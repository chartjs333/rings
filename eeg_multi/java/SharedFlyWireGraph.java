import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.IntStream;

/**
 * Single immutable FlyWire v783 topology shared across all patients and all channels in one JVM.
 *
 * <p>Stores the 4-byte locality-tiled packed edges, frequency-sorted per-tile weight dictionaries,
 * exact outgoing CSR for sparse bursts, single internal-index-to-FlyWire-ID table, and the shared
 * unit mathematical upper bound {@code U1} with precomputed directed-rounding positive/absolute edge
 * sums for fast per-patient and per-channel strict IEEE-754 upper-bound verification.
 */
public final class SharedFlyWireGraph {
    public static final int CHANNELS = 28;
    public static final double TAU = 2.0 * Math.PI;
    public static final double OMEGA_DT = TAU * 10.0 * 0.001;
    public static final double INV_TAU = 1.0 / TAU;
    public static final double HALF_PI = Math.PI / 2.0;
    private static final int TILED_MIN_NODES = 2048;

    public final int nodes;
    public final long totalEdges;
    public final int stimulus;
    public final long stimulusFlywireId;
    public final long[] flywireIds;
    public final boolean tiledMode;

    // Fallback CSR (used only when nodes < TILED_MIN_NODES or unsorted CSR)
    public final int[] row, pre;
    public final double[] weights;

    // Tiled packed CSC-push + exact outgoing CSR (shared immutable across all patients)
    public final int[] order, invOrder;
    public final int stimPerm;
    public final PackedTile[] tiles;
    public final int tileBits, tilePow2, dstMask;
    public final int[] outRow, outDst;
    public final double[] outW;

    // Shared unit upper bound + rigorous directed-rounding per-node sums (in perm order)
    public final double[] unitBoundPerm;
    public final double[] u1PosUpPerm;
    public final double[] u1AbsUpPerm;
    public final double[] onePosUpPerm;
    public final double[] oneAbsUpPerm;
    public final int[] inDegPerm;

    public final double graphLoadSeconds;
    public final double graphPrepareSeconds;

    /** Result of strict per-channel IEEE-754 upper-bound verification. */
    public record ChannelBound(
            boolean verified,
            double maxPosDrive,
            int candidateCount,
            int[] candidateOrigIndices,
            long[] candidateFlywireIds
    ) {}

    /** Result of strict per-patient (28-channel) IEEE-754 upper-bound verification. */
    public record PatientBounds(
            boolean allChannelsVerified,
            double patientMaxPosDrive,
            int unionCandidateCount,
            int[] permToCand,
            int[] candToOrig,
            int[] candChannelMask,
            ChannelBound[] channels
    ) {}

    /** Per-tile primitive double->index weight interner with frequency-sorted dictionary finalization. */
    private static final class WeightDictBuilder {
        private long[] keys;
        private int[] vals;
        private int[] freq;
        private double[] uniq;
        private int mask, size, threshold;

        WeightDictBuilder(int initCap) {
            int cap = 16;
            while (cap < initCap) cap <<= 1;
            keys = new long[cap];
            vals = new int[cap];
            Arrays.fill(vals, -1);
            freq = new int[Math.max(16, initCap >>> 1)];
            uniq = new double[freq.length];
            mask = cap - 1;
            threshold = (cap * 2) / 3;
        }

        int intern(double w) {
            long bits = Double.doubleToRawLongBits(w);
            int slot = mix(bits) & mask;
            while (true) {
                int v = vals[slot];
                if (v < 0) {
                    int id = size++;
                    keys[slot] = bits;
                    vals[slot] = id;
                    if (id == uniq.length) {
                        uniq = Arrays.copyOf(uniq, uniq.length << 1);
                        freq = Arrays.copyOf(freq, freq.length << 1);
                    }
                    uniq[id] = w;
                    freq[id] = 1;
                    if (size >= threshold) rehash();
                    return id;
                }
                if (keys[slot] == bits) {
                    freq[v]++;
                    return v;
                }
                slot = (slot + 1) & mask;
            }
        }

        private void rehash() {
            int nCap = keys.length << 1;
            long[] nKeys = new long[nCap];
            int[] nVals = new int[nCap];
            Arrays.fill(nVals, -1);
            int nMask = nCap - 1;
            for (int i = 0; i < keys.length; i++) {
                int v = vals[i];
                if (v >= 0) {
                    int s = mix(keys[i]) & nMask;
                    while (nVals[s] >= 0) s = (s + 1) & nMask;
                    nKeys[s] = keys[i];
                    nVals[s] = v;
                }
            }
            keys = nKeys;
            vals = nVals;
            mask = nMask;
            threshold = (nCap * 2) / 3;
        }

        private static int mix(long z) {
            z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L;
            z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL;
            return (int) (z ^ (z >>> 31));
        }

        double[] finalizeFrequencySorted(int[] edgePack, int tileBits, int dstMask) {
            int n = size;
            long[] sort = new long[n];
            for (int i = 0; i < n; i++) {
                sort[i] = (((long) (0x7FFFFFFF - freq[i])) << 32) | (i & 0xFFFFFFFFL);
            }
            Arrays.sort(sort);
            int[] remap = new int[n];
            double[] dict = new double[n];
            for (int newId = 0; newId < n; newId++) {
                int oldId = (int) sort[newId];
                remap[oldId] = newId;
                dict[newId] = uniq[oldId];
            }
            for (int j = 0; j < edgePack.length; j++) {
                int p = edgePack[j];
                int dst = p & dstMask;
                int oldId = p >>> tileBits;
                edgePack[j] = (remap[oldId] << tileBits) | dst;
            }
            return dict;
        }
    }

    /** Immutable locality tile storing incoming edges in strictly ascending original CSR source order. */
    public static final class PackedTile {
        public final int first, count, stimLocal, edgeCount;
        public final int[] srcsPerm;
        public final int[] edgePtr;
        public final int[] edgePack;
        public final double[] dict;
        public final char[] targets;
        public final double[] weights;

        PackedTile(int nodes, int[] row, int[] pre, double[] w, int[] order, int[] invOrder,
                   int first, int limit, int stimulus, int tileBits, int dstMask, int[] scratchCount) {
            this.first = first;
            this.count = limit - first;
            if (count > 65535) throw new IllegalStateException("Tile exceeds 16-bit target index");
            int sl = -1, totalM = 0, nonEmpty = 0;
            for (int r = 0; r < count; r++) {
                int orig = order[first + r];
                if (orig == stimulus) sl = r;
                int e0 = row[orig], e1 = row[orig + 1];
                totalM += (e1 - e0);
                for (int e = e0; e < e1; e++) {
                    if (scratchCount[pre[e]]++ == 0) nonEmpty++;
                }
            }
            this.stimLocal = sl;
            this.edgeCount = totalM;
            int[] origSrcs = new int[nonEmpty];
            this.srcsPerm = new int[nonEmpty];
            this.edgePtr = new int[nonEmpty + 1];
            int idx = 0, off = 0;
            for (int s = 0; s < nodes; s++) {
                int c = scratchCount[s];
                if (c != 0) {
                    origSrcs[idx] = s;
                    srcsPerm[idx] = invOrder[s];
                    edgePtr[idx] = off;
                    scratchCount[s] = off;
                    off += c;
                    idx++;
                }
            }
            edgePtr[nonEmpty] = off;

            int maxDict = (tileBits >= 31) ? 0 : (1 << (31 - tileBits));
            WeightDictBuilder builder = maxDict > 0 ? new WeightDictBuilder(Math.min(Math.max(64, totalM >>> 3), 16384)) : null;
            int[] pack = builder != null ? new int[totalM] : null;
            boolean overflow = (builder == null);

            if (!overflow) {
                for (int r = 0; r < count && !overflow; r++) {
                    int orig = order[first + r];
                    for (int e = row[orig]; e < row[orig + 1]; e++) {
                        int wid = builder.intern(w[e]);
                        if (wid >= maxDict) { overflow = true; break; }
                        int j = scratchCount[pre[e]]++;
                        pack[j] = (wid << tileBits) | r;
                    }
                }
            }

            if (!overflow) {
                this.dict = builder.finalizeFrequencySorted(pack, tileBits, dstMask);
                this.edgePack = pack;
                this.targets = null;
                this.weights = null;
            } else {
                for (int i = 0; i < nonEmpty; i++) scratchCount[origSrcs[i]] = edgePtr[i];
                char[] tg = new char[totalM];
                double[] wt = new double[totalM];
                for (int r = 0; r < count; r++) {
                    int orig = order[first + r];
                    char cr = (char) r;
                    for (int e = row[orig]; e < row[orig + 1]; e++) {
                        int j = scratchCount[pre[e]]++;
                        tg[j] = cr;
                        wt[j] = w[e];
                    }
                }
                this.edgePack = null;
                this.dict = null;
                this.targets = tg;
                this.weights = wt;
            }
            for (int i = 0; i < nonEmpty; i++) scratchCount[origSrcs[i]] = 0;
        }

        private PackedTile(int first, int count, int stimLocal, int edgeCount,
                           int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                           char[] targets, double[] weights) {
            this.first = first;
            this.count = count;
            this.stimLocal = stimLocal;
            this.edgeCount = edgeCount;
            this.srcsPerm = srcsPerm;
            this.edgePtr = edgePtr;
            this.edgePack = edgePack;
            this.dict = dict;
            this.targets = targets;
            this.weights = weights;
        }

        public PackedTile projectHot(long[] hotBits) {
            int nSrc = srcsPerm.length;
            int keptSrc = 0, keptEdges = 0;
            for (int si = 0; si < nSrc; si++) {
                int sp = srcsPerm[si];
                if ((hotBits[sp >>> 6] & (1L << sp)) != 0L) {
                    keptSrc++;
                    keptEdges += (edgePtr[si + 1] - edgePtr[si]);
                }
            }
            int[] hSrc = new int[keptSrc];
            int[] hPtr = new int[keptSrc + 1];
            if (edgePack != null) {
                int[] hPack = new int[keptEdges];
                int k = 0, off = 0;
                for (int si = 0; si < nSrc; si++) {
                    int sp = srcsPerm[si];
                    if ((hotBits[sp >>> 6] & (1L << sp)) != 0L) {
                        int e0 = edgePtr[si], len = edgePtr[si + 1] - e0;
                        hSrc[k] = sp;
                        hPtr[k] = off;
                        System.arraycopy(edgePack, e0, hPack, off, len);
                        off += len;
                        k++;
                    }
                }
                hPtr[keptSrc] = off;
                return new PackedTile(first, count, stimLocal, keptEdges, hSrc, hPtr, hPack, dict, null, null);
            } else {
                char[] hTg = new char[keptEdges];
                double[] hWt = new double[keptEdges];
                int k = 0, off = 0;
                for (int si = 0; si < nSrc; si++) {
                    int sp = srcsPerm[si];
                    if ((hotBits[sp >>> 6] & (1L << sp)) != 0L) {
                        int e0 = edgePtr[si], len = edgePtr[si + 1] - e0;
                        hSrc[k] = sp;
                        hPtr[k] = off;
                        System.arraycopy(targets, e0, hTg, off, len);
                        System.arraycopy(weights, e0, hWt, off, len);
                        off += len;
                        k++;
                    }
                }
                hPtr[keptSrc] = off;
                return new PackedTile(first, count, stimLocal, keptEdges, hSrc, hPtr, null, null, hTg, hWt);
            }
        }
    }

    /** Load a RINGSCSR binary graph once and build all shared immutable structures. */
    public static SharedFlyWireGraph load(Path path, long stimulusFlywireId) throws IOException {
        long t0 = System.nanoTime();
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = ch.size();
            if (size < 24) throw new IOException("Truncated graph header");
            ByteBuffer hdr = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, hdr);
            hdr.flip();
            byte[] magic = new byte[8];
            hdr.get(magic);
            if (!Arrays.equals(magic, "RINGSCSR".getBytes(StandardCharsets.US_ASCII))) {
                throw new IOException("Expected RINGSCSR header");
            }
            long nLong = hdr.getLong();
            long mLong = hdr.getLong();
            if (nLong < 1 || nLong > Integer.MAX_VALUE / CHANNELS || mLong < 0 ||
                    mLong > Integer.MAX_VALUE - 8 || size != 32 + 16 * nLong + 12 * mLong) {
                throw new IOException("Invalid or unsupported graph dimensions or length");
            }
            int n = (int) nLong;
            int m = (int) mLong;
            ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);

            long[] ids = new long[n];
            int stim = -1;
            int rem = n, idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                for (int k = 0; k < take; k++, idx++) {
                    long id = buf.getLong();
                    ids[idx] = id;
                    if (id == stimulusFlywireId) {
                        if (stim >= 0) throw new IOException("Duplicate stimulus root");
                        stim = idx;
                    }
                }
                rem -= take;
            }
            if (stim < 0) throw new IOException("Stimulus root absent from graph: " + stimulusFlywireId);

            int[] row = new int[n + 1];
            rem = n + 1;
            idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                for (int k = 0; k < take; k++, idx++) {
                    long offset = buf.getLong();
                    if (offset < 0 || offset > m || (idx == 0 ? offset != 0 : offset < row[idx - 1])) {
                        throw new IOException("Invalid CSR row offset at index " + idx);
                    }
                    row[idx] = (int) offset;
                }
                rem -= take;
            }
            if (row[n] != m) throw new IOException("Last CSR offset differs from edge count");

            int[] pre = new int[m];
            rem = m;
            idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 4);
                buf.clear().limit(take * 4);
                readFully(ch, buf);
                buf.flip();
                buf.asIntBuffer().get(pre, idx, take);
                for (int k = idx; k < idx + take; k++) {
                    if (pre[k] < 0 || pre[k] >= n) throw new IOException("Invalid presynaptic node at edge " + k);
                }
                idx += take;
                rem -= take;
            }

            double[] weights = new double[m];
            rem = m;
            idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                buf.asDoubleBuffer().get(weights, idx, take);
                for (int k = idx; k < idx + take; k++) {
                    if (!Double.isFinite(weights[k])) throw new IOException("Nonfinite weight at edge " + k);
                }
                idx += take;
                rem -= take;
            }
            double loadSec = (System.nanoTime() - t0) * 1e-9;
            return new SharedFlyWireGraph(ids, row, pre, weights, stim, stimulusFlywireId, loadSec);
        }
    }

    public SharedFlyWireGraph(long[] flywireIds, int[] row, int[] pre, double[] weights,
                              int stimulus, long stimulusFlywireId, double loadSeconds) {
        long tPrep = System.nanoTime();
        this.nodes = row.length - 1;
        this.totalEdges = pre.length;
        this.stimulus = stimulus;
        this.stimulusFlywireId = stimulusFlywireId;
        this.flywireIds = flywireIds;
        this.graphLoadSeconds = loadSeconds;

        boolean strictlySorted = true;
        for (int n = 0; n < nodes; n++) {
            int start = row[n], end = row[n + 1];
            if (end < start) throw new IllegalArgumentException("Decreasing CSR offsets");
            for (int e = start; e < end; e++) {
                int p = pre[e];
                if (p < 0 || p >= nodes || !Double.isFinite(weights[e])) {
                    throw new IllegalArgumentException("Invalid CSR edge " + e);
                }
                if (e > start && p <= pre[e - 1]) strictlySorted = false;
            }
        }

        boolean forceTiled = Boolean.getBoolean("rings.multi.forceTiled");
        if (strictlySorted && (nodes >= TILED_MIN_NODES || forceTiled) && pre.length > 0) {
            this.tiledMode = true;
            this.row = null;
            this.pre = null;
            this.weights = null;

            int m = pre.length;
            int[] oRow = new int[nodes + 1];
            for (int e = 0; e < m; e++) oRow[pre[e] + 1]++;
            for (int i = 0; i < nodes; i++) oRow[i + 1] += oRow[i];
            int[] oDst = new int[m];
            double[] oW = new double[m];
            int[] cur = oRow.clone();
            for (int n = 0; n < nodes; n++) {
                for (int e = row[n]; e < row[n + 1]; e++) {
                    int pos = cur[pre[e]]++;
                    oDst[pos] = n;
                    oW[pos] = weights[e];
                }
            }
            this.outRow = oRow;
            this.outDst = oDst;
            this.outW = oW;

            int depth = chooseDepth(nodes);
            int numTiles = 1 << depth;
            int passes = Integer.getInteger("rings.multi.bisectPasses", 4);
            this.order = computeRecursiveBisection(nodes, row, pre, oRow, oDst, depth, Math.max(1, passes));
            this.invOrder = new int[nodes];
            for (int i = 0; i < nodes; i++) invOrder[order[i]] = i;
            this.stimPerm = invOrder[stimulus];

            int[] tileStarts = computeAlignedTileStarts(nodes, numTiles);
            int actualTiles = tileStarts.length - 1;
            int maxTile = 1;
            for (int b = 0; b < actualTiles; b++) {
                int len = tileStarts[b + 1] - tileStarts[b];
                if (len > maxTile) maxTile = len;
            }
            int pow2 = 1, bits = 0;
            while (pow2 < maxTile) { pow2 <<= 1; bits++; }
            this.tileBits = bits;
            this.tilePow2 = pow2;
            this.dstMask = pow2 - 1;

            this.tiles = buildTilesParallel(nodes, row, pre, weights, order, invOrder, tileStarts, stimulus, bits, dstMask);

            double[] uOrig = computeUnitBound(nodes, row, pre, weights, stimulus);
            if (uOrig != null) {
                double[] uPerm = new double[nodes];
                for (int i = 0; i < nodes; i++) uPerm[i] = uOrig[order[i]];
                this.unitBoundPerm = uPerm;
                double[] upPos = new double[nodes];
                double[] upAbs = new double[nodes];
                double[] oPos = new double[nodes];
                double[] oAbs = new double[nodes];
                int[] degArr = new int[nodes];
                precomputeDirectedBoundSums(nodes, tiles, tileBits, dstMask, uPerm, upPos, upAbs, oPos, oAbs, degArr);
                this.u1PosUpPerm = upPos;
                this.u1AbsUpPerm = upAbs;
                this.onePosUpPerm = oPos;
                this.oneAbsUpPerm = oAbs;
                this.inDegPerm = degArr;
            } else {
                this.unitBoundPerm = null;
                this.u1PosUpPerm = null;
                this.u1AbsUpPerm = null;
                this.onePosUpPerm = null;
                this.oneAbsUpPerm = null;
                this.inDegPerm = null;
            }
        } else {
            this.tiledMode = false;
            this.row = row;
            this.pre = pre;
            this.weights = weights;
            this.order = null;
            this.invOrder = null;
            this.stimPerm = stimulus;
            this.tiles = null;
            this.tileBits = 0;
            this.tilePow2 = 0;
            this.dstMask = 0;
            this.outRow = null;
            this.outDst = null;
            this.outW = null;
            double[] uOrig = computeUnitBound(nodes, row, pre, weights, stimulus);
            this.unitBoundPerm = uOrig;
            if (uOrig != null) {
                double[] upPos = new double[nodes];
                double[] upAbs = new double[nodes];
                double[] oPos = new double[nodes];
                double[] oAbs = new double[nodes];
                int[] degArr = new int[nodes];
                for (int i = 0; i < nodes; i++) {
                    double sp = 0.0, sa = 0.0, op = 0.0, oa = 0.0;
                    int e0 = row[i], e1 = row[i + 1];
                    degArr[i] = e1 - e0;
                    for (int e = e0; e < e1; e++) {
                        double w = weights[e];
                        double us = uOrig[pre[e]];
                        double aw = Math.abs(w);
                        if (w > 0.0) {
                            sp = addUp(sp, mulUp(w, us));
                            op = addUp(op, w);
                        }
                        sa = addUp(sa, mulUp(aw, us));
                        oa = addUp(oa, aw);
                    }
                    upPos[i] = sp;
                    upAbs[i] = sa;
                    oPos[i] = op;
                    oAbs[i] = oa;
                }
                this.u1PosUpPerm = upPos;
                this.u1AbsUpPerm = upAbs;
                this.onePosUpPerm = oPos;
                this.oneAbsUpPerm = oAbs;
                this.inDegPerm = degArr;
            } else {
                this.u1PosUpPerm = null;
                this.u1AbsUpPerm = null;
                this.onePosUpPerm = null;
                this.oneAbsUpPerm = null;
                this.inDegPerm = null;
            }
        }
        this.graphPrepareSeconds = (System.nanoTime() - tPrep) * 1e-9;
    }

    /** Rigorous upward-rounded IEEE-754 float64 sum for nonnegative operands. */
    private static double addUp(double a, double b) {
        double s = a + b;
        return (a == 0.0 || b == 0.0) ? s : Math.nextUp(s);
    }

    /** Rigorous upward-rounded IEEE-754 float64 product for nonnegative operands. */
    private static double mulUp(double a, double b) {
        double p = a * b;
        return (a == 0.0 || b == 0.0) ? 0.0 : Math.nextUp(p);
    }

    private static void precomputeDirectedBoundSums(
            int nodes, PackedTile[] tiles, int tileBits, int dstMask, double[] u1Perm,
            double[] u1PosUp, double[] u1AbsUp, double[] onePosUp, double[] oneAbsUp, int[] inDeg) {
        IntStream.range(0, tiles.length).parallel().forEach(tid -> {
            PackedTile tile = tiles[tid];
            int count = tile.count;
            int first = tile.first;
            double[] sp = new double[count];
            double[] sa = new double[count];
            double[] op = new double[count];
            double[] oa = new double[count];
            int[] deg = new int[count];
            int nSrc = tile.srcsPerm.length;
            if (tile.edgePack != null) {
                int[] ep = tile.edgePack;
                double[] dict = tile.dict;
                for (int si = 0; si < nSrc; si++) {
                    double us = u1Perm[tile.srcsPerm[si]];
                    for (int j = tile.edgePtr[si], j1 = tile.edgePtr[si + 1]; j < j1; j++) {
                        int p = ep[j];
                        int dst = p & dstMask;
                        double w = dict[p >>> tileBits];
                        double aw = Math.abs(w);
                        deg[dst]++;
                        if (w > 0.0) {
                            sp[dst] = addUp(sp[dst], mulUp(w, us));
                            op[dst] = addUp(op[dst], w);
                        }
                        sa[dst] = addUp(sa[dst], mulUp(aw, us));
                        oa[dst] = addUp(oa[dst], aw);
                    }
                }
            } else {
                char[] tg = tile.targets;
                double[] wt = tile.weights;
                for (int si = 0; si < nSrc; si++) {
                    double us = u1Perm[tile.srcsPerm[si]];
                    for (int j = tile.edgePtr[si], j1 = tile.edgePtr[si + 1]; j < j1; j++) {
                        int dst = tg[j] & dstMask;
                        double w = wt[j];
                        double aw = Math.abs(w);
                        deg[dst]++;
                        if (w > 0.0) {
                            sp[dst] = addUp(sp[dst], mulUp(w, us));
                            op[dst] = addUp(op[dst], w);
                        }
                        sa[dst] = addUp(sa[dst], mulUp(aw, us));
                        oa[dst] = addUp(oa[dst], aw);
                    }
                }
            }
            System.arraycopy(sp, 0, u1PosUp, first, count);
            System.arraycopy(sa, 0, u1AbsUp, first, count);
            System.arraycopy(op, 0, onePosUp, first, count);
            System.arraycopy(oa, 0, oneAbsUp, first, count);
            System.arraycopy(deg, 0, inDeg, first, count);
        });
    }

    /**
     * Strictly verifies IEEE-754 float64 monotonicity {@code F(U) <= U} for a single channel's
     * {@code maxPosDrive} in O(N) using the shared precomputed upward-rounded graph sums.
     *
     * <p>Returns {@code verified = false} (triggering automatic fallback to full scoring across all
     * nodes) whenever {@code unitBoundPerm == null}, {@code threshold <= 0}, or any node fails the
     * strict directed-rounding proof.
     */
    public ChannelBound verifyChannelBound(double maxPosDrive, double threshold) {
        if (unitBoundPerm == null || u1PosUpPerm == null || !(threshold > 0.0)) {
            return new ChannelBound(false, maxPosDrive, nodes, null, null);
        }
        if (maxPosDrive <= 0.0) {
            return new ChannelBound(true, 0.0, 0, new int[0], new long[0]);
        }

        double scale = maxPosDrive * (1.0 + 1e-6);
        double margin = Math.max(1e-8, 1e-6 * maxPosDrive);
        // Because U[j] = fl(fl(u1[j] * scale) + margin), exact real U[j] <= scaleHi * u1[j] + marginHi
        // where scaleHi = scale * (1 + 2^-50) and marginHi = margin * (1 + 2^-50) + Double.MIN_VALUE.
        double scaleHi = Math.nextUp(scale * (1.0 + 0x1.0p-50));
        double marginHi = Math.nextUp(margin * (1.0 + 0x1.0p-50)) + Double.MIN_VALUE;
        if (!Double.isFinite(scaleHi) || !Double.isFinite(marginHi)) {
            return new ChannelBound(false, maxPosDrive, nodes, null, null);
        }

        int candCount = 0;
        int[] candBuf = new int[Math.min(nodes, 4096)];
        for (int i = 0; i < nodes; i++) {
            double base = unitBoundPerm[i];
            double ui = base > 0.0 ? (base * scale + margin) : margin;
            if (!Double.isFinite(ui)) {
                return new ChannelBound(false, maxPosDrive, nodes, null, null);
            }
            // Rigorous IEEE-754 upper bound on exact real sum_{w>0} w * U[pre] and sum |w| * U[pre]
            double sPosUp = addUp(mulUp(scaleHi, u1PosUpPerm[i]), mulUp(marginHi, onePosUpPerm[i]));
            double sAbsUp = addUp(mulUp(scaleHi, u1AbsUpPerm[i]), mulUp(marginHi, oneAbsUpPerm[i]));
            double epsFactor = Math.nextUp(2.0 * (inDegPerm[i] + 1) * 0x1.0p-52);
            double slackUp = mulUp(epsFactor, sAbsUp);
            double sFpUp = addUp(sPosUp, slackUp);
            double coupledUp = mulUp(0.4, sFpUp);
            double rhs = (i == stimPerm) ? addUp(maxPosDrive, coupledUp) : coupledUp;
            if (!Double.isFinite(rhs) || rhs > ui) {
                return new ChannelBound(false, maxPosDrive, nodes, null, null);
            }
            if (ui > threshold) {
                if (candCount == candBuf.length) candBuf = Arrays.copyOf(candBuf, candBuf.length << 1);
                candBuf[candCount++] = i;
            }
        }
        int[] origIdx = new int[candCount];
        long[] fwIds = new long[candCount];
        for (int k = 0; k < candCount; k++) {
            int orig = tiledMode ? order[candBuf[k]] : candBuf[k];
            origIdx[k] = orig;
            fwIds[k] = flywireIds[orig];
        }
        Arrays.sort(origIdx);
        for (int k = 0; k < candCount; k++) fwIds[k] = flywireIds[origIdx[k]];
        return new ChannelBound(true, maxPosDrive, candCount, origIdx, fwIds);
    }

    /**
     * Verifies strict upper bounds individually for every one of the 28 channels of a patient,
     * and constructs the union candidate table for scoring (automatically falling back to all
     * nodes if any channel cannot be strictly proved).
     */
    public PatientBounds verifyPatientBounds(double[] driveOrig, int steps, double threshold) {
        double[] chMax = new double[CHANNELS];
        double patMax = 0.0;
        for (int t = 0; t < steps; t++) {
            int base = t * CHANNELS;
            for (int c = 0; c < CHANNELS; c++) {
                double v = driveOrig[base + c];
                if (v > chMax[c]) chMax[c] = v;
                if (v > patMax) patMax = v;
            }
        }
        ChannelBound[] chBounds = new ChannelBound[CHANNELS];
        boolean allOk = true;
        for (int c = 0; c < CHANNELS; c++) {
            chBounds[c] = verifyChannelBound(chMax[c], threshold);
            if (!chBounds[c].verified()) allOk = false;
        }
        int[] permToCand = new int[nodes];
        if (!allOk) {
            for (int i = 0; i < nodes; i++) permToCand[i] = i;
            int[] candToOrig = new int[nodes];
            for (int p = 0; p < nodes; p++) candToOrig[p] = tiledMode ? order[p] : p;
            int[] mask = new int[nodes];
            Arrays.fill(mask, (1 << CHANNELS) - 1);
            return new PatientBounds(false, patMax, nodes, permToCand, candToOrig, mask, chBounds);
        }

        int[] permMask = new int[nodes];
        for (int c = 0; c < CHANNELS; c++) {
            int bit = 1 << c;
            int[] origs = chBounds[c].candidateOrigIndices();
            for (int orig : origs) {
                int p = tiledMode ? invOrder[orig] : orig;
                permMask[p] |= bit;
            }
        }
        int unionCnt = 0;
        for (int p = 0; p < nodes; p++) {
            if (permMask[p] != 0) permToCand[p] = unionCnt++;
            else permToCand[p] = -1;
        }
        int[] candToOrig = new int[unionCnt];
        int[] candMask = new int[unionCnt];
        for (int p = 0; p < nodes; p++) {
            int ci = permToCand[p];
            if (ci >= 0) {
                candToOrig[ci] = tiledMode ? order[p] : p;
                candMask[ci] = permMask[p];
            }
        }
        return new PatientBounds(true, patMax, unionCnt, permToCand, candToOrig, candMask, chBounds);
    }

    private static int chooseDepth(int nodes) {
        int override = Integer.getInteger("rings.multi.tileDepth", -1);
        if (override >= 1 && override <= 11 && (nodes >>> override) >= 64) return override;
        int d = 4;
        while ((nodes >>> d) > 600 && d < 8) d++;
        while ((nodes >>> d) < 128 && d > 1) d--;
        return d;
    }

    private static int[] computeAlignedTileStarts(int nodes, int targetTiles) {
        int[] raw = new int[targetTiles + 1];
        int k = 0;
        raw[k++] = 0;
        for (int b = 1; b < targetTiles; b++) {
            int pos = ((int) ((long) b * nodes / targetTiles)) & ~63;
            if (pos > raw[k - 1] && pos < nodes) raw[k++] = pos;
        }
        raw[k++] = nodes;
        return Arrays.copyOf(raw, k);
    }

    private static double[] computeUnitBound(int nodes, int[] row, int[] pre, double[] weights, int stimulus) {
        double[] u = new double[nodes];
        double[] next = new double[nodes];
        u[stimulus] = 1.0;
        int chunks = Math.min(32, Math.max(1, nodes / 1024));
        for (int it = 0; it < 24; it++) {
            double[] curU = u, nxtU = next;
            double[] chunkDiff = new double[chunks];
            boolean[] bad = new boolean[1];
            IntStream.range(0, chunks).parallel().forEach(ch -> {
                int i0 = (int) ((long) ch * nodes / chunks);
                int i1 = (int) ((long) (ch + 1) * nodes / chunks);
                double md = 0.0;
                for (int i = i0; i < i1; i++) {
                    double s = 0.0;
                    for (int e = row[i]; e < row[i + 1]; e++) {
                        double w = weights[e];
                        if (w > 0.0) s += w * curU[pre[e]];
                    }
                    double val = (i == stimulus ? 1.0 : 0.0) + 0.4 * s;
                    if (!Double.isFinite(val) || val > 1e6) { bad[0] = true; return; }
                    nxtU[i] = val;
                    double d = Math.abs(val - curU[i]);
                    if (d > md) md = d;
                }
                chunkDiff[ch] = md;
            });
            if (bad[0]) return null;
            double[] tmp = u; u = next; next = tmp;
            double maxDiff = 0.0;
            for (double d : chunkDiff) if (d > maxDiff) maxDiff = d;
            if (maxDiff <= 1e-11) return u;
        }
        return null;
    }

    private static int[] computeRecursiveBisection(int nodes, int[] row, int[] pre,
                                                   int[] outOff, int[] outTgt, int depth, int passes) {
        int[] order = new int[nodes];
        for (int i = 0; i < nodes; i++) order[i] = i;
        int[] partId = new int[nodes];
        float[] coord = new float[nodes];
        long[] sortKeys = new long[nodes];

        int numSegs = 1;
        int[] segStart = new int[1 << depth];
        int[] segEnd = new int[1 << depth];
        segStart[0] = 0;
        segEnd[0] = nodes;

        for (int d = 0; d < depth; d++) {
            for (int s = 0; s < numSegs; s++) {
                int a = segStart[s], b = segEnd[s], len = b - a;
                float inv = len > 1 ? 1.0f / (len - 1) : 0.0f;
                for (int i = a; i < b; i++) {
                    int u = order[i];
                    partId[u] = s;
                    coord[u] = (i - a) * inv;
                }
            }
            int iters = (d == 0) ? passes + 2 : passes;
            for (int p = 0; p < iters; p++) {
                if (numSegs < 8) {
                    int chunks = 32;
                    IntStream.range(0, chunks).parallel().forEach(ch -> {
                        int i0 = (int) ((long) ch * nodes / chunks);
                        int i1 = (int) ((long) (ch + 1) * nodes / chunks);
                        for (int i = i0; i < i1; i++) {
                            int u = order[i];
                            int s = partId[u];
                            float sum = 0.0f;
                            int deg = 0;
                            for (int e = row[u]; e < row[u + 1]; e++) {
                                int v = pre[e];
                                if (partId[v] == s) { sum += coord[v]; deg++; }
                            }
                            for (int e = outOff[u]; e < outOff[u + 1]; e++) {
                                int v = outTgt[e];
                                if (partId[v] == s) { sum += coord[v]; deg++; }
                            }
                            float c = deg > 0 ? sum / deg : coord[u];
                            sortKeys[i] = (((long) Float.floatToRawIntBits(c)) << 32) | (u & 0xFFFFFFFFL);
                        }
                    });
                    for (int s = 0; s < numSegs; s++) Arrays.parallelSort(sortKeys, segStart[s], segEnd[s]);
                } else {
                    final int[] curStart = segStart, curEnd = segEnd;
                    IntStream.range(0, numSegs).parallel().forEach(s -> {
                        int a = curStart[s], b = curEnd[s];
                        for (int i = a; i < b; i++) {
                            int u = order[i];
                            float sum = 0.0f;
                            int deg = 0;
                            for (int e = row[u]; e < row[u + 1]; e++) {
                                int v = pre[e];
                                if (partId[v] == s) { sum += coord[v]; deg++; }
                            }
                            for (int e = outOff[u]; e < outOff[u + 1]; e++) {
                                int v = outTgt[e];
                                if (partId[v] == s) { sum += coord[v]; deg++; }
                            }
                            float c = deg > 0 ? sum / deg : coord[u];
                            sortKeys[i] = (((long) Float.floatToRawIntBits(c)) << 32) | (u & 0xFFFFFFFFL);
                        }
                        Arrays.sort(sortKeys, a, b);
                    });
                }
                for (int s = 0; s < numSegs; s++) {
                    int a = segStart[s], b = segEnd[s], len = b - a;
                    float inv = len > 1 ? 1.0f / (len - 1) : 0.0f;
                    for (int i = a; i < b; i++) {
                        int u = (int) sortKeys[i];
                        order[i] = u;
                        coord[u] = (i - a) * inv;
                    }
                }
            }
            int[] nextStart = new int[1 << depth];
            int[] nextEnd = new int[1 << depth];
            for (int s = 0; s < numSegs; s++) {
                int a = segStart[s], b = segEnd[s], mid = (a + b) >>> 1;
                nextStart[2 * s] = a; nextEnd[2 * s] = mid;
                nextStart[2 * s + 1] = mid; nextEnd[2 * s + 1] = b;
            }
            segStart = nextStart;
            segEnd = nextEnd;
            numSegs <<= 1;
        }
        return order;
    }

    private static PackedTile[] buildTilesParallel(int nodes, int[] row, int[] pre, double[] w,
                                                   int[] order, int[] invOrder, int[] tileStarts,
                                                   int stimulus, int tileBits, int dstMask) {
        int numTiles = tileStarts.length - 1;
        PackedTile[] tiles = new PackedTile[numTiles];
        ThreadLocal<int[]> tlScratch = ThreadLocal.withInitial(() -> new int[nodes]);
        try {
            IntStream.range(0, numTiles).parallel().forEach(b -> {
                tiles[b] = new PackedTile(nodes, row, pre, w, order, invOrder,
                    tileStarts[b], tileStarts[b + 1], stimulus, tileBits, dstMask, tlScratch.get());
            });
        } finally {
            tlScratch.remove();
        }
        return tiles;
    }

    private static void readFully(FileChannel ch, ByteBuffer buf) throws IOException {
        while (buf.hasRemaining()) {
            if (ch.read(buf) < 0) throw new IOException("Unexpected EOF in binary input");
        }
    }

    public static double advance(double previous, double input) {
        double raw = previous + OMEGA_DT + input * 0.001;
        if (raw >= -3.14 && raw <= 3.14) return raw;
        if (!Double.isFinite(raw)) throw new ArithmeticException("Nonfinite RINGS phase");
        double a = Math.abs(raw) <= 1048576.0
            ? raw - TAU * Math.floor((raw + Math.PI) * INV_TAU)
            : Math.IEEEremainder(raw, TAU);
        if (a < -Math.PI) a += TAU;
        if (a >= Math.PI) a -= TAU;
        return a;
    }

    public static double advanceZero(double phi, int k) {
        for (int m = 0; m < k; m++) {
            double raw = phi + OMEGA_DT;
            if (raw >= -3.14 && raw <= 3.14) {
                phi = raw;
            } else {
                double a = raw - TAU * Math.floor((raw + Math.PI) * INV_TAU);
                if (a < -Math.PI) a += TAU;
                if (a >= Math.PI) a -= TAU;
                phi = a;
            }
        }
        return phi;
    }
}
