import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.Phaser;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;

/**
 * Exact, high-throughput CPU MIDI renderer for RINGS.
 *
 * <p>Preserves exact IEEE-754 float64 arithmetic (-XX:-UseFMA), exact CSR incoming summation order,
 * exact phase wrap to [-pi, pi), exact MIDI score parsing, exact amplitude journals, and exact PCM16
 * WAV synthesis. Combines:
 * <ul>
 *   <li>Single-JVM fused pipeline (MIDI score -> simulation -> WAV audio) with concurrent geometry load.</li>
 *   <li>Strict IEEE-754 verified upper-bound candidate proof (F(U) <= U) reducing journal/track scanning
 *       from all nodes to only provably reachable above-threshold candidates (with exact full fallback).</li>
 *   <li>Per-voice independent simulation clock with exact duplicate-timeline coalescing, leading/mid-piece
 *       silence jumping, trailing exact-zero early exit, and a CSR sparse-frontier fast-path for low-activity
 *       ticks (including closed-gate half-cycles and early phase drift).</li>
 *   <li>Dynamic compact SIMD stride (1/2/4/8/16/32) with 4-byte packed tile edges and per-tile exact
 *       bit-for-bit weight dictionaries that fit in L1/L2 cache, plus an L1 active-source bitset.</li>
 * </ul>
 */
public final class MidiCpu {
    public static final int CHANNELS = 28;
    static final double TAU = 2.0 * Math.PI;
    static final double OMEGA_DT = TAU * 10.0 * 0.001;
    static final double INV_TAU = 1.0 / TAU;
    static final double HALF_PI = Math.PI / 2.0;

    private static final int TILED_MIN_NODES = 2048;
    private static final int SPARSE_ACT_LIMIT = 256;
    private static final int SPARSE_AWAKE_LIMIT = 2048;
    private static final int SPARSE_CAND_LIMIT = 4096;
    private static final int JOURNAL_MEM_CAP = 65536; // ~1 MB per voice before spilling to temp file
    private static final boolean PROFILE = Boolean.getBoolean("rings.midi.profile");

    interface Kernel {
        String name();

        boolean pushTilePacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                               long[] oldActiveBits, double[] old, double[] sumTile,
                               int count, int activeSlots, int strideShift, int tileBits, int dstMask);

        boolean pushTileUnpacked(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                                 long[] oldActiveBits, double[] old, double[] sumTile,
                                 int count, int activeSlots, int strideShift, int dstMask);

        int phaseFastPath(int eval, int fullNibbles, int pairOff, double[] sumTile, int sBase,
                          double[] phase, double[] next, int bBase, int[] outActiveNow);
    }

    private static final class ScalarKernel implements Kernel {
        @Override public String name() { return "scalar"; }

        @Override
        public boolean pushTilePacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                      long[] oldActiveBits, double[] old, double[] sumTile,
                                      int count, int activeSlots, int strideShift, int tileBits, int dstMask) {
            boolean any = false;
            int nSrc = srcsPerm.length;
            if (activeSlots == 1 && strideShift == 0) {
                for (int si = 0; si < nSrc; si++) {
                    int srcP = srcsPerm[si];
                    if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
                    if (!any) { Arrays.fill(sumTile, 0, count, 0.0); any = true; }
                    double o0 = old[srcP];
                    for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                        int e = edgePack[j];
                        sumTile[e & dstMask] += dict[e >>> tileBits] * o0;
                    }
                }
                return any;
            }
            for (int si = 0; si < nSrc; si++) {
                int srcP = srcsPerm[si];
                if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
                if (!any) { Arrays.fill(sumTile, 0, count << strideShift, 0.0); any = true; }
                int ob = srcP << strideShift;
                for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                    int e = edgePack[j];
                    int db = (e & dstMask) << strideShift;
                    double w = dict[e >>> tileBits];
                    for (int c = 0; c < activeSlots; c++) sumTile[db + c] += w * old[ob + c];
                }
            }
            return any;
        }

        @Override
        public boolean pushTileUnpacked(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                                        long[] oldActiveBits, double[] old, double[] sumTile,
                                        int count, int activeSlots, int strideShift, int dstMask) {
            boolean any = false;
            int nSrc = srcsPerm.length;
            for (int si = 0; si < nSrc; si++) {
                int srcP = srcsPerm[si];
                if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
                if (!any) { Arrays.fill(sumTile, 0, count << strideShift, 0.0); any = true; }
                int ob = srcP << strideShift;
                for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                    int db = (targets[j] & dstMask) << strideShift;
                    double w = weights[j];
                    for (int c = 0; c < activeSlots; c++) sumTile[db + c] += w * old[ob + c];
                }
            }
            return any;
        }

        @Override
        public int phaseFastPath(int eval, int fullNibbles, int pairOff, double[] sumTile, int sBase,
                                 double[] phase, double[] next, int bBase, int[] outActiveNow) {
            return eval;
        }
    }

    private static Kernel loadKernel() {
        if (!Boolean.getBoolean("rings.cpu.scalar")) {
            try {
                Class<?> cls = Class.forName("MidiVectorKernels");
                return (Kernel) cls.getDeclaredConstructor().newInstance();
            } catch (Throwable ignored) {
                // Transparent fallback to pure Java 21 scalar kernel.
            }
        }
        return new ScalarKernel();
    }

    static double advance(double previous, double input) {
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

    static double advanceZero(double phi, int k) {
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

    private static int strideShiftFor(int activeSlots) {
        if (activeSlots <= 1) return 0;
        if (activeSlots <= 2) return 1;
        if (activeSlots <= 4) return 2;
        if (activeSlots <= 8) return 3;
        if (activeSlots <= 16) return 4;
        return 5;
    }

    // ---- Fast primitive hash tables (zero boxing) ----

    private static final class LongToIntMap {
        private final long[] keys;
        private final int[] vals;
        private final int mask;

        LongToIntMap(long[] ids) {
            int cap = 1;
            while (cap < ids.length * 2) cap <<= 1;
            keys = new long[cap];
            vals = new int[cap];
            Arrays.fill(vals, -1);
            mask = cap - 1;
            for (int i = 0; i < ids.length; i++) {
                long k = ids[i];
                int idx = mix(k) & mask;
                while (vals[idx] >= 0) idx = (idx + 1) & mask;
                keys[idx] = k;
                vals[idx] = i;
            }
        }

        int get(long k) {
            int idx = mix(k) & mask;
            while (true) {
                int v = vals[idx];
                if (v < 0) return -1;
                if (keys[idx] == k) return v;
                idx = (idx + 1) & mask;
            }
        }

        private static int mix(long k) {
            return (int) (((k ^ (k >>> 32)) * 0x9E3779B97F4A7C15L) >>> 32);
        }
    }

    private static final class WeightDictBuilder {
        private long[] keys;
        private int[] vals;
        private int[] freq;
        private int mask, size;
        private double[] dict;

        WeightDictBuilder(int initialCap) {
            int cap = 1;
            while (cap < initialCap) cap <<= 1;
            keys = new long[cap];
            vals = new int[cap];
            Arrays.fill(vals, -1);
            mask = cap - 1;
            int dc = Math.max(16, cap >>> 1);
            dict = new double[dc];
            freq = new int[dc];
        }

        int intern(double w) {
            long k = Double.doubleToRawLongBits(w);
            int idx = (int) (((k ^ (k >>> 32)) * 0x9E3779B97F4A7C15L) >>> 32) & mask;
            while (true) {
                int v = vals[idx];
                if (v < 0) {
                    int id = size++;
                    keys[idx] = k;
                    vals[idx] = id;
                    if (id == dict.length) {
                        int nc = dict.length * 2;
                        dict = Arrays.copyOf(dict, nc);
                        freq = Arrays.copyOf(freq, nc);
                    }
                    dict[id] = w;
                    freq[id] = 1;
                    if (size * 2 >= keys.length) rehash();
                    return id;
                }
                if (keys[idx] == k) {
                    freq[v]++;
                    return v;
                }
                idx = (idx + 1) & mask;
            }
        }

        private void rehash() {
            int newCap = keys.length * 2;
            long[] nk = new long[newCap];
            int[] nv = new int[newCap];
            Arrays.fill(nv, -1);
            int nm = newCap - 1;
            for (int i = 0; i < keys.length; i++) {
                int v = vals[i];
                if (v >= 0) {
                    long k = keys[i];
                    int idx = (int) (((k ^ (k >>> 32)) * 0x9E3779B97F4A7C15L) >>> 32) & nm;
                    while (nv[idx] >= 0) idx = (idx + 1) & nm;
                    nk[idx] = k;
                    nv[idx] = v;
                }
            }
            keys = nk;
            vals = nv;
            mask = nm;
        }

        /** Sorts dictionary by descending usage frequency so hottest weights stay in L1 cache; remaps edgePack. */
        double[] finalizeFrequencySorted(int[] edgePack, int tileBits, int dstMask) {
            int n = size;
            long[] order = new long[n];
            for (int i = 0; i < n; i++) {
                // Sort descending by freq (invert bits via ~freq), tie-break by original id
                order[i] = (((long) (Integer.MAX_VALUE - freq[i])) << 32) | (i & 0xFFFFFFFFL);
            }
            Arrays.sort(order);
            double[] sortedDict = new double[n];
            int[] oldToNew = new int[n];
            for (int newId = 0; newId < n; newId++) {
                int oldId = (int) order[newId];
                sortedDict[newId] = dict[oldId];
                oldToNew[oldId] = newId;
            }
            for (int j = 0; j < edgePack.length; j++) {
                int e = edgePack[j];
                int newId = oldToNew[e >>> tileBits];
                edgePack[j] = (newId << tileBits) | (e & dstMask);
            }
            return sortedDict;
        }
    }

    // ---- Fast geometry loader (bit-identical to Chaconne.Geometry.read, zero regex/boxing) ----

    private static double[] readGeometry(Path file, long[] ids, int stimulus) throws IOException {
        LongToIntMap index = new LongToIntMap(ids);
        int n = ids.length;
        double[] x = new double[n], y = new double[n], z = new double[n];
        Arrays.fill(x, Double.NaN);
        int located = 0;
        try (var reader = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            String header = reader.readLine();
            if (!"root_id,x_um,y_um,z_um".equals(header)) {
                throw new IOException("Expected root_id,x_um,y_um,z_um in " + file);
            }
            for (String line; (line = reader.readLine()) != null;) {
                int c1 = line.indexOf(',');
                if (c1 < 0) throw new IOException("Invalid coordinate row in " + file);
                int c2 = line.indexOf(',', c1 + 1);
                if (c2 < 0) throw new IOException("Invalid coordinate row in " + file);
                int c3 = line.indexOf(',', c2 + 1);
                if (c3 < 0 || line.indexOf(',', c3 + 1) >= 0) {
                    throw new IOException("Invalid coordinate row in " + file);
                }
                long id = Long.parseUnsignedLong(line, 0, c1, 10);
                int i = index.get(id);
                if (i < 0) continue;
                if (!Double.isNaN(x[i])) throw new IOException("Duplicate coordinates for " + line.substring(0, c1));
                double xv = Double.parseDouble(line.substring(c1 + 1, c2));
                double yv = Double.parseDouble(line.substring(c2 + 1, c3));
                double zv = Double.parseDouble(line.substring(c3 + 1));
                if (!Double.isFinite(xv) || !Double.isFinite(yv) || !Double.isFinite(zv)) {
                    throw new IOException("Nonfinite coordinate for " + line.substring(0, c1));
                }
                x[i] = xv; y[i] = yv; z[i] = zv;
                located++;
            }
        }
        if (Double.isNaN(x[stimulus])) throw new IOException("No coordinates for the input neuron");
        if (located != n) throw new IOException("Visualization requires coordinates for every neuron");
        double xs = x[stimulus], ys = y[stimulus], zs = z[stimulus];
        double[] radius = new double[n];
        for (int i = 0; i < n; i++) {
            radius[i] = Math.hypot(Math.hypot(x[i] - xs, y[i] - ys), z[i] - zs);
        }
        return radius;
    }

    // ---- Graph loading, upper-bound candidate proof, and tiled representation ----

    private static final class PackedTile {
        final int first, count, stimLocal;
        final int[] srcsPerm;
        final int[] edgePtr;
        final int[] edgePack;      // (wIdx << tileBits) | dst when packed; null otherwise
        final double[] localDict;  // exact bit-for-bit weight dictionary when packed
        final char[] targets;      // non-null only if edgePack == null
        final double[] weights;    // non-null only if edgePack == null

        PackedTile(int first, int count, int stimLocal, int[] srcsPerm, int[] edgePtr,
                   int[] edgePack, double[] localDict, char[] targets, double[] weights) {
            this.first = first;
            this.count = count;
            this.stimLocal = stimLocal;
            this.srcsPerm = srcsPerm;
            this.edgePtr = edgePtr;
            this.edgePack = edgePack;
            this.localDict = localDict;
            this.targets = targets;
            this.weights = weights;
        }

        /**
         * Builds an exact projection containing ONLY sources whose bit is set in hotBits,
         * preserving strictly ascending origSrc order and bit-identical weights.
         */
        PackedTile projectHot(long[] hotBits) {
            int nSrc = srcsPerm.length;
            int hotSrcCnt = 0, hotEdgeCnt = 0;
            for (int si = 0; si < nSrc; si++) {
                int srcP = srcsPerm[si];
                if ((hotBits[srcP >>> 6] & (1L << srcP)) != 0L) {
                    hotSrcCnt++;
                    hotEdgeCnt += (edgePtr[si + 1] - edgePtr[si]);
                }
            }
            int[] hSrcs = new int[hotSrcCnt];
            int[] hPtr = new int[hotSrcCnt + 1];
            if (edgePack != null) {
                int[] hPack = new int[hotEdgeCnt];
                int hi = 0, hj = 0;
                for (int si = 0; si < nSrc; si++) {
                    int srcP = srcsPerm[si];
                    if ((hotBits[srcP >>> 6] & (1L << srcP)) != 0L) {
                        hSrcs[hi] = srcP;
                        hPtr[hi] = hj;
                        int s0 = edgePtr[si], len = edgePtr[si + 1] - s0;
                        System.arraycopy(edgePack, s0, hPack, hj, len);
                        hj += len;
                        hi++;
                    }
                }
                hPtr[hotSrcCnt] = hj;
                return new PackedTile(first, count, stimLocal, hSrcs, hPtr, hPack, localDict, null, null);
            } else {
                char[] hTgts = new char[hotEdgeCnt];
                double[] hWts = new double[hotEdgeCnt];
                int hi = 0, hj = 0;
                for (int si = 0; si < nSrc; si++) {
                    int srcP = srcsPerm[si];
                    if ((hotBits[srcP >>> 6] & (1L << srcP)) != 0L) {
                        hSrcs[hi] = srcP;
                        hPtr[hi] = hj;
                        int s0 = edgePtr[si], len = edgePtr[si + 1] - s0;
                        System.arraycopy(targets, s0, hTgts, hj, len);
                        System.arraycopy(weights, s0, hWts, hj, len);
                        hj += len;
                        hi++;
                    }
                }
                hPtr[hotSrcCnt] = hj;
                return new PackedTile(first, count, stimLocal, hSrcs, hPtr, null, null, hTgts, hWts);
            }
        }

        PackedTile(int nodes, int[] row, int[] pre, double[] w, int[] order, int[] invOrder,
                   int first, int limit, int stimulus, int tileBits, int[] scratchCount) {
            this.first = first;
            this.count = limit - first;
            if (count > 65535) throw new IllegalStateException("Tile exceeds 16-bit target index");
            int sl = -1, totalM = 0, nonEmpty = 0;
            for (int r = 0; r < count; r++) {
                int orig = order[first + r];
                if (orig == stimulus) sl = r;
                int e0 = row[orig], e1 = row[orig + 1];
                totalM += (e1 - e0);
                for (int e = e0; e < e1; e++) if (scratchCount[pre[e]]++ == 0) nonEmpty++;
            }
            this.stimLocal = sl;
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

            int maxDict = (tileBits < 31) ? (1 << (32 - tileBits)) : 0;
            if (tileBits < 31 && totalM > 0) {
                int[] pack = new int[totalM];
                WeightDictBuilder dictBuilder = new WeightDictBuilder(Math.min(8192, Math.max(64, totalM / 8)));
                boolean overflow = false;
                for (int r = 0; r < count && !overflow; r++) {
                    int orig = order[first + r];
                    for (int e = row[orig]; e < row[orig + 1]; e++) {
                        int j = scratchCount[pre[e]]++;
                        int wid = dictBuilder.intern(w[e]);
                        if (wid >= maxDict) { overflow = true; break; }
                        pack[j] = (wid << tileBits) | r;
                    }
                }
                if (!overflow) {
                    this.edgePack = pack;
                    this.localDict = dictBuilder.finalizeFrequencySorted(pack, tileBits, (1 << tileBits) - 1);
                    this.targets = null;
                    this.weights = null;
                    for (int i = 0; i < nonEmpty; i++) scratchCount[origSrcs[i]] = 0;
                    return;
                }
                // Reset cursors before falling back to unpacked storage
                for (int i = 0; i < nonEmpty; i++) scratchCount[origSrcs[i]] = edgePtr[i];
            }

            this.edgePack = null;
            this.localDict = null;
            this.targets = new char[totalM];
            this.weights = new double[totalM];
            for (int r = 0; r < count; r++) {
                int orig = order[first + r];
                char cr = (char) r;
                for (int e = row[orig]; e < row[orig + 1]; e++) {
                    int j = scratchCount[pre[e]]++;
                    targets[j] = cr;
                    weights[j] = w[e];
                }
            }
            for (int i = 0; i < nonEmpty; i++) scratchCount[origSrcs[i]] = 0;
        }
    }

    private static final class MidiModel {
        final int nodes, stimulus, workerCount;
        final long[] ids;
        final int[] row, pre;
        final double[] weights;
        final int[] outOff, outTgt;
        final double[] outWeight;
        final boolean tiledMode;
        final boolean tilesAligned64;
        final Kernel kernel;
        final int[] order, invOrder;
        final int stimPerm;
        final PackedTile[] tiles;
        final int tileBits, tilePow2, dstMask;
        final int[] candidateOrig;   // strictly ascending original node indices; null => exact full fallback
        final int[] candidatePerm;   // invOrder[candidateOrig[k]]

        MidiModel(Path graphPath, long rootId, double threshold, int threads,
                  Future<double[]>[] geoFutureOut, Path coordsPath, ExecutorService bgExec) throws IOException {
            long[] idsLocal;
            int[] rowLocal, preLocal;
            double[] weightLocal;
            int n, m;
            try (FileChannel channel = FileChannel.open(graphPath, StandardOpenOption.READ)) {
                long length = channel.size();
                if (length < 24 || length > Integer.MAX_VALUE) {
                    throw new IOException("Graph file must be between 24 bytes and 2 GiB");
                }
                MappedByteBuffer data = channel.map(FileChannel.MapMode.READ_ONLY, 0, length);
                data.order(ByteOrder.LITTLE_ENDIAN);
                byte[] magic = new byte[8];
                data.get(magic);
                if (!Arrays.equals(magic, "RINGSCSR".getBytes(StandardCharsets.US_ASCII))) {
                    throw new IOException("Invalid graph magic");
                }
                long nodesL = data.getLong(), edgesL = data.getLong();
                if (nodesL < 1 || nodesL >= Integer.MAX_VALUE || edgesL < 0 || edgesL > Integer.MAX_VALUE) {
                    throw new IOException("Invalid graph dimensions");
                }
                long expected = 24L + nodesL * 8L + (nodesL + 1L) * 8L + edgesL * 4L + edgesL * 8L;
                if (length != expected) throw new IOException("Graph file size mismatch");
                n = Math.toIntExact(nodesL);
                m = Math.toIntExact(edgesL);

                idsLocal = new long[n];
                data.asLongBuffer().get(idsLocal);
                data.position(data.position() + n * 8);

                int stimFound = -1;
                for (int i = 0; i < n; i++) {
                    if (idsLocal[i] == rootId) {
                        if (stimFound >= 0) throw new IOException("Duplicate stimulus root ID");
                        stimFound = i;
                    }
                }
                if (stimFound < 0) throw new IOException("Stimulus root ID missing from graph");
                this.stimulus = stimFound;
                this.ids = idsLocal;

                // Start reading coordinates CSV concurrently on background thread right away!
                final long[] idsRef = idsLocal;
                final int stimRef = stimFound;
                geoFutureOut[0] = bgExec.submit(() -> readGeometry(coordsPath, idsRef, stimRef));

                long[] rowLong = new long[n + 1];
                data.asLongBuffer().get(rowLong);
                data.position(data.position() + (n + 1) * 8);
                if (rowLong[0] != 0 || rowLong[n] != m) throw new IllegalArgumentException("Invalid CSR");
                rowLocal = new int[n + 1];
                for (int i = 0; i <= n; i++) {
                    if (i > 0 && (rowLong[i] < rowLong[i - 1] || rowLong[i] > m)) {
                        throw new IllegalArgumentException("Invalid CSR offset");
                    }
                    rowLocal[i] = Math.toIntExact(rowLong[i]);
                }

                preLocal = new int[m];
                data.asIntBuffer().get(preLocal);
                data.position(data.position() + m * 4);
                weightLocal = new double[m];
                data.asDoubleBuffer().get(weightLocal);
            }

            this.nodes = n;
            this.row = rowLocal;
            this.pre = preLocal;
            this.weights = weightLocal;
            this.workerCount = Math.min(threads, Math.max(1, n));
            this.kernel = loadKernel();

            // Single parallel pass: validate edges and check strictly ascending CSR presynaptic indices
            int chunks = Math.min(Math.max(1, this.workerCount), Math.max(1, n));
            boolean[] chunkSorted = new boolean[chunks];
            boolean[] chunkInvalid = new boolean[chunks];
            IntStream.range(0, chunks).parallel().forEach(ch -> {
                int a = (int) ((long) ch * n / chunks);
                int b = (int) ((long) (ch + 1) * n / chunks);
                boolean sorted = true;
                for (int i = a; i < b; i++) {
                    int start = rowLocal[i], end = rowLocal[i + 1];
                    for (int e = start; e < end; e++) {
                        int p = preLocal[e];
                        if (p < 0 || p >= n || !Double.isFinite(weightLocal[e])) {
                            chunkInvalid[ch] = true;
                            return;
                        }
                        if (e > start && p <= preLocal[e - 1]) sorted = false;
                    }
                }
                chunkSorted[ch] = sorted;
            });
            boolean strictlySorted = true;
            for (int ch = 0; ch < chunks; ch++) {
                if (chunkInvalid[ch]) throw new IllegalArgumentException("Invalid CSR edge");
                strictlySorted &= chunkSorted[ch];
            }

            // Build outgoing CSR adjacency + weights in parallel (bucketed by destination range of pre[e])
            long tpOut0 = PROFILE ? System.nanoTime() : 0;
            int[] outOffLocal = new int[n + 1];
            int[] outTgtLocal = new int[m];
            double[] outWeightLocal = new double[m];
            if (m > 0) {
                int pThreads = Math.min(this.workerCount, 16);
                if (pThreads <= 1 || m < 100_000) {
                    for (int e = 0; e < m; e++) outOffLocal[preLocal[e] + 1]++;
                    for (int i = 0; i < n; i++) outOffLocal[i + 1] += outOffLocal[i];
                    int[] cur = outOffLocal.clone();
                    for (int i = 0; i < n; i++) {
                        for (int e = rowLocal[i]; e < rowLocal[i + 1]; e++) {
                            int pos = cur[preLocal[e]]++;
                            outTgtLocal[pos] = i;
                            outWeightLocal[pos] = weightLocal[e];
                        }
                    }
                } else {
                    int[] bucketBounds = new int[pThreads + 1];
                    for (int b = 0; b <= pThreads; b++) bucketBounds[b] = (int) ((long) b * n / pThreads);
                    int[][] localCounts = new int[pThreads][];
                    IntStream.range(0, pThreads).parallel().forEach(b -> {
                        int lo = bucketBounds[b], hi = bucketBounds[b + 1];
                        int[] cnt = new int[hi - lo];
                        for (int e = 0; e < m; e++) {
                            int p = preLocal[e];
                            if (p >= lo && p < hi) cnt[p - lo]++;
                        }
                        localCounts[b] = cnt;
                    });
                    int running = 0;
                    for (int b = 0; b < pThreads; b++) {
                        int lo = bucketBounds[b];
                        int[] cnt = localCounts[b];
                        for (int k = 0; k < cnt.length; k++) {
                            outOffLocal[lo + k] = running;
                            running += cnt[k];
                        }
                    }
                    outOffLocal[n] = running;
                    IntStream.range(0, pThreads).parallel().forEach(b -> {
                        int lo = bucketBounds[b], hi = bucketBounds[b + 1];
                        int[] cur = new int[hi - lo];
                        System.arraycopy(outOffLocal, lo, cur, 0, hi - lo);
                        for (int i = 0; i < n; i++) {
                            for (int e = rowLocal[i], eEnd = rowLocal[i + 1]; e < eEnd; e++) {
                                int p = preLocal[e];
                                if (p >= lo && p < hi) {
                                    int pos = cur[p - lo]++;
                                    outTgtLocal[pos] = i;
                                    outWeightLocal[pos] = weightLocal[e];
                                }
                            }
                        }
                    });
                }
            }
            this.outOff = outOffLocal;
            this.outTgt = outTgtLocal;
            this.outWeight = outWeightLocal;
            long tpUb0 = PROFILE ? System.nanoTime() : 0;

            // Compute exact IEEE-754 verified upper-bound candidate set for threshold
            this.candidateOrig = computeUpperBoundCandidates(n, rowLocal, preLocal, weightLocal,
                                                             outOffLocal, outTgtLocal, outWeightLocal,
                                                             this.stimulus, threshold, this.workerCount);
            long tpBi0 = PROFILE ? System.nanoTime() : 0;

            if (strictlySorted && n >= TILED_MIN_NODES && m > 0) {
                this.tiledMode = true;
                int depth = chooseDepth(n);
                int numTiles = 1 << depth;
                int[][] bi = balancedBisection(n, rowLocal, preLocal, outOffLocal, outTgtLocal, depth, 2);
                long tpTile0 = PROFILE ? System.nanoTime() : 0;
                this.order = bi[0];
                int[] segStart = bi[1], segEnd = bi[2];
                this.invOrder = new int[n];
                for (int i = 0; i < n; i++) this.invOrder[this.order[i]] = i;
                this.stimPerm = this.invOrder[this.stimulus];

                int maxC = 1;
                boolean aligned = true;
                for (int b = 0; b < numTiles; b++) {
                    int c = segEnd[b] - segStart[b];
                    if (c > maxC) maxC = c;
                    if ((segStart[b] & 63) != 0) aligned = false;
                    if (b + 1 < numTiles && (segEnd[b] & 63) != 0) aligned = false;
                }
                this.tilesAligned64 = aligned;
                int bits = 1;
                while ((1 << bits) < maxC) bits++;
                final int bitsFinal = bits;
                this.tileBits = bitsFinal;
                this.tilePow2 = 1 << bitsFinal;
                this.dstMask = this.tilePow2 - 1;

                PackedTile[] built = new PackedTile[numTiles];
                ThreadLocal<int[]> tlScratch = ThreadLocal.withInitial(() -> new int[n]);
                final int stimRef = this.stimulus;
                try {
                    IntStream.range(0, numTiles).parallel().forEach(b -> {
                        built[b] = new PackedTile(n, rowLocal, preLocal, weightLocal,
                                this.order, this.invOrder, segStart[b], segEnd[b], stimRef, bitsFinal, tlScratch.get());
                    });
                } finally {
                    tlScratch.remove();
                }
                this.tiles = built;
                if (PROFILE) {
                    long tpEnd = System.nanoTime();
                    System.err.printf(Locale.ROOT,
                        "[PROFILE setup] outCSR=%.3fs upperBound=%.3fs(cands=%d) bisection=%.3fs buildTiles=%.3fs depth=%d maxC=%d bits=%d align64=%s%n",
                        (tpUb0 - tpOut0) * 1e-9, (tpBi0 - tpUb0) * 1e-9,
                        candidateOrig == null ? -1 : candidateOrig.length,
                        (tpTile0 - tpBi0) * 1e-9, (tpEnd - tpTile0) * 1e-9, depth, maxC, bitsFinal, aligned);
                }
            } else {
                this.tiledMode = false;
                this.tilesAligned64 = false;
                this.order = IntStream.range(0, n).toArray();
                this.invOrder = this.order;
                this.stimPerm = this.stimulus;
                this.tiles = null;
                this.tileBits = 0;
                this.tilePow2 = 0;
                this.dstMask = 0;
            }

            if (this.candidateOrig != null) {
                this.candidatePerm = new int[this.candidateOrig.length];
                for (int i = 0; i < this.candidateOrig.length; i++) {
                    this.candidatePerm[i] = this.invOrder[this.candidateOrig[i]];
                }
            } else {
                this.candidatePerm = null;
            }
        }

        private static int chooseDepth(int nodes) {
            String override = System.getProperty("rings.midi.tileDepth");
            if (override != null) {
                int d = Integer.parseInt(override);
                if (d >= 1 && d <= 10 && (nodes >>> d) >= 16) return d;
            }
            // Target ~540 nodes/tile (256 tiles on FlyWire -> avg localDict ~44 KB in L2, tileBits=10).
            int d = 4;
            while ((nodes >>> d) > 600 && d < 8) d++;
            while ((nodes >>> d) < 64 && d > 1) d--;
            return d;
        }
    }

    /**
     * Computes a provably conservative upper bound U >= 0 such that F(U) <= U in exact IEEE-754 float64
     * CSR order (no FMA). Because y_j(t) >= 0 and IEEE-754 addition/multiplication are monotonically
     * non-decreasing, F(U) <= U implies y_i(t) <= U[i] for every node i and every step t >= 0.
     * Returns strictly ascending original node indices with U[i] > threshold, or null if verification fails.
     */
    private static int[] computeUpperBoundCandidates(int n, int[] row, int[] pre, double[] weight,
                                                     int[] outOff, int[] outTgt, double[] outWeight,
                                                     int stimulus, double threshold, int threads) {
        if (threshold <= 0.0 || n <= 128) return null;
        double maxDrive = 1.0;
        double[] U = new double[n];
        double[] Unext = new double[n];
        U[stimulus] = maxDrive;
        double stopTol = Math.max(1e-12, threshold * 1e-4);
        double lastDiff = Double.POSITIVE_INFINITY;
        int workers = Math.max(1, threads);

        // Warm-start first 2 iterations with tiny sparse outgoing push (1 -> ~80 -> ~2400 nodes!)
        int[] active = new int[]{stimulus};
        int activeCnt = 1;
        for (int it = 0; it < 2 && activeCnt < 4096; it++) {
            double[] sum = new double[n];
            int[] nextAct = new int[Math.min(n, Math.max(256, activeCnt * 128))];
            int nextCnt = 0;
            boolean[] mark = new boolean[n];
            for (int k = 0; k < activeCnt; k++) {
                int src = active[k];
                double uv = U[src];
                for (int e = outOff[src], eEnd = outOff[src + 1]; e < eEnd; e++) {
                    double w = outWeight[e];
                    if (w > 0.0) {
                        int dst = outTgt[e];
                        sum[dst] += w * uv;
                        if (!mark[dst]) {
                            mark[dst] = true;
                            if (nextCnt == nextAct.length) nextAct = Arrays.copyOf(nextAct, Math.min(n, nextAct.length * 2));
                            nextAct[nextCnt++] = dst;
                        }
                    }
                }
            }
            if (!mark[stimulus]) {
                mark[stimulus] = true;
                if (nextCnt == nextAct.length) nextAct = Arrays.copyOf(nextAct, Math.min(n, nextAct.length * 2));
                nextAct[nextCnt++] = stimulus;
            }
            Arrays.fill(Unext, 0.0);
            for (int k = 0; k < nextCnt; k++) {
                int dst = nextAct[k];
                Unext[dst] = (dst == stimulus ? maxDrive : 0.0) + 0.4 * sum[dst];
            }
            double[] tmp = U; U = Unext; Unext = tmp;
            active = nextAct;
            activeCnt = nextCnt;
        }

        for (int it = 0; it < 43; it++) {
            final double[] curU = U, nxtU = Unext;
            double maxDiff = IntStream.range(0, workers).parallel().mapToDouble(wid -> {
                int a = (int) ((long) wid * n / workers);
                int b = (int) ((long) (wid + 1) * n / workers);
                double md = 0.0;
                for (int i = a; i < b; i++) {
                    double s = 0.0;
                    for (int e = row[i]; e < row[i + 1]; e++) {
                        double w = weight[e];
                        if (w > 0.0) s += w * curU[pre[e]];
                    }
                    double v = (i == stimulus ? maxDrive : 0.0) + 0.4 * s;
                    nxtU[i] = v;
                    double d = Math.abs(v - curU[i]);
                    if (d > md) md = d;
                }
                return md;
            }).max().orElse(0.0);
            double[] tmp = U; U = Unext; Unext = tmp;
            lastDiff = maxDiff;
            if (!Double.isFinite(maxDiff)) return null;
            if (maxDiff <= stopTol) break;
        }
        if (!Double.isFinite(lastDiff) || lastDiff > threshold * 0.25) return null;

        double eps = 2.0 * lastDiff + 1e-12;
        for (int i = 0; i < n; i++) {
            double v = Math.nextUp(U[i] + eps);
            if (!Double.isFinite(v)) return null;
            U[i] = v;
        }

        // Strict IEEE-754 verification pass: F(U) <= U for EVERY node i in exact CSR order
        final double[] finalU = U;
        long violations = IntStream.range(0, workers).parallel().mapToLong(wid -> {
            int a = (int) ((long) wid * n / workers);
            int b = (int) ((long) (wid + 1) * n / workers);
            long bad = 0;
            for (int i = a; i < b; i++) {
                double s = 0.0;
                for (int e = row[i]; e < row[i + 1]; e++) {
                    double w = weight[e];
                    if (w > 0.0) s += w * finalU[pre[e]];
                }
                double v = (i == stimulus ? maxDrive : 0.0) + 0.4 * s;
                if (!(v <= finalU[i])) bad++;
            }
            return bad;
        }).sum();

        if (violations != 0) return null;

        int cnt = 0;
        for (int i = 0; i < n; i++) if (U[i] > threshold) cnt++;
        int[] cands = new int[cnt];
        int k = 0;
        for (int i = 0; i < n; i++) if (U[i] > threshold) cands[k++] = i;
        return cands;
    }

    /** Equal-edge-balanced recursive bisection preserving strictly ascending origSrc inside every tile. */
    private static int[][] balancedBisection(int nodes, int[] row, int[] pre, int[] outOff, int[] outTgt,
                                             int depth, int passes) {
        int[] order = new int[nodes];
        for (int i = 0; i < nodes; i++) order[i] = i;
        int[] partId = new int[nodes];
        float[] coord = new float[nodes];
        long[] sortKeys = new long[nodes];

        int numTiles = 1 << depth;
        int avgTile = (nodes + numTiles - 1) / numTiles;
        // Prefer maxTileCap == 1024 (tileBits == 10) whenever average tile size fits comfortably,
        // enabling constant-shift AVX2 edge unpacking (e & 1023, e >>> 10).
        int maxTileCap = (avgTile <= 800) ? 1024 : 1;
        if (maxTileCap == 1) {
            while (maxTileCap < avgTile * 2) maxTileCap <<= 1;
        }
        if (maxTileCap > 32768) maxTileCap = 32768;

        int numSegs = 1;
        int[] segStart = new int[numTiles];
        int[] segEnd = new int[numTiles];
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
                final int[] cs = segStart, ce = segEnd;
                final int ns = numSegs;
                if (ns < 8) {
                    int chunks = 32;
                    IntStream.range(0, chunks).parallel().forEach(ch -> {
                        int i0 = (int) ((long) ch * nodes / chunks);
                        int i1 = (int) ((long) (ch + 1) * nodes / chunks);
                        for (int i = i0; i < i1; i++) {
                            int u = order[i], s = partId[u], deg = 0;
                            float sum = 0.0f;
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
                    for (int s = 0; s < ns; s++) Arrays.parallelSort(sortKeys, cs[s], ce[s]);
                } else {
                    IntStream.range(0, ns).parallel().forEach(s -> {
                        int a = cs[s], b = ce[s];
                        for (int i = a; i < b; i++) {
                            int u = order[i], deg = 0;
                            float sum = 0.0f;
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
                for (int s = 0; s < ns; s++) {
                    int a = cs[s], b = ce[s], len = b - a;
                    float inv = len > 1 ? 1.0f / (len - 1) : 0.0f;
                    for (int i = a; i < b; i++) {
                        int u = (int) sortKeys[i];
                        order[i] = u;
                        coord[u] = (i - a) * inv;
                    }
                }
            }
            int[] nextS = new int[numTiles];
            int[] nextE = new int[numTiles];
            int remSplits = depth - 1 - d;
            long maxHalfL = ((long) maxTileCap) << remSplits;
            int maxHalf = (maxHalfL > nodes) ? nodes : (int) maxHalfL;
            int minHalf = (nodes >= (numTiles << 6)) ? (64 << remSplits) : 1;
            for (int s = 0; s < numSegs; s++) {
                int a = segStart[s], b = segEnd[s];
                long totalW = 0;
                for (int i = a; i < b; i++) {
                    int u = order[i];
                    totalW += (row[u + 1] - row[u]) + 16;
                }
                long half = totalW >>> 1, acc = 0;
                int mid = (a + b) >>> 1;
                for (int i = a; i < b - 1; i++) {
                    int u = order[i];
                    acc += (row[u + 1] - row[u]) + 16;
                    if (acc >= half) { mid = i + 1; break; }
                }
                if (mid - a > maxHalf) mid = a + maxHalf;
                if (b - mid > maxHalf) mid = b - maxHalf;
                if (mid - a < minHalf && b - a >= minHalf * 2) mid = a + minHalf;
                if (b - mid < minHalf && b - a >= minHalf * 2) mid = b - minHalf;
                // Align split boundary to a multiple of 64 so every tile owns disjoint 64-bit words
                if (b - a > 64) {
                    int loLim = (a + minHalf + 63) & ~63;
                    int hiLim = (d + 1 == depth && s + 1 == numSegs) ? ((b - 1) & ~63) : ((b - minHalf) & ~63);
                    if (loLim <= hiLim) {
                        int aligned = (mid + 31) & ~63;
                        if (aligned < loLim) aligned = loLim;
                        if (aligned > hiLim) aligned = hiLim;
                        if ((aligned - a) <= maxHalf && (b - aligned) <= maxHalf) {
                            mid = aligned;
                        }
                    }
                }
                if (mid <= a) mid = a + 1;
                if (mid >= b) mid = b - 1;
                nextS[2 * s] = a; nextE[2 * s] = mid;
                nextS[2 * s + 1] = mid; nextE[2 * s + 1] = b;
            }
            segStart = nextS;
            segEnd = nextE;
            numSegs <<= 1;
        }
        return new int[][]{order, segStart, segEnd};
    }

    // ---- Per-voice track writer & bounded-memory spill-capable journal log ----

    private static final class TrackWriter implements AutoCloseable {
        final OutputStream stream;
        ByteBuffer buf;

        TrackWriter(Path path) throws IOException {
            buf = ByteBuffer.allocate(4096).order(ByteOrder.BIG_ENDIAN);
            buf.position(8);
            stream = new BufferedOutputStream(Files.newOutputStream(path), 64 * 1024);
        }

        void append(int origNode, double amp) {
            if (buf.remaining() < 12) {
                ByteBuffer bigger = ByteBuffer.allocate(Math.multiplyExact(buf.capacity(), 2)).order(ByteOrder.BIG_ENDIAN);
                buf.flip();
                bigger.put(buf);
                buf = bigger;
            }
            buf.putInt(origNode);
            buf.putDouble(amp);
        }

        void finishStep(int step) throws IOException {
            int size = buf.position();
            if (size == 8) return;
            buf.putInt(0, step);
            buf.putInt(4, (size - 8) / 12);
            stream.write(buf.array(), 0, size);
            buf.position(8);
        }

        @Override public void close() throws IOException { stream.close(); }
    }

    /**
     * Bounded-memory log of (step, origNode, value) journal change events for a single UniqueVoice.
     * Stays 100% in RAM up to JOURNAL_MEM_CAP entries, then spills seamlessly to a temp file.
     */
    private static final class JournalLog implements AutoCloseable {
        private final Path spillDir;
        private int[] memSteps = new int[1024];
        private int[] memNodes = new int[1024];
        private double[] memVals = new double[1024];
        private int memSize = 0;

        private Path spillPath = null;
        private DataOutputStream spillOut = null;
        private long totalCount = 0;

        JournalLog(Path spillDir) {
            this.spillDir = spillDir;
        }

        void append(int step, int origNode, double value) throws IOException {
            totalCount++;
            if (spillOut != null) {
                spillOut.writeInt(step);
                spillOut.writeInt(origNode);
                spillOut.writeDouble(value);
                return;
            }
            if (memSize == memSteps.length) {
                if (memSize >= JOURNAL_MEM_CAP) {
                    spillToDisk();
                    spillOut.writeInt(step);
                    spillOut.writeInt(origNode);
                    spillOut.writeDouble(value);
                    return;
                }
                int nextCap = Math.min(JOURNAL_MEM_CAP, memSteps.length * 2);
                memSteps = Arrays.copyOf(memSteps, nextCap);
                memNodes = Arrays.copyOf(memNodes, nextCap);
                memVals = Arrays.copyOf(memVals, nextCap);
            }
            memSteps[memSize] = step;
            memNodes[memSize] = origNode;
            memVals[memSize] = value;
            memSize++;
        }

        private void spillToDisk() throws IOException {
            spillPath = Files.createTempFile(spillDir, ".jlog-", ".bin");
            spillOut = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(spillPath), 128 * 1024));
            for (int i = 0; i < memSize; i++) {
                spillOut.writeInt(memSteps[i]);
                spillOut.writeInt(memNodes[i]);
                spillOut.writeDouble(memVals[i]);
            }
            memSteps = null;
            memNodes = null;
            memVals = null;
            memSize = 0;
        }

        void finishWriting() throws IOException {
            if (spillOut != null) {
                spillOut.close();
                spillOut = null;
            }
        }

        Reader openReader() throws IOException {
            finishWriting();
            if (spillPath != null) {
                return new Reader(spillPath);
            }
            return new Reader(memSteps, memNodes, memVals, memSize);
        }

        @Override public void close() throws IOException {
            IOException err = null;
            if (spillOut != null) {
                try { spillOut.close(); } catch (IOException e) { err = e; }
                spillOut = null;
            }
            if (spillPath != null) {
                try { Files.deleteIfExists(spillPath); } catch (IOException e) { if (err == null) err = e; }
                spillPath = null;
            }
            if (err != null) throw err;
        }

        static final class Reader implements AutoCloseable {
            private final int[] steps, nodes;
            private final double[] vals;
            private final int limit;
            private int idx = 0;
            private final DataInputStream in;
            boolean hasCur;
            int curStep, curNode;
            double curVal;

            Reader(int[] steps, int[] nodes, double[] vals, int limit) {
                this.steps = steps; this.nodes = nodes; this.vals = vals; this.limit = limit;
                this.in = null;
                advance();
            }

            Reader(Path spill) throws IOException {
                this.steps = null; this.nodes = null; this.vals = null; this.limit = 0;
                this.in = new DataInputStream(new BufferedInputStream(Files.newInputStream(spill), 128 * 1024));
                advance();
            }

            void advance() {
                if (in == null) {
                    if (idx < limit) {
                        curStep = steps[idx]; curNode = nodes[idx]; curVal = vals[idx];
                        idx++; hasCur = true;
                    } else {
                        hasCur = false;
                    }
                    return;
                }
                try {
                    curStep = in.readInt();
                    curNode = in.readInt();
                    curVal = in.readDouble();
                    hasCur = true;
                } catch (EOFException eof) {
                    hasCur = false;
                } catch (IOException e) {
                    throw new java.io.UncheckedIOException(e);
                }
            }

            @Override public void close() throws IOException {
                if (in != null) in.close();
            }
        }
    }

    /** One deduplicated pitch timeline (may serve 1 or more identical-timeline lanes in a batch). */
    private static final class UniqueVoice implements AutoCloseable {
        final int[] memberLanes;   // strictly ascending 0..27
        final int[] starts, ends;  // strictly disjoint sorted intervals [starts[i], ends[i])
        final int firstOn, lastOff, totalKeyMs;
        final TrackWriter[] tracks;
        final JournalLog journal;
        int intervalCursor = 0;

        UniqueVoice(int[] memberLanes, int[] memberPitches, int[] starts, int[] ends,
                    Path trackDir, Path spillDir) throws IOException {
            this.memberLanes = memberLanes;
            this.starts = starts;
            this.ends = ends;
            this.firstOn = starts.length > 0 ? starts[0] : Integer.MAX_VALUE;
            this.lastOff = ends.length > 0 ? ends[ends.length - 1] : 0;
            int tot = 0;
            for (int i = 0; i < starts.length; i++) tot += (ends[i] - starts[i]);
            this.totalKeyMs = tot;
            this.tracks = new TrackWriter[memberPitches.length];
            this.journal = new JournalLog(spillDir);
            try {
                for (int i = 0; i < memberPitches.length; i++) {
                    this.tracks[i] = new TrackWriter(trackDir.resolve("pitch-" + memberPitches[i] + ".bin"));
                }
            } catch (IOException err) {
                try { close(); } catch (IOException sup) { err.addSuppressed(sup); }
                throw err;
            }
        }

        boolean isKeyDown(int t) {
            int cur = intervalCursor;
            while (cur < ends.length && t >= ends[cur]) cur++;
            intervalCursor = cur;
            return cur < starts.length && t >= starts[cur];
        }

        int nextKeyOn(int t) {
            int cur = intervalCursor;
            while (cur < ends.length && t >= ends[cur]) cur++;
            intervalCursor = cur;
            if (cur >= starts.length) return Integer.MAX_VALUE;
            return Math.max(t, starts[cur]);
        }

        void appendTrack(int origNode, double amp) {
            for (TrackWriter tw : tracks) tw.append(origNode, amp);
        }

        void finishTrackStep(int step) throws IOException {
            for (TrackWriter tw : tracks) tw.finishStep(step);
        }

        void closeTracks() throws IOException {
            IOException err = null;
            for (int i = 0; i < tracks.length; i++) {
                if (tracks[i] != null) {
                    try { tracks[i].close(); } catch (IOException e) { if (err == null) err = e; else err.addSuppressed(e); }
                    tracks[i] = null;
                }
            }
            if (err != null) throw err;
        }

        @Override public void close() throws IOException {
            IOException err = null;
            try { closeTracks(); } catch (IOException e) { err = e; }
            try { journal.close(); } catch (IOException e) { if (err == null) err = e; else err.addSuppressed(e); }
            if (err != null) throw err;
        }
    }

    /** K-way merges per-voice sorted (step, origNode, value) logs into exact EEG2AM01 amplitudes.bin. */
    private static void mergeBatchJournal(List<UniqueVoice> voices, Path outPath,
                                          int nodes, int duration, double threshold) throws IOException {
        JournalLog.Reader[] readers = new JournalLog.Reader[voices.size()];
        try (OutputStream out = new BufferedOutputStream(Files.newOutputStream(outPath), 128 * 1024)) {
            ByteBuffer hdr = ByteBuffer.allocate(28).order(ByteOrder.LITTLE_ENDIAN);
            hdr.put("EEG2AM01".getBytes(StandardCharsets.US_ASCII));
            hdr.putInt(nodes).putInt(CHANNELS).putInt(duration).putDouble(threshold);
            out.write(hdr.array());

            for (int i = 0; i < voices.size(); i++) readers[i] = voices.get(i).journal.openReader();

            long[] slots = new long[1024];
            double[] vals = new double[1024];
            int[] sortOrder = new int[1024];
            ByteBuffer block = ByteBuffer.allocate(8192).order(ByteOrder.LITTLE_ENDIAN);

            while (true) {
                int minStep = Integer.MAX_VALUE;
                for (JournalLog.Reader r : readers) {
                    if (r.hasCur && r.curStep < minStep) minStep = r.curStep;
                }
                if (minStep == Integer.MAX_VALUE) break;

                int count = 0;
                for (int v = 0; v < readers.length; v++) {
                    JournalLog.Reader r = readers[v];
                    int[] lanes = voices.get(v).memberLanes;
                    while (r.hasCur && r.curStep == minStep) {
                        long baseSlot = (long) r.curNode * CHANNELS;
                        double val = r.curVal;
                        for (int lane : lanes) {
                            if (count == slots.length) {
                                int nc = slots.length * 2;
                                slots = Arrays.copyOf(slots, nc);
                                vals = Arrays.copyOf(vals, nc);
                                sortOrder = Arrays.copyOf(sortOrder, nc);
                            }
                            slots[count] = baseSlot + lane;
                            vals[count] = val;
                            count++;
                        }
                        r.advance();
                    }
                }

                // Sort entries within this step by strictly ascending slot = origNode * 28 + origLane.
                // Check if already sorted (fast O(count) path when 1 voice active at this step!).
                boolean sorted = true;
                for (int i = 1; i < count; i++) {
                    if (slots[i] < slots[i - 1]) { sorted = false; break; }
                }
                int neededBytes = 12 + count * 16;
                if (block.capacity() < neededBytes) {
                    int nc = block.capacity();
                    while (nc < neededBytes) nc = Math.multiplyExact(nc, 2);
                    block = ByteBuffer.allocate(nc).order(ByteOrder.LITTLE_ENDIAN);
                }
                block.clear();
                block.putInt(minStep);
                block.putLong(count);
                if (sorted) {
                    for (int i = 0; i < count; i++) {
                        block.putLong(slots[i]);
                        block.putDouble(vals[i]);
                    }
                } else {
                    long[] keys = new long[count];
                    for (int i = 0; i < count; i++) keys[i] = (slots[i] << 24) | (i & 0xFFFFFFL);
                    if (count < (1 << 24) && ((long) nodes * CHANNELS) < (1L << 39)) {
                        Arrays.sort(keys);
                        for (int i = 0; i < count; i++) {
                            int idx = (int) (keys[i] & 0xFFFFFFL);
                            block.putLong(slots[idx]);
                            block.putDouble(vals[idx]);
                        }
                    } else {
                        Integer[] boxed = new Integer[count];
                        for (int i = 0; i < count; i++) boxed[i] = i;
                        final long[] sRef = slots;
                        Arrays.sort(boxed, Comparator.comparingLong(i -> sRef[i]));
                        for (int i = 0; i < count; i++) {
                            int idx = boxed[i];
                            block.putLong(slots[idx]);
                            block.putDouble(vals[idx]);
                        }
                    }
                }
                out.write(block.array(), 0, neededBytes);
            }
        } finally {
            IOException err = null;
            for (JournalLog.Reader r : readers) {
                if (r != null) {
                    try { r.close(); } catch (IOException e) { if (err == null) err = e; else err.addSuppressed(e); }
                }
            }
            if (err != null) throw err;
        }
    }

    // ---- Batch Simulator (Per-lane independent clock + sparse fast-forward + packed AVX2 tiled dense) ----

    private static final class BatchRunner {
        final MidiModel model;
        final double threshold;
        final int duration;
        final byte[] seen;
        final UniqueVoice[] slotVoice;
        final int[] laneTime;
        final double[] laneSharedPhase;
        final int[] laneActiveCount;
        final int[] laneAwakeCount;
        final int[][] laneActiveList;
        final int[][] laneAwakeList;
        final double[][] lanePrevCand; // [slot][candIdx] when candidateOrig != null

        int activeSlots;
        int strideShift;
        int stride;
        int which = 0; // output[which] ALWAYS holds current "old" outputs

        double[] phase;
        int[] sleepTick;
        double[][] output;
        int[][] activePerm;
        long[][] activeBits;
        int[] materialized;
        int[] sleeping;

        // Reusable scratch for single-threaded Step A sparse frontier
        final int[] markStamp;
        int stampGen = 1;
        final int[] candOrigBuf;
        final double[] candNewValBuf;
        final double[] candOldValBuf;
        final int[] activeOrigSortBuf;
        final double[] sparseSum;

        // Per-step control shared with workers
        final double[] laneDrive;
        final boolean[] stopFlag = new boolean[1];
        final int[][] workerActCounts;
        final int[][] workerAwakeCounts;
        // Exact hot-source tile projection (100% bit-exact: used ONLY when every active source is in hotBits)
        PackedTile[] stepTiles;
        PackedTile[] hotTiles = null;
        long[] hotBits = null;
        int[] hotFreq;
        int hotSampleTicks = 0;
        int hotHits = 0, hotMisses = 0, hotConsecMisses = 0, hotRebuilds = 0;
        int hotEdgeCount = 0;
        boolean hotResampling = false;
        // Profiling counters (only populated when PROFILE == true)
        final int[] denseByWidth = new int[CHANNELS + 1];
        final long[] denseNsByWidth = new long[CHANNELS + 1];
        final long[] workerPushNs;
        final long[] workerPhaseNs;
        final long[] workerBarNs;
        final long[] workerTickWorkNs;
        long profImbalanceNs = 0, profWakeupNs = 0;
        long profStepANs = 0, profAfterDenseNs = 0, profStepStartNs = 0, profHotBuildNs = 0;
        int profCase1Jumps = 0, profCase2Ticks = 0, profCase3Ticks = 0, profCase3Overflows = 0;

        BatchRunner(MidiModel model, List<UniqueVoice> activeVoices, int duration, double threshold, byte[] seen) {
            this.model = model;
            this.duration = duration;
            this.threshold = threshold;
            this.seen = seen;
            int u = activeVoices.size();
            this.activeSlots = u;
            this.strideShift = strideShiftFor(u);
            this.stride = 1 << this.strideShift;

            this.slotVoice = activeVoices.toArray(new UniqueVoice[0]);
            this.laneTime = new int[u];
            this.laneSharedPhase = new double[u];
            this.laneActiveCount = new int[u];
            this.laneAwakeCount = new int[u];
            this.laneActiveList = new int[u][SPARSE_ACT_LIMIT + 1];
            this.laneAwakeList = new int[u][SPARSE_AWAKE_LIMIT + 1];
            this.laneDrive = new double[u];

            int n = model.nodes;
            if (model.candidateOrig != null) {
                this.lanePrevCand = new double[u][model.candidateOrig.length];
            } else {
                this.lanePrevCand = null;
            }

            this.phase = new double[n << strideShift];
            this.sleepTick = new int[n << strideShift];
            this.output = new double[][]{new double[n << strideShift], new double[n << strideShift]};
            this.activePerm = new int[][]{new int[n], new int[n]};
            int bitWords = (n + 63) >>> 6;
            this.activeBits = new long[][]{new long[bitWords], new long[bitWords]};
            this.materialized = new int[n];
            this.sleeping = new int[n];

            this.markStamp = new int[n];
            this.candOrigBuf = new int[SPARSE_CAND_LIMIT + 16];
            this.candNewValBuf = new double[SPARSE_CAND_LIMIT + 16];
            this.candOldValBuf = new double[SPARSE_CAND_LIMIT + 16];
            this.activeOrigSortBuf = new int[SPARSE_ACT_LIMIT + 16];
            this.sparseSum = model.tiledMode ? new double[n] : null;

            int threads = model.tiledMode ? Math.min(model.workerCount, model.tiles.length) : Math.min(model.workerCount, n);
            this.workerActCounts = new int[threads][u];
            this.workerAwakeCounts = new int[threads][u];
            this.workerPushNs = new long[threads];
            this.workerPhaseNs = new long[threads];
            this.workerBarNs = new long[threads];
            this.workerTickWorkNs = new long[threads];
            this.stepTiles = model.tiles;
            this.hotFreq = model.tiledMode ? new int[n] : null;
        }

        void run() throws IOException {
            // Initial Step A fast-forward before starting worker pool (handles leading silence,
            // small graphs, and all-sparse batches with zero worker thread launch overhead!)
            runStepAFastForward();
            if (activeSlots == 0) return;

            if (!model.tiledMode) {
                runFallbackLoop();
                return;
            }

            final int numTiles = model.tiles.length;
            final int threads = Math.min(model.workerCount, numTiles);
            final AtomicInteger nextTile = new AtomicInteger(0);
            final IOException[] ioFailure = new IOException[1];

            prepareDenseStep(true);

            Phaser barrier = new Phaser(threads) {
                @Override protected boolean onAdvance(int p, int registeredParties) {
                    if (registeredParties == 0) return true;
                    try {
                        afterDenseStep(threads);
                    } catch (IOException e) {
                        ioFailure[0] = e;
                        stopFlag[0] = true;
                        return true;
                    }
                    nextTile.set(0);
                    return stopFlag[0];
                }
            };

            final boolean aligned64 = model.tilesAligned64;
            Runnable[] tasks = new Runnable[threads];
            for (int wid = 0; wid < threads; wid++) {
                final int wId = wid;
                tasks[wid] = () -> {
                    double[] sumTile = new double[model.tilePow2 << strideShift];
                    int[] fastOut = new int[1];
                    int[] myAct = workerActCounts[wId];
                    int[] myAwake = workerAwakeCounts[wId];
                    final Kernel kernel = model.kernel;
                    final int tileBits = model.tileBits;
                    final int dstMask = model.dstMask;
                    long lPush = 0, lPhase = 0, lBar = 0;

                    try {
                        while (!stopFlag[0]) {
                            final int curSlots = activeSlots;
                            final int sShift = strideShift;
                            if (sumTile.length < (model.tilePow2 << sShift)) {
                                sumTile = new double[model.tilePow2 << sShift];
                            }
                            final PackedTile[] tiles = stepTiles;
                            final int curWhich = which;
                            final double[] old = output[curWhich];
                            final double[] next = output[1 - curWhich];
                            final int[] nextAct = activePerm[1 - curWhich];
                            final long[] actBits = activeBits[curWhich];
                            final long[] nextBits = activeBits[1 - curWhich];
                            final double[] ph = phase;
                            final int[] slpTick = sleepTick;
                            final int[] mat = materialized;
                            final int[] slpArr = sleeping;
                            final int fullMask = (1 << curSlots) - 1;
                            final int fullNibbleMask = computeFullNibbleMask(curSlots);

                            Arrays.fill(myAct, 0, curSlots, 0);
                            Arrays.fill(myAwake, 0, curSlots, 0);
                            int actAll = 0, awAll = 0;
                            long tTickStart = PROFILE ? System.nanoTime() : 0;

                            while (true) {
                                int tid = nextTile.getAndIncrement();
                                if (tid >= numTiles) break;
                                PackedTile tile = tiles[tid];
                                int first = tile.first, count = tile.count, stimLocal = tile.stimLocal;

                                long tP0 = PROFILE ? System.nanoTime() : 0;
                                boolean anyPushed = tile.edgePack != null
                                    ? kernel.pushTilePacked(tile.srcsPerm, tile.edgePtr, tile.edgePack, tile.localDict,
                                                            actBits, old, sumTile, count, curSlots, sShift, tileBits, dstMask)
                                    : kernel.pushTileUnpacked(tile.srcsPerm, tile.edgePtr, tile.targets, tile.weights,
                                                              actBits, old, sumTile, count, curSlots, sShift, dstMask);
                                long tP1 = PROFILE ? System.nanoTime() : 0;
                                if (PROFILE) lPush += (tP1 - tP0);

                                if (curSlots == 1 && sShift == 0) {
                                    // Ultra-tight 1-lane phase loop (0 bit-shift overhead)
                                    double lShared = laneSharedPhase[0];
                                    int lTime = laneTime[0];
                                    double lDrive = laneDrive[0];
                                    int aCnt = 0, awCnt = 0;
                                    long wBits = 0L;
                                    for (int r = 0; r < count; r++) {
                                        int permN = first + r;
                                        boolean isStim = (r == stimLocal);
                                        double s = anyPushed ? sumTile[r] : 0.0;
                                        double u = (isStim ? lDrive : 0.0) + 0.4 * s;
                                        if (u == 0.0) {
                                            int live = mat[permN];
                                            if (live != 0 && slpArr[permN] == 0) {
                                                slpArr[permN] = 1;
                                                slpTick[permN] = lTime;
                                            }
                                            if (nextAct[permN] != 0) {
                                                next[permN] = 0.0;
                                                nextAct[permN] = 0;
                                            }
                                        } else {
                                            double prev;
                                            if (mat[permN] == 0) {
                                                mat[permN] = 1;
                                                prev = lShared;
                                            } else if (slpArr[permN] != 0) {
                                                slpArr[permN] = 0;
                                                prev = advanceZero(ph[permN], lTime - slpTick[permN]);
                                            } else {
                                                prev = ph[permN];
                                            }
                                            double a = advance(prev, u);
                                            ph[permN] = a;
                                            double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                                            next[permN] = v;
                                            awCnt++;
                                            if (v != 0.0) {
                                                nextAct[permN] = 1;
                                                aCnt++;
                                                wBits |= (1L << (r & 63));
                                            } else {
                                                nextAct[permN] = 0;
                                            }
                                        }
                                        if (aligned64 && (r & 63) == 63) {
                                            nextBits[permN >>> 6] = wBits;
                                            wBits = 0L;
                                        }
                                    }
                                    if (aligned64 && (count & 63) != 0) {
                                        nextBits[(first + count - 1) >>> 6] = wBits;
                                    }
                                    myAct[0] += aCnt;
                                    myAwake[0] += awCnt;
                                } else if (curSlots == 2 && sShift == 1) {
                                    // Unrolled 2-lane phase loop (zero bit-twiddling on awake non-stimulus fast path)
                                    double ls0 = laneSharedPhase[0], ls1 = laneSharedPhase[1];
                                    int lt0 = laneTime[0], lt1 = laneTime[1];
                                    double ld0 = laneDrive[0], ld1 = laneDrive[1];
                                    long wBits = 0L;
                                    for (int r = 0; r < count; r++) {
                                        int permN = first + r;
                                        boolean isStim = (r == stimLocal);
                                        int live = mat[permN], slp = slpArr[permN];
                                        int awake = live & ~slp;
                                        int b2 = permN << 1, s2 = r << 1;

                                        if (!isStim && anyPushed && awake == 3) {
                                            double u0 = 0.4 * sumTile[s2];
                                            double u1 = 0.4 * sumTile[s2 + 1];
                                            if (u0 != 0.0 && u1 != 0.0) {
                                                double r0 = ph[b2] + OMEGA_DT + u0 * 0.001;
                                                double r1 = ph[b2 + 1] + OMEGA_DT + u1 * 0.001;
                                                if (Math.abs(r0) <= 3.14 && Math.abs(r1) <= 3.14) {
                                                    ph[b2] = r0;
                                                    ph[b2 + 1] = r1;
                                                    double v0 = (Math.abs(r0) <= HALF_PI && u0 > 0.0) ? u0 : 0.0;
                                                    double v1 = (Math.abs(r1) <= HALF_PI && u1 > 0.0) ? u1 : 0.0;
                                                    next[b2] = v0;
                                                    next[b2 + 1] = v1;
                                                    int activeNow = (v0 != 0.0 ? 1 : 0) | (v1 != 0.0 ? 2 : 0);
                                                    nextAct[permN] = activeNow;
                                                    awAll++;
                                                    if (activeNow != 0) {
                                                        wBits |= (1L << (r & 63));
                                                        if (activeNow == 3) actAll++;
                                                        else myAct[activeNow - 1]++;
                                                    }
                                                    if (aligned64 && (r & 63) == 63) { nextBits[permN >>> 6] = wBits; wBits = 0L; }
                                                    continue;
                                                }
                                            }
                                        }

                                        if (!anyPushed && !isStim && awake == 0) {
                                            if (nextAct[permN] != 0) { next[b2] = 0.0; next[b2 + 1] = 0.0; nextAct[permN] = 0; }
                                            if (aligned64 && (r & 63) == 63) { nextBits[permN >>> 6] = wBits; wBits = 0L; }
                                            continue;
                                        }

                                        int activeNow = 0;
                                        double u0 = (isStim ? ld0 : 0.0) + 0.4 * (anyPushed ? sumTile[s2] : 0.0);
                                        if (u0 == 0.0) {
                                            if ((live & 1) != 0 && (slp & 1) == 0) { slp |= 1; slpTick[b2] = lt0; }
                                            next[b2] = 0.0;
                                        } else {
                                            double prev = ((live & 1) == 0) ? ls0 : (((slp & 1) != 0) ? advanceZero(ph[b2], lt0 - slpTick[b2]) : ph[b2]);
                                            live |= 1; slp &= ~1;
                                            double a = advance(prev, u0); ph[b2] = a;
                                            double v = Math.abs(a) <= HALF_PI && u0 > 0.0 ? u0 : 0.0;
                                            next[b2] = v;
                                            if (v != 0.0) activeNow |= 1;
                                        }
                                        double u1 = (isStim ? ld1 : 0.0) + 0.4 * (anyPushed ? sumTile[s2 + 1] : 0.0);
                                        if (u1 == 0.0) {
                                            if ((live & 2) != 0 && (slp & 2) == 0) { slp |= 2; slpTick[b2 + 1] = lt1; }
                                            next[b2 + 1] = 0.0;
                                        } else {
                                            double prev = ((live & 2) == 0) ? ls1 : (((slp & 2) != 0) ? advanceZero(ph[b2 + 1], lt1 - slpTick[b2 + 1]) : ph[b2 + 1]);
                                            live |= 2; slp &= ~2;
                                            double a = advance(prev, u1); ph[b2 + 1] = a;
                                            double v = Math.abs(a) <= HALF_PI && u1 > 0.0 ? u1 : 0.0;
                                            next[b2 + 1] = v;
                                            if (v != 0.0) activeNow |= 2;
                                        }
                                        mat[permN] = live; slpArr[permN] = slp; nextAct[permN] = activeNow;
                                        if (activeNow != 0) {
                                            wBits |= (1L << (r & 63));
                                            if (activeNow == 3) actAll++;
                                            else myAct[activeNow - 1]++;
                                        }
                                        int awNow = live & ~slp;
                                        if (awNow == 3) awAll++;
                                        else if (awNow != 0) myAwake[awNow - 1]++;
                                        if (aligned64 && (r & 63) == 63) { nextBits[permN >>> 6] = wBits; wBits = 0L; }
                                    }
                                    if (aligned64 && (count & 63) != 0) {
                                        nextBits[(first + count - 1) >>> 6] = wBits;
                                    }
                                } else {
                                    long wBits = 0L;
                                    final int tailOff = curSlots & ~3;
                                    final int tailCnt = curSlots - tailOff;
                                    for (int r = 0; r < count; r++) {
                                        int permN = first + r;
                                        boolean isStim = (r == stimLocal);
                                        int live = mat[permN];
                                        int slp = slpArr[permN];
                                        int awake = live & ~slp;
                                        int stale = nextAct[permN];

                                        if (!anyPushed && !isStim && awake == 0) {
                                            if (stale != 0) {
                                                int bBase = permN << sShift;
                                                while (stale != 0) {
                                                    next[bBase + Integer.numberOfTrailingZeros(stale)] = 0.0;
                                                    stale &= stale - 1;
                                                }
                                                nextAct[permN] = 0;
                                            }
                                            if (aligned64 && (r & 63) == 63) {
                                                nextBits[permN >>> 6] = wBits;
                                                wBits = 0L;
                                            }
                                            continue;
                                        }

                                        int bBase = permN << sShift;
                                        int sBase = r << sShift;
                                        int activeNow = 0;
                                        int eval = fullMask;

                                        if (!isStim && anyPushed) {
                                            if (fullNibbleMask != 0) {
                                                int fullNibbles = awake & (awake >>> 1) & (awake >>> 2) & (awake >>> 3) & fullNibbleMask;
                                                if (fullNibbles != 0) {
                                                    fastOut[0] = 0;
                                                    eval = kernel.phaseFastPath(eval, fullNibbles, -1, sumTile, sBase, ph, next, bBase, fastOut);
                                                    activeNow |= fastOut[0];
                                                }
                                            }
                                            // Fast unrolled scalar checks for 1/2/3-lane tails (e.g. W=3, W=5, W=6, W=7)
                                            if (tailCnt == 1 && ((awake >>> tailOff) & 1) == 1) {
                                                int t0 = bBase + tailOff;
                                                double u0 = 0.4 * sumTile[sBase + tailOff];
                                                if (u0 != 0.0) {
                                                    double r0 = ph[t0] + OMEGA_DT + u0 * 0.001;
                                                    if (Math.abs(r0) <= 3.14) {
                                                        ph[t0] = r0;
                                                        double v0 = (Math.abs(r0) <= HALF_PI && u0 > 0.0) ? u0 : 0.0;
                                                        next[t0] = v0;
                                                        if (v0 != 0.0) activeNow |= (1 << tailOff);
                                                        eval &= ~(1 << tailOff);
                                                    }
                                                }
                                            } else if (tailCnt == 2 && ((awake >>> tailOff) & 3) == 3) {
                                                int t0 = bBase + tailOff, st0 = sBase + tailOff;
                                                double u0 = 0.4 * sumTile[st0], u1 = 0.4 * sumTile[st0 + 1];
                                                if (u0 != 0.0 && u1 != 0.0) {
                                                    double r0 = ph[t0] + OMEGA_DT + u0 * 0.001;
                                                    double r1 = ph[t0 + 1] + OMEGA_DT + u1 * 0.001;
                                                    if (Math.abs(r0) <= 3.14 && Math.abs(r1) <= 3.14) {
                                                        ph[t0] = r0; ph[t0 + 1] = r1;
                                                        double v0 = (Math.abs(r0) <= HALF_PI && u0 > 0.0) ? u0 : 0.0;
                                                        double v1 = (Math.abs(r1) <= HALF_PI && u1 > 0.0) ? u1 : 0.0;
                                                        next[t0] = v0; next[t0 + 1] = v1;
                                                        if (v0 != 0.0) activeNow |= (1 << tailOff);
                                                        if (v1 != 0.0) activeNow |= (1 << (tailOff + 1));
                                                        eval &= ~(3 << tailOff);
                                                    }
                                                }
                                            } else if (tailCnt == 3 && ((awake >>> tailOff) & 7) == 7) {
                                                int t0 = bBase + tailOff, st0 = sBase + tailOff;
                                                double u0 = 0.4 * sumTile[st0], u1 = 0.4 * sumTile[st0 + 1], u2 = 0.4 * sumTile[st0 + 2];
                                                if (u0 != 0.0 && u1 != 0.0 && u2 != 0.0) {
                                                    double r0 = ph[t0] + OMEGA_DT + u0 * 0.001;
                                                    double r1 = ph[t0 + 1] + OMEGA_DT + u1 * 0.001;
                                                    double r2 = ph[t0 + 2] + OMEGA_DT + u2 * 0.001;
                                                    if (Math.abs(r0) <= 3.14 && Math.abs(r1) <= 3.14 && Math.abs(r2) <= 3.14) {
                                                        ph[t0] = r0; ph[t0 + 1] = r1; ph[t0 + 2] = r2;
                                                        double v0 = (Math.abs(r0) <= HALF_PI && u0 > 0.0) ? u0 : 0.0;
                                                        double v1 = (Math.abs(r1) <= HALF_PI && u1 > 0.0) ? u1 : 0.0;
                                                        double v2 = (Math.abs(r2) <= HALF_PI && u2 > 0.0) ? u2 : 0.0;
                                                        next[t0] = v0; next[t0 + 1] = v1; next[t0 + 2] = v2;
                                                        if (v0 != 0.0) activeNow |= (1 << tailOff);
                                                        if (v1 != 0.0) activeNow |= (1 << (tailOff + 1));
                                                        if (v2 != 0.0) activeNow |= (1 << (tailOff + 2));
                                                        eval &= ~(7 << tailOff);
                                                    }
                                                }
                                            }
                                        }

                                        while (eval != 0) {
                                            int c = Integer.numberOfTrailingZeros(eval);
                                            int bit = 1 << c;
                                            eval &= eval - 1;
                                            int idx = bBase + c;
                                            double s = anyPushed ? sumTile[sBase + c] : 0.0;
                                            double u = (isStim ? laneDrive[c] : 0.0) + 0.4 * s;
                                            if (u == 0.0) {
                                                if ((live & bit) != 0 && (slp & bit) == 0) {
                                                    slp |= bit;
                                                    slpTick[idx] = laneTime[c];
                                                }
                                                next[idx] = 0.0;
                                                continue;
                                            }
                                            double prev;
                                            if ((live & bit) == 0) {
                                                live |= bit;
                                                prev = laneSharedPhase[c];
                                            } else if ((slp & bit) != 0) {
                                                slp &= ~bit;
                                                prev = advanceZero(ph[idx], laneTime[c] - slpTick[idx]);
                                            } else {
                                                prev = ph[idx];
                                            }
                                            double a = advance(prev, u);
                                            ph[idx] = a;
                                            double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                                            next[idx] = v;
                                            if (v != 0.0) activeNow |= bit;
                                        }

                                        mat[permN] = live;
                                        slpArr[permN] = slp;
                                        nextAct[permN] = activeNow;
                                        if (activeNow != 0) {
                                            wBits |= (1L << (r & 63));
                                            if (activeNow == fullMask) actAll++;
                                            else for (int m = activeNow; m != 0; m &= m - 1) myAct[Integer.numberOfTrailingZeros(m)]++;
                                        }
                                        int awNow = live & ~slp;
                                        if (awNow == fullMask) awAll++;
                                        else if (awNow != 0) {
                                            for (int m = awNow; m != 0; m &= m - 1) myAwake[Integer.numberOfTrailingZeros(m)]++;
                                        }
                                        if (aligned64 && (r & 63) == 63) {
                                            nextBits[permN >>> 6] = wBits;
                                            wBits = 0L;
                                        }
                                    }
                                    if (aligned64 && (count & 63) != 0) {
                                        nextBits[(first + count - 1) >>> 6] = wBits;
                                    }
                                }
                                if (PROFILE) lPhase += (System.nanoTime() - tP1);
                            }

                            if (actAll != 0) for (int c = 0; c < curSlots; c++) myAct[c] += actAll;
                            if (awAll != 0) for (int c = 0; c < curSlots; c++) myAwake[c] += awAll;

                            long tB0 = PROFILE ? System.nanoTime() : 0;
                            if (PROFILE) workerTickWorkNs[wId] = tB0 - tTickStart;
                            if (threads > 1) {
                                if (barrier.arriveAndAwaitAdvance() < 0) return;
                            } else {
                                afterDenseStep(1);
                                nextTile.set(0);
                            }
                            if (PROFILE) lBar += (System.nanoTime() - tB0);
                        }
                    } catch (IOException e) {
                        ioFailure[0] = e;
                        stopFlag[0] = true;
                        barrier.forceTermination();
                    } catch (RuntimeException | Error e) {
                        stopFlag[0] = true;
                        barrier.forceTermination();
                        throw e;
                    } finally {
                        if (PROFILE) {
                            workerPushNs[wId] = lPush;
                            workerPhaseNs[wId] = lPhase;
                            workerBarNs[wId] = lBar;
                        }
                    }
                };
            }

            executeWorkers(tasks, barrier);
            if (ioFailure[0] != null) throw ioFailure[0];
            if (PROFILE) {
                int totDense = 0; long totDenseNs = 0;
                StringBuilder sb = new StringBuilder();
                for (int w = 1; w <= CHANNELS; w++) {
                    if (denseByWidth[w] > 0) {
                        totDense += denseByWidth[w];
                        totDenseNs += denseNsByWidth[w];
                        sb.append(String.format(Locale.ROOT, " W=%d:%d(%.2fs,%.2fms/t)",
                            w, denseByWidth[w], denseNsByWidth[w] * 1e-9, denseNsByWidth[w] * 1e-6 / denseByWidth[w]));
                    }
                }
                long sPush = 0, sPhase = 0, sBar = 0;
                for (int w = 0; w < threads; w++) { sPush += workerPushNs[w]; sPhase += workerPhaseNs[w]; sBar += workerBarNs[w]; }
                System.err.printf(Locale.ROOT,
                    "[PROFILE batch] dense=%d(%.2fs)%s | avg/thr: push=%.2fs phase=%.2fs bar=%.2fs (imbal=%.2fs wakeup=%.2fs) | hot: hits=%d miss=%d rebuilds=%d edges=%d(%.1f%%) build=%.3fs | stepA=%.3fs (c1Jumps=%d c2=%d c3=%d ovf=%d) | afterDense=%.3fs%n",
                    totDense, totDenseNs * 1e-9, sb,
                    sPush * 1e-9 / threads, sPhase * 1e-9 / threads, sBar * 1e-9 / threads,
                    profImbalanceNs * 1e-9, profWakeupNs * 1e-9,
                    hotHits, hotMisses, hotRebuilds, hotEdgeCount,
                    model.weights.length > 0 ? 100.0 * hotEdgeCount / model.weights.length : 0.0, profHotBuildNs * 1e-9,
                    profStepANs * 1e-9, profCase1Jumps, profCase2Ticks, profCase3Ticks, profCase3Overflows, profAfterDenseNs * 1e-9);
            }
        }

        private static int computeFullNibbleMask(int curSlots) {
            int full = curSlots >>> 2;
            int mask = 0;
            for (int i = 0; i < full; i++) mask |= (1 << (i << 2));
            return mask;
        }

        private void prepareDenseStep(boolean bitsDirty) {
            for (int c = 0; c < activeSlots; c++) {
                laneDrive[c] = slotVoice[c].isKeyDown(laneTime[c]) ? 1.0 : 0.0;
            }
            if (bitsDirty || !model.tilesAligned64) {
                rebuildActiveBits();
            }
            if (model.tiledMode) {
                selectStepTiles();
            }
            if (PROFILE) profStepStartNs = System.nanoTime();
        }

        private void selectStepTiles() {
            long[] ab = activeBits[which];
            int words = ab.length;
            if (hotTiles == null || hotResampling) {
                if (hotFreq != null && hotSampleTicks < 16) {
                    int[] arr = activePerm[which];
                    for (int p = 0; p < arr.length; p++) if (arr[p] != 0) hotFreq[p]++;
                    hotSampleTicks++;
                    if (hotSampleTicks == 16) {
                        buildHotProjection(6, 0.62);
                        Arrays.fill(hotFreq, 0);
                        hotResampling = false;
                        hotConsecMisses = 0;
                    }
                }
                if (hotTiles == null || hotResampling) {
                    stepTiles = model.tiles;
                    return;
                }
            }

            long[] hb = hotBits;
            boolean subset = true;
            for (int w = 0; w < words; w++) {
                if ((ab[w] & ~hb[w]) != 0L) { subset = false; break; }
            }
            if (subset) {
                hotHits++;
                hotConsecMisses = 0;
                stepTiles = hotTiles;
            } else {
                hotMisses++;
                hotConsecMisses++;
                stepTiles = model.tiles;
                if (hotConsecMisses >= 24 && hotRebuilds < 2 && hotFreq != null) {
                    Arrays.fill(hotFreq, 0);
                    hotSampleTicks = 0;
                    hotResampling = true;
                }
            }
        }

        private void buildHotProjection(int minFreq, double maxFrac) {
            long t0 = PROFILE ? System.nanoTime() : 0;
            int n = model.nodes;
            long[] hb = new long[(n + 63) >>> 6];
            int hotCnt = 0;
            for (int p = 0; p < n; p++) {
                if (hotFreq[p] >= minFreq) {
                    hb[p >>> 6] |= (1L << p);
                    hotCnt++;
                }
            }
            if (hotCnt == 0 || hotCnt > (int) (maxFrac * n)) {
                return;
            }
            PackedTile[] full = model.tiles;
            PackedTile[] proj = new PackedTile[full.length];
            IntStream.range(0, full.length).parallel().forEach(b -> proj[b] = full[b].projectHot(hb));
            int edges = 0;
            for (PackedTile pt : proj) edges += (pt.edgePack != null ? pt.edgePack.length : pt.targets.length);
            if (edges > (int) (0.62 * model.weights.length)) {
                return;
            }
            // Keep spatial tile order to preserve L3 sharing of old[] across concurrent workers
            this.hotBits = hb;
            this.hotTiles = proj;
            this.hotEdgeCount = edges;
            this.hotRebuilds++;
            if (PROFILE) profHotBuildNs += (System.nanoTime() - t0);
        }

        private void rebuildActiveBits() {
            int[] arr = activePerm[which];
            long[] bits = activeBits[which];
            int n = model.nodes;
            int words = bits.length;
            for (int w = 0; w < words; w++) {
                int base = w << 6;
                int lim = Math.min(n, base + 64);
                long m = 0L;
                for (int i = base; i < lim; i++) {
                    if (arr[i] != 0) m |= (1L << (i - base));
                }
                bits[w] = m;
            }
        }

        private void afterDenseStep(int threads) throws IOException {
            long profA0 = 0;
            if (PROFILE) {
                profA0 = System.nanoTime();
                long wallTick = profA0 - profStepStartNs;
                denseByWidth[activeSlots]++;
                denseNsByWidth[activeSlots] += wallTick;
                long sumW = 0, maxW = 0;
                for (int w = 0; w < threads; w++) {
                    long ww = workerTickWorkNs[w];
                    sumW += ww;
                    if (ww > maxW) maxW = ww;
                }
                profImbalanceNs += (maxW - sumW / threads);
                if (wallTick > maxW) profWakeupNs += (wallTick - maxW);
            }
            int curSlots = activeSlots;
            int sShift = strideShift;
            int prevBuf = which;
            int nextBuf = 1 - prevBuf;
            double[] prevOut = output[prevBuf];
            double[] nextOut = output[nextBuf];
            int[] prevMasks = activePerm[prevBuf];
            int[] nextMasks = activePerm[nextBuf];

            // Record events for the just-completed step (step = laneTime[c] + 1)
            if (model.candidateOrig != null) {
                int[] candOrig = model.candidateOrig;
                int[] candPerm = model.candidatePerm;
                int cLen = candOrig.length;
                for (int c = 0; c < curSlots; c++) {
                    UniqueVoice voice = slotVoice[c];
                    int step1 = laneTime[c] + 1;
                    double[] prevCand = lanePrevCand[c];
                    for (int k = 0; k < cLen; k++) {
                        double val = nextOut[(candPerm[k] << sShift) + c];
                        double old = prevCand[k];
                        if (val > threshold) {
                            int orig = candOrig[k];
                            voice.appendTrack(orig, val);
                            seen[orig] = 1;
                        }
                        if (val != old && (val > threshold || old > threshold)) {
                            voice.journal.append(step1, candOrig[k], val);
                        }
                        prevCand[k] = val;
                    }
                    voice.finishTrackStep(step1);
                }
            } else {
                int n = model.nodes;
                int[] inv = model.invOrder;
                for (int orig = 0; orig < n; orig++) {
                    int p = inv[orig];
                    int m = nextMasks[p] | prevMasks[p];
                    if (m == 0) continue;
                    int base = p << sShift;
                    while (m != 0) {
                        int c = Integer.numberOfTrailingZeros(m);
                        m &= m - 1;
                        if (c >= curSlots) continue;
                        double val = nextOut[base + c];
                        double old = prevOut[base + c];
                        if (val > threshold) {
                            slotVoice[c].appendTrack(orig, val);
                            seen[orig] = 1;
                        }
                        if (val != old && (val > threshold || old > threshold)) {
                            slotVoice[c].journal.append(laneTime[c] + 1, orig, val);
                        }
                    }
                }
                for (int c = 0; c < curSlots; c++) slotVoice[c].finishTrackStep(laneTime[c] + 1);
            }

            // Flip ping-pong buffer, sum worker counts, advance clocks
            which = nextBuf;
            int needCollectMask = 0;
            boolean needStepA = false;
            for (int c = 0; c < curSlots; c++) {
                int aSum = 0, awSum = 0;
                for (int w = 0; w < threads; w++) {
                    aSum += workerActCounts[w][c];
                    awSum += workerAwakeCounts[w][c];
                }
                laneActiveCount[c] = aSum;
                laneAwakeCount[c] = awSum;
                laneSharedPhase[c] = advance(laneSharedPhase[c], 0.0);
                laneTime[c]++;
                if (laneTime[c] >= duration || (laneTime[c] >= slotVoice[c].lastOff && aSum == 0)) {
                    needStepA = true;
                } else if (aSum <= SPARSE_ACT_LIMIT && awSum <= SPARSE_AWAKE_LIMIT) {
                    needCollectMask |= (1 << c);
                    needStepA = true;
                }
            }

            if (needCollectMask != 0) {
                collectActiveAndAwakeLists(needCollectMask);
            }
            if (PROFILE) profAfterDenseNs += (System.nanoTime() - profA0);
            if (needStepA) {
                runStepAFastForward();
                if (activeSlots == 0) {
                    stopFlag[0] = true;
                    return;
                }
            }
            prepareDenseStep(needStepA);
        }

        private void collectActiveAndAwakeLists(int slotMask) {
            int n = model.nodes;
            int[] act = activePerm[which];
            int[] mat = materialized;
            int[] slp = sleeping;
            int[] aPos = new int[activeSlots];
            int[] awPos = new int[activeSlots];
            for (int p = 0; p < n; p++) {
                int am = act[p] & slotMask;
                while (am != 0) {
                    int c = Integer.numberOfTrailingZeros(am);
                    am &= am - 1;
                    laneActiveList[c][aPos[c]++] = p;
                }
                int awm = (mat[p] & ~slp[p]) & slotMask;
                while (awm != 0) {
                    int c = Integer.numberOfTrailingZeros(awm);
                    awm &= awm - 1;
                    laneAwakeList[c][awPos[c]++] = p;
                }
            }
            for (int m = slotMask; m != 0; m &= m - 1) {
                int c = Integer.numberOfTrailingZeros(m);
                laneActiveCount[c] = aPos[c];
                laneAwakeCount[c] = awPos[c];
            }
        }

        /**
         * Step A: Advances every slot through leading/mid-piece silence jumps, closed-gate 0-active
         * ticks, and sparse-frontier ticks until every remaining slot is ready for a dense pass.
         */
        private void runStepAFastForward() throws IOException {
            long t0 = PROFILE ? System.nanoTime() : 0;
            for (int c = 0; c < activeSlots; c++) {
                fastForwardSlot(c);
            }
            // Compact out finished slots (iterate backwards so swap-with-last never skips an element)
            boolean anyRemoved = false;
            for (int c = activeSlots - 1; c >= 0; c--) {
                if (laneTime[c] >= duration || (laneTime[c] >= slotVoice[c].lastOff && laneActiveCount[c] == 0)) {
                    removeSlot(c);
                    anyRemoved = true;
                }
            }
            if (anyRemoved && activeSlots > 0) {
                shrinkStrideIfNeeded();
            }
            if (PROFILE) profStepANs += (System.nanoTime() - t0);
        }

        private void fastForwardSlot(int c) throws IOException {
            UniqueVoice voice = slotVoice[c];
            final int bit = 1 << c;
            final int notBit = ~bit;
            final int sShift = strideShift;
            final int stimOrig = model.stimulus;
            final int stimPerm = model.stimPerm;
            final double[] old = output[which];
            final int[] oldAct = activePerm[which];
            final int[] row = model.row;
            final int[] pre = model.pre;
            final double[] weights = model.weights;
            final int[] outOff = model.outOff;
            final int[] outTgt = model.outTgt;
            final int[] order = model.order;
            final int[] invOrder = model.invOrder;

            // Find stimulus position inside candidateOrig (if candidateOrig != null) for O(1) stim recording
            int stimCandIdx = -1;
            if (model.candidateOrig != null) {
                stimCandIdx = Arrays.binarySearch(model.candidateOrig, stimOrig);
            }

            while (laneTime[c] < duration) {
                int t = laneTime[c];
                int aCnt = laneActiveCount[c];
                int awCnt = laneAwakeCount[c];

                // Exact trailing early exit: past last key-off with zero active outputs => zero forever!
                if (t >= voice.lastOff && aCnt == 0) {
                    laneTime[c] = duration;
                    return;
                }
                if (aCnt > SPARSE_ACT_LIMIT || awCnt > SPARSE_AWAKE_LIMIT) {
                    return;
                }

                boolean keyDown = voice.isKeyDown(t);

                // Case 1: 0 active, 0 awake, key off => jump directly to nextKeyOn!
                if (aCnt == 0 && awCnt == 0 && !keyDown) {
                    int nextOn = voice.nextKeyOn(t);
                    if (nextOn >= duration) {
                        laneTime[c] = duration;
                        return;
                    }
                    laneSharedPhase[c] = advanceZero(laneSharedPhase[c], nextOn - t);
                    laneTime[c] = nextOn;
                    if (PROFILE) profCase1Jumps++;
                    continue;
                }

                // Case 2: 0 active, non-stimulus all asleep => only stimulus can update!
                if (aCnt == 0 && (awCnt == 0 || (awCnt == 1 && laneAwakeList[c][0] == stimPerm))) {
                    if (PROFILE) profCase2Ticks++;
                    int idx = (stimPerm << sShift) + c;
                    double u = keyDown ? 1.0 : 0.0;
                    if (u == 0.0) {
                        if ((materialized[stimPerm] & bit) != 0 && (sleeping[stimPerm] & bit) == 0) {
                            sleeping[stimPerm] |= bit;
                            sleepTick[idx] = t;
                        }
                        laneAwakeCount[c] = 0;
                        laneSharedPhase[c] = advance(laneSharedPhase[c], 0.0);
                        laneTime[c] = t + 1;
                        continue;
                    }
                    double prev;
                    if ((materialized[stimPerm] & bit) == 0) {
                        materialized[stimPerm] |= bit;
                        prev = laneSharedPhase[c];
                    } else if ((sleeping[stimPerm] & bit) != 0) {
                        sleeping[stimPerm] &= notBit;
                        prev = advanceZero(phase[idx], t - sleepTick[idx]);
                    } else {
                        prev = phase[idx];
                    }
                    double a = advance(prev, u);
                    phase[idx] = a;
                    laneAwakeList[c][0] = stimPerm;
                    laneAwakeCount[c] = 1;
                    double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                    laneSharedPhase[c] = advance(laneSharedPhase[c], 0.0);
                    if (v != 0.0) {
                        old[idx] = v;
                        oldAct[stimPerm] |= bit;
                        laneActiveList[c][0] = stimPerm;
                        laneActiveCount[c] = 1;
                        if (stimCandIdx >= 0) lanePrevCand[c][stimCandIdx] = v;
                        if (v > threshold) {
                            int step1 = t + 1;
                            voice.appendTrack(stimOrig, v);
                            voice.finishTrackStep(step1);
                            voice.journal.append(step1, stimOrig, v);
                            seen[stimOrig] = 1;
                        }
                    }
                    laneTime[c] = t + 1;
                    continue;
                }

                // Case 3: Sparse frontier (1..SPARSE_ACT_LIMIT active, <= SPARSE_AWAKE_LIMIT awake)
                int gen = ++stampGen;
                if (gen == Integer.MAX_VALUE) {
                    Arrays.fill(markStamp, 0);
                    gen = stampGen = 1;
                }
                int candCount = 0;
                boolean overflow = false;
                int[] aList = laneActiveList[c];
                int[] awList = laneAwakeList[c];
                boolean useSparsePush = model.tiledMode; // strictly sorted CSR => ascending origSrc push is bit-exact!

                if (useSparsePush) {
                    // Sort active sources by strictly ascending original node ID so every destination accumulates in exact CSR order!
                    int[] srcOrig = activeOrigSortBuf;
                    for (int i = 0; i < aCnt; i++) srcOrig[i] = order[aList[i]];
                    if (aCnt > 1) Arrays.sort(srcOrig, 0, aCnt);

                    double[] sSum = sparseSum;
                    double[] outW = model.outWeight;
                    for (int i = 0; i < aCnt && !overflow; i++) {
                        int origSrc = srcOrig[i];
                        double oVal = old[(invOrder[origSrc] << sShift) + c];
                        for (int e = outOff[origSrc], eEnd = outOff[origSrc + 1]; e < eEnd; e++) {
                            int dst = outTgt[e];
                            if (markStamp[dst] != gen) {
                                if (candCount >= SPARSE_CAND_LIMIT) { overflow = true; break; }
                                markStamp[dst] = gen;
                                candOrigBuf[candCount++] = dst;
                                sSum[dst] = 0.0;
                            }
                            sSum[dst] += outW[e] * oVal;
                        }
                    }
                    if (!overflow && keyDown && markStamp[stimOrig] != gen) {
                        if (candCount >= SPARSE_CAND_LIMIT) overflow = true;
                        else {
                            markStamp[stimOrig] = gen;
                            candOrigBuf[candCount++] = stimOrig;
                            sSum[stimOrig] = 0.0;
                        }
                    }
                    for (int i = 0; i < awCnt && !overflow; i++) {
                        int origAw = order[awList[i]];
                        if (markStamp[origAw] != gen) {
                            if (candCount >= SPARSE_CAND_LIMIT) { overflow = true; break; }
                            markStamp[origAw] = gen;
                            candOrigBuf[candCount++] = origAw;
                            sSum[origAw] = 0.0;
                        }
                    }
                } else {
                    if (keyDown) {
                        markStamp[stimOrig] = gen;
                        candOrigBuf[candCount++] = stimOrig;
                    }
                    for (int i = 0; i < aCnt && !overflow; i++) {
                        int origSrc = order[aList[i]];
                        for (int e = outOff[origSrc], eEnd = outOff[origSrc + 1]; e < eEnd; e++) {
                            int dst = outTgt[e];
                            if (markStamp[dst] != gen) {
                                if (candCount >= SPARSE_CAND_LIMIT) { overflow = true; break; }
                                markStamp[dst] = gen;
                                candOrigBuf[candCount++] = dst;
                            }
                        }
                    }
                    for (int i = 0; i < awCnt && !overflow; i++) {
                        int origAw = order[awList[i]];
                        if (markStamp[origAw] != gen) {
                            if (candCount >= SPARSE_CAND_LIMIT) { overflow = true; break; }
                            markStamp[origAw] = gen;
                            candOrigBuf[candCount++] = origAw;
                        }
                    }
                }
                if (overflow) {
                    // Frontier grew too large for single-threaded sparse; join parallel dense pass!
                    if (PROFILE) profCase3Overflows++;
                    return;
                }
                if (PROFILE) profCase3Ticks++;

                // Exact phase update for every candidate node (strictly reading `old` before any writes)
                if (model.candidateOrig == null && candCount > 1) {
                    // Ascending original node order guarantees exact track & journal ordering
                    Arrays.sort(candOrigBuf, 0, candCount);
                }

                double sharedPh = laneSharedPhase[c];
                for (int k = 0; k < candCount; k++) {
                    int origN = candOrigBuf[k];
                    int permN = invOrder[origN];
                    int idx = (permN << sShift) + c;
                    candOldValBuf[k] = old[idx];

                    double s;
                    if (useSparsePush) {
                        s = sparseSum[origN];
                    } else {
                        s = 0.0;
                        for (int e = row[origN], eEnd = row[origN + 1]; e < eEnd; e++) {
                            int pPerm = invOrder[pre[e]];
                            if ((oldAct[pPerm] & bit) != 0) {
                                s += weights[e] * old[(pPerm << sShift) + c];
                            }
                        }
                    }
                    double u = ((origN == stimOrig && keyDown) ? 1.0 : 0.0) + 0.4 * s;
                    if (u == 0.0) {
                        if ((materialized[permN] & bit) != 0 && (sleeping[permN] & bit) == 0) {
                            sleeping[permN] |= bit;
                            sleepTick[idx] = t;
                        }
                        candNewValBuf[k] = 0.0;
                        continue;
                    }
                    double prev;
                    if ((materialized[permN] & bit) == 0) {
                        materialized[permN] |= bit;
                        prev = sharedPh;
                    } else if ((sleeping[permN] & bit) != 0) {
                        sleeping[permN] &= notBit;
                        prev = advanceZero(phase[idx], t - sleepTick[idx]);
                    } else {
                        prev = phase[idx];
                    }
                    double a = advance(prev, u);
                    phase[idx] = a;
                    candNewValBuf[k] = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                }

                // Clear old active entries in-place before overwriting aList
                for (int i = 0; i < aCnt; i++) {
                    int permP = aList[i];
                    old[(permP << sShift) + c] = 0.0;
                    oldAct[permP] &= notBit;
                }

                // Write new nonzero outputs in-place and rebuild aList & awList
                int newActCnt = 0;
                int newAwCnt = 0;
                for (int k = 0; k < candCount; k++) {
                    int permN = invOrder[candOrigBuf[k]];
                    double v = candNewValBuf[k];
                    if (v != 0.0) {
                        old[(permN << sShift) + c] = v;
                        oldAct[permN] |= bit;
                        if (newActCnt <= SPARSE_ACT_LIMIT) {
                            if (newActCnt < SPARSE_ACT_LIMIT) aList[newActCnt] = permN;
                            newActCnt++;
                        }
                    }
                    if (((materialized[permN] & ~sleeping[permN]) & bit) != 0) {
                        if (newAwCnt <= SPARSE_AWAKE_LIMIT) {
                            if (newAwCnt < SPARSE_AWAKE_LIMIT) awList[newAwCnt] = permN;
                            newAwCnt++;
                        }
                    }
                }
                laneActiveCount[c] = newActCnt;
                laneAwakeCount[c] = newAwCnt;

                // Record events for 1-based step (t + 1)
                int step1 = t + 1;
                if (model.candidateOrig != null) {
                    int[] candOrig = model.candidateOrig;
                    int[] candPerm = model.candidatePerm;
                    double[] prevCand = lanePrevCand[c];
                    for (int k = 0; k < candOrig.length; k++) {
                        double val = old[(candPerm[k] << sShift) + c];
                        double prevVal = prevCand[k];
                        if (val > threshold) {
                            int orig = candOrig[k];
                            voice.appendTrack(orig, val);
                            seen[orig] = 1;
                        }
                        if (val != prevVal && (val > threshold || prevVal > threshold)) {
                            voice.journal.append(step1, candOrig[k], val);
                        }
                        prevCand[k] = val;
                    }
                    voice.finishTrackStep(step1);
                } else {
                    for (int k = 0; k < candCount; k++) {
                        double val = candNewValBuf[k];
                        double prevVal = candOldValBuf[k];
                        int origN = candOrigBuf[k];
                        if (val > threshold) {
                            voice.appendTrack(origN, val);
                            seen[origN] = 1;
                        }
                        if (val != prevVal && (val > threshold || prevVal > threshold)) {
                            voice.journal.append(step1, origN, val);
                        }
                    }
                    voice.finishTrackStep(step1);
                }

                laneSharedPhase[c] = advance(sharedPh, 0.0);
                laneTime[c] = t + 1;
            }
        }

        private void removeSlot(int c) {
            int last = activeSlots - 1;
            int n = model.nodes;
            int sShift = strideShift;
            int bitC = 1 << c;
            int bitLast = 1 << last;
            int notC = ~bitC;
            int notLast = ~bitLast;

            if (c != last) {
                double[] o0 = output[0], o1 = output[1], ph = phase;
                int[] st = sleepTick;
                int[] a0 = activePerm[0], a1 = activePerm[1], mat = materialized, slp = sleeping;
                for (int p = 0; p < n; p++) {
                    int base = p << sShift;
                    o0[base + c] = o0[base + last];
                    o1[base + c] = o1[base + last];
                    ph[base + c] = ph[base + last];
                    st[base + c] = st[base + last];
                    o0[base + last] = 0.0;
                    o1[base + last] = 0.0;
                    a0[p] = ((a0[p] & notC) | (((a0[p] & bitLast) != 0) ? bitC : 0)) & notLast;
                    a1[p] = ((a1[p] & notC) | (((a1[p] & bitLast) != 0) ? bitC : 0)) & notLast;
                    mat[p] = ((mat[p] & notC) | (((mat[p] & bitLast) != 0) ? bitC : 0)) & notLast;
                    slp[p] = ((slp[p] & notC) | (((slp[p] & bitLast) != 0) ? bitC : 0)) & notLast;
                }
                slotVoice[c] = slotVoice[last];
                laneTime[c] = laneTime[last];
                laneSharedPhase[c] = laneSharedPhase[last];
                laneActiveCount[c] = laneActiveCount[last];
                laneAwakeCount[c] = laneAwakeCount[last];
                int[] tmpA = laneActiveList[c]; laneActiveList[c] = laneActiveList[last]; laneActiveList[last] = tmpA;
                int[] tmpAw = laneAwakeList[c]; laneAwakeList[c] = laneAwakeList[last]; laneAwakeList[last] = tmpAw;
                if (lanePrevCand != null) {
                    double[] tmpP = lanePrevCand[c]; lanePrevCand[c] = lanePrevCand[last]; lanePrevCand[last] = tmpP;
                }
            } else {
                double[] o0 = output[0], o1 = output[1];
                int[] a0 = activePerm[0], a1 = activePerm[1], mat = materialized, slp = sleeping;
                for (int p = 0; p < n; p++) {
                    int base = p << sShift;
                    o0[base + last] = 0.0;
                    o1[base + last] = 0.0;
                    a0[p] &= notLast;
                    a1[p] &= notLast;
                    mat[p] &= notLast;
                    slp[p] &= notLast;
                }
            }
            slotVoice[last] = null;
            activeSlots = last;
        }

        private void shrinkStrideIfNeeded() {
            int wantShift = strideShiftFor(activeSlots);
            if (wantShift >= strideShift) return;
            int n = model.nodes;
            int oldShift = strideShift;
            int slots = activeSlots;
            double[] newOld = new double[n << wantShift];
            double[] newNext = new double[n << wantShift];
            double[] newPhase = new double[n << wantShift];
            int[] newSleep = new int[n << wantShift];
            double[] curOld = output[which];
            for (int p = 0; p < n; p++) {
                int ob = p << oldShift;
                int nb = p << wantShift;
                for (int c = 0; c < slots; c++) {
                    newOld[nb + c] = curOld[ob + c];
                    newPhase[nb + c] = phase[ob + c];
                    newSleep[nb + c] = sleepTick[ob + c];
                }
            }
            output[which] = newOld;
            output[1 - which] = newNext;
            Arrays.fill(activePerm[1 - which], 0);
            phase = newPhase;
            sleepTick = newSleep;
            strideShift = wantShift;
            stride = 1 << wantShift;
        }

        /** Fallback dense CSR loop for small or unsorted graphs when sparse cutoff is exceeded. */
        private void runFallbackLoop() throws IOException {
            int n = model.nodes;
            int[] row = model.row, pre = model.pre;
            double[] w = model.weights;
            while (activeSlots > 0) {
                prepareDenseStep(true);
                int curSlots = activeSlots, sShift = strideShift;
                int prevBuf = which, nextBuf = 1 - prevBuf;
                double[] old = output[prevBuf], next = output[nextBuf];
                int[] oldAct = activePerm[prevBuf], nextAct = activePerm[nextBuf];
                Arrays.fill(workerActCounts[0], 0, curSlots, 0);
                Arrays.fill(workerAwakeCounts[0], 0, curSlots, 0);

                for (int node = 0; node < n; node++) {
                    boolean isStim = (node == model.stimulus);
                    int bBase = node << sShift;
                    int live = materialized[node], slp = sleeping[node];
                    int activeNow = 0;
                    for (int c = 0; c < curSlots; c++) {
                        int bit = 1 << c, idx = bBase + c;
                        double s = 0.0;
                        for (int e = row[node], eEnd = row[node + 1]; e < eEnd; e++) {
                            int p = pre[e];
                            if ((oldAct[p] & bit) != 0) s += w[e] * old[(p << sShift) + c];
                        }
                        double u = (isStim ? laneDrive[c] : 0.0) + 0.4 * s;
                        if (u == 0.0) {
                            if ((live & bit) != 0 && (slp & bit) == 0) {
                                slp |= bit;
                                sleepTick[idx] = laneTime[c];
                            }
                            next[idx] = 0.0;
                            continue;
                        }
                        double prev;
                        if ((live & bit) == 0) {
                            live |= bit;
                            prev = laneSharedPhase[c];
                        } else if ((slp & bit) != 0) {
                            slp &= ~bit;
                            prev = advanceZero(phase[idx], laneTime[c] - sleepTick[idx]);
                        } else {
                            prev = phase[idx];
                        }
                        double a = advance(prev, u);
                        phase[idx] = a;
                        double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                        next[idx] = v;
                        workerAwakeCounts[0][c]++;
                        if (v != 0.0) { activeNow |= bit; workerActCounts[0][c]++; }
                    }
                    materialized[node] = live;
                    sleeping[node] = slp;
                    nextAct[node] = activeNow;
                }
                afterDenseStep(1);
            }
        }
    }

    private static void executeWorkers(Runnable[] tasks, Phaser barrier) {
        if (tasks.length == 1) {
            tasks[0].run();
            return;
        }
        ExecutorService pool = Executors.newFixedThreadPool(tasks.length);
        try {
            List<Future<?>> futures = new ArrayList<>(tasks.length);
            for (Runnable task : tasks) futures.add(pool.submit(task));
            Throwable failure = null;
            for (Future<?> f : futures) {
                try {
                    f.get();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    barrier.forceTermination();
                    if (failure == null) failure = e;
                } catch (ExecutionException e) {
                    barrier.forceTermination();
                    if (failure == null) failure = e.getCause();
                }
            }
            if (failure != null) {
                if (failure instanceof RuntimeException re) throw re;
                if (failure instanceof Error err) throw err;
                throw new RuntimeException(failure);
            }
        } finally {
            pool.shutdownNow();
        }
    }

    // ---- Interval normalization & JSON helpers ----

    private static int[][] mergeIntervals(List<int[]> raw) {
        if (raw == null || raw.isEmpty()) return new int[][]{new int[0], new int[0]};
        raw.sort((a, b) -> a[0] != b[0] ? Integer.compare(a[0], b[0]) : Integer.compare(a[1], b[1]));
        int[] starts = new int[raw.size()];
        int[] ends = new int[raw.size()];
        int count = 0;
        for (int[] iv : raw) {
            if (count > 0 && iv[0] <= ends[count - 1]) {
                if (iv[1] > ends[count - 1]) ends[count - 1] = iv[1];
            } else {
                starts[count] = iv[0];
                ends[count] = iv[1];
                count++;
            }
        }
        return new int[][]{Arrays.copyOf(starts, count), Arrays.copyOf(ends, count)};
    }

    private static String jsonQuote(String s) {
        StringBuilder sb = new StringBuilder(s.length() + 2);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' || c == '"') sb.append('\\').append(c);
            else if (c < 0x20 || c > 0x7E) sb.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
            else sb.append(c);
        }
        return sb.append('"').toString();
    }

    private static void writeRunJson(Path folder, int duration, int[] batch, String graphSha,
                                     String midiName, double threshold) throws IOException {
        Files.createDirectories(folder);
        StringBuilder sb = new StringBuilder(512);
        sb.append("{\"samples\": ").append(duration).append(", \"channel_names\": [");
        for (int i = 0; i < CHANNELS; i++) {
            if (i > 0) sb.append(", ");
            if (i < batch.length) sb.append("\"MIDI ").append(batch[i]).append('"');
            else sb.append("\"\\u2014\"");
        }
        sb.append("], \"graph_sha256\": ").append(jsonQuote(graphSha));
        sb.append(", \"pitches\": ").append(Arrays.toString(batch));
        sb.append(", \"midi\": ").append(jsonQuote(midiName));
        sb.append(", \"threshold\": ").append(threshold).append('}');
        Files.writeString(folder.resolve("run.json"), sb.toString(), StandardCharsets.UTF_8);
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 12) {
            throw new IllegalArgumentException(
                "Expected GRAPH COORDS MIDI DURATION_ARG TAIL_MS STIMULUS THRESHOLD SPREAD THREADS GRAPH_SHA TRACKS STAGE");
        }
        Path graphPath = Path.of(args[0]);
        Path coordsPath = Path.of(args[1]);
        Path midiPath = Path.of(args[2]);
        int durationArg = Integer.parseInt(args[3]); // <= 0 means full score + tail
        int tailMs = Integer.parseInt(args[4]);
        long root = Long.parseUnsignedLong(args[5]);
        double threshold = Double.parseDouble(args[6]);
        double spreadCents = Double.parseDouble(args[7]);
        int threads = Integer.parseInt(args[8]);
        String graphSha = args[9];
        Path tracksDir = Path.of(args[10]);
        Path stageDir = Path.of(args[11]);

        if (threads == 0) threads = Math.min(16, Runtime.getRuntime().availableProcessors());
        if (tailMs < 0 || !Double.isFinite(threshold) || threshold < 0
                || !Double.isFinite(spreadCents) || spreadCents < 0 || spreadCents > 50 || threads < 1) {
            throw new IllegalArgumentException("Invalid threshold, spread, tail or threads");
        }

        // 1. Parse MIDI score directly in this JVM (zero extra JVM startup)
        ChaconneScore.Score score = ChaconneScore.read(midiPath);
        for (String warning : score.warnings()) System.err.println(warning);
        long fullDur = Math.addExact(score.durationMillis(), tailMs);
        long durL = durationArg > 0 ? Math.min(durationArg, fullDur) : fullDur;
        if (durL <= 0 || durL >= Integer.MAX_VALUE || (durL + 1L) * 44100L / 1000L * 2L > 0xfffffff0L - 44L) {
            throw new IllegalArgumentException("Duration outside PCM WAV limits");
        }
        int duration = (int) durL;

        TreeMap<Integer, List<int[]>> notes = new TreeMap<>();
        for (var note : score.notes()) {
            int pitch = note.pitch();
            long from = note.startMillis();
            long to = Math.min(duration, note.endMillis());
            if (pitch < 0 || pitch > 127 || from < 0) throw new IOException("Invalid MIDI note");
            if (from < to) {
                notes.computeIfAbsent(pitch, k -> new ArrayList<>()).add(new int[]{(int) from, (int) to});
            }
        }
        if (notes.isEmpty()) notes.put(0, List.of());
        int[] pitches = notes.keySet().stream().mapToInt(Integer::intValue).toArray();

        // 2. Load graph + build tiles + prove upper-bound candidates (geometry loads concurrently!)
        ExecutorService bgExec = Executors.newSingleThreadExecutor();
        @SuppressWarnings("unchecked")
        Future<double[]>[] geoFutureHolder = new Future[1];
        MidiModel model;
        double setupSeconds;
        try {
            long setupStart = System.nanoTime();
            model = new MidiModel(graphPath, root, threshold, threads, geoFutureHolder, coordsPath, bgExec);
            setupSeconds = (System.nanoTime() - setupStart) * 1e-9;

            byte[] seen = new byte[model.nodes];
            List<String> batchJson = new ArrayList<>();
            double simulationSeconds = 0.0;
            String midiName = midiPath.getFileName().toString();

            // 3. Simulate each 28-pitch batch
            for (int off = 0; off < pitches.length; off += CHANNELS) {
                int[] batch = Arrays.copyOfRange(pitches, off, Math.min(off + CHANNELS, pitches.length));
                int batchNumber = 1 + off / CHANNELS;
                Path folder = stageDir.resolve(String.format(Locale.ROOT, "voices-%02d", batchNumber));
                writeRunJson(folder, duration, batch, graphSha, midiName, threshold);

                System.out.printf(Locale.ROOT, "MIDI CPU batch %d: %d pitches, %d steps, %s%n",
                        batchNumber, batch.length, duration, model.kernel.name());

                long simStart = System.nanoTime();

                // Deduplicate pitches in this batch that share identical merged note intervals
                record IntervalKey(int[] starts, int[] ends) {
                    @Override public boolean equals(Object o) {
                        return o instanceof IntervalKey k && Arrays.equals(starts, k.starts) && Arrays.equals(ends, k.ends);
                    }
                    @Override public int hashCode() {
                        return 31 * Arrays.hashCode(starts) + Arrays.hashCode(ends);
                    }
                }
                Map<IntervalKey, List<Integer>> groups = new LinkedHashMap<>();
                for (int lane = 0; lane < batch.length; lane++) {
                    int[][] merged = mergeIntervals(notes.get(batch[lane]));
                    groups.computeIfAbsent(new IntervalKey(merged[0], merged[1]), k -> new ArrayList<>()).add(lane);
                }

                List<UniqueVoice> allVoices = new ArrayList<>(groups.size());
                List<UniqueVoice> nonEmptyVoices = new ArrayList<>(groups.size());
                try {
                    for (var entry : groups.entrySet()) {
                        List<Integer> laneList = entry.getValue();
                        int[] mLanes = new int[laneList.size()];
                        int[] mPitches = new int[laneList.size()];
                        for (int i = 0; i < laneList.size(); i++) {
                            mLanes[i] = laneList.get(i);
                            mPitches[i] = batch[mLanes[i]];
                        }
                        UniqueVoice uv = new UniqueVoice(mLanes, mPitches, entry.getKey().starts, entry.getKey().ends,
                                tracksDir, tracksDir);
                        allVoices.add(uv);
                        if (uv.starts.length > 0) nonEmptyVoices.add(uv);
                    }
                    // Longest critical-path voices first so slot 0 drives the longest chain
                    nonEmptyVoices.sort((a, b) -> Integer.compare(b.totalKeyMs, a.totalKeyMs));

                    if (!nonEmptyVoices.isEmpty()) {
                        BatchRunner runner = new BatchRunner(model, nonEmptyVoices, duration, threshold, seen);
                        runner.run();
                    }

                    // Flush/close track writers and K-way merge per-voice journal logs into exact amplitudes.bin
                    for (UniqueVoice uv : allVoices) uv.closeTracks();
                    mergeBatchJournal(nonEmptyVoices, folder.resolve("amplitudes.bin"), model.nodes, duration, threshold);
                } finally {
                    IOException closeErr = null;
                    for (UniqueVoice uv : allVoices) {
                        try { uv.close(); } catch (IOException e) { if (closeErr == null) closeErr = e; else closeErr.addSuppressed(e); }
                    }
                    if (closeErr != null) throw closeErr;
                }

                double batchSec = (System.nanoTime() - simStart) * 1e-9;
                batchJson.add(String.format(Locale.ROOT, "{\"pitches\":%s,\"simulation_seconds\":%.9f}",
                        Arrays.toString(batch), batchSec));
                simulationSeconds += batchSec;
            }

            // 4. Synthesize PCM16 WAV in this same JVM (geometry already parsed concurrently!)
            long audioStart = System.nanoTime();
            double[] distances;
            try {
                distances = geoFutureHolder[0].get();
            } catch (ExecutionException e) {
                if (e.getCause() instanceof IOException ioe) throw ioe;
                if (e.getCause() instanceof RuntimeException re) throw re;
                throw new RuntimeException(e.getCause());
            }
            double maxDist = 0.0;
            for (int i = 0; i < seen.length; i++) {
                if (seen[i] != 0) maxDist = Math.max(maxDist, distances[i]);
            }
            ChaconneAudio.render(tracksDir, stageDir.resolve("music.wav"), duration,
                    0, 127, distances, maxDist, spreadCents, 44100);
            double audioSeconds = (System.nanoTime() - audioStart) * 1e-9;

            Files.writeString(stageDir.resolve("cpu-timing.json"), String.format(Locale.ROOT,
                    "{\"backend\":\"java-cpu\",\"simd_kernel\":\"%s\",\"threads\":%d,\"stimulus_index\":%d,"
                    + "\"graph_setup_seconds\":%.9f,\"simulation_seconds\":%.9f,\"audio_seconds\":%.9f,"
                    + "\"duration_ms\":%d,\"voice_batches\":%d,\"batches\":[%s]}%n",
                    model.kernel.name(), threads, model.stimulus, setupSeconds, simulationSeconds,
                    audioSeconds, duration, batchJson.size(), String.join(",", batchJson)));
        } finally {
            bgExec.shutdownNow();
        }
    }
}
