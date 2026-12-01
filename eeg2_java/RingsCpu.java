import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.Phaser;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.IntConsumer;
import java.util.stream.IntStream;

/**
 * Synchronous, time-stepped RINGS maps on CPU. Each of the 28 EEG columns has independent state.
 *
 * <p>Preserves exact IEEE-754 float64 arithmetic, exact CSR incoming summation order, and exact
 * phase recurrence (matching eeg2/matrix.cu with FMA contraction disabled). Uses 4-byte packed
 * locality-tiled edges with frequency-sorted per-tile weight dictionaries, 64-node-aligned tiles
 * with lock-free L1 active bitsets, touched-array elimination, IEEE-754 monotonicity upper-bound
 * candidate pruning, dead-channel elimination, independent per-channel clocks with exact sparse
 * outgoing push and bulk sleep, power-of-2 dynamic SIMD strides (32->16->8->4), persistent Phaser
 * workers, and optional AVX2 Vector API kernels (with pure Java 21 fallback).
 */
public final class RingsCpu {
    public static final int CHANNELS = 28;
    static final int STRIDE = 32;
    static final int ALL = (1 << CHANNELS) - 1;
    static final double TAU = 2.0 * Math.PI;
    static final double OMEGA_DT = TAU * 10.0 * 0.001;
    static final double INV_TAU = 1.0 / TAU;
    static final double HALF_PI = Math.PI / 2.0;
    private static final int TILED_MIN_NODES = 2048;
    static final int SPARSE_ACT_LIMIT = 512;
    static final int SPARSE_AWAKE_LIMIT = 4096;

    private final int nodes, stimulus, workerCount;
    private final boolean tiledMode;
    private final Kernel kernel;

    // Fallback CSR data (used only for small or non-strictly-sorted CSR graphs)
    private final int[] row, pre;
    private final double[] weights;

    // Locality-tiled packed CSC-Push data + exact outgoing CSR for sparse steps
    private final int[] order, invOrder;
    private final int stimPerm;
    private final PackedTile[] tiles;
    private final int tileBits, tilePow2, dstMask;
    private final int[] outRow, outDst;
    private final double[] outW;
    private final double[] unitBoundPerm;
    private final long totalEdges;

    public record Result(int[] qualified, long materializedLanes, long neuronLaneUpdates) {}

    /** Optional per-step diagnostic callback (used for short-fragment exactness/amplitude checks). */
    @FunctionalInterface
    public interface StepObserver {
        void onStep(int step, double[] outputOrig, double[] phaseOrig);
    }

    /** Optional per-channel per-step bitwise verifier for testing independent-clock mode exactness. */
    @FunctionalInterface
    public interface ChannelStepHashObserver {
        void onChannelStep(int step, int origChannel, long outHash, long phaseHash,
                           double sum, double max, int nnz);
    }

    /** Read-only, zero-copy frames. Arrays may only be accessed during the callback. */
    @FunctionalInterface
    public interface OutputObserver {
        void onStep(int step, double[] previous, double[] output, int[] previousMasks,
                    int[] nonzeroMasks, int stride, int[] originalToInternalNode,
                    int[] internalToOriginalChannel);
    }

    /** Internal hot-loop kernel interface; implemented by ScalarKernel and optional RingsVectorKernels. */
    interface Kernel {
        String name();

        boolean pushTilePacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                               int tileBits, int dstMask, long[] activeBits, int[] oldActive,
                               double[] old, double[] sumTile, int count, int strideShift, int activeCols);

        boolean pushTileUnpacked(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                                 int dstMask, long[] activeBits, int[] oldActive,
                                 double[] old, double[] sumTile, int count, int strideShift, int activeCols);

        long processTileNodes(boolean allPhases, boolean anyPushed, boolean tileHasCandidates,
                              int first, int count, int stimLocal,
                              int curSlots, int slotMask, int strideShift, int activeCols, int scoringMask,
                              double[] driveOrig, int[] tickSnap, int[] origSnap, double[] sharedPhaseVec,
                              double[] sumTile, double[] phase, double[] nextBuf,
                              int[] sleepTick, int[] materialized, int[] sleeping,
                              int[] nextActive, long[] nextActiveBits,
                              int[] permToCand, double threshold, int minimum,
                              int[] streak, byte[] qualifiedCand, int[] hasStreakCand,
                              boolean countSparse, int[] localActCnt, int[] localAwCnt, int[] needMasks);
    }

    private static Kernel loadKernel() {
        if (!Boolean.getBoolean("rings.cpu.scalar")) {
            try {
                Class<?> cls = Class.forName("RingsVectorKernels");
                return (Kernel) cls.getDeclaredConstructor().newInstance();
            } catch (Throwable ignored) {
                // Fall back cleanly to pure Java 21 scalar kernel when Vector API module is unavailable.
            }
        }
        return new ScalarKernel();
    }

    public String kernelName() {
        return kernel.name();
    }

    /** The input arrays are CSR in reference summation order and must remain unchanged. */
    public RingsCpu(int[] row, int[] pre, double[] weights, int stimulus, int workers) {
        nodes = row.length - 1;
        if (nodes < 1 || (long) nodes * CHANNELS > Integer.MAX_VALUE || workers < 1 ||
            stimulus < 0 || stimulus >= nodes || row[0] != 0 || row[nodes] != pre.length ||
            weights.length != pre.length)
            throw new IllegalArgumentException("Invalid graph dimensions, stimulus or workers");
        int count = Math.min(workers, Math.max(1, nodes));
        if (count > 65535) throw new IllegalArgumentException("A Phaser supports at most 65535 workers");
        this.workerCount = count;
        this.stimulus = stimulus;
        this.totalEdges = pre.length;
        this.kernel = loadKernel();

        boolean strictlySorted = true;
        for (int n = 0; n < nodes; n++) {
            int start = row[n], end = row[n + 1];
            if (end < start) throw new IllegalArgumentException("Decreasing CSR offsets");
            for (int e = start; e < end; e++) {
                int p = pre[e];
                if (p < 0 || p >= nodes || !Double.isFinite(weights[e]))
                    throw new IllegalArgumentException("Invalid CSR edge " + e);
                if (e > start && p <= pre[e - 1]) strictlySorted = false;
            }
        }

        if (strictlySorted && nodes >= TILED_MIN_NODES && pre.length > 0) {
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
            int passes = Integer.getInteger("rings.cpu.bisectPasses", 4);
            this.order = computeRecursiveBisection(nodes, row, pre, oRow, oDst, depth, Math.max(1, passes));
            this.invOrder = new int[nodes];
            for (int i = 0; i < nodes; i++) invOrder[order[i]] = i;
            this.stimPerm = invOrder[stimulus];

            // Align tile starts to multiples of 64 so every tile owns disjoint 64-bit words in nextActiveBits!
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
            } else {
                this.unitBoundPerm = null;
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
            this.unitBoundPerm = null;
        }
    }

    private static int chooseDepth(int nodes) {
        int override = Integer.getInteger("rings.cpu.tileDepth", -1);
        if (override >= 1 && override <= 11 && (nodes >>> override) >= 64) return override;
        // Target ~512-576 nodes/tile (256 tiles on FlyWire, tileBits=10 -> best L2/source balance).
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
            if (pos > raw[k - 1] && pos < nodes) {
                raw[k++] = pos;
            }
        }
        raw[k++] = nodes;
        return Arrays.copyOf(raw, k);
    }

    private static int chooseStrideShift(int slots) {
        if (slots <= 4) return 2;   // STRIDE = 4
        if (slots <= 8) return 3;   // STRIDE = 8
        if (slots <= 16) return 4;  // STRIDE = 16
        return 5;                   // STRIDE = 32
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

    static void scoreCandidate(int candIdx, int origC, double v, double threshold, int minimum,
                               int[] streak, byte[] qualifiedCand, int[] hasStreakCand) {
        int ci = candIdx * CHANNELS + origC;
        if (qualifiedCand[ci] == 0) {
            int origBit = 1 << origC;
            if (v > threshold) {
                hasStreakCand[candIdx] |= origBit;
                if (++streak[ci] == minimum) {
                    qualifiedCand[ci] = 1;
                    hasStreakCand[candIdx] &= ~origBit;
                }
            } else if (streak[ci] != 0) {
                streak[ci] = 0;
                hasStreakCand[candIdx] &= ~origBit;
            }
        }
    }

    /** Computes tight candidate upper bound U1 for maxPosDrive == 1.0 by fixed-point iteration. */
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

    /**
     * Strictly verifies IEEE-754 monotonicity F(U) <= U in exact CSR incoming order (via tiles)
     * with worst-case floating-point rounding slack across positive and negative weights.
     */
    private int[] buildVerifiedCandidates(double maxPosDrive, double threshold) {
        if (unitBoundPerm == null || !(threshold > 0.0)) return null;
        if (maxPosDrive <= 0.0) {
            int[] map = new int[nodes];
            Arrays.fill(map, -1);
            return map;
        }
        // Strict super-solution U = maxPosDrive * u1 * (1 + 1e-6) + margin (0.4 * margin < margin gives
        // strict positive slack at every node to absorb the <= 1e-11 iteration residual & FP rounding).
        double[] u = new double[nodes];
        double scale = maxPosDrive * (1.0 + 1e-6);
        double margin = Math.max(1e-8, 1e-6 * maxPosDrive);
        for (int i = 0; i < nodes; i++) {
            double base = unitBoundPerm[i];
            double val = base > 0.0 ? (base * scale + margin) : margin;
            if (!Double.isFinite(val)) return null;
            u[i] = val;
        }
        AtomicBoolean ok = new AtomicBoolean(true);
        IntStream.range(0, tiles.length).parallel().forEach(tid -> {
            if (!ok.get()) return;
            PackedTile tile = tiles[tid];
            int count = tile.count;
            double[] sPos = new double[count];
            double[] sAbs = new double[count];
            int[] deg = new int[count];
            int nSrc = tile.srcsPerm.length;
            if (tile.edgePack != null) {
                int[] ep = tile.edgePack;
                double[] dict = tile.dict;
                int tb = tileBits, dm = dstMask;
                for (int si = 0; si < nSrc; si++) {
                    double us = u[tile.srcsPerm[si]];
                    int e0 = tile.edgePtr[si], e1 = tile.edgePtr[si + 1];
                    for (int j = e0; j < e1; j++) {
                        int p = ep[j];
                        int dst = p & dm;
                        double w = dict[p >>> tb];
                        deg[dst]++;
                        if (w > 0.0) sPos[dst] += w * us;
                        sAbs[dst] += Math.abs(w) * us;
                    }
                }
            } else {
                char[] tg = tile.targets;
                double[] wt = tile.weights;
                int dm = dstMask;
                for (int si = 0; si < nSrc; si++) {
                    double us = u[tile.srcsPerm[si]];
                    int e0 = tile.edgePtr[si], e1 = tile.edgePtr[si + 1];
                    for (int j = e0; j < e1; j++) {
                        int dst = tg[j] & dm;
                        double w = wt[j];
                        deg[dst]++;
                        if (w > 0.0) sPos[dst] += w * us;
                        sAbs[dst] += Math.abs(w) * us;
                    }
                }
            }
            int first = tile.first;
            for (int r = 0; r < count; r++) {
                double slack = 2.0 * (deg[r] + 1) * 0x1.0p-52 * sAbs[r];
                double rhs = Math.nextUp((r == tile.stimLocal ? maxPosDrive : 0.0) + 0.4 * (sPos[r] + slack));
                if (!Double.isFinite(rhs) || rhs > u[first + r]) {
                    ok.set(false);
                    return;
                }
            }
        });
        if (!ok.get()) return null;

        int[] permToCand = new int[nodes];
        int cand = 0;
        for (int i = 0; i < nodes; i++) {
            permToCand[i] = u[i] > threshold ? cand++ : -1;
        }
        return permToCand;
    }

    /** Fast parallel in-place Recursive Bisection reusing outgoing CSR for L2/L3 cache locality. */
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

    /** Locality tile storing incoming edges in strictly ascending original CSR source order. */
    private static final class PackedTile {
        final int first, count, stimLocal, edgeCount;
        final int[] srcsPerm;
        final int[] edgePtr;
        final int[] edgePack;
        final double[] dict;
        final char[] targets;
        final double[] weights;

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

        PackedTile projectHot(long[] hotBits) {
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

    private static int[] computeChannelOrder(double[] drive, int steps) {
        int sampleStep = Math.max(1, steps / 500);
        int[][] co = new int[CHANNELS][CHANNELS];
        int[] posCnt = new int[CHANNELS];
        for (int t = 0; t < steps; t += sampleStep) {
            int mask = 0, base = t * CHANNELS;
            for (int c = 0; c < CHANNELS; c++) if (drive[base + c] > 0.0) mask |= (1 << c);
            for (int a = 0; a < CHANNELS; a++) {
                if ((mask & (1 << a)) != 0) {
                    posCnt[a]++;
                    for (int b = a + 1; b < CHANNELS; b++) {
                        if ((mask & (1 << b)) != 0) { co[a][b]++; co[b][a]++; }
                    }
                }
            }
        }
        boolean[] used = new boolean[CHANNELS];
        int[] order = new int[CHANNELS];
        int cur = 0;
        for (int c = 1; c < CHANNELS; c++) if (posCnt[c] > posCnt[cur]) cur = c;
        order[0] = cur;
        used[cur] = true;
        for (int k = 1; k < CHANNELS; k++) {
            int best = -1;
            double bestSim = -1.0;
            for (int c = 0; c < CHANNELS; c++) {
                if (used[c]) continue;
                int union = posCnt[cur] + posCnt[c] - co[cur][c];
                double sim = union > 0 ? (double) co[cur][c] / union : 0.0;
                if (sim > bestSim) { bestSim = sim; best = c; }
            }
            order[k] = best;
            used[best] = true;
            cur = best;
        }
        return order;
    }

    /** Pure Java 21 fallback kernel (compiles with --release 21 and zero incubator modules). */
    private static final class ScalarKernel implements Kernel {
        @Override public String name() { return "scalar"; }

        @Override
        public boolean pushTilePacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                      int tileBits, int dstMask, long[] activeBits, int[] oldActive,
                                      double[] old, double[] sumTile, int count, int strideShift, int activeCols) {
            boolean any = false;
            int nSrc = srcsPerm.length;
            for (int si = 0; si < nSrc; si++) {
                int srcP = srcsPerm[si];
                if ((activeBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
                int act = oldActive[srcP];
                if (act == 0) continue;
                if (!any) {
                    Arrays.fill(sumTile, 0, count << strideShift, 0.0);
                    any = true;
                }
                int s0 = edgePtr[si], s1 = edgePtr[si + 1];
                int ob = srcP << strideShift;
                if ((act & (act - 1)) == 0) {
                    int c = Integer.numberOfTrailingZeros(act);
                    double o0 = old[ob + c];
                    for (int j = s0; j < s1; j++) {
                        int p = edgePack[j];
                        sumTile[((p & dstMask) << strideShift) + c] += o0 * dict[p >>> tileBits];
                    }
                } else {
                    int lo = Integer.numberOfTrailingZeros(act);
                    int hi = Math.min(activeCols, 32 - Integer.numberOfLeadingZeros(act));
                    for (int j = s0; j < s1; j++) {
                        int p = edgePack[j];
                        int db = (p & dstMask) << strideShift;
                        double w = dict[p >>> tileBits];
                        for (int c = lo; c < hi; c++) {
                            sumTile[db + c] += old[ob + c] * w;
                        }
                    }
                }
            }
            return any;
        }

        @Override
        public boolean pushTileUnpacked(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                                        int dstMask, long[] activeBits, int[] oldActive,
                                        double[] old, double[] sumTile, int count, int strideShift, int activeCols) {
            boolean any = false;
            int nSrc = srcsPerm.length;
            for (int si = 0; si < nSrc; si++) {
                int srcP = srcsPerm[si];
                if ((activeBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
                int act = oldActive[srcP];
                if (act == 0) continue;
                if (!any) {
                    Arrays.fill(sumTile, 0, count << strideShift, 0.0);
                    any = true;
                }
                int s0 = edgePtr[si], s1 = edgePtr[si + 1];
                int ob = srcP << strideShift;
                int lo = Integer.numberOfTrailingZeros(act);
                int hi = Math.min(activeCols, 32 - Integer.numberOfLeadingZeros(act));
                for (int j = s0; j < s1; j++) {
                    int db = (targets[j] & dstMask) << strideShift;
                    double w = weights[j];
                    for (int c = lo; c < hi; c++) {
                        sumTile[db + c] += old[ob + c] * w;
                    }
                }
            }
            return any;
        }

        @Override
        public long processTileNodes(boolean allPhases, boolean anyPushed, boolean tileHasCandidates,
                                     int first, int count, int stimLocal,
                                     int curSlots, int slotMask, int strideShift, int activeCols, int scoringMask,
                                     double[] driveOrig, int[] tickSnap, int[] origSnap, double[] sharedPhaseVec,
                                     double[] sumTile, double[] phase, double[] nextBuf,
                                     int[] sleepTick, int[] materialized, int[] sleeping,
                                     int[] nextActive, long[] nextActiveBits,
                                     int[] permToCand, double threshold, int minimum,
                                     int[] streak, byte[] qualifiedCand, int[] hasStreakCand,
                                     boolean countSparse, int[] localActCnt, int[] localAwCnt, int[] needMasks) {
            int needAct = countSparse ? needMasks[0] : 0;
            int needAw = countSparse ? needMasks[1] : 0;
            long laneUpdates = 0L;
            int wordIdx = first >>> 6;
            long curWord = 0L;
            int bitInWord = first & 63;

            for (int r = 0; r < count; r++) {
                int permN = first + r;
                boolean isStim = (r == stimLocal);
                int live = materialized[permN];
                int slp = sleeping[permN];
                int staleMask = nextActive[permN];
                int candIdx = tileHasCandidates ? permToCand[permN] : -1;
                boolean canQual = (candIdx >= 0);
                int activeNow = 0;

                if (!allPhases && !isStim && !anyPushed) {
                    int awake = (live & ~slp) & slotMask;
                    if (awake == 0) {
                        if (staleMask != 0) {
                            int base = permN << strideShift;
                            while (staleMask != 0) {
                                nextBuf[base + Integer.numberOfTrailingZeros(staleMask)] = 0.0;
                                staleMask &= staleMask - 1;
                            }
                            nextActive[permN] = 0;
                        }
                    } else {
                        int base = permN << strideShift;
                        slp |= awake;
                        int m = awake;
                        while (m != 0) {
                            int c = Integer.numberOfTrailingZeros(m);
                            sleepTick[base + c] = tickSnap[c];
                            nextBuf[base + c] = 0.0;
                            if (canQual && ((scoringMask >>> c) & 1) != 0) {
                                int origC = origSnap[c];
                                int ci = candIdx * CHANNELS + origC;
                                if (streak[ci] != 0) {
                                    streak[ci] = 0;
                                    hasStreakCand[candIdx] &= ~(1 << origC);
                                }
                            }
                            m &= m - 1;
                        }
                        int needClear = staleMask & ~awake;
                        while (needClear != 0) {
                            nextBuf[base + Integer.numberOfTrailingZeros(needClear)] = 0.0;
                            needClear &= needClear - 1;
                        }
                        sleeping[permN] = slp;
                        nextActive[permN] = 0;
                    }
                } else {
                    int base = permN << strideShift;
                    int sBase = r << strideShift;
                    int eval;
                    if (allPhases || isStim) {
                        eval = slotMask;
                    } else {
                        int nz = 0;
                        if (anyPushed) {
                            int m = slotMask;
                            while (m != 0) {
                                int c = Integer.numberOfTrailingZeros(m);
                                if (sumTile[sBase + c] != 0.0) nz |= (1 << c);
                                m &= m - 1;
                            }
                        }
                        eval = nz | ((live & ~slp) & slotMask);
                    }
                    int handledMask = 0;
                    while (eval != 0) {
                        int c = Integer.numberOfTrailingZeros(eval);
                        int bit = 1 << c;
                        eval &= eval - 1;
                        int pi = base + c;
                        double s = anyPushed ? sumTile[sBase + c] : 0.0;
                        double u = (isStim ? driveOrig[tickSnap[c] * CHANNELS + origSnap[c]] : 0.0) + 0.4 * s;
                        if (!allPhases && (live & bit) == 0) {
                            if (u == 0.0) continue;
                            live |= bit;
                            laneUpdates++;
                            double a = advance(sharedPhaseVec[c], u);
                            phase[pi] = a;
                            double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                            nextBuf[pi] = v;
                            handledMask |= bit;
                            if (v != 0.0) activeNow |= bit;
                            if (canQual && ((scoringMask >>> c) & 1) != 0) {
                                scoreCandidate(candIdx, origSnap[c], v, threshold, minimum,
                                    streak, qualifiedCand, hasStreakCand);
                            }
                        } else if (!allPhases && u == 0.0) {
                            if ((slp & bit) == 0) {
                                slp |= bit;
                                sleepTick[pi] = tickSnap[c];
                                nextBuf[pi] = 0.0;
                                handledMask |= bit;
                                if (canQual && ((scoringMask >>> c) & 1) != 0) {
                                    int origC = origSnap[c];
                                    int ci = candIdx * CHANNELS + origC;
                                    if (streak[ci] != 0) {
                                        streak[ci] = 0;
                                        hasStreakCand[candIdx] &= ~(1 << origC);
                                    }
                                }
                            } else {
                                nextBuf[pi] = 0.0;
                                handledMask |= bit;
                            }
                        } else {
                            laneUpdates++;
                            double prev;
                            if (!allPhases && (slp & bit) != 0) {
                                slp &= ~bit;
                                prev = advanceZero(phase[pi], tickSnap[c] - sleepTick[pi]);
                            } else {
                                prev = phase[pi];
                            }
                            double a = advance(prev, u);
                            phase[pi] = a;
                            double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                            nextBuf[pi] = v;
                            handledMask |= bit;
                            if (v != 0.0) activeNow |= bit;
                            if (canQual && ((scoringMask >>> c) & 1) != 0) {
                                scoreCandidate(candIdx, origSnap[c], v, threshold, minimum,
                                    streak, qualifiedCand, hasStreakCand);
                            }
                        }
                    }
                    int needClear = staleMask & ~handledMask;
                    while (needClear != 0) {
                        nextBuf[base + Integer.numberOfTrailingZeros(needClear)] = 0.0;
                        needClear &= needClear - 1;
                    }
                    materialized[permN] = live;
                    sleeping[permN] = slp;
                    nextActive[permN] = activeNow;
                }

                if (activeNow != 0) {
                    curWord |= (1L << bitInWord);
                    int toCountAct = activeNow & needAct;
                    while (toCountAct != 0) {
                        int c = Integer.numberOfTrailingZeros(toCountAct);
                        if (++localActCnt[c] > SPARSE_ACT_LIMIT) needAct &= ~(1 << c);
                        toCountAct &= toCountAct - 1;
                    }
                }
                if (countSparse && !isStim) {
                    int toCountAw = (live & ~slp) & needAw;
                    while (toCountAw != 0) {
                        int c = Integer.numberOfTrailingZeros(toCountAw);
                        if (++localAwCnt[c] > SPARSE_AWAKE_LIMIT) needAw &= ~(1 << c);
                        toCountAw &= toCountAw - 1;
                    }
                }

                if (++bitInWord == 64) {
                    nextActiveBits[wordIdx++] = curWord;
                    curWord = 0L;
                    bitInWord = 0;
                }
            }
            if (bitInWord != 0) nextActiveBits[wordIdx] = curWord;
            if (countSparse) {
                needMasks[0] = needAct;
                needMasks[1] = needAw;
            }
            return laneUpdates;
        }
    }

    private static IntConsumer framePublisher(OutputObserver observer, double[][] output,
            int[][] masks, int stride, int[] nodeOrder, int[] channelOrder) {
        if (observer == null) return null;
        int[] nodeMap = nodeOrder != null ? nodeOrder : IntStream.range(0, masks[0].length).toArray();
        int[] channelMap = channelOrder != null ? channelOrder : IntStream.range(0, CHANNELS).toArray();
        return step -> {
            int old = step & 1, next = 1 - old;
            observer.onStep(step, output[old], output[next], masks[old], masks[next],
                            stride, nodeMap, channelMap);
        };
    }

    public Result run(double[] drive, int warmup, double threshold, int minimum) {
        return run(drive, warmup, threshold, minimum, false, null);
    }

    public Result run(double[] drive, int warmup, double threshold, int minimum, boolean allPhases) {
        return run(drive, warmup, threshold, minimum, allPhases, null);
    }

    public Result run(double[] drive, int warmup, double threshold, int minimum, boolean allPhases,
                      StepObserver observer) {
        return run(drive, warmup, threshold, minimum, allPhases, observer, null);
    }

    /** Runs adaptive tiled simulation with per-channel bitwise hash verification. */
    public Result runWithChannelStepHashes(double[] drive, int warmup, double threshold, int minimum,
                                           ChannelStepHashObserver chObserver) {
        int steps = validateDrive(drive, warmup, threshold, minimum);
        if (tiledMode) {
            return runTiledEngine(drive, steps, warmup, threshold, minimum, chObserver);
        }
        return runFallbackWithChannelHashes(drive, steps, warmup, threshold, minimum, chObserver);
    }

    /** Streams per-step amplitudes for rendering; EEG response scoring is disabled. */
    public Result runOutputs(double[] drive, OutputObserver observer) {
        return run(drive, 0, 0.0, 1, false, null, Objects.requireNonNull(observer));
    }

    private int validateDrive(double[] drive, int warmup, double threshold, int minimum) {
        int steps = drive.length / CHANNELS;
        if (drive.length % CHANNELS != 0 || warmup < 0 || warmup >= steps || minimum < 1 ||
            !Double.isFinite(threshold) || threshold < 0)
            throw new IllegalArgumentException("Invalid drive dimensions or scoring parameters");
        for (double u : drive) if (!Double.isFinite(u)) throw new IllegalArgumentException("Nonfinite drive");
        return steps;
    }

    private Result run(double[] drive, int warmup, double threshold, int minimum, boolean allPhases,
                       StepObserver observer, OutputObserver outputObserver) {
        int steps = validateDrive(drive, warmup, threshold, minimum);
        if (tiledMode) {
            String mode = System.getProperty("rings.cpu.mode", "auto");
            boolean forceLegacyLockstep = Boolean.getBoolean("rings.cpu.lockstep") || "lockstep".equals(mode);
            boolean useFastEngine = !allPhases && observer == null && outputObserver == null && !forceLegacyLockstep;
            if (useFastEngine) {
                return runTiledEngine(drive, steps, warmup, threshold, minimum, null);
            }
            return runTiledLockstep(drive, steps, warmup, threshold, minimum, allPhases, observer, outputObserver);
        }
        return runFallbackCsr(drive, steps, warmup, threshold, minimum, allPhases, observer, outputObserver);
    }

    // =========================================================================
    // PERSISTENT PHASER WORKER RUNNER FOR INDEPENDENT-CLOCK ENGINE
    // =========================================================================

    private static final int CMD_EXIT = 0;
    private static final int CMD_DENSE = 1;
    private static final int CMD_BULK_SLEEP = 2;
    private static final int CMD_SPARSE_BURST = 3;
    private static final int CMD_COMPACT = 4;
    private static final int CMD_REBUILD_BITS = 5;
    private static final int CMD_BUILD_HOT = 6;

    private static final class SparseScratch {
        final double[] oldVal;
        final double[] sum;
        final int[] sumStampArr;
        final int[] evalStampArr;
        int[] touched;
        int[] evalList;
        final int[] mutStampArr;
        final byte[] localState;
        int[] mutList;
        int sumStamp = 1, evalStamp = 1, mutStamp = 1;

        SparseScratch(int nodes) {
            oldVal = new double[nodes];
            sum = new double[nodes];
            sumStampArr = new int[nodes];
            evalStampArr = new int[nodes];
            touched = new int[Math.min(nodes, 32768)];
            evalList = new int[Math.min(nodes, 32768)];
            mutStampArr = new int[nodes];
            localState = new byte[nodes];
            mutList = new int[Math.min(nodes, 65536)];
        }
    }

    private static final class SparseBurstResult {
        int[] actOrig = new int[64];
        double[] actVal = new double[64];
        int actCnt;
        int[] awakeOrig = new int[64];
        int awakeCnt;
        int[] mutPerm = new int[64];
        byte[] mutState = new byte[64];
        int mutCnt;
        int finalTick;
        double finalSharedPhase;
        long laneUpdates;
        boolean done;

        void ensureAct(int n) {
            if (actOrig.length < n) {
                int cap = Math.max(n, actOrig.length << 1);
                actOrig = Arrays.copyOf(actOrig, cap);
                actVal = Arrays.copyOf(actVal, cap);
            }
        }

        void ensureAwake(int n) {
            if (awakeOrig.length < n) {
                awakeOrig = Arrays.copyOf(awakeOrig, Math.max(n, awakeOrig.length << 1));
            }
        }

        void ensureMut(int n) {
            if (mutPerm.length < n) {
                int cap = Math.max(n, mutPerm.length << 1);
                mutPerm = Arrays.copyOf(mutPerm, cap);
                mutState = Arrays.copyOf(mutState, cap);
            }
        }
    }

    private static void rebuildActiveBitsRange(int[] oldActive, long[] activeBits, int w0, int w1, int nodes) {
        for (int w = w0; w < w1; w++) {
            int base = w << 6;
            int lim = Math.min(base + 64, nodes);
            long bits = 0L;
            for (int i = base; i < lim; i++) {
                if (oldActive[i] != 0) bits |= (1L << (i - base));
            }
            activeBits[w] = bits;
        }
    }

    private static final class PaddedAtomicInt {
        @SuppressWarnings("unused") long p0, p1, p2, p3, p4, p5, p6, p7;
        final AtomicInteger value = new AtomicInteger(0);
        @SuppressWarnings("unused") long q0, q1, q2, q3, q4, q5, q6, q7;
    }

    /** Shared command state for persistent Phaser workers (no per-step FutureTask allocations). */
    private final class IndepWorkers implements AutoCloseable {
        final int threads;
        final int maxStride;
        final Phaser phaser;
        final Phaser densePhaser;
        final Thread[] bgThreads;
        volatile Throwable error;

        // Shared command parameters written by coordinator (worker 0) before start arrival
        volatile int cmd;
        final PaddedAtomicInt paddedWorkIdx = new PaddedAtomicInt();

        // Continuous dense-loop state (updated inside densePhaser.onAdvance with single barrier/step!)
        volatile boolean continueDense;
        int denseParity, denseStepsDone;
        int curSlots, liveSlotMask, activeCols, strideShift, scoringMask;
        double[][] output;
        int[][] activePerm;
        long[][] activeBitsBuf;
        PackedTile[] runTiles, hotTiles;
        long[] hotBits;
        int[] srcHitFreq;
        int hotRebuilds, hotHits, hotMisses;
        boolean[] tileHasCand;
        double[] driveOrig, oldBuf, nextBuf, phase, sharedPhaseVec;
        int[] oldActive, nextActive, sleepTick, materialized, sleeping;
        int[] slotTick, slotOrigCh, slotActCnt, slotNonStimAwakeCnt, slotPrevActCnt;
        boolean[] slotDone;
        int[] permToCand, streak, hasStreakCand;
        long[] oldActiveBits, nextActiveBits;
        byte[] qualifiedCand;
        double threshold;
        int minimum;
        long totalLaneUpdates;
        long stepT0, profDenseNs;
        final long[] widthSteps = new long[33];
        final long[] widthNs = new long[33];

        final double[][] workerSumTiles;
        final int[][] workerActCnts;
        final int[][] workerAwakeCnts;
        final int[][] workerNeedMasks;
        final long[] workerUpdates;
        final long[] workerMat;
        final long[] workerPushNs;
        final long[] workerNodeNs;

        // Bulk sleep / compact / sparse / hot-build parameters
        int bulkMask;
        int[] sparseSlots;
        int steps, warmup;
        SparseScratch[] scratches;
        SparseBurstResult[] burstResults;
        ChannelStepHashObserver chObserver;
        // Compact parameters
        int doneMask, newSlots, oldStrideShift, newStrideShift;
        int[] newToOld;
        boolean compactShrink;
        double[] cOldPhase, cNewPhase, cOldOut0, cNewOut0, cOldOut1, cNewOut1;
        int[] cOldSleep, cNewSleep, cAct0, cAct1;
        // Hot build parameters
        long[] hotCandBits;
        PackedTile[] hotOutTiles;

        final int bitWords;
        final boolean profile;

        IndepWorkers(int threads, int maxStride, boolean profile) {
            this.threads = threads;
            this.maxStride = maxStride;
            this.bitWords = (nodes + 63) >>> 6;
            this.profile = profile;
            this.workerSumTiles = new double[threads][];
            this.workerActCnts = new int[threads][CHANNELS];
            this.workerAwakeCnts = new int[threads][CHANNELS];
            this.workerNeedMasks = new int[threads][2];
            this.workerUpdates = new long[threads];
            this.workerMat = new long[threads];
            this.workerPushNs = new long[threads];
            this.workerNodeNs = new long[threads];
            this.scratches = new SparseScratch[threads];

            if (threads > 1) {
                this.phaser = new Phaser(threads);
                this.densePhaser = new Phaser(threads) {
                    @Override protected boolean onAdvance(int p, int registeredParties) {
                        if (registeredParties == 0) return true;
                        onDenseStepComplete();
                        return false;
                    }
                };
                this.bgThreads = new Thread[threads - 1];
                for (int w = 1; w < threads; w++) {
                    final int wid = w;
                    Thread th = new Thread(() -> workerLoop(wid), "rings-cpu-" + wid);
                    th.setDaemon(true);
                    th.start();
                    bgThreads[w - 1] = th;
                }
            } else {
                this.phaser = null;
                this.densePhaser = null;
                this.bgThreads = null;
            }
        }

        void dispatch(int command) {
            this.cmd = command;
            this.paddedWorkIdx.value.set(0);
            if (threads == 1) {
                executeCommand(0, command);
                return;
            }
            phaser.arriveAndAwaitAdvance();
            executeCommand(0, command);
            phaser.arriveAndAwaitAdvance();
            Throwable err = this.error;
            if (err != null) {
                if (err instanceof Error e) throw e;
                if (err instanceof RuntimeException r) throw r;
                throw new IllegalStateException("Simulation worker failed", err);
            }
        }

        private void workerLoop(int wid) {
            try {
                while (true) {
                    if (phaser.arriveAndAwaitAdvance() < 0) return;
                    int c = this.cmd;
                    if (c == CMD_EXIT) return;
                    executeCommand(wid, c);
                    if (phaser.arriveAndAwaitAdvance() < 0) return;
                }
            } catch (Throwable t) {
                this.error = t;
                phaser.forceTermination();
                if (densePhaser != null) densePhaser.forceTermination();
            }
        }

        private void executeCommand(int wid, int c) {
            switch (c) {
                case CMD_DENSE -> doDenseLoop(wid);
                case CMD_BULK_SLEEP -> doBulkSleep(wid);
                case CMD_SPARSE_BURST -> doSparseBurst(wid);
                case CMD_COMPACT -> doCompact(wid);
                case CMD_REBUILD_BITS -> doRebuildBits(wid);
                case CMD_BUILD_HOT -> doBuildHot(wid);
                default -> {}
            }
        }

        private void doDenseLoop(int wid) {
            while (true) {
                doOneDenseStep(wid);
                if (threads > 1) {
                    if (densePhaser.arriveAndAwaitAdvance() < 0) return;
                } else {
                    onDenseStepComplete();
                }
                if (!continueDense) break;
            }
        }

        private void doOneDenseStep(int wid) {
            double[] sumTile = workerSumTiles[wid];
            if (sumTile == null) {
                // Allocate per-worker in its own thread with staggered extra padding to avoid 256KB cache-set aliasing.
                sumTile = new double[tilePow2 * maxStride + ((wid & 7) << 4)];
                workerSumTiles[wid] = sumTile;
            }
            final AtomicInteger wIdx = paddedWorkIdx.value;
            final int[] localAct = workerActCnts[wid];
            final int[] localAw = workerAwakeCnts[wid];
            final int[] need = workerNeedMasks[wid];
            final int slotsF = curSlots;
            final int sMask = liveSlotMask;
            Arrays.fill(localAct, 0, slotsF, 0);
            Arrays.fill(localAw, 0, slotsF, 0);
            need[0] = sMask;
            need[1] = sMask;
            final PackedTile[] rTiles = runTiles;
            final int numTiles = rTiles.length;
            final boolean[] tCand = tileHasCand;
            final long[] oBits = oldActiveBits;
            final long[] nBits = nextActiveBits;
            final int[] oAct = oldActive;
            final int[] nAct = nextActive;
            final double[] oBuf = oldBuf;
            final double[] nBuf = nextBuf;
            final double[] ph = phase;
            final int[] slpT = sleepTick;
            final int[] mat = materialized;
            final int[] slp = sleeping;
            final int[] sTick = slotTick;
            final int[] sOrig = slotOrigCh;
            final double[] shVec = sharedPhaseVec;
            final double[] drv = driveOrig;
            final int[] p2c = permToCand;
            final int[] strk = streak;
            final byte[] qualC = qualifiedCand;
            final int[] hstC = hasStreakCand;
            final double thr = threshold;
            final int minD = minimum;
            final int scM = scoringMask;
            final int sh = strideShift;
            final int aCols = activeCols;
            final Kernel kern = kernel;
            final int tBits = tileBits;
            final int dMask = dstMask;
            long laneUpdates = 0L;
            long pushNs = 0L;
            long nodeNs = 0L;

            while (true) {
                int tid = wIdx.getAndIncrement();
                if (tid >= numTiles) break;
                PackedTile tile = rTiles[tid];
                long tp0 = profile ? System.nanoTime() : 0L;
                boolean anyPushed = tile.edgePack != null
                    ? kern.pushTilePacked(tile.srcsPerm, tile.edgePtr, tile.edgePack, tile.dict,
                        tBits, dMask, oBits, oAct, oBuf, sumTile, tile.count, sh, aCols)
                    : kern.pushTileUnpacked(tile.srcsPerm, tile.edgePtr, tile.targets, tile.weights,
                        dMask, oBits, oAct, oBuf, sumTile, tile.count, sh, aCols);
                long tp1 = profile ? System.nanoTime() : 0L;
                if (profile) pushNs += tp1 - tp0;

                laneUpdates += kern.processTileNodes(
                    false, anyPushed, tCand[tid],
                    tile.first, tile.count, tile.stimLocal,
                    slotsF, sMask, sh, aCols, scM,
                    drv, sTick, sOrig, shVec,
                    sumTile, ph, nBuf, slpT, mat, slp,
                    nAct, nBits, p2c, thr, minD,
                    strk, qualC, hstC,
                    true, localAct, localAw, need);
                if (profile) nodeNs += System.nanoTime() - tp1;
            }
            workerUpdates[wid] = laneUpdates;
            if (profile) {
                workerPushNs[wid] += pushNs;
                workerNodeNs[wid] += nodeNs;
            }
        }

        /** Runs once per dense step inside densePhaser.onAdvance; continues seamlessly if no Step A is needed. */
        private void onDenseStepComplete() {
            denseParity ^= 1;
            denseStepsDone++;
            for (int wid = 0; wid < threads; wid++) totalLaneUpdates += workerUpdates[wid];

            int m = liveSlotMask;
            boolean anyReadyToJump = false;
            boolean allZero = true;
            boolean allNonDense = true;
            while (m != 0) {
                int c = Integer.numberOfTrailingZeros(m);
                m &= m - 1;
                slotPrevActCnt[c] = slotActCnt[c];
                int aSum = 0, awSum = 0;
                for (int wid = 0; wid < threads; wid++) {
                    aSum += workerActCnts[wid][c];
                    awSum += workerAwakeCnts[wid][c];
                }
                slotActCnt[c] = aSum;
                slotNonStimAwakeCnt[c] = awSum;
                sharedPhaseVec[c] = advance(sharedPhaseVec[c], 0.0);
                if (chObserver != null) {
                    emitSlotStepHash(chObserver, slotTick[c], c, slotOrigCh[c], strideShift,
                        output[denseParity], phase, sleepTick, materialized, sleeping, sharedPhaseVec[c]);
                }
                slotTick[c]++;
                if (slotTick[c] >= steps) {
                    slotDone[c] = true;
                    liveSlotMask &= ~(1 << c);
                } else {
                    if (aSum == 0) {
                        if (awSum == 0 && slotPrevActCnt[c] == 0) anyReadyToJump = true;
                    } else {
                        allZero = false;
                    }
                    if (!(aSum <= SPARSE_ACT_LIMIT && awSum <= SPARSE_AWAKE_LIMIT)) {
                        allNonDense = false;
                    }
                }
            }

            if (profile) {
                long now = System.nanoTime();
                long dt = now - stepT0;
                profDenseNs += dt;
                widthSteps[activeCols]++;
                widthNs[activeCols] += dt;
            }

            int liveCnt = Integer.bitCount(liveSlotMask);
            boolean needCompact = (liveCnt == 0) || (((liveCnt + 3) & ~3) < activeCols);
            boolean needStepA = (liveCnt > 0) && (anyReadyToJump || allZero || allNonDense);
            boolean needHotBuild = (hotTiles == null && denseStepsDone == 35 && hotRebuilds < 1);

            if (needStepA || needCompact || needHotBuild) {
                continueDense = false;
                return;
            }

            // Prepare next dense step directly with ZERO extra Phaser barrier!
            oldBuf = output[denseParity];
            nextBuf = output[1 - denseParity];
            oldActive = activePerm[denseParity];
            nextActive = activePerm[1 - denseParity];
            oldActiveBits = activeBitsBuf[denseParity];
            nextActiveBits = activeBitsBuf[1 - denseParity];

            int scMask = 0;
            for (int lm = liveSlotMask; lm != 0; lm &= lm - 1) {
                int c = Integer.numberOfTrailingZeros(lm);
                if (slotTick[c] >= warmup) scMask |= (1 << c);
            }
            scoringMask = scMask;

            if (hotTiles != null) {
                boolean subset = true;
                for (int w = 0; w < bitWords; w++) {
                    if ((oldActiveBits[w] & ~hotBits[w]) != 0L) { subset = false; break; }
                }
                if (subset) { runTiles = hotTiles; hotHits++; }
                else {
                    runTiles = tiles;
                    hotMisses++;
                    if (hotMisses >= 16 && hotHits < hotMisses) hotTiles = null;
                }
            } else {
                runTiles = tiles;
                if (denseStepsDone < 36) {
                    for (int w = 0; w < bitWords; w++) {
                        long bits = oldActiveBits[w];
                        int base = w << 6;
                        while (bits != 0L) {
                            srcHitFreq[base + Long.numberOfTrailingZeros(bits)]++;
                            bits &= bits - 1;
                        }
                    }
                }
            }

            paddedWorkIdx.value.set(0);
            if (profile) stepT0 = System.nanoTime();
            continueDense = true;
        }

        private void doBulkSleep(int wid) {
            int n0 = (int) ((long) wid * nodes / threads);
            int n1 = (int) ((long) (wid + 1) * nodes / threads);
            int bMask = bulkMask;
            int sh = strideShift;
            int[] p2c = permToCand;
            for (int p = n0; p < n1; p++) {
                int st = nextActive[p] & bMask;
                if (st != 0) {
                    int base = p << sh;
                    nextActive[p] &= ~st;
                    while (st != 0) {
                        nextBuf[base + Integer.numberOfTrailingZeros(st)] = 0.0;
                        st &= st - 1;
                    }
                }
                if (p != stimPerm) {
                    int toSleep = (materialized[p] & ~sleeping[p]) & bMask;
                    if (toSleep != 0) {
                        sleeping[p] |= toSleep;
                        int base = p << sh;
                        int ci = p2c[p];
                        int m = toSleep;
                        while (m != 0) {
                            int c = Integer.numberOfTrailingZeros(m);
                            sleepTick[base + c] = slotTick[c];
                            if (ci >= 0) {
                                int origC = slotOrigCh[c];
                                int idx = ci * CHANNELS + origC;
                                if (streak[idx] != 0) {
                                    streak[idx] = 0;
                                    hasStreakCand[ci] &= ~(1 << origC);
                                }
                            }
                            m &= m - 1;
                        }
                    }
                }
            }
        }

        private void doSparseBurst(int wid) {
            int len = sparseSlots.length;
            AtomicInteger wIdx = paddedWorkIdx.value;
            while (true) {
                int idx = wIdx.getAndIncrement();
                if (idx >= len) break;
                if (scratches[wid] == null) scratches[wid] = new SparseScratch(nodes);
                int slot = sparseSlots[idx];
                runSparseBurstForSlot(slot, slotOrigCh[slot], slotTick[slot], sharedPhaseVec[slot],
                    steps, Integer.MAX_VALUE, warmup, threshold, minimum, strideShift, driveOrig,
                    materialized, sleeping, sleepTick, phase, permToCand, streak, qualifiedCand,
                    scratches[wid], burstResults[slot], chObserver);
            }
        }

        private void doCompact(int wid) {
            int n0 = (int) ((long) wid * nodes / threads);
            int n1 = (int) ((long) (wid + 1) * nodes / threads);
            int dMask = doneMask;
            if (newSlots == 0) {
                long cnt = 0L;
                for (int p = n0; p < n1; p++) cnt += Integer.bitCount(materialized[p] & dMask);
                workerMat[wid] = cnt;
                return;
            }
            int oSh = oldStrideShift, nSh = newStrideShift;
            int oldStr = 1 << oSh;
            int nsF = newSlots;
            boolean shrink = compactShrink;
            long doneMat = 0L;
            for (int p = n0; p < n1; p++) {
                int mOld = materialized[p];
                doneMat += Integer.bitCount(mOld & dMask);
                int sOld = sleeping[p];
                int oa0 = cAct0[p], oa1 = cAct1[p];
                int mNew = 0, sNew = 0, na0 = 0, na1 = 0;
                int ob = p << oSh;
                int nb = p << nSh;
                for (int nc = 0; nc < nsF; nc++) {
                    int oc = newToOld[nc];
                    int obit = 1 << oc;
                    int nbit = 1 << nc;
                    if ((mOld & obit) != 0) mNew |= nbit;
                    if ((sOld & obit) != 0) sNew |= nbit;
                    if ((oa0 & obit) != 0) na0 |= nbit;
                    if ((oa1 & obit) != 0) na1 |= nbit;
                    if (shrink || nc != oc) {
                        cNewPhase[nb + nc] = cOldPhase[ob + oc];
                        cNewSleep[nb + nc] = cOldSleep[ob + oc];
                        cNewOut0[nb + nc] = cOldOut0[ob + oc];
                        cNewOut1[nb + nc] = cOldOut1[ob + oc];
                    }
                }
                if (!shrink) {
                    for (int nc = nsF; nc < oldStr; nc++) {
                        cNewOut0[nb + nc] = 0.0;
                        cNewOut1[nb + nc] = 0.0;
                    }
                }
                materialized[p] = mNew;
                sleeping[p] = sNew;
                cAct0[p] = na0;
                cAct1[p] = na1;
            }
            workerMat[wid] = doneMat;
        }

        private void doRebuildBits(int wid) {
            int w0 = (int) ((long) wid * bitWords / threads);
            int w1 = (int) ((long) (wid + 1) * bitWords / threads);
            rebuildActiveBitsRange(oldActive, oldActiveBits, w0, w1, nodes);
        }

        private void doBuildHot(int wid) {
            int numTiles = tiles.length;
            AtomicInteger wIdx = paddedWorkIdx.value;
            while (true) {
                int tid = wIdx.getAndIncrement();
                if (tid >= numTiles) break;
                hotOutTiles[tid] = tiles[tid].projectHot(hotCandBits);
            }
        }

        @Override
        public void close() {
            if (threads > 1 && phaser != null) {
                this.cmd = CMD_EXIT;
                phaser.arriveAndDeregister();
                for (Thread t : bgThreads) {
                    try { t.join(5000); } catch (InterruptedException ignored) { Thread.currentThread().interrupt(); }
                }
            }
        }
    }

    private Result runTiledEngine(double[] driveOrig, int steps, int warmup, double threshold,
                                  int minimum, ChannelStepHashObserver chObserver) {
        final boolean profile = Boolean.getBoolean("rings.cpu.profile");
        long profT0 = profile ? System.nanoTime() : 0L;

        // 1. Scan channels: compute exact open-gate firing profile in isolation (~0.15 ms) to:
        //    (a) eliminate dead channels (never fire positive output),
        //    (b) choose exact sync-clock vs independent-clock mode via exact work-column cost model.
        int[] firstPos = new int[CHANNELS];
        int[] lastPos = new int[CHANNELS];
        int[] posCount = new int[CHANNELS];
        int[] openCount = new int[CHANNELS];
        int[] anyOpenMask = new int[steps];
        double maxPosDrive = 0.0;
        Arrays.fill(firstPos, steps);
        Arrays.fill(lastPos, -1);
        for (int c = 0; c < CHANNELS; c++) {
            double ph = 0.0;
            for (int t = 0; t < steps; t++) {
                double v = driveOrig[t * CHANNELS + c];
                ph = advance(ph, v);
                if (v > 0.0) {
                    if (firstPos[c] == steps) firstPos[c] = t;
                    lastPos[c] = t;
                    posCount[c]++;
                    if (v > maxPosDrive) maxPosDrive = v;
                    if (Math.abs(ph) <= HALF_PI) {
                        openCount[c]++;
                        anyOpenMask[t] |= (1 << c);
                    }
                }
            }
        }

        long deadMatCount = 0L;
        long deadLaneUpdates = 0L;
        int[] liveOrig = new int[CHANNELS];
        int liveCount = 0;

        for (int origC = 0; origC < CHANNELS; origC++) {
            if (firstPos[origC] == steps || openCount[origC] == 0) {
                double ph = 0.0, shPh = 0.0;
                boolean mat = false, slp = false;
                int slpTick = 0;
                for (int t = 0; t < steps; t++) {
                    double u = driveOrig[t * CHANNELS + origC];
                    if (!mat) {
                        if (u != 0.0) {
                            mat = true;
                            deadLaneUpdates++;
                            ph = advance(shPh, u);
                        }
                    } else if (u == 0.0) {
                        if (!slp) { slp = true; slpTick = t; }
                    } else {
                        deadLaneUpdates++;
                        double prev = slp ? advanceZero(ph, t - slpTick) : ph;
                        slp = false;
                        ph = advance(prev, u);
                    }
                    shPh = advance(shPh, 0.0);
                    if (chObserver != null) {
                        double stimPh = !mat ? shPh : (slp ? advanceZero(ph, (t + 1) - slpTick) : ph);
                        emitDeadChannelStepHash(chObserver, t, origC, stimPh, shPh);
                    }
                }
                if (mat) deadMatCount++;
            } else {
                liveOrig[liveCount++] = origC;
            }
        }

        if (liveCount == 0) {
            return new Result(new int[nodes], deadMatCount, deadLaneUpdates);
        }

        // Universal exact work-column cost model: compare synchronized clocks vs independent clocks.
        long syncWork = 0L;
        for (int t = 0; t < steps; t++) {
            if (anyOpenMask[t] != 0) {
                int rem = 0;
                for (int i = 0; i < liveCount; i++) if (lastPos[liveOrig[i]] >= t) rem++;
                syncWork += ((rem + 3) & ~3);
            }
        }
        int maxOpen = 0;
        for (int i = 0; i < liveCount; i++) if (openCount[liveOrig[i]] > maxOpen) maxOpen = openCount[liveOrig[i]];
        long indepWork = 0L;
        for (int k = 0; k < maxOpen; k++) {
            int rem = 0;
            for (int i = 0; i < liveCount; i++) if (openCount[liveOrig[i]] > k) rem++;
            indepWork += ((rem + 3) & ~3);
        }
        String modeProp = System.getProperty("rings.cpu.mode", "auto");
        boolean useLockstep;
        if ("lockstep".equals(modeProp) || "sync".equals(modeProp)) useLockstep = true;
        else if ("indep".equals(modeProp)) useLockstep = false;
        else useLockstep = (liveCount > 24) && (indepWork * 100L > syncWork * 55L);
        if (useLockstep && chObserver == null) {
            return runTiledLockstep(driveOrig, steps, warmup, threshold, minimum, false, null, null);
        }

        // Sort live channels descending by openCount so busiest stay in low slots while shorter exit cleanly.
        for (int i = 1; i < liveCount; i++) {
            int key = liveOrig[i];
            int kp = openCount[key];
            int j = i - 1;
            while (j >= 0 && openCount[liveOrig[j]] < kp) {
                liveOrig[j + 1] = liveOrig[j];
                j--;
            }
            liveOrig[j + 1] = key;
        }

        // 2. Verify exact IEEE-754 candidate upper bound F(U) <= U for scoring skip.
        int[] permToCand = buildVerifiedCandidates(maxPosDrive, threshold);
        int numCandidates;
        if (permToCand == null) {
            permToCand = new int[nodes];
            for (int i = 0; i < nodes; i++) permToCand[i] = i;
            numCandidates = nodes;
        } else {
            int c = 0;
            for (int v : permToCand) if (v >= 0) c++;
            numCandidates = c;
        }
        int numTiles = tiles.length;
        boolean[] tileHasCand = new boolean[numTiles];
        int tilesWithCand = 0;
        for (int tid = 0; tid < numTiles; tid++) {
            PackedTile tile = tiles[tid];
            boolean anyC = false;
            for (int r = 0; r < tile.count; r++) {
                if (permToCand[tile.first + r] >= 0) { anyC = true; break; }
            }
            tileHasCand[tid] = anyC;
            if (anyC) tilesWithCand++;
        }
        int[] candToOrig = new int[numCandidates];
        for (int p = 0; p < nodes; p++) {
            int ci = permToCand[p];
            if (ci >= 0) candToOrig[ci] = order[p];
        }
        byte[] qualifiedCand = new byte[numCandidates * CHANNELS];
        int[] hasStreakCand = new int[numCandidates];
        int[] streak = new int[numCandidates * CHANNELS];
        int stimCandIdx = permToCand[stimPerm];

        long profSetupEnd = profile ? System.nanoTime() : 0L;

        // 3. Allocate initial power-of-2 compact state arrays (4, 8, 16, or 32).
        int curSlots = liveCount;
        int curStrideShift = chooseStrideShift(curSlots);
        int curStride = 1 << curStrideShift;
        int activeCols = ((curSlots + 3) & ~3);
        int liveSlotMask = (1 << curSlots) - 1;
        double[] phase = new double[nodes << curStrideShift];
        int[] sleepTick = new int[nodes << curStrideShift];
        double[][] output = {new double[nodes << curStrideShift], new double[nodes << curStrideShift]};
        int[][] activePerm = {new int[nodes], new int[nodes]};
        int[] materialized = new int[nodes];
        int[] sleeping = new int[nodes];
        int bitWords = (nodes + 63) >>> 6;
        long[][] activeBitsBuf = {new long[bitWords], new long[bitWords]};
        boolean bitsDirty = true;

        int[] slotOrigCh = Arrays.copyOf(liveOrig, curSlots);
        int[] slotTick = new int[curSlots];
        int[] slotLastPos = new int[curSlots];
        for (int c = 0; c < curSlots; c++) slotLastPos[c] = lastPos[slotOrigCh[c]];
        double[] sharedPhaseVec = new double[curStride];
        int[] slotActCnt = new int[curSlots];
        int[] slotNonStimAwakeCnt = new int[curSlots];
        int[] slotPrevActCnt = new int[curSlots];
        boolean[] slotDone = new boolean[curSlots];

        long finishedMatLanes = 0L;
        int[] srcHitFreq = new int[nodes];

        int threads = Math.min(workerCount, numTiles);
        SparseBurstResult[] burstResults = new SparseBurstResult[CHANNELS];
        for (int c = 0; c < CHANNELS; c++) burstResults[c] = new SparseBurstResult();

        long profStepANs = 0L, profCompactNs = 0L;
        int stepABulkCount = 0, stepASparseBursts = 0, compactCount = 0;

        try (IndepWorkers workers = new IndepWorkers(threads, curStride, profile)) {
            workers.driveOrig = driveOrig;
            workers.materialized = materialized;
            workers.sleeping = sleeping;
            workers.permToCand = permToCand;
            workers.tileHasCand = tileHasCand;
            workers.threshold = threshold;
            workers.minimum = minimum;
            workers.streak = streak;
            workers.qualifiedCand = qualifiedCand;
            workers.hasStreakCand = hasStreakCand;
            workers.steps = steps;
            workers.warmup = warmup;
            workers.burstResults = burstResults;
            workers.chObserver = chObserver;
            workers.output = output;
            workers.activePerm = activePerm;
            workers.activeBitsBuf = activeBitsBuf;
            workers.srcHitFreq = srcHitFreq;
            workers.totalLaneUpdates = deadLaneUpdates;
            workers.denseParity = 0;

            while (curSlots > 0) {
                long tStepA0 = profile ? System.nanoTime() : 0L;

                // ---------------- PHASE A: Fast-forward silent/sparse slots & lazy nibble-boundary compaction ----------------
                while (curSlots > 0) {
                    int denseParity = workers.denseParity;
                    int[] oldActive = activePerm[denseParity];
                    int[] nextActive = activePerm[1 - denseParity];
                    long[] oldBits = activeBitsBuf[denseParity];
                    double[] oldBuf = output[denseParity];
                    double[] nextBuf = output[1 - denseParity];
                    boolean anyProgressed = false;

                    // A1: Bulk sleep & stale-next cleanup (independent-clock mode)
                    int bulkMask = 0;
                    for (int lm = liveSlotMask; lm != 0; lm &= lm - 1) {
                        int c = Integer.numberOfTrailingZeros(lm);
                        if (slotActCnt[c] == 0 && (slotNonStimAwakeCnt[c] > 0 || slotPrevActCnt[c] > 0)) {
                            bulkMask |= (1 << c);
                        }
                    }
                    if (bulkMask != 0) {
                        stepABulkCount++;
                        workers.bulkMask = bulkMask;
                        workers.strideShift = curStrideShift;
                        workers.nextActive = nextActive;
                        workers.nextBuf = nextBuf;
                        workers.sleepTick = sleepTick;
                        workers.slotTick = slotTick;
                        workers.slotOrigCh = slotOrigCh;
                        workers.dispatch(CMD_BULK_SLEEP);

                        int m = bulkMask;
                        while (m != 0) {
                            int c = Integer.numberOfTrailingZeros(m);
                            m &= m - 1;
                            int t = slotTick[c];
                            int origC = slotOrigCh[c];
                            double v = advanceStimOnlyOneTick(
                                c, origC, t, curStrideShift, driveOrig, warmup, threshold, minimum,
                                stimCandIdx, materialized, sleeping, sleepTick, phase,
                                sharedPhaseVec, streak, qualifiedCand, hasStreakCand);
                            if (v != Double.NEGATIVE_INFINITY) workers.totalLaneUpdates++;
                            if (v > 0.0) {
                                oldBuf[(stimPerm << curStrideShift) + c] = v;
                                oldActive[stimPerm] |= (1 << c);
                                oldBits[stimPerm >>> 6] |= (1L << stimPerm);
                                slotActCnt[c] = 1;
                            } else {
                                slotActCnt[c] = 0;
                            }
                            slotNonStimAwakeCnt[c] = 0;
                            slotPrevActCnt[c] = 0;
                            sharedPhaseVec[c] = advance(sharedPhaseVec[c], 0.0);
                            if (chObserver != null) {
                                emitSlotStepHash(chObserver, t, c, origC, curStrideShift,
                                    oldBuf, phase, sleepTick, materialized, sleeping, sharedPhaseVec[c]);
                            }
                            slotTick[c] = t + 1;
                            if (slotTick[c] >= steps) { slotDone[c] = true; liveSlotMask &= ~(1 << c); }
                        }
                    }

                    // A2: Case 0 — Stimulus-only O(1)/tick jump
                    for (int lm = liveSlotMask; lm != 0; lm &= lm - 1) {
                        int c = Integer.numberOfTrailingZeros(lm);
                        if (slotActCnt[c] != 0 || slotNonStimAwakeCnt[c] != 0 || slotPrevActCnt[c] != 0) {
                            continue;
                        }
                        int origC = slotOrigCh[c];
                        int lp = slotLastPos[c];
                        while (slotTick[c] < steps) {
                            int t = slotTick[c];
                            if (chObserver == null && t > lp) {
                                finishSilentSlotStimOnly(c, origC, t, steps, curStrideShift,
                                    driveOrig, materialized, sleeping, sleepTick, phase, sharedPhaseVec, workers);
                                slotTick[c] = steps;
                                slotDone[c] = true;
                                liveSlotMask &= ~(1 << c);
                                break;
                            }
                            double v = advanceStimOnlyOneTick(
                                c, origC, t, curStrideShift, driveOrig, warmup, threshold, minimum,
                                stimCandIdx, materialized, sleeping, sleepTick, phase,
                                sharedPhaseVec, streak, qualifiedCand, hasStreakCand);
                            if (v != Double.NEGATIVE_INFINITY) workers.totalLaneUpdates++;
                            sharedPhaseVec[c] = advance(sharedPhaseVec[c], 0.0);
                            if (v > 0.0) {
                                oldBuf[(stimPerm << curStrideShift) + c] = v;
                                oldActive[stimPerm] |= (1 << c);
                                oldBits[stimPerm >>> 6] |= (1L << stimPerm);
                                slotActCnt[c] = 1;
                                if (chObserver != null) {
                                    emitSlotStepHash(chObserver, t, c, origC, curStrideShift,
                                        oldBuf, phase, sleepTick, materialized, sleeping, sharedPhaseVec[c]);
                                }
                                slotTick[c] = t + 1;
                                if (slotTick[c] >= steps) { slotDone[c] = true; liveSlotMask &= ~(1 << c); }
                                break;
                            }
                            if (chObserver != null) {
                                emitSlotStepHash(chObserver, t, c, origC, curStrideShift,
                                    oldBuf, phase, sleepTick, materialized, sleeping, sharedPhaseVec[c]);
                            }
                            slotTick[c] = t + 1;
                            if (slotTick[c] >= steps) { slotDone[c] = true; liveSlotMask &= ~(1 << c); break; }
                        }
                    }

                    // A3: Case 2 — Exact sparse outgoing push
                    int sparseMask = 0;
                    int needScanMask = 0;
                    for (int lm = liveSlotMask; lm != 0; lm &= lm - 1) {
                        int c = Integer.numberOfTrailingZeros(lm);
                        if (slotActCnt[c] >= 1 && slotActCnt[c] <= SPARSE_ACT_LIMIT
                                && slotNonStimAwakeCnt[c] <= SPARSE_AWAKE_LIMIT) {
                            int bit = 1 << c;
                            sparseMask |= bit;
                            boolean stimOnly = (slotActCnt[c] == 1 && slotNonStimAwakeCnt[c] == 0
                                && slotPrevActCnt[c] == 0 && (oldActive[stimPerm] & bit) != 0);
                            if (!stimOnly) {
                                needScanMask |= bit;
                            } else {
                                SparseBurstResult br = burstResults[c];
                                br.ensureAct(1);
                                br.actOrig[0] = stimulus;
                                br.actVal[0] = oldBuf[(stimPerm << curStrideShift) + c];
                                br.actCnt = 1;
                                br.awakeCnt = 0;
                                oldBuf[(stimPerm << curStrideShift) + c] = 0.0;
                                int remAct = oldActive[stimPerm] & ~bit;
                                oldActive[stimPerm] = remAct;
                                if (remAct == 0) oldBits[stimPerm >>> 6] &= ~(1L << stimPerm);
                            }
                        }
                    }

                    if (needScanMask != 0) {
                        for (int m = needScanMask; m != 0; m &= m - 1) {
                            int c = Integer.numberOfTrailingZeros(m);
                            burstResults[c].actCnt = 0;
                            burstResults[c].awakeCnt = 0;
                        }
                        extractSparseLists(needScanMask, curStrideShift, nextActive, nextBuf,
                            oldActive, oldBuf, oldBits, materialized, sleeping, burstResults);
                    }

                    if (sparseMask != 0) {
                        stepASparseBursts++;
                        int[] sparseSlots = new int[Integer.bitCount(sparseMask)];
                        int sc = 0;
                        for (int m = sparseMask; m != 0; m &= m - 1) sparseSlots[sc++] = Integer.numberOfTrailingZeros(m);
                        workers.sparseSlots = sparseSlots;
                        workers.strideShift = curStrideShift;
                        workers.slotOrigCh = slotOrigCh;
                        workers.slotTick = slotTick;
                        workers.sharedPhaseVec = sharedPhaseVec;
                        workers.sleepTick = sleepTick;
                        workers.phase = phase;
                        if (sparseSlots.length < 3 || threads == 1) {
                            if (workers.scratches[0] == null) workers.scratches[0] = new SparseScratch(nodes);
                            for (int slot : sparseSlots) {
                                runSparseBurstForSlot(slot, slotOrigCh[slot], slotTick[slot], sharedPhaseVec[slot],
                                    steps, Integer.MAX_VALUE, warmup, threshold, minimum, curStrideShift, driveOrig,
                                    materialized, sleeping, sleepTick, phase, permToCand, streak, qualifiedCand,
                                    workers.scratches[0], burstResults[slot], chObserver);
                            }
                        } else {
                            workers.dispatch(CMD_SPARSE_BURST);
                        }

                        for (int slot : sparseSlots) {
                            SparseBurstResult br = burstResults[slot];
                            int bit = 1 << slot;
                            for (int i = 0; i < br.mutCnt; i++) {
                                int p = br.mutPerm[i];
                                byte st = br.mutState[i];
                                materialized[p] |= bit;
                                if (st == 2) sleeping[p] |= bit;
                                else sleeping[p] &= ~bit;
                            }
                            for (int i = 0; i < br.actCnt; i++) {
                                int p = invOrder[br.actOrig[i]];
                                oldBuf[(p << curStrideShift) + slot] = br.actVal[i];
                                oldActive[p] |= bit;
                                oldBits[p >>> 6] |= (1L << p);
                            }
                            int origC = slotOrigCh[slot];
                            int origBit = 1 << origC;
                            for (int ci = 0; ci < numCandidates; ci++) {
                                if (streak[ci * CHANNELS + origC] != 0) hasStreakCand[ci] |= origBit;
                                else hasStreakCand[ci] &= ~origBit;
                            }
                            slotTick[slot] = br.finalTick;
                            sharedPhaseVec[slot] = br.finalSharedPhase;
                            slotActCnt[slot] = br.actCnt;
                            slotNonStimAwakeCnt[slot] = br.awakeCnt;
                            slotPrevActCnt[slot] = 0;
                            slotDone[slot] = br.done;
                            if (br.done) liveSlotMask &= ~bit;
                            workers.totalLaneUpdates += br.laneUpdates;
                            if (br.actCnt == 0 && !br.done) anyProgressed = true;
                        }
                    }

                    // A4: Lazy compaction — compact ONLY when liveCnt drops to 0 or crosses a 4-lane nibble boundary!
                    int doneMask = (~liveSlotMask) & ((1 << curSlots) - 1);
                    int newSlots = Integer.bitCount(liveSlotMask);
                    if (doneMask != 0 && (newSlots == 0 || ((newSlots + 3) & ~3) < activeCols)) {
                        long tC0 = profile ? System.nanoTime() : 0L;
                        compactCount++;
                        bitsDirty = true;
                        int[] newToOld = new int[newSlots];
                        int k = 0;
                        for (int c = 0; c < curSlots; c++) if (!slotDone[c]) newToOld[k++] = c;
                        int newStrideShift = newSlots > 0 ? chooseStrideShift(newSlots) : 0;
                        boolean shrink = newSlots > 0 && newStrideShift < curStrideShift;

                        double[] nPhase = shrink ? new double[nodes << newStrideShift] : phase;
                        int[] nSleepTick = shrink ? new int[nodes << newStrideShift] : sleepTick;
                        double[] nOut0 = shrink ? new double[nodes << newStrideShift] : output[0];
                        double[] nOut1 = shrink ? new double[nodes << newStrideShift] : output[1];

                        workers.doneMask = doneMask;
                        workers.newSlots = newSlots;
                        workers.newToOld = newToOld;
                        workers.oldStrideShift = curStrideShift;
                        workers.newStrideShift = newStrideShift;
                        workers.compactShrink = shrink;
                        workers.cOldPhase = phase;
                        workers.cNewPhase = nPhase;
                        workers.cOldSleep = sleepTick;
                        workers.cNewSleep = nSleepTick;
                        workers.cOldOut0 = output[0];
                        workers.cNewOut0 = nOut0;
                        workers.cOldOut1 = output[1];
                        workers.cNewOut1 = nOut1;
                        workers.cAct0 = activePerm[0];
                        workers.cAct1 = activePerm[1];
                        workers.dispatch(CMD_COMPACT);

                        for (int w = 0; w < threads; w++) finishedMatLanes += workers.workerMat[w];

                        if (newSlots == 0) {
                            curSlots = 0;
                            if (profile) profCompactNs += System.nanoTime() - tC0;
                            break;
                        }

                        phase = nPhase;
                        sleepTick = nSleepTick;
                        output[0] = nOut0;
                        output[1] = nOut1;
                        int[] nOrig = new int[newSlots];
                        int[] nTick = new int[newSlots];
                        int[] nLP = new int[newSlots];
                        int[] nAct = new int[newSlots];
                        int[] nAw = new int[newSlots];
                        int[] nPrev = new int[newSlots];
                        boolean[] nDone = new boolean[newSlots];
                        double[] nSh = new double[1 << newStrideShift];
                        for (int nc = 0; nc < newSlots; nc++) {
                            int oc = newToOld[nc];
                            nOrig[nc] = slotOrigCh[oc];
                            nTick[nc] = slotTick[oc];
                            nLP[nc] = slotLastPos[oc];
                            nAct[nc] = slotActCnt[oc];
                            nAw[nc] = slotNonStimAwakeCnt[oc];
                            nPrev[nc] = slotPrevActCnt[oc];
                            nDone[nc] = false;
                            nSh[nc] = sharedPhaseVec[oc];
                        }
                        slotOrigCh = nOrig;
                        slotTick = nTick;
                        slotLastPos = nLP;
                        slotActCnt = nAct;
                        slotNonStimAwakeCnt = nAw;
                        slotPrevActCnt = nPrev;
                        slotDone = nDone;
                        sharedPhaseVec = nSh;
                        curSlots = newSlots;
                        liveSlotMask = (1 << curSlots) - 1;
                        curStrideShift = newStrideShift;
                        curStride = 1 << newStrideShift;
                        activeCols = ((curSlots + 3) & ~3);
                        if (profile) profCompactNs += System.nanoTime() - tC0;
                    }

                    if (!anyProgressed) break;
                }

                if (profile) profStepANs += System.nanoTime() - tStepA0;
                if (curSlots == 0) break;

                // ---------------- PHASE B: Continuous Single-Barrier Packed-Tile SIMD Dense Loop ----------------
                int denseParity = workers.denseParity;
                double[] oldBuf = output[denseParity];
                double[] nextBuf = output[1 - denseParity];
                int[] oldActive = activePerm[denseParity];
                int[] nextActive = activePerm[1 - denseParity];
                long[] oldActiveBits = activeBitsBuf[denseParity];
                long[] nextActiveBits = activeBitsBuf[1 - denseParity];

                if (bitsDirty) {
                    workers.oldActive = oldActive;
                    workers.oldActiveBits = oldActiveBits;
                    workers.dispatch(CMD_REBUILD_BITS);
                    bitsDirty = false;
                }

                if (workers.hotTiles == null && workers.denseStepsDone == 35 && workers.hotRebuilds < 1) {
                    workers.hotRebuilds++;
                    long[] candHot = new long[bitWords];
                    long hotEdges = 0L;
                    for (int p = 0; p < nodes; p++) {
                        if (srcHitFreq[p] > 0) {
                            candHot[p >>> 6] |= (1L << p);
                            int orig = order[p];
                            hotEdges += (outRow[orig + 1] - outRow[orig]);
                        }
                    }
                    if (hotEdges > 0 && hotEdges <= (long) (totalEdges * 0.35)) {
                        workers.hotBits = candHot;
                        workers.hotTiles = new PackedTile[numTiles];
                        workers.hotCandBits = candHot;
                        workers.hotOutTiles = workers.hotTiles;
                        workers.dispatch(CMD_BUILD_HOT);
                    }
                }

                PackedTile[] stepTiles = tiles;
                if (workers.hotTiles != null) {
                    boolean subset = true;
                    for (int w = 0; w < bitWords; w++) {
                        if ((oldActiveBits[w] & ~workers.hotBits[w]) != 0L) { subset = false; break; }
                    }
                    if (subset) { stepTiles = workers.hotTiles; workers.hotHits++; }
                    else {
                        workers.hotMisses++;
                        if (workers.hotMisses >= 16 && workers.hotHits < workers.hotMisses) workers.hotTiles = null;
                    }
                } else if (workers.denseStepsDone < 36) {
                    for (int w = 0; w < bitWords; w++) {
                        long bits = oldActiveBits[w];
                        int base = w << 6;
                        while (bits != 0L) {
                            srcHitFreq[base + Long.numberOfTrailingZeros(bits)]++;
                            bits &= bits - 1;
                        }
                    }
                }

                int scMask = 0;
                for (int lm = liveSlotMask; lm != 0; lm &= lm - 1) {
                    int c = Integer.numberOfTrailingZeros(lm);
                    if (slotTick[c] >= warmup) scMask |= (1 << c);
                }

                workers.runTiles = stepTiles;
                workers.curSlots = curSlots;
                workers.liveSlotMask = liveSlotMask;
                workers.activeCols = activeCols;
                workers.strideShift = curStrideShift;
                workers.scoringMask = scMask;
                workers.oldBuf = oldBuf;
                workers.nextBuf = nextBuf;
                workers.oldActive = oldActive;
                workers.nextActive = nextActive;
                workers.oldActiveBits = oldActiveBits;
                workers.nextActiveBits = nextActiveBits;
                workers.phase = phase;
                workers.sleepTick = sleepTick;
                workers.slotTick = slotTick;
                workers.slotOrigCh = slotOrigCh;
                workers.slotActCnt = slotActCnt;
                workers.slotNonStimAwakeCnt = slotNonStimAwakeCnt;
                workers.slotPrevActCnt = slotPrevActCnt;
                workers.slotDone = slotDone;
                workers.sharedPhaseVec = sharedPhaseVec;
                workers.continueDense = true;
                if (profile) workers.stepT0 = System.nanoTime();

                workers.dispatch(CMD_DENSE);
                liveSlotMask = workers.liveSlotMask;
            }

            if (profile) {
                long sumPush = 0L, sumNode = 0L;
                for (int w = 0; w < threads; w++) { sumPush += workers.workerPushNs[w]; sumNode += workers.workerNodeNs[w]; }
                double avgPushS = (sumPush * 1e-9) / threads;
                double avgNodeS = (sumNode * 1e-9) / threads;
                double denseS = workers.profDenseNs * 1e-9;
                System.err.printf(Locale.ROOT,
                    "[RingsCpu profile] mode=indep(iW=%d/sW=%d) liveCh=%d/28 cand=%d/%d (candTiles=%d/%d) dense=%d bulk=%d sparse=%d compact=%d hot=%d/%d | prep=%.3fs stepA=%.3fs dense=%.3fs(push=%.3fs node=%.3fs bar=%.3fs) compact=%.3fs%n",
                    indepWork, syncWork,
                    liveCount, numCandidates, nodes, tilesWithCand, numTiles, workers.denseStepsDone,
                    stepABulkCount, stepASparseBursts, compactCount, workers.hotHits, workers.hotHits + workers.hotMisses,
                    (profSetupEnd - profT0) * 1e-9, profStepANs * 1e-9, denseS,
                    avgPushS, avgNodeS, denseS - avgPushS - avgNodeS, profCompactNs * 1e-9);
                for (int w = 1; w <= 32; w++) {
                    if (workers.widthSteps[w] > 0) {
                        System.err.printf(Locale.ROOT, "  activeCols=%2d: steps=%3d total=%.3fs (%.2f ms/step)%n",
                            w, workers.widthSteps[w], workers.widthNs[w] * 1e-9,
                            workers.widthNs[w] * 1e-6 / workers.widthSteps[w]);
                    }
                }
            }

            int[] qualOrig = new int[nodes];
            for (int ci = 0; ci < numCandidates; ci++) {
                int q = 0;
                int cb = ci * CHANNELS;
                for (int origC = 0; origC < CHANNELS; origC++) {
                    if (qualifiedCand[cb + origC] != 0) q |= (1 << origC);
                }
                if (q != 0) qualOrig[candToOrig[ci]] = q;
            }
            return new Result(qualOrig, deadMatCount + finishedMatLanes, workers.totalLaneUpdates);
        }
    }

    private void finishSilentSlotStimOnly(int c, int origC, int startTick, int steps, int strideShift,
                                          double[] driveOrig, int[] materialized, int[] sleeping,
                                          int[] sleepTick, double[] phase, double[] sharedPhaseVec,
                                          IndepWorkers workers) {
        int bit = 1 << c;
        int pi = (stimPerm << strideShift) + c;
        boolean mat = (materialized[stimPerm] & bit) != 0;
        boolean slp = (sleeping[stimPerm] & bit) != 0;
        int slpT = sleepTick[pi];
        double ph = phase[pi];
        double sh = sharedPhaseVec[c];
        for (int tt = startTick; tt < steps; tt++) {
            double u = driveOrig[tt * CHANNELS + origC];
            if (!mat) {
                if (u != 0.0) { mat = true; workers.totalLaneUpdates++; ph = advance(sh, u); }
            } else if (u == 0.0) {
                if (!slp) { slp = true; slpT = tt; }
            } else {
                workers.totalLaneUpdates++;
                double prev = slp ? advanceZero(ph, tt - slpT) : ph;
                slp = false;
                ph = advance(prev, u);
            }
            sh = advance(sh, 0.0);
        }
        if (mat) materialized[stimPerm] |= bit;
        if (slp) sleeping[stimPerm] |= bit; else sleeping[stimPerm] &= ~bit;
        sleepTick[pi] = slpT;
        phase[pi] = ph;
        sharedPhaseVec[c] = sh;
    }

    private void extractSparseLists(int nsMask, int sh, int[] nextActive, double[] nextBuf,
                                    int[] oldActive, double[] oldBuf, long[] oldBits,
                                    int[] materialized, int[] sleeping, SparseBurstResult[] burstResults) {
        for (int p = 0; p < nodes; p++) {
            int st = nextActive[p] & nsMask;
            if (st != 0) {
                int base = p << sh;
                nextActive[p] &= ~st;
                while (st != 0) {
                    nextBuf[base + Integer.numberOfTrailingZeros(st)] = 0.0;
                    st &= st - 1;
                }
            }
            int oa = oldActive[p] & nsMask;
            if (oa != 0) {
                int base = p << sh;
                int origN = order[p];
                int remAct = oldActive[p] & ~oa;
                oldActive[p] = remAct;
                if (remAct == 0) oldBits[p >>> 6] &= ~(1L << p);
                while (oa != 0) {
                    int c = Integer.numberOfTrailingZeros(oa);
                    SparseBurstResult br = burstResults[c];
                    br.ensureAct(br.actCnt + 1);
                    br.actOrig[br.actCnt] = origN;
                    br.actVal[br.actCnt] = oldBuf[base + c];
                    br.actCnt++;
                    oldBuf[base + c] = 0.0;
                    oa &= oa - 1;
                }
            }
            if (p != stimPerm) {
                int aw = (materialized[p] & ~sleeping[p]) & nsMask;
                if (aw != 0) {
                    int origN = order[p];
                    while (aw != 0) {
                        int c = Integer.numberOfTrailingZeros(aw);
                        SparseBurstResult br = burstResults[c];
                        br.ensureAwake(br.awakeCnt + 1);
                        br.awakeOrig[br.awakeCnt++] = origN;
                        aw &= aw - 1;
                    }
                }
            }
        }
    }

    private double advanceStimOnlyOneTick(int c, int origC, int t, int strideShift, double[] driveOrig,
                                          int warmup, double threshold, int minimum, int stimCandIdx,
                                          int[] materialized, int[] sleeping, int[] sleepTick,
                                          double[] phase, double[] sharedPhaseVec,
                                          int[] streak, byte[] qualifiedCand, int[] hasStreakCand) {
        int bit = 1 << c;
        int pi = (stimPerm << strideShift) + c;
        double u = driveOrig[t * CHANNELS + origC];
        int live = materialized[stimPerm];
        int slp = sleeping[stimPerm];
        boolean scoring = t >= warmup && stimCandIdx >= 0;
        if ((live & bit) == 0) {
            if (u == 0.0) return Double.NEGATIVE_INFINITY;
            materialized[stimPerm] = live | bit;
            double a = advance(sharedPhaseVec[c], u);
            phase[pi] = a;
            double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
            if (scoring) scoreCandidate(stimCandIdx, origC, v, threshold, minimum, streak, qualifiedCand, hasStreakCand);
            return v;
        } else if (u == 0.0) {
            if ((slp & bit) == 0) {
                sleeping[stimPerm] = slp | bit;
                sleepTick[pi] = t;
                if (scoring) {
                    int ci = stimCandIdx * CHANNELS + origC;
                    if (streak[ci] != 0) {
                        streak[ci] = 0;
                        hasStreakCand[stimCandIdx] &= ~(1 << origC);
                    }
                }
            }
            return Double.NEGATIVE_INFINITY;
        } else {
            double prev;
            if ((slp & bit) != 0) {
                sleeping[stimPerm] = slp & ~bit;
                prev = advanceZero(phase[pi], t - sleepTick[pi]);
            } else {
                prev = phase[pi];
            }
            double a = advance(prev, u);
            phase[pi] = a;
            double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
            if (scoring) scoreCandidate(stimCandIdx, origC, v, threshold, minimum, streak, qualifiedCand, hasStreakCand);
            return v;
        }
    }

    private void runSparseBurstForSlot(int slot, int origC, int startTick, double startSharedPhase,
                                       int steps, int maxSteps, int warmup, double threshold, int minimum,
                                       int strideShift, double[] driveOrig,
                                       int[] materialized, int[] sleeping, int[] sleepTick, double[] phase,
                                       int[] permToCand, int[] streak, byte[] qualifiedCand,
                                       SparseScratch scr, SparseBurstResult res,
                                       ChannelStepHashObserver chObserver) {
        int bit = 1 << slot;
        int t = startTick;
        int tLim = maxSteps >= steps - startTick ? steps : startTick + maxSteps;
        double shPhase = startSharedPhase;
        long laneUpdates = 0L;

        int burstStamp = ++scr.mutStamp;
        if (burstStamp == Integer.MAX_VALUE) {
            Arrays.fill(scr.mutStampArr, 0);
            burstStamp = scr.mutStamp = 1;
        }
        int mutCnt = 0;
        int[] mutList = scr.mutList;
        int[] mutStampArr = scr.mutStampArr;
        byte[] localState = scr.localState;

        int actCnt = res.actCnt;
        int awakeCnt = res.awakeCnt;
        int[] actOrig = res.actOrig;
        double[] actVal = res.actVal;
        int[] awakeOrig = res.awakeOrig;

        int[] nextActOrig = new int[Math.max(64, actCnt * 2)];
        double[] nextActVal = new double[nextActOrig.length];
        int[] nextAwakeOrig = new int[Math.max(64, awakeCnt * 2)];

        int[] touched = scr.touched;
        int[] evalList = scr.evalList;
        double[] sumArr = scr.sum;
        double[] oldVal = scr.oldVal;
        int[] sumStampArr = scr.sumStampArr;
        int[] evalStampArr = scr.evalStampArr;

        while (t < tLim && (actCnt >= 1 || (maxSteps == 1 && awakeCnt >= 1))
                && actCnt <= SPARSE_ACT_LIMIT && awakeCnt <= SPARSE_AWAKE_LIMIT) {
            for (int i = 0; i < actCnt; i++) oldVal[actOrig[i]] = actVal[i];
            if (actCnt > 1) Arrays.sort(actOrig, 0, actCnt);

            int sStamp = ++scr.sumStamp;
            if (sStamp == Integer.MAX_VALUE) {
                Arrays.fill(sumStampArr, 0);
                sStamp = scr.sumStamp = 1;
            }
            int touchedCnt = 0;
            for (int i = 0; i < actCnt; i++) {
                int src = actOrig[i];
                double yPrev = oldVal[src];
                int e0 = outRow[src], e1 = outRow[src + 1];
                for (int e = e0; e < e1; e++) {
                    int dst = outDst[e];
                    if (sumStampArr[dst] != sStamp) {
                        sumStampArr[dst] = sStamp;
                        sumArr[dst] = 0.0 + outW[e] * yPrev;
                        if (touchedCnt == touched.length) touched = Arrays.copyOf(touched, touched.length << 1);
                        touched[touchedCnt++] = dst;
                    } else {
                        sumArr[dst] += outW[e] * yPrev;
                    }
                }
            }

            int eStamp = ++scr.evalStamp;
            if (eStamp == Integer.MAX_VALUE) {
                Arrays.fill(evalStampArr, 0);
                eStamp = scr.evalStamp = 1;
            }
            int evalCnt = 0;
            evalStampArr[stimulus] = eStamp;
            evalList[evalCnt++] = stimulus;
            for (int i = 0; i < touchedCnt; i++) {
                int u = touched[i];
                if (evalStampArr[u] != eStamp) {
                    evalStampArr[u] = eStamp;
                    if (evalCnt == evalList.length) evalList = Arrays.copyOf(evalList, evalList.length << 1);
                    evalList[evalCnt++] = u;
                }
            }
            for (int i = 0; i < awakeCnt; i++) {
                int u = awakeOrig[i];
                if (evalStampArr[u] != eStamp) {
                    evalStampArr[u] = eStamp;
                    if (evalCnt == evalList.length) evalList = Arrays.copyOf(evalList, evalList.length << 1);
                    evalList[evalCnt++] = u;
                }
            }

            int nAct = 0, nAwake = 0;
            boolean scoring = t >= warmup;
            for (int i = 0; i < evalCnt; i++) {
                int origN = evalList[i];
                int permN = invOrder[origN];
                int pi = (permN << strideShift) + slot;
                double s = (sumStampArr[origN] == sStamp) ? sumArr[origN] : 0.0;
                double u = (origN == stimulus ? driveOrig[t * CHANNELS + origC] : 0.0) + 0.4 * s;

                byte st;
                if (mutStampArr[permN] == burstStamp) {
                    st = localState[permN];
                } else {
                    int lm = materialized[permN];
                    if ((lm & bit) == 0) st = 0;
                    else st = (byte) (((sleeping[permN] & bit) != 0) ? 2 : 1);
                }

                int ci = permToCand[permN];
                if (st == 0) {
                    if (u == 0.0) continue;
                    if (mutStampArr[permN] != burstStamp) {
                        mutStampArr[permN] = burstStamp;
                        if (mutCnt == mutList.length) mutList = Arrays.copyOf(mutList, mutList.length << 1);
                        mutList[mutCnt++] = permN;
                    }
                    localState[permN] = 1;
                    laneUpdates++;
                    double a = advance(shPhase, u);
                    phase[pi] = a;
                    double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                    if (origN != stimulus) {
                        if (nAwake == nextAwakeOrig.length) nextAwakeOrig = Arrays.copyOf(nextAwakeOrig, nextAwakeOrig.length << 1);
                        nextAwakeOrig[nAwake++] = origN;
                    }
                    if (v != 0.0) {
                        if (nAct == nextActOrig.length) {
                            int nc = nextActOrig.length << 1;
                            nextActOrig = Arrays.copyOf(nextActOrig, nc);
                            nextActVal = Arrays.copyOf(nextActVal, nc);
                        }
                        nextActOrig[nAct] = origN;
                        nextActVal[nAct] = v;
                        nAct++;
                    }
                    if (scoring && ci >= 0) {
                        int idx = ci * CHANNELS + origC;
                        if (qualifiedCand[idx] == 0) {
                            if (v > threshold) {
                                if (++streak[idx] == minimum) qualifiedCand[idx] = 1;
                            } else {
                                streak[idx] = 0;
                            }
                        }
                    }
                } else if (u == 0.0) {
                    if (st == 1) {
                        if (mutStampArr[permN] != burstStamp) {
                            mutStampArr[permN] = burstStamp;
                            if (mutCnt == mutList.length) mutList = Arrays.copyOf(mutList, mutList.length << 1);
                            mutList[mutCnt++] = permN;
                        }
                        localState[permN] = 2;
                        sleepTick[pi] = t;
                        if (scoring && ci >= 0) streak[ci * CHANNELS + origC] = 0;
                    }
                } else {
                    laneUpdates++;
                    double prev;
                    if (st == 2) {
                        if (mutStampArr[permN] != burstStamp) {
                            mutStampArr[permN] = burstStamp;
                            if (mutCnt == mutList.length) mutList = Arrays.copyOf(mutList, mutList.length << 1);
                            mutList[mutCnt++] = permN;
                        }
                        localState[permN] = 1;
                        prev = advanceZero(phase[pi], t - sleepTick[pi]);
                    } else {
                        prev = phase[pi];
                    }
                    double a = advance(prev, u);
                    phase[pi] = a;
                    double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                    if (origN != stimulus) {
                        if (nAwake == nextAwakeOrig.length) nextAwakeOrig = Arrays.copyOf(nextAwakeOrig, nextAwakeOrig.length << 1);
                        nextAwakeOrig[nAwake++] = origN;
                    }
                    if (v != 0.0) {
                        if (nAct == nextActOrig.length) {
                            int nc = nextActOrig.length << 1;
                            nextActOrig = Arrays.copyOf(nextActOrig, nc);
                            nextActVal = Arrays.copyOf(nextActVal, nc);
                        }
                        nextActOrig[nAct] = origN;
                        nextActVal[nAct] = v;
                        nAct++;
                    }
                    if (scoring && ci >= 0) {
                        int idx = ci * CHANNELS + origC;
                        if (qualifiedCand[idx] == 0) {
                            if (v > threshold) {
                                if (++streak[idx] == minimum) qualifiedCand[idx] = 1;
                            } else {
                                streak[idx] = 0;
                            }
                        }
                    }
                }
            }

            shPhase = advance(shPhase, 0.0);
            int[] tAO = actOrig; actOrig = nextActOrig; nextActOrig = tAO;
            double[] tAV = actVal; actVal = nextActVal; nextActVal = tAV;
            int[] tAW = awakeOrig; awakeOrig = nextAwakeOrig; nextAwakeOrig = tAW;
            actCnt = nAct;
            awakeCnt = nAwake;

            if (chObserver != null) {
                emitSparseBurstStepHash(chObserver, t, slot, origC, strideShift, actOrig, actVal, actCnt,
                    phase, sleepTick, materialized, sleeping, mutStampArr, localState, burstStamp, shPhase);
            }
            t++;
        }

        scr.touched = touched;
        scr.evalList = evalList;
        scr.mutList = mutList;
        res.actOrig = actOrig;
        res.actVal = actVal;
        res.actCnt = actCnt;
        res.awakeOrig = awakeOrig;
        res.awakeCnt = awakeCnt;
        res.ensureMut(mutCnt);
        for (int i = 0; i < mutCnt; i++) {
            int p = mutList[i];
            res.mutPerm[i] = p;
            res.mutState[i] = localState[p];
        }
        res.mutCnt = mutCnt;
        res.finalTick = t;
        res.finalSharedPhase = shPhase;
        res.laneUpdates = laneUpdates;
        res.done = (t >= steps);
    }

    private void emitDeadChannelStepHash(ChannelStepHashObserver obs, int step, int origC,
                                         double stimPhase, double sharedPhase) {
        long outHash = 0xcbf29ce484222325L;
        long phHash = 0xcbf29ce484222325L;
        long zeroBits = Double.doubleToRawLongBits(0.0);
        long shBits = Double.doubleToRawLongBits(sharedPhase);
        long stBits = Double.doubleToRawLongBits(stimPhase);
        for (int origN = 0; origN < nodes; origN++) {
            outHash = (outHash ^ zeroBits) * 0x100000001b3L;
            phHash = (phHash ^ (origN == stimulus ? stBits : shBits)) * 0x100000001b3L;
        }
        obs.onChannelStep(step, origC, outHash, phHash, 0.0, 0.0, 0);
    }

    private void emitSlotStepHash(ChannelStepHashObserver obs, int step, int slot, int origC, int strideShift,
                                  double[] outArr, double[] phase, int[] sleepTick,
                                  int[] materialized, int[] sleeping, double sharedPhase) {
        int bit = 1 << slot;
        long outHash = 0xcbf29ce484222325L;
        long phHash = 0xcbf29ce484222325L;
        double sum = 0.0, max = 0.0;
        int nnz = 0;
        for (int origN = 0; origN < nodes; origN++) {
            int p = invOrder[origN];
            int pi = (p << strideShift) + slot;
            double v = outArr[pi];
            double ph;
            if ((materialized[p] & bit) == 0) ph = sharedPhase;
            else if ((sleeping[p] & bit) != 0) ph = advanceZero(phase[pi], (step + 1) - sleepTick[pi]);
            else ph = phase[pi];
            outHash = (outHash ^ Double.doubleToRawLongBits(v)) * 0x100000001b3L;
            phHash = (phHash ^ Double.doubleToRawLongBits(ph)) * 0x100000001b3L;
            sum += v;
            if (v > max) max = v;
            if (v != 0.0) nnz++;
        }
        obs.onChannelStep(step, origC, outHash, phHash, sum, max, nnz);
    }

    private void emitSparseBurstStepHash(ChannelStepHashObserver obs, int step, int slot, int origC, int strideShift,
                                         int[] actOrig, double[] actVal, int actCnt,
                                         double[] phase, int[] sleepTick, int[] materialized, int[] sleeping,
                                         int[] mutStampArr, byte[] localState, int burstStamp, double sharedPhase) {
        int bit = 1 << slot;
        double[] denseOut = new double[nodes];
        for (int i = 0; i < actCnt; i++) denseOut[actOrig[i]] = actVal[i];
        long outHash = 0xcbf29ce484222325L;
        long phHash = 0xcbf29ce484222325L;
        double sum = 0.0, max = 0.0;
        int nnz = 0;
        for (int origN = 0; origN < nodes; origN++) {
            int p = invOrder[origN];
            int pi = (p << strideShift) + slot;
            double v = denseOut[origN];
            byte st;
            if (mutStampArr[p] == burstStamp) st = localState[p];
            else if ((materialized[p] & bit) == 0) st = 0;
            else st = (byte) (((sleeping[p] & bit) != 0) ? 2 : 1);
            double ph;
            if (st == 0) ph = sharedPhase;
            else if (st == 2) ph = advanceZero(phase[pi], (step + 1) - sleepTick[pi]);
            else ph = phase[pi];
            outHash = (outHash ^ Double.doubleToRawLongBits(v)) * 0x100000001b3L;
            phHash = (phHash ^ Double.doubleToRawLongBits(ph)) * 0x100000001b3L;
            sum += v;
            if (v > max) max = v;
            if (v != 0.0) nnz++;
        }
        obs.onChannelStep(step, origC, outHash, phHash, sum, max, nnz);
    }

    // =========================================================================
    // TILED LOCKSTEP ENGINE (allPhases, StepObserver, OutputObserver)
    // =========================================================================

    private Result runTiledLockstep(double[] driveOrig, int steps, int warmup, double threshold, int minimum,
                                    boolean allPhases, StepObserver observer, OutputObserver outputObserver) {
        int[] chOrder = computeChannelOrder(driveOrig, steps);
        double maxPosDrive = 0.0;
        for (double v : driveOrig) if (v > maxPosDrive) maxPosDrive = v;

        int[] permToCand;
        int numCandidates;
        int[] candToOrig;
        byte[] qualifiedCand;
        int[] hasStreakCand;
        int[] streak;
        int numTiles = tiles.length;
        boolean[] tileHasCand = new boolean[numTiles];

        if (outputObserver != null) {
            permToCand = new int[nodes];
            Arrays.fill(permToCand, -1);
            numCandidates = 0;
            candToOrig = new int[0];
            qualifiedCand = new byte[0];
            hasStreakCand = new int[0];
            streak = new int[0];
        } else {
            permToCand = buildVerifiedCandidates(maxPosDrive, threshold);
            if (permToCand == null) {
                permToCand = new int[nodes];
                for (int i = 0; i < nodes; i++) permToCand[i] = i;
                numCandidates = nodes;
            } else {
                int c = 0;
                for (int v : permToCand) if (v >= 0) c++;
                numCandidates = c;
            }
            for (int tid = 0; tid < numTiles; tid++) {
                PackedTile tile = tiles[tid];
                for (int r = 0; r < tile.count; r++) {
                    if (permToCand[tile.first + r] >= 0) { tileHasCand[tid] = true; break; }
                }
            }
            candToOrig = new int[numCandidates];
            for (int p = 0; p < nodes; p++) {
                int ci = permToCand[p];
                if (ci >= 0) candToOrig[ci] = order[p];
            }
            qualifiedCand = new byte[numCandidates * CHANNELS];
            hasStreakCand = new int[numCandidates];
            streak = new int[numCandidates * CHANNELS];
        }

        final int strideShift = 5;
        final int stride = STRIDE; // 32
        double[] phase = new double[nodes << strideShift];
        int[] sleepTick = allPhases ? null : new int[nodes << strideShift];
        double[][] output = {new double[nodes << strideShift], new double[nodes << strideShift]};
        int[][] activePerm = {new int[nodes], new int[nodes]};
        int bitWords = (nodes + 63) >>> 6;
        long[][] activeBitsBuf = {new long[bitWords], new long[bitWords]};
        IntConsumer publish = framePublisher(outputObserver, output, activePerm, stride, invOrder, chOrder);
        int[] materialized = new int[nodes];
        if (allPhases) Arrays.fill(materialized, ALL);
        int[] sleeping = new int[nodes];

        double[] obsOut = observer != null ? new double[nodes * CHANNELS] : null;
        double[] obsPhase = observer != null ? new double[nodes * CHANNELS] : null;

        final boolean profile = Boolean.getBoolean("rings.cpu.profile");
        final boolean canSkipSilent = !allPhases && observer == null && outputObserver == null;
        final int stimCandIdx = (outputObserver == null) ? permToCand[stimPerm] : -1;
        int threads = Math.min(workerCount, numTiles);
        AtomicInteger nextTile = new AtomicInteger(0);
        long[] workerUpdates = new long[threads];
        long[] workerPushNs = new long[threads];
        long[] workerNodeNs = new long[threads];
        final int[] curTick = {0};
        final int[] curParity = {0};
        final double[] sharedPhaseBox = {0.0};
        final boolean[] prevAnyAct = {false};
        final boolean[] allNonStimAsleep = {true};
        final long[] skipLaneUpdates = {0L};
        final int[] skippedTicks = {0};
        final double[] skipShVec = new double[CHANNELS];

        Runnable advanceLockstep = () -> {
            int t = curTick[0];
            int nextWhich = 1 - curParity[0];
            if (publish != null) publish.accept(t);
            double nextSh = advance(sharedPhaseBox[0], 0.0);
            sharedPhaseBox[0] = nextSh;
            long[] nb = activeBitsBuf[nextWhich];
            boolean any = false;
            for (int w = 0; w < bitWords; w++) {
                if (nb[w] != 0L) { any = true; break; }
            }
            boolean nonStimAsleepNow = !prevAnyAct[0];
            curParity[0] = nextWhich;
            prevAnyAct[0] = any;
            allNonStimAsleep[0] = nonStimAsleepNow;
            curTick[0] = t + 1;

            // Exact O(1) zero-active-tick fast-forward when all non-stim nodes are already asleep and no source fired.
            if (canSkipSilent && !any && nonStimAsleepNow) {
                double[] activeOut = output[nextWhich];
                int[] activeMask = activePerm[nextWhich];
                long[] activeBits = activeBitsBuf[nextWhich];
                while (curTick[0] < steps) {
                    int tt = curTick[0];
                    double sh = sharedPhaseBox[0];
                    Arrays.fill(skipShVec, sh);
                    boolean anyWoke = false;
                    for (int c = 0; c < CHANNELS; c++) {
                        double v = advanceStimOnlyOneTick(
                            c, chOrder[c], tt, strideShift, driveOrig, warmup, threshold, minimum,
                            stimCandIdx, materialized, sleeping, sleepTick, phase,
                            skipShVec, streak, qualifiedCand, hasStreakCand);
                        if (v != Double.NEGATIVE_INFINITY) skipLaneUpdates[0]++;
                        if (v > 0.0) {
                            activeOut[(stimPerm << strideShift) + c] = v;
                            activeMask[stimPerm] |= (1 << c);
                            activeBits[stimPerm >>> 6] |= (1L << stimPerm);
                            anyWoke = true;
                        }
                    }
                    sharedPhaseBox[0] = advance(sh, 0.0);
                    curTick[0] = tt + 1;
                    skippedTicks[0]++;
                    if (anyWoke) {
                        prevAnyAct[0] = true;
                        break;
                    }
                }
            }
            nextTile.set(0);
        };

        Phaser barrier = new Phaser(threads) {
            @Override protected boolean onAdvance(int p, int registeredParties) {
                if (registeredParties == 0) return true;
                advanceLockstep.run();
                return false;
            }
        };
        Phaser obsBarrier = observer != null ? new Phaser(threads) : null;

        final int[] p2c = permToCand;
        Runnable[] tasks = new Runnable[threads];
        for (int wid = 0; wid < threads; wid++) {
            final int wId = wid;
            tasks[wid] = () -> {
                double[] sumTile = new double[(tilePow2 << strideShift) + ((wId & 7) << 4)];
                double[] sharedPhaseVec = new double[stride];
                int[] tickSnap = new int[CHANNELS];
                long laneUpdates = 0L;
                long pushNs = 0L, nodeNs = 0L;

                try {
                    while (true) {
                        int t = curTick[0];
                        if (t >= steps) break;
                        int which = curParity[0];
                        double[] old = output[which], next = output[1 - which];
                        int[] oldActive = activePerm[which], nextActive = activePerm[1 - which];
                        long[] oldBits = activeBitsBuf[which], nextBits = activeBitsBuf[1 - which];
                        boolean hasPrev = prevAnyAct[0];
                        double shPh = sharedPhaseBox[0];
                        int scoringMask = (outputObserver == null && t >= warmup) ? ALL : 0;
                        Arrays.fill(sharedPhaseVec, shPh);
                        Arrays.fill(tickSnap, t);

                        while (true) {
                            int tid = nextTile.getAndIncrement();
                            if (tid >= numTiles) break;
                            PackedTile tile = tiles[tid];

                            long tp0 = profile ? System.nanoTime() : 0L;
                            boolean anyPushed = hasPrev && (tile.edgePack != null
                                ? kernel.pushTilePacked(tile.srcsPerm, tile.edgePtr, tile.edgePack, tile.dict,
                                    tileBits, dstMask, oldBits, oldActive, old, sumTile, tile.count, strideShift, CHANNELS)
                                : kernel.pushTileUnpacked(tile.srcsPerm, tile.edgePtr, tile.targets, tile.weights,
                                    dstMask, oldBits, oldActive, old, sumTile, tile.count, strideShift, CHANNELS));
                            long tp1 = profile ? System.nanoTime() : 0L;
                            if (profile) pushNs += tp1 - tp0;

                            laneUpdates += kernel.processTileNodes(
                                allPhases, anyPushed, tileHasCand[tid],
                                tile.first, tile.count, tile.stimLocal,
                                CHANNELS, ALL, strideShift, CHANNELS, scoringMask,
                                driveOrig, tickSnap, chOrder, sharedPhaseVec,
                                sumTile, phase, next, sleepTick, materialized, sleeping,
                                nextActive, nextBits, p2c, threshold, minimum,
                                streak, qualifiedCand, hasStreakCand,
                                false, null, null, null);
                            if (profile) nodeNs += System.nanoTime() - tp1;
                        }

                        if (threads > 1) {
                            if (barrier.arriveAndAwaitAdvance() < 0) return;
                        } else {
                            advanceLockstep.run();
                        }

                        if (observer != null) {
                            if (wId == 0) {
                                double obsSh = sharedPhaseBox[0];
                                for (int origN = 0; origN < nodes; origN++) {
                                    int permN = invOrder[origN];
                                    int base = permN << strideShift;
                                    int live = materialized[permN];
                                    int slp = sleeping[permN];
                                    int dstBase = origN * CHANNELS;
                                    for (int c = 0; c < CHANNELS; c++) {
                                        int origC = chOrder[c];
                                        int bit = 1 << c;
                                        obsOut[dstBase + origC] = next[base + c];
                                        double ph;
                                        if (!allPhases && (live & bit) == 0) {
                                            ph = obsSh;
                                        } else if (!allPhases && (slp & bit) != 0) {
                                            ph = advanceZero(phase[base + c], (t + 1) - sleepTick[base + c]);
                                        } else {
                                            ph = phase[base + c];
                                        }
                                        obsPhase[dstBase + origC] = ph;
                                    }
                                }
                                observer.onStep(t, obsOut, obsPhase);
                            }
                            if (threads > 1 && obsBarrier.arriveAndAwaitAdvance() < 0) return;
                        }
                    }
                    workerUpdates[wId] = laneUpdates;
                    if (profile) { workerPushNs[wId] = pushNs; workerNodeNs[wId] = nodeNs; }
                } catch (RuntimeException | Error e) {
                    barrier.forceTermination();
                    if (obsBarrier != null) obsBarrier.forceTermination();
                    throw e;
                }
            };
        }

        long tLk0 = profile ? System.nanoTime() : 0L;
        executeWorkers(tasks, barrier);
        if (profile) {
            double totalS = (System.nanoTime() - tLk0) * 1e-9;
            long sp = 0L, sn = 0L;
            for (int w = 0; w < threads; w++) { sp += workerPushNs[w]; sn += workerNodeNs[w]; }
            double pS = (sp * 1e-9) / threads, nS = (sn * 1e-9) / threads;
            System.err.printf(Locale.ROOT,
                "[RingsCpu lockstep] total=%.3fs (push=%.3fs node=%.3fs bar=%.3fs) skipped=%d/%d cand=%d/%d%n",
                totalS, pS, nS, totalS - pS - nS, skippedTicks[0], steps, numCandidates, nodes);
        }

        long matCount = 0L, totalUpdates = skipLaneUpdates[0];
        for (int p = 0; p < nodes; p++) matCount += Integer.bitCount(materialized[p]);
        for (long u : workerUpdates) totalUpdates += u;
        int[] qualOrig = new int[nodes];
        for (int ci = 0; ci < numCandidates; ci++) {
            int q = 0;
            int cb = ci * CHANNELS;
            for (int origC = 0; origC < CHANNELS; origC++) {
                if (qualifiedCand[cb + origC] != 0) q |= (1 << origC);
            }
            if (q != 0) qualOrig[candToOrig[ci]] = q;
        }
        return new Result(qualOrig, matCount, totalUpdates);
    }

    // =========================================================================
    // FALLBACK CSR-PULL ENGINE (small or non-strictly-sorted graphs)
    // =========================================================================

    private Result runFallbackWithChannelHashes(double[] drive, int steps, int warmup, double threshold,
                                                int minimum, ChannelStepHashObserver chObserver) {
        return runFallbackCsr(drive, steps, warmup, threshold, minimum, false,
            (step, outArr, phArr) -> {
                for (int origC = 0; origC < CHANNELS; origC++) {
                    long outHash = 0xcbf29ce484222325L;
                    long phHash = 0xcbf29ce484222325L;
                    double sum = 0.0, max = 0.0;
                    int nnz = 0;
                    for (int origN = 0; origN < nodes; origN++) {
                        int idx = origN * CHANNELS + origC;
                        double v = outArr[idx];
                        outHash = (outHash ^ Double.doubleToRawLongBits(v)) * 0x100000001b3L;
                        phHash = (phHash ^ Double.doubleToRawLongBits(phArr[idx])) * 0x100000001b3L;
                        sum += v;
                        if (v > max) max = v;
                        if (v != 0.0) nnz++;
                    }
                    chObserver.onChannelStep(step, origC, outHash, phHash, sum, max, nnz);
                }
            }, null);
    }

    private Result runFallbackCsr(double[] drive, int steps, int warmup, double threshold, int minimum,
                                  boolean allPhases, StepObserver observer, OutputObserver outputObserver) {
        int slots = nodes * CHANNELS;
        double[] phase = new double[slots];
        int[] sleepTick = allPhases ? null : new int[slots];
        double[][] output = {new double[slots], new double[slots]};
        int[][] activeArr = {new int[nodes], new int[nodes]};
        IntConsumer publish = framePublisher(outputObserver, output, activeArr, CHANNELS, null, null);
        int[] materialized = new int[nodes];
        if (allPhases) Arrays.fill(materialized, ALL);
        int[] sleeping = new int[nodes];
        int[] qualified = new int[nodes];
        int[] hasStreak = new int[nodes];
        int[] streak = outputObserver == null ? new int[slots] : null;
        double[] obsPhase = observer != null ? new double[slots] : null;

        int threads = Math.min(workerCount, nodes);
        long[] workerUpdates = new long[threads];
        Phaser barrier = publish == null ? new Phaser(threads) : new Phaser(threads) {
            @Override protected boolean onAdvance(int step, int registeredParties) {
                publish.accept(step);
                return registeredParties == 0;
            }
        };
        Runnable[] tasks = new Runnable[threads];

        for (int wid = 0; wid < threads; wid++) {
            final int wId = wid;
            final int first = (int) ((long) wid * nodes / threads);
            final int limit = (int) ((long) (wid + 1) * nodes / threads);
            tasks[wid] = () -> {
                double[] acc = new double[CHANNELS];
                double sharedPhase = 0.0;
                long laneUpdates = 0L;
                try {
                    for (int t = 0; t < steps; t++) {
                        int which = t & 1;
                        double[] old = output[which], next = output[1 - which];
                        int[] oldActive = activeArr[which], nextActive = activeArr[1 - which];
                        boolean hasPrev = (t != 0);
                        boolean scoring = outputObserver == null && t >= warmup;

                        for (int n = first; n < limit; n++) {
                            boolean isStim = (n == stimulus);
                            int tch = isStim ? ALL : 0;
                            boolean anySum = false;
                            if (hasPrev) {
                                int e0 = row[n], e1 = row[n + 1];
                                for (int e = e0; e < e1; e++) {
                                    int src = pre[e];
                                    int act = oldActive[src];
                                    if (act == 0) continue;
                                    if (!anySum) {
                                        Arrays.fill(acc, 0.0);
                                        anySum = true;
                                    }
                                    tch |= act;
                                    double w = weights[e];
                                    int sb = src * CHANNELS;
                                    for (int c = 0; c < CHANNELS; c++) {
                                        acc[c] += w * old[sb + c];
                                    }
                                }
                            }

                            int live = materialized[n];
                            int slp = sleeping[n];
                            int eval = allPhases ? ALL : (tch | (live & ~slp));
                            int staleMask = nextActive[n];
                            if (eval == 0) {
                                if (staleMask != 0) {
                                    int base = n * CHANNELS;
                                    while (staleMask != 0) {
                                        next[base + Integer.numberOfTrailingZeros(staleMask)] = 0.0;
                                        staleMask &= staleMask - 1;
                                    }
                                    nextActive[n] = 0;
                                }
                                continue;
                            }

                            int qual = qualified[n], hst = hasStreak[n], activeNow = 0;
                            int base = n * CHANNELS;
                            int evalOrig = eval;
                            while (eval != 0) {
                                int c = Integer.numberOfTrailingZeros(eval);
                                int bit = 1 << c;
                                eval &= eval - 1;
                                int i = base + c;
                                double s = (anySum && (tch & bit) != 0) ? acc[c] : 0.0;
                                double u = (isStim ? drive[t * CHANNELS + c] : 0.0) + 0.4 * s;
                                if (!allPhases && (live & bit) == 0) {
                                    if (u == 0.0) continue;
                                    live |= bit;
                                    laneUpdates++;
                                    double a = advance(sharedPhase, u);
                                    phase[i] = a;
                                    double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                                    next[i] = v;
                                    if (v != 0.0) activeNow |= bit;
                                    if (scoring && (qual & bit) == 0) {
                                        if (v > threshold) {
                                            hst |= bit;
                                            if (++streak[i] == minimum) { qual |= bit; hst &= ~bit; }
                                        } else if ((hst & bit) != 0) {
                                            streak[i] = 0;
                                            hst &= ~bit;
                                        }
                                    }
                                } else {
                                    if (!allPhases && u == 0.0) {
                                        if ((slp & bit) == 0) {
                                            slp |= bit;
                                            sleepTick[i] = t;
                                            next[i] = 0.0;
                                            if (scoring && (hst & bit) != 0) {
                                                streak[i] = 0;
                                                hst &= ~bit;
                                            }
                                        } else {
                                            next[i] = 0.0;
                                        }
                                        continue;
                                    }
                                    laneUpdates++;
                                    double prev;
                                    if (!allPhases && (slp & bit) != 0) {
                                        slp &= ~bit;
                                        prev = advanceZero(phase[i], t - sleepTick[i]);
                                    } else {
                                        prev = phase[i];
                                    }
                                    double a = advance(prev, u);
                                    phase[i] = a;
                                    double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                                    next[i] = v;
                                    if (v != 0.0) activeNow |= bit;
                                    if (scoring && (qual & bit) == 0) {
                                        if (v > threshold) {
                                            hst |= bit;
                                            if (++streak[i] == minimum) { qual |= bit; hst &= ~bit; }
                                        } else if ((hst & bit) != 0) {
                                            streak[i] = 0;
                                            hst &= ~bit;
                                        }
                                    }
                                }
                            }
                            int needClear = staleMask & ~evalOrig;
                            while (needClear != 0) {
                                next[base + Integer.numberOfTrailingZeros(needClear)] = 0.0;
                                needClear &= needClear - 1;
                            }
                            materialized[n] = live;
                            sleeping[n] = slp;
                            qualified[n] = qual;
                            hasStreak[n] = hst;
                            nextActive[n] = activeNow;
                        }
                        sharedPhase = advance(sharedPhase, 0.0);
                        if (threads == 1 && publish != null) publish.accept(t);
                        if (threads > 1 && barrier.arriveAndAwaitAdvance() < 0) return;

                        if (observer != null) {
                            if (wId == 0) {
                                for (int n = 0; n < nodes; n++) {
                                    int base = n * CHANNELS, live = materialized[n], slp = sleeping[n];
                                    for (int c = 0; c < CHANNELS; c++) {
                                        int bit = 1 << c, i = base + c;
                                        if (!allPhases && (live & bit) == 0) obsPhase[i] = sharedPhase;
                                        else if (!allPhases && (slp & bit) != 0)
                                            obsPhase[i] = advanceZero(phase[i], (t + 1) - sleepTick[i]);
                                        else obsPhase[i] = phase[i];
                                    }
                                }
                                observer.onStep(t, next, obsPhase);
                            }
                            if (threads > 1 && barrier.arriveAndAwaitAdvance() < 0) return;
                        }
                    }
                    workerUpdates[wId] = laneUpdates;
                } catch (RuntimeException | Error e) {
                    barrier.forceTermination();
                    throw e;
                }
            };
        }

        executeWorkers(tasks, barrier);

        long matCount = 0L, totalUpdates = 0L;
        for (int mask : materialized) matCount += Integer.bitCount(mask);
        for (long u : workerUpdates) totalUpdates += u;
        return new Result(qualified, matCount, totalUpdates);
    }

    private static void executeWorkers(Runnable[] tasks, Phaser barrier) {
        if (tasks.length == 1) {
            tasks[0].run();
            return;
        }
        ExecutorService pool = Executors.newFixedThreadPool(tasks.length);
        try {
            List<Future<?>> jobs = new ArrayList<>(tasks.length);
            for (Runnable task : tasks) jobs.add(pool.submit(task));
            for (Future<?> job : jobs) job.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Simulation interrupted", e);
        } catch (ExecutionException e) {
            if (e.getCause() instanceof Error error) throw error;
            if (e.getCause() instanceof RuntimeException runtime) throw runtime;
            throw new IllegalStateException("Simulation worker failed", e.getCause());
        } finally {
            barrier.forceTermination();
            pool.shutdownNow();
        }
    }
}
