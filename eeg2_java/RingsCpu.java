import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.Phaser;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.IntConsumer;
import java.util.stream.IntStream;

/**
 * Synchronous, time-stepped RINGS maps on CPU. Each of the 28 EEG columns has independent state.
 *
 * <p>Preserves exact IEEE-754 float64 arithmetic, exact CSR incoming summation order, and exact
 * phase recurrence (matching eeg2/matrix.cu with FMA contraction disabled). For large graphs with
 * strictly ascending CSR presynaptic indices (such as FlyWire v783), destination nodes are grouped
 * into L2-sized locality tiles via recursive bisection while sources are pushed in strictly
 * ascending original CSR order, eliminating event delivery, occupied bitsets, and dirty flags.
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

    private final int nodes, stimulus, workerCount;
    private final boolean tiledMode;
    private final Kernel kernel;

    // Fallback CSR data (used only for small or non-strictly-sorted CSR graphs)
    private final int[] row, pre;
    private final double[] weights;

    // Locality-tiled CSC-Push data (used for large strictly-sorted CSR graphs such as FlyWire v783)
    private final int[] invOrder;
    private final Tile[] tiles;
    private final int tilePow2, dstMask;

    public record Result(int[] qualified, long materializedLanes, long neuronLaneUpdates) {}

    /** Optional per-step diagnostic callback (used for short-fragment exactness/amplitude checks). */
    @FunctionalInterface
    public interface StepObserver {
        /** Called once per step after all nodes are updated; outputs are in original node & channel order. */
        void onStep(int step, double[] outputOrig, double[] phaseOrig);
    }

    /** Read-only, zero-copy frames. Arrays may only be accessed during the callback. */
    @FunctionalInterface
    public interface OutputObserver {
        /**
         * Receives consecutive output frames at the end of zero-based step. The previous
         * frame for step zero is silent. For original node n, r = originalToInternalNode[n].
         * A set mask bit c corresponds to output[r * stride + c] and original lane
         * internalToOriginalChannel[c]. Both frames use the same layout.
         */
        void onStep(int step, double[] previous, double[] output, int[] previousMasks,
                    int[] nonzeroMasks, int stride, int[] originalToInternalNode,
                    int[] internalToOriginalChannel);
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

    /** Internal hot-loop kernel interface; implemented by ScalarKernel and optional RingsVectorKernels. */
    interface Kernel {
        String name();

        /**
         * Pushes active sources into sumTile/touched. Lazily clears sumTile & touched on first hit.
         * Returns true if at least one active source contributed to this tile.
         */
        boolean pushTile(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                         int[] oldActive, double[] old, double[] sumTile, int[] touched,
                         int count, int dstMask);

        /**
         * Vectorized fast-path over 4-channel nibbles for non-stimulus awake materialized nodes.
         * Returns updated remaining `eval` mask (lanes not handled by the fast path) and writes
         * updated activeNow/qual/hst into the 3-element `outState` array.
         */
        int phaseFastPath(int eval, int vecReady, boolean allPhases, boolean hasSum,
                          double[] sumTile, int sBase, double[] phase, double[] next,
                          int base32, int base28, boolean scoring, double threshold, int minimum,
                          int[] streak, int[] outState);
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
            int depth = chooseDepth(nodes);
            int numTiles = 1 << depth;
            int[] order = computeRecursiveBisection(nodes, row, pre, depth, 7);
            this.invOrder = new int[nodes];
            for (int i = 0; i < nodes; i++) invOrder[order[i]] = i;
            this.tiles = buildTilesParallel(nodes, row, pre, weights, order, invOrder, numTiles, stimulus);
            int maxTile = 1;
            for (Tile tile : tiles) if (tile.count > maxTile) maxTile = tile.count;
            int pow2 = 1;
            while (pow2 < maxTile) pow2 <<= 1;
            this.tilePow2 = pow2;
            this.dstMask = pow2 - 1;
        } else {
            this.tiledMode = false;
            this.row = row;
            this.pre = pre;
            this.weights = weights;
            this.invOrder = null;
            this.tiles = null;
            this.tilePow2 = 0;
            this.dstMask = 0;
        }
    }

    private static int chooseDepth(int nodes) {
        // Target ~500-600 nodes/tile (~136 KB sumTile -> fits cleanly in 256 KB private L2 per core).
        int d = 4;
        while ((nodes >>> d) > 600 && d < 8) d++;
        while ((nodes >>> d) < 64 && d > 1) d--;
        return d;
    }

    static double advance(double previous, double input) {
        // Mirror eeg2/matrix.cu with contraction disabled. Multiply by the same rounded inverse.
        double raw = previous + OMEGA_DT + input * 0.001;
        if (raw >= -3.14 && raw <= 3.14) return raw; // Guaranteed floor((raw+pi)/(2pi)) == 0, bit-exact.
        if (!Double.isFinite(raw)) throw new ArithmeticException("Nonfinite RINGS phase");
        double a = Math.abs(raw) <= 1048576.0
            ? raw - TAU * Math.floor((raw + Math.PI) * INV_TAU)
            : Math.IEEEremainder(raw, TAU);
        if (a < -Math.PI) a += TAU;
        if (a >= Math.PI) a -= TAU;
        return a;
    }

    /** Exact register catch-up for k ticks with u == 0.0 (bit-identical to k calls of advance(phi, 0.0)). */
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

    /**
     * Fast parallel in-place Recursive Bisection of destination rows for L2/L3 cache locality.
     * Preserves strictly ascending original source IDs inside every tile -> bit-exact CSR reductions.
     */
    private static int[] computeRecursiveBisection(int nodes, int[] row, int[] pre, int depth, int passes) {
        int m = pre.length;
        int[] outOff = new int[nodes + 1];
        for (int e = 0; e < m; e++) outOff[pre[e] + 1]++;
        for (int i = 0; i < nodes; i++) outOff[i + 1] += outOff[i];
        int[] outTgt = new int[m];
        int[] cur = outOff.clone();
        for (int n = 0; n < nodes; n++) {
            for (int e = row[n]; e < row[n + 1]; e++) outTgt[cur[pre[e]]++] = n;
        }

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
            int iters = (d == 0) ? passes + 3 : passes;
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

    private static final class Tile {
        final int first, count, stimLocal;
        final int[] srcsPerm;  // invOrder[origSrc], stored in strictly ascending origSrc order
        final int[] edgePtr;   // length srcsPerm.length + 1
        final char[] targets;  // local row r in [0, count)
        final double[] weights;

        Tile(int nodes, int[] row, int[] pre, double[] w, int[] order, int[] invOrder,
             int first, int limit, int stimulus, int[] scratchCount) {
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

    private static Tile[] buildTilesParallel(int nodes, int[] row, int[] pre, double[] w,
                                             int[] order, int[] invOrder, int numTiles, int stimulus) {
        Tile[] tiles = new Tile[numTiles];
        ThreadLocal<int[]> tlScratch = ThreadLocal.withInitial(() -> new int[nodes]);
        try {
            IntStream.range(0, numTiles).parallel().forEach(b -> {
                int f = (int) ((long) b * nodes / numTiles);
                int lim = (int) ((long) (b + 1) * nodes / numTiles);
                tiles[b] = new Tile(nodes, row, pre, w, order, invOrder, f, lim, stimulus, tlScratch.get());
            });
        } finally {
            tlScratch.remove();
        }
        return tiles;
    }

    /** Greedy correlation ordering of the 28 independent EEG channels (~0.05 ms) to tighten active spans. */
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
        public boolean pushTile(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                                int[] oldActive, double[] old, double[] sumTile, int[] touched,
                                int count, int dstMask) {
            boolean any = false;
            int nSrc = srcsPerm.length;
            for (int si = 0; si < nSrc; si++) {
                int srcP = srcsPerm[si];
                int act = oldActive[srcP];
                if (act == 0) continue;
                if (!any) {
                    Arrays.fill(touched, 0, count, 0);
                    Arrays.fill(sumTile, 0, count * STRIDE, 0.0);
                    any = true;
                }
                int s0 = edgePtr[si], s1 = edgePtr[si + 1];
                int ob = srcP << 5;
                int lo = Integer.numberOfTrailingZeros(act) & ~3;
                int hi = ((31 - Integer.numberOfLeadingZeros(act)) & ~3) + 4;
                for (int j = s0; j < s1; j++) {
                    int dst = targets[j] & dstMask;
                    touched[dst] |= act;
                    int db = dst << 5;
                    double w = weights[j];
                    for (int c = lo; c < hi; c++) {
                        sumTile[db + c] += w * old[ob + c];
                    }
                }
            }
            return any;
        }

        @Override
        public int phaseFastPath(int eval, int vecReady, boolean allPhases, boolean hasSum,
                                 double[] sumTile, int sBase, double[] phase, double[] next,
                                 int base32, int base28, boolean scoring, double threshold, int minimum,
                                 int[] streak, int[] outState) {
            return eval; // Handled cleanly by the scalar loop in RingsCpu.
        }
    }

    public Result run(double[] drive, int warmup, double threshold, int minimum) {
        return run(drive, warmup, threshold, minimum, false, null);
    }

    /** Each invocation starts from zero. allPhases controls eager versus shared silent phase. */
    public Result run(double[] drive, int warmup, double threshold, int minimum, boolean allPhases) {
        return run(drive, warmup, threshold, minimum, allPhases, null);
    }

    /** Runs simulation with optional per-step exact amplitude/phase observer (for short verification). */
    public Result run(double[] drive, int warmup, double threshold, int minimum, boolean allPhases,
                      StepObserver observer) {
        return run(drive, warmup, threshold, minimum, allPhases, observer, null);
    }

    /** Streams per-step amplitudes for rendering; EEG response scoring is disabled. */
    public Result runOutputs(double[] drive, OutputObserver observer) {
        return run(drive, 0, 0.0, 1, false, null, Objects.requireNonNull(observer));
    }

    private Result run(double[] drive, int warmup, double threshold, int minimum, boolean allPhases,
                       StepObserver observer, OutputObserver outputObserver) {
        int steps = drive.length / CHANNELS;
        if (drive.length % CHANNELS != 0 || warmup < 0 || warmup >= steps || minimum < 1 ||
            !Double.isFinite(threshold) || threshold < 0)
            throw new IllegalArgumentException("Invalid drive dimensions or scoring parameters");
        for (double u : drive) if (!Double.isFinite(u)) throw new IllegalArgumentException("Nonfinite drive");
        if (tiledMode) {
            return runTiled(drive, steps, warmup, threshold, minimum, allPhases, observer, outputObserver);
        }
        return runFallbackCsr(drive, steps, warmup, threshold, minimum, allPhases, observer, outputObserver);
    }

    private Result runTiled(double[] driveOrig, int steps, int warmup, double threshold, int minimum,
                            boolean allPhases, StepObserver observer, OutputObserver outputObserver) {
        int[] chOrder = computeChannelOrder(driveOrig, steps);
        double[] drive = new double[steps * CHANNELS];
        for (int t = 0; t < steps; t++) {
            int b = t * CHANNELS;
            for (int c = 0; c < CHANNELS; c++) drive[b + c] = driveOrig[b + chOrder[c]];
        }

        int slots = nodes * CHANNELS;
        double[] phase = new double[nodes * STRIDE];
        int[] sleepTick = allPhases ? null : new int[slots];
        double[][] output = {new double[nodes * STRIDE], new double[nodes * STRIDE]};
        int[][] activePerm = {new int[nodes], new int[nodes]};
        IntConsumer publish = framePublisher(outputObserver, output, activePerm, STRIDE, invOrder, chOrder);
        int[] materialized = new int[nodes];
        if (allPhases) Arrays.fill(materialized, ALL);
        int[] sleeping = new int[nodes];
        int[] qualifiedPerm = new int[nodes];
        int[] hasStreak = new int[nodes];
        int[] streak = outputObserver == null ? new int[slots] : null;

        // Optional buffers for per-step observer (allocated only when observer != null)
        double[] obsOut = observer != null ? new double[slots] : null;
        double[] obsPhase = observer != null ? new double[slots] : null;

        int numTiles = tiles.length;
        int threads = Math.min(workerCount, numTiles);
        AtomicInteger nextTile = new AtomicInteger(0);
        long[] workerUpdates = new long[threads];
        double[] sharedPhaseBox = new double[1];

        Phaser barrier = new Phaser(threads) {
            @Override protected boolean onAdvance(int p, int registeredParties) {
                if (publish != null) publish.accept(p);
                nextTile.set(0);
                return registeredParties == 0;
            }
        };

        Runnable[] tasks = new Runnable[threads];
        for (int wid = 0; wid < threads; wid++) {
            final int wId = wid;
            tasks[wid] = () -> {
                double[] sumTile = new double[tilePow2 * STRIDE];
                int[] touched = new int[tilePow2];
                int[] fastOut = new int[3]; // [activeNow, qual, hst]
                double sharedPhase = 0.0;
                long laneUpdates = 0L;

                try {
                    for (int t = 0; t < steps; t++) {
                        int which = t & 1;
                        double[] old = output[which], next = output[1 - which];
                        int[] oldActive = activePerm[which], nextActive = activePerm[1 - which];
                        boolean hasPrev = (t != 0);
                        boolean scoring = outputObserver == null && t >= warmup;

                        while (true) {
                            int tid = nextTile.getAndIncrement();
                            if (tid >= numTiles) break;
                            Tile tile = tiles[tid];
                            int first = tile.first, count = tile.count, stimLocal = tile.stimLocal;

                            boolean anyPushed = hasPrev && kernel.pushTile(
                                tile.srcsPerm, tile.edgePtr, tile.targets, tile.weights,
                                oldActive, old, sumTile, touched, count, dstMask);

                            for (int r = 0; r < count; r++) {
                                int permN = first + r;
                                boolean isStim = (r == stimLocal);
                                int tch = isStim ? ALL : (anyPushed ? touched[r] : 0);
                                int live = materialized[permN];
                                int slp = sleeping[permN];
                                int eval = allPhases ? ALL : (tch | (live & ~slp));
                                int staleMask = nextActive[permN];

                                if (eval == 0) {
                                    if (staleMask != 0) {
                                        int base32 = permN << 5;
                                        while (staleMask != 0) {
                                            next[base32 + Integer.numberOfTrailingZeros(staleMask)] = 0.0;
                                            staleMask &= staleMask - 1;
                                        }
                                        nextActive[permN] = 0;
                                    }
                                    continue;
                                }

                                int qual = qualifiedPerm[permN];
                                int hst = hasStreak[permN];
                                int activeNow = 0;
                                int base32 = permN << 5;
                                int base28 = permN * CHANNELS;
                                int sBase = r << 5;
                                int evalOrig = eval;

                                if (!isStim) {
                                    int vecReady = allPhases ? ALL : (live & ~slp & tch);
                                    int fullNibbles = vecReady & (vecReady >>> 1) & (vecReady >>> 2) & (vecReady >>> 3) & 0x1111111;
                                    if (fullNibbles != 0) {
                                        fastOut[0] = 0;
                                        fastOut[1] = qual;
                                        fastOut[2] = hst;
                                        int rem = kernel.phaseFastPath(
                                            eval, fullNibbles, allPhases, anyPushed,
                                            sumTile, sBase, phase, next, base32, base28,
                                            scoring, threshold, minimum, streak, fastOut);
                                        if (rem != eval) {
                                            laneUpdates += Integer.bitCount(eval ^ rem);
                                            eval = rem;
                                            activeNow |= fastOut[0];
                                            qual = fastOut[1];
                                            hst = fastOut[2];
                                        }
                                    }
                                }

                                while (eval != 0) {
                                    int c = Integer.numberOfTrailingZeros(eval);
                                    int bit = 1 << c;
                                    eval &= eval - 1;
                                    int pi32 = base32 + c, pi28 = base28 + c;
                                    double s = (anyPushed && (tch & bit) != 0) ? sumTile[sBase + c] : 0.0;
                                    double u = (isStim ? drive[t * CHANNELS + c] : 0.0) + 0.4 * s;

                                    if (!allPhases && (live & bit) == 0) {
                                        if (u == 0.0) continue;
                                        live |= bit;
                                        laneUpdates++;
                                        double a = advance(sharedPhase, u);
                                        phase[pi32] = a;
                                        double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                                        next[pi32] = v;
                                        if (v != 0.0) activeNow |= bit;
                                        if (scoring && (qual & bit) == 0) {
                                            if (v > threshold) {
                                                hst |= bit;
                                                if (++streak[pi28] == minimum) { qual |= bit; hst &= ~bit; }
                                            } else if ((hst & bit) != 0) {
                                                streak[pi28] = 0;
                                                hst &= ~bit;
                                            }
                                        }
                                    } else {
                                        if (!allPhases && u == 0.0) {
                                            if ((slp & bit) == 0) {
                                                slp |= bit;
                                                sleepTick[pi28] = t;
                                                next[pi32] = 0.0;
                                                if (scoring && (hst & bit) != 0) {
                                                    streak[pi28] = 0;
                                                    hst &= ~bit;
                                                }
                                            } else {
                                                next[pi32] = 0.0;
                                            }
                                            continue;
                                        }
                                        laneUpdates++;
                                        double prev;
                                        if (!allPhases && (slp & bit) != 0) {
                                            slp &= ~bit;
                                            prev = advanceZero(phase[pi32], t - sleepTick[pi28]);
                                        } else {
                                            prev = phase[pi32];
                                        }
                                        double a = advance(prev, u);
                                        phase[pi32] = a;
                                        double v = Math.abs(a) <= HALF_PI && u > 0.0 ? u : 0.0;
                                        next[pi32] = v;
                                        if (v != 0.0) activeNow |= bit;
                                        if (scoring && (qual & bit) == 0) {
                                            if (v > threshold) {
                                                hst |= bit;
                                                if (++streak[pi28] == minimum) { qual |= bit; hst &= ~bit; }
                                            } else if ((hst & bit) != 0) {
                                                streak[pi28] = 0;
                                                hst &= ~bit;
                                            }
                                        }
                                    }
                                }

                                int needClear = staleMask & ~evalOrig;
                                while (needClear != 0) {
                                    next[base32 + Integer.numberOfTrailingZeros(needClear)] = 0.0;
                                    needClear &= needClear - 1;
                                }
                                materialized[permN] = live;
                                sleeping[permN] = slp;
                                qualifiedPerm[permN] = qual;
                                hasStreak[permN] = hst;
                                nextActive[permN] = activeNow;
                            }
                        }

                        sharedPhase = advance(sharedPhase, 0.0);
                        if (threads > 1) {
                            if (barrier.arriveAndAwaitAdvance() < 0) return;
                        } else {
                            if (publish != null) publish.accept(t);
                            nextTile.set(0);
                        }

                        if (observer != null) {
                            if (wId == 0) {
                                sharedPhaseBox[0] = sharedPhase;
                                for (int origN = 0; origN < nodes; origN++) {
                                    int permN = invOrder[origN];
                                    int base32 = permN << 5;
                                    int base28 = permN * CHANNELS;
                                    int live = materialized[permN];
                                    int slp = sleeping[permN];
                                    int dstBase = origN * CHANNELS;
                                    for (int c = 0; c < CHANNELS; c++) {
                                        int origC = chOrder[c];
                                        int bit = 1 << c;
                                        obsOut[dstBase + origC] = next[base32 + c];
                                        double ph;
                                        if (!allPhases && (live & bit) == 0) {
                                            ph = sharedPhase;
                                        } else if (!allPhases && (slp & bit) != 0) {
                                            ph = advanceZero(phase[base32 + c], (t + 1) - sleepTick[base28 + c]);
                                        } else {
                                            ph = phase[base32 + c];
                                        }
                                        obsPhase[dstBase + origC] = ph;
                                    }
                                }
                                observer.onStep(t, obsOut, obsPhase);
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
        int[] qualOrig = new int[nodes];
        for (int origN = 0; origN < nodes; origN++) {
            int permN = invOrder[origN];
            matCount += Integer.bitCount(materialized[permN]);
            int qPerm = qualifiedPerm[permN];
            int qOrig = 0;
            while (qPerm != 0) {
                int c = Integer.numberOfTrailingZeros(qPerm);
                qOrig |= (1 << chOrder[c]);
                qPerm &= qPerm - 1;
            }
            qualOrig[origN] = qOrig;
        }
        for (long u : workerUpdates) totalUpdates += u;
        return new Result(qualOrig, matCount, totalUpdates);
    }

    /** Exact CSR-Pull engine for small or non-strictly-sorted graphs (zero graph setup overhead). */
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
