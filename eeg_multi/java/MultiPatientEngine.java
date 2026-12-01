import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.Phaser;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * RINGS Multi-Patient Java CPU Engine sharing a single immutable {@link SharedFlyWireGraph}.
 *
 * <p>Implements all three benchmarked execution strategies inside one JVM with zero signal leakage
 * between patients or channels and strict IEEE-754 float64 bit-exactness matching {@code eeg-cpu-opt}:
 * <ol>
 *   <li>{@code sequential}: processes one patient at a time across all {@code T} threads.</li>
 *   <li>{@code parallel_shared}: runs multiple independent patients concurrently on the shared
 *       immutable graph, partitioning {@code T} threads across active patients.</li>
 *   <li>{@code batch_fused}: pools all {@code 28 * B} independent {@code (patient, channel)} lanes
 *       into cross-patient 32-lane SIMD super-slabs with activity clustering, parallel sparse bursts,
 *       dynamic width compression, adaptive {@code hotTiles}, and edge-fused multi-slab traversal
 *       ({@code fuseK = 1, 2, 4}) loading each 4-byte packed edge and weight dictionary entry once
 *       across 32, 64, or 128 independent neural states.</li>
 * </ol>
 */
public final class MultiPatientEngine {
    public static final int CHANNELS = SharedFlyWireGraph.CHANNELS;
    public static final int SPARSE_ACT_LIMIT = 512;
    public static final int SPARSE_AWAKE_LIMIT = 4096;
    private static final int MAX_DENSE_BURST = 1_000_000;
    private static final int SPARSE_CHECK_PERIOD = 8;
    private static final int HOT_WINDOW_STEPS = 64;

    public record PatientJob(
            int patientIndex,
            String patientId,
            String group,
            String driveSha256,
            double[] driveOrig,
            int steps,
            int warmup,
            double threshold,
            int minimum,
            CheckpointIO.PatientCheckpoint initialCheckpoint
    ) {}

    public record RunConfig(
            String mode,            // "sequential" | "parallel_shared" | "batch_fused"
            int threads,
            int batchSize,
            int fuseK,              // 1, 2, or 4 (for batch_fused)
            boolean collectMetrics,
            boolean exportCheckpoints,
            int stopAfterSteps,     // <= 0 means run full job.steps
            LiveVizHub liveViz,
            ChannelStepHashObserver hashObserver
    ) {}

    /** Optional per-(patient, channel, step) bitwise verifier matching eeg-cpu-opt hashes. */
    @FunctionalInterface
    public interface ChannelStepHashObserver {
        void onChannelStep(int patientIndex, int step, int origChannel,
                           long outHash, long phaseHash, double sum, double max, int nnz);
    }

    public record PatientOutcome(
            int patientIndex,
            String patientId,
            String group,
            PatientScorer scorer,
            int[] qualifiedFlags,
            CheckpointIO.PatientCheckpoint finalCheckpoint,
            double computeSeconds,
            double boundVerifySeconds
    ) {}

    public record EngineTelemetry(
            String mode,
            String kernelName,
            int threads,
            int batchSize,
            int fuseK,
            int numPatients,
            long totalPatientMs,
            double totalPatientEegSeconds,
            double simulationSeconds,
            double totalWallSeconds,
            double throughputPatientSecPerSec,
            double graphLoadSeconds,
            double graphPrepareSeconds,
            double boundVerifySeconds,
            double pushSeconds,
            double nodePhaseSeconds,
            double barrierSeconds,
            double sparseSeconds,
            long denseSteps,
            long sparseSteps,
            long skippedSteps,
            long deadChannelSteps,
            long hotTilesRebuilds,
            long hotTilesHits,
            long hotTilesMisses,
            long laneUpdates,
            double usedHeapAfterMb,
            double maxHeapMb,
            long gcCountDelta,
            double gcTimeSecondsDelta
    ) {}

    public record BatchResult(PatientOutcome[] outcomes, EngineTelemetry telemetry) {}

    private final SharedFlyWireGraph graph;
    private final MultiKernel kernel;

    public MultiPatientEngine(SharedFlyWireGraph graph) {
        this.graph = graph;
        this.kernel = MultiKernel.load();
    }

    public String kernelName() {
        return kernel.name();
    }

    public SharedFlyWireGraph graph() {
        return graph;
    }

    static int fullMask(int n) {
        if (n <= 0) return 0;
        if (n >= 32) return -1;
        return (1 << n) - 1;
    }

    static int chooseStrideShift(int slots) {
        if (slots <= 4) return 2;
        if (slots <= 8) return 3;
        if (slots <= 16) return 4;
        return 5;
    }

    /** Runs a JIT warmup pass on a tiny disposable copy so C2 compiles all hot paths before timing. */
    public double jitWarmup(int steps, int threads, String mode, int fuseK) {
        long t0 = System.nanoTime();
        int nPatients = "batch_fused".equals(mode) ? Math.min(4, Math.max(2, fuseK * 2)) : 1;
        int wSteps = Math.max(10, Math.min(steps, 60));
        PatientJob[] jobs = new PatientJob[nPatients];
        for (int p = 0; p < nPatients; p++) {
            double[] drv = new double[wSteps * CHANNELS];
            for (int t = 0; t < wSteps; t++) {
                for (int c = 0; c < CHANNELS; c++) {
                    int k = (p + t + c) % 5;
                    drv[t * CHANNELS + c] = (k == 0) ? 0.35 : ((k == 1) ? -0.12 : ((k == 2) ? 0.08 : 0.0));
                }
            }
            jobs[p] = new PatientJob(p, "warmup_" + p, "Warmup", "", drv, wSteps, 0, 0.001, 5, null);
        }
        RunConfig cfg = new RunConfig(mode, threads, nPatients, fuseK, true, false, -1, null, null);
        runBatch(jobs, cfg);
        return (System.nanoTime() - t0) * 1e-9;
    }

    /** Executes all jobs according to {@code config} on the shared immutable FlyWire graph. */
    public BatchResult runBatch(PatientJob[] jobs, RunConfig config) {
        long gcCount0 = readGcCount();
        long gcTimeMs0 = readGcTimeMs();
        long wallT0 = System.nanoTime();

        int nPatients = jobs.length;
        int threads = Math.max(1, config.threads());
        int batchSize = Math.max(1, Math.min(config.batchSize(), Math.max(1, nPatients)));
        String mode = config.mode();
        int fuseK = Math.max(1, config.fuseK());

        // 1. Strict individual IEEE-754 upper-bound verification per patient and per channel
        long boundT0 = System.nanoTime();
        PatientScorer[] scorers = new PatientScorer[nPatients];
        double[] boundSecs = new double[nPatients];
        for (int i = 0; i < nPatients; i++) {
            long bt0 = System.nanoTime();
            PatientJob job = jobs[i];
            validateJob(job);
            SharedFlyWireGraph.PatientBounds pb = graph.verifyPatientBounds(job.driveOrig(), job.steps(), job.threshold());
            scorers[i] = new PatientScorer(
                    job.patientIndex(), job.patientId(), job.group(),
                    graph, pb, job.threshold(), job.minimum(), job.warmup(), config.collectMetrics());
            if (job.initialCheckpoint() != null) {
                restoreScorerFromCheckpoint(scorers[i], job.initialCheckpoint());
            }
            boundSecs[i] = (System.nanoTime() - bt0) * 1e-9;
        }
        double totalBoundSec = (System.nanoTime() - boundT0) * 1e-9;

        // 2. Execute simulation using selected strategy
        long simT0 = System.nanoTime();
        TelemetryAccum acc = new TelemetryAccum();
        CheckpointIO.PatientCheckpoint[] finalCkpts = new CheckpointIO.PatientCheckpoint[nPatients];
        double[] patComputeSecs = new double[nPatients];

        if (!graph.tiledMode) {
            runFallbackAll(jobs, scorers, config, finalCkpts, patComputeSecs, acc);
        } else if ("sequential".equals(mode)) {
            for (int i = 0; i < nPatients; i++) {
                long pt0 = System.nanoTime();
                PatientJob[] single = {jobs[i]};
                PatientScorer[] singleSc = {scorers[i]};
                CheckpointIO.PatientCheckpoint[] ck = runSlabGroup(single, singleSc, threads, 1, config, acc);
                if (ck != null) finalCkpts[i] = ck[0];
                patComputeSecs[i] = (System.nanoTime() - pt0) * 1e-9;
                if (config.liveViz() != null) config.liveViz().markPatientDone(jobs[i].patientIndex());
            }
        } else if ("parallel_shared".equals(mode)) {
            runParallelShared(jobs, scorers, threads, batchSize, config, finalCkpts, patComputeSecs, acc);
        } else if ("batch_fused".equals(mode)) {
            for (int start = 0; start < nPatients; start += batchSize) {
                int end = Math.min(nPatients, start + batchSize);
                int len = end - start;
                long waveT0 = System.nanoTime();
                PatientJob[] waveJobs = Arrays.copyOfRange(jobs, start, end);
                PatientScorer[] waveSc = Arrays.copyOfRange(scorers, start, end);
                CheckpointIO.PatientCheckpoint[] ck = runSlabGroup(waveJobs, waveSc, threads, fuseK, config, acc);
                double waveSec = (System.nanoTime() - waveT0) * 1e-9;
                for (int k = 0; k < len; k++) {
                    if (ck != null) finalCkpts[start + k] = ck[k];
                    patComputeSecs[start + k] = waveSec / len;
                    if (config.liveViz() != null) config.liveViz().markPatientDone(jobs[start + k].patientIndex());
                }
            }
        } else {
            throw new IllegalArgumentException("Unknown multi-patient mode: " + mode);
        }

        double simSec = (System.nanoTime() - simT0) * 1e-9;

        PatientOutcome[] outcomes = new PatientOutcome[nPatients];
        long totalPatMs = 0L;
        for (int i = 0; i < nPatients; i++) {
            PatientJob job = jobs[i];
            int startStep = job.initialCheckpoint() != null ? job.initialCheckpoint().completedSteps : 0;
            int targetStep = (config.stopAfterSteps() > 0) ? Math.min(job.steps(), config.stopAfterSteps()) : job.steps();
            totalPatMs += Math.max(0, targetStep - startStep);
            outcomes[i] = new PatientOutcome(
                    job.patientIndex(), job.patientId(), job.group(),
                    scorers[i], scorers[i].buildQualifiedFlags(),
                    finalCkpts[i], patComputeSecs[i], boundSecs[i]);
        }

        double totalWallSec = (System.nanoTime() - wallT0) * 1e-9;
        double patEegSec = totalPatMs / 1000.0;
        double throughput = totalWallSec > 0.0 ? (patEegSec / totalWallSec) : 0.0;

        Runtime rt = Runtime.getRuntime();
        double usedMb = (rt.totalMemory() - rt.freeMemory()) / 1048576.0;
        double maxMb = rt.maxMemory() / 1048576.0;
        long gcCountDelta = readGcCount() - gcCount0;
        double gcTimeDelta = (readGcTimeMs() - gcTimeMs0) * 1e-3;

        EngineTelemetry tel = new EngineTelemetry(
                mode, kernel.name(), threads, batchSize, fuseK, nPatients,
                totalPatMs, patEegSec, simSec, totalWallSec, throughput,
                graph.graphLoadSeconds, graph.graphPrepareSeconds, totalBoundSec,
                acc.pushNs.get() * 1e-9, acc.nodeNs.get() * 1e-9, acc.barrierNs.get() * 1e-9,
                acc.sparseNs.get() * 1e-9,
                acc.denseSteps.get(), acc.sparseSteps.get(), acc.skippedSteps.get(), acc.deadChannelSteps.get(),
                acc.hotRebuilds.get(), acc.hotHits.get(), acc.hotMisses.get(), acc.laneUpdates.get(),
                usedMb, maxMb, gcCountDelta, gcTimeDelta);
        return new BatchResult(outcomes, tel);
    }

    private void validateJob(PatientJob job) {
        if (job.driveOrig().length != job.steps() * CHANNELS || job.steps() < 1
                || job.warmup() < 0 || job.warmup() >= job.steps()
                || job.minimum() < 1 || !Double.isFinite(job.threshold()) || job.threshold() < 0.0) {
            throw new IllegalArgumentException("Invalid job parameters for patient " + job.patientId());
        }
        for (double v : job.driveOrig()) {
            if (!Double.isFinite(v)) {
                throw new IllegalArgumentException("Nonfinite EEG drive value for patient " + job.patientId());
            }
        }
    }

    private void restoreScorerFromCheckpoint(PatientScorer sc, CheckpointIO.PatientCheckpoint ck) {
        if (ck.nodes != graph.nodes) {
            throw new IllegalArgumentException("Checkpoint node count mismatch");
        }
        if (ck.collectMetrics != sc.collectMetrics) {
            throw new IllegalArgumentException("Checkpoint collectMetrics mismatch");
        }
        // Map checkpoint candidate indices via canonical origNode -> current permToCand
        for (int oldCi = 0; oldCi < ck.numCandidates; oldCi++) {
            int orig = ck.candToOrig[oldCi];
            int perm = graph.tiledMode ? graph.invOrder[orig] : orig;
            int newCi = sc.permToCand[perm];
            if (newCi < 0) continue;
            int oldBase = oldCi * CHANNELS;
            int newBase = newCi * CHANNELS;
            System.arraycopy(ck.streak, oldBase, sc.streak, newBase, CHANNELS);
            System.arraycopy(ck.qualified, oldBase, sc.qualified, newBase, CHANNELS);
            if (sc.collectMetrics) {
                System.arraycopy(ck.firstResponseMs, oldBase, sc.firstResponseMs, newBase, CHANNELS);
                System.arraycopy(ck.episodeCount, oldBase, sc.episodeCount, newBase, CHANNELS);
                System.arraycopy(ck.totalDurationMs, oldBase, sc.totalDurationMs, newBase, CHANNELS);
                System.arraycopy(ck.maxOutputAmp, oldBase, sc.maxOutputAmp, newBase, CHANNELS);
            }
        }
    }

    // =========================================================================
    // APPROACH 2: PARALLEL INDEPENDENT PATIENTS SHARING ONE IMMUTABLE GRAPH
    // =========================================================================

    private void runParallelShared(PatientJob[] jobs, PatientScorer[] scorers, int threads, int batchSize,
                                   RunConfig config, CheckpointIO.PatientCheckpoint[] finalCkpts,
                                   double[] patComputeSecs, TelemetryAccum acc) {
        int n = jobs.length;
        int concurrency = Math.min(batchSize, Math.min(n, threads));
        if (concurrency <= 1) {
            for (int i = 0; i < n; i++) {
                long pt0 = System.nanoTime();
                CheckpointIO.PatientCheckpoint[] ck = runSlabGroup(
                        new PatientJob[]{jobs[i]}, new PatientScorer[]{scorers[i]}, threads, 1, config, acc);
                if (ck != null) finalCkpts[i] = ck[0];
                patComputeSecs[i] = (System.nanoTime() - pt0) * 1e-9;
                if (config.liveViz() != null) config.liveViz().markPatientDone(jobs[i].patientIndex());
            }
            return;
        }

        // Partition the T CPU threads cleanly across the concurrent patient slots
        int baseThreads = threads / concurrency;
        int extraThreads = threads % concurrency;
        AtomicInteger nextJob = new AtomicInteger(0);
        ExecutorService pool = Executors.newFixedThreadPool(concurrency, r -> {
            Thread t = new Thread(r, "rings-par-patient");
            t.setDaemon(true);
            return t;
        });
        try {
            List<Future<?>> futs = new ArrayList<>(concurrency);
            for (int slot = 0; slot < concurrency; slot++) {
                final int slotThreads = baseThreads + (slot < extraThreads ? 1 : 0);
                futs.add(pool.submit(() -> {
                    while (true) {
                        int i = nextJob.getAndIncrement();
                        if (i >= n) break;
                        long pt0 = System.nanoTime();
                        CheckpointIO.PatientCheckpoint[] ck = runSlabGroup(
                                new PatientJob[]{jobs[i]}, new PatientScorer[]{scorers[i]}, slotThreads, 1, config, acc);
                        if (ck != null) finalCkpts[i] = ck[0];
                        patComputeSecs[i] = (System.nanoTime() - pt0) * 1e-9;
                        if (config.liveViz() != null) config.liveViz().markPatientDone(jobs[i].patientIndex());
                    }
                }));
            }
            for (Future<?> f : futs) f.get();
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Interrupted during parallel_shared execution", ie);
        } catch (ExecutionException ee) {
            Throwable cause = ee.getCause();
            if (cause instanceof RuntimeException re) throw re;
            throw new RuntimeException("parallel_shared worker failed", cause);
        } finally {
            pool.shutdownNow();
        }
    }

    // =========================================================================
    // UNIFIED SLAB-GROUP ENGINE (SERVES SEQUENTIAL, PARALLEL_SHARED & BATCH_FUSED)
    // =========================================================================

    private static final class TelemetryAccum {
        final AtomicLong pushNs = new AtomicLong();
        final AtomicLong nodeNs = new AtomicLong();
        final AtomicLong barrierNs = new AtomicLong();
        final AtomicLong sparseNs = new AtomicLong();
        final AtomicLong denseSteps = new AtomicLong();
        final AtomicLong sparseSteps = new AtomicLong();
        final AtomicLong skippedSteps = new AtomicLong();
        final AtomicLong deadChannelSteps = new AtomicLong();
        final AtomicLong hotRebuilds = new AtomicLong();
        final AtomicLong hotHits = new AtomicLong();
        final AtomicLong hotMisses = new AtomicLong();
        final AtomicLong laneUpdates = new AtomicLong();
    }

    private record LaneSpec(
            int localPatientIdx,
            int globalPatientIdx,
            int origCh,
            double[] driveOrig,
            int targetSteps,
            int warmup,
            PatientScorer scorer,
            CheckpointIO.PatientCheckpoint initCkpt,
            double posDensity
    ) {}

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
        int stepsRun;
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

    private static final class SlabState {
        final int nodes;
        final int bitWords;
        int curSlots;
        int strideShift;
        int activeCols;
        int liveSlotMask;
        int scoringMask;
        int parity;

        final int[] slotLocalPat = new int[32];
        final int[] slotGlobalPat = new int[32];
        final int[] slotOrigCh = new int[32];
        final double[][] slotDrive = new double[32][];
        final PatientScorer[] slotScorer = new PatientScorer[32];
        final int[] slotTargetSteps = new int[32];
        final int[] slotWarmup = new int[32];
        final int[] slotTick = new int[32];
        final boolean[] slotDone = new boolean[32];
        final int[] slotActCnt = new int[32];
        final int[] slotNonStimAwakeCnt = new int[32];
        final int[] slotPrevActCnt = new int[32];
        final double[] sharedPhaseVec = new double[32];

        double[] phase;
        int[] sleepTick;
        double[][] output;
        int[][] activePerm;
        long[][] activeBitsBuf;
        int[] materialized;
        int[] sleeping;
        boolean[] tileHasCand;

        SlabState(SharedFlyWireGraph graph, List<LaneSpec> lanes) {
            this.nodes = graph.nodes;
            this.bitWords = (nodes + 63) >>> 6;
            this.curSlots = lanes.size();
            this.strideShift = chooseStrideShift(curSlots);
            this.activeCols = Math.min(1 << strideShift, (curSlots + 3) & ~3);
            this.liveSlotMask = fullMask(curSlots);
            this.parity = 0;

            int cap = nodes << strideShift;
            this.phase = new double[cap];
            this.sleepTick = new int[cap];
            this.output = new double[][]{new double[cap], new double[cap]};
            this.activePerm = new int[][]{new int[nodes], new int[nodes]};
            this.activeBitsBuf = new long[][]{new long[bitWords], new long[bitWords]};
            this.materialized = new int[nodes];
            this.sleeping = new int[nodes];

            for (int c = 0; c < curSlots; c++) {
                LaneSpec ls = lanes.get(c);
                slotLocalPat[c] = ls.localPatientIdx();
                slotGlobalPat[c] = ls.globalPatientIdx();
                slotOrigCh[c] = ls.origCh();
                slotDrive[c] = ls.driveOrig();
                slotScorer[c] = ls.scorer();
                slotTargetSteps[c] = ls.targetSteps();
                slotWarmup[c] = ls.warmup();
                if (ls.initCkpt() != null) {
                    CheckpointIO.PatientCheckpoint ck = ls.initCkpt();
                    slotTick[c] = ck.completedSteps;
                    slotDone[c] = ck.completedSteps >= ls.targetSteps();
                    sharedPhaseVec[c] = ck.sharedPhase[ls.origCh()];
                    int bit = 1 << c;
                    int actCnt = 0, awCnt = 0;
                    for (int orig = 0; orig < nodes; orig++) {
                        int perm = graph.invOrder[orig];
                        int ckIdx = orig * CHANNELS + ls.origCh();
                        int pi = (perm << strideShift) + c;
                        phase[pi] = ck.phase[ckIdx];
                        sleepTick[pi] = ck.sleepTick[ckIdx];
                        double prevV = ck.prevOutput[ckIdx];
                        if (prevV != 0.0) {
                            output[0][pi] = prevV;
                            activePerm[0][perm] |= bit;
                            activeBitsBuf[0][perm >>> 6] |= (1L << perm);
                            actCnt++;
                        }
                        byte st = ck.nodeState[ckIdx];
                        if (st == 1) {
                            materialized[perm] |= bit;
                            if (orig != graph.stimulus) awCnt++;
                        } else if (st == 2) {
                            materialized[perm] |= bit;
                            sleeping[perm] |= bit;
                        }
                    }
                    slotActCnt[c] = actCnt;
                    slotPrevActCnt[c] = actCnt;
                    slotNonStimAwakeCnt[c] = awCnt;
                } else {
                    slotTick[c] = 0;
                    slotDone[c] = (ls.targetSteps() <= 0);
                    sharedPhaseVec[c] = 0.0;
                    slotActCnt[c] = 0;
                    slotPrevActCnt[c] = 0;
                    slotNonStimAwakeCnt[c] = 0;
                }
            }
            recomputeTileHasCand(graph);
        }

        void recomputeTileHasCand(SharedFlyWireGraph graph) {
            int numTiles = graph.tiles.length;
            if (tileHasCand == null) tileHasCand = new boolean[numTiles];
            Arrays.fill(tileHasCand, false);
            for (int tid = 0; tid < numTiles; tid++) {
                SharedFlyWireGraph.PackedTile tile = graph.tiles[tid];
                outer:
                for (int r = 0; r < tile.count; r++) {
                    int perm = tile.first + r;
                    for (int c = 0; c < curSlots; c++) {
                        if (!slotDone[c] && slotScorer[c].permToCand[perm] >= 0) {
                            tileHasCand[tid] = true;
                            break outer;
                        }
                    }
                }
            }
        }

        boolean hasUnfinishedLanes() {
            for (int c = 0; c < curSlots; c++) if (!slotDone[c]) return true;
            return false;
        }

        void refreshMasks() {
            int live = 0, sc = 0;
            for (int c = 0; c < curSlots; c++) {
                if (!slotDone[c]) {
                    int bit = 1 << c;
                    live |= bit;
                    if (slotTick[c] >= slotWarmup[c]) sc |= bit;
                }
            }
            liveSlotMask = live;
            scoringMask = sc;
        }

        boolean canFuseS5(int cols) {
            return strideShift == 5 && activeCols == cols && (cols == 28 || cols == 32);
        }

        /** Extracts one lane's canonical state into a PatientCheckpoint builder buffer. */
        void exportLaneToBuilder(SharedFlyWireGraph graph, int slot, CheckpointBuilder[] builders) {
            int lp = slotLocalPat[slot];
            int origC = slotOrigCh[slot];
            CheckpointBuilder b = builders[lp];
            if (b == null) return;
            b.completedSteps = Math.max(b.completedSteps, slotTick[slot]);
            b.sharedPhase[origC] = sharedPhaseVec[slot];
            int bit = 1 << slot;
            double[] curOut = output[parity];
            for (int orig = 0; orig < nodes; orig++) {
                int perm = graph.invOrder[orig];
                int pi = (perm << strideShift) + slot;
                int dst = orig * CHANNELS + origC;
                b.phase[dst] = phase[pi];
                b.prevOutput[dst] = curOut[pi];
                b.sleepTick[dst] = sleepTick[pi];
                if ((materialized[perm] & bit) == 0) b.nodeState[dst] = 0;
                else b.nodeState[dst] = (byte) (((sleeping[perm] & bit) != 0) ? 2 : 1);
            }
        }

        /** Compacts finished lanes out of this slab, shrinking strideShift when possible. */
        void compactFinished(SharedFlyWireGraph graph, CheckpointBuilder[] ckBuilders) {
            int rem = 0;
            for (int c = 0; c < curSlots; c++) if (!slotDone[c]) rem++;
            if (rem == curSlots) {
                refreshMasks();
                return;
            }
            if (ckBuilders != null) {
                for (int c = 0; c < curSlots; c++) {
                    if (slotDone[c]) exportLaneToBuilder(graph, c, ckBuilders);
                }
            }
            if (rem == 0) {
                curSlots = 0;
                liveSlotMask = 0;
                scoringMask = 0;
                return;
            }
            int[] oldSlotForNew = new int[rem];
            int k = 0;
            for (int c = 0; c < curSlots; c++) {
                if (!slotDone[c]) oldSlotForNew[k++] = c;
            }
            int newShift = chooseStrideShift(rem);
            int oldShift = this.strideShift;
            int newActiveCols = Math.min(1 << newShift, (rem + 3) & ~3);
            int curP = this.parity;
            int nxtP = 1 - curP;

            double[] newPhase = (newShift == oldShift) ? phase : new double[nodes << newShift];
            int[] newSleep = (newShift == oldShift) ? sleepTick : new int[nodes << newShift];
            double[] newOutCur = (newShift == oldShift) ? output[curP] : new double[nodes << newShift];
            double[] newOutNxt = (newShift == oldShift) ? output[nxtP] : new double[nodes << newShift];
            double[] oldOutCur = output[curP];
            int[] oldActCur = activePerm[curP];
            int[] oldActNxt = activePerm[nxtP];
            long[] curBits = activeBitsBuf[curP];
            Arrays.fill(curBits, 0L);

            for (int p = 0; p < nodes; p++) {
                int ob = p << oldShift;
                int nb = p << newShift;
                int oldMat = materialized[p];
                int oldSlp = sleeping[p];
                int oldA = oldActCur[p];
                int newMat = 0, newSlp = 0, newA = 0;
                for (int nc = 0; nc < rem; nc++) {
                    int oc = oldSlotForNew[nc];
                    int obit = 1 << oc;
                    int nbit = 1 << nc;
                    if ((oldMat & obit) != 0) newMat |= nbit;
                    if ((oldSlp & obit) != 0) newSlp |= nbit;
                    if ((oldA & obit) != 0) newA |= nbit;
                    newPhase[nb + nc] = phase[ob + oc];
                    newSleep[nb + nc] = sleepTick[ob + oc];
                    newOutCur[nb + nc] = oldOutCur[ob + oc];
                }
                if (newShift == oldShift) {
                    for (int nc = rem; nc < curSlots; nc++) {
                        newOutCur[nb + nc] = 0.0;
                    }
                    if (oldActNxt[p] != 0) {
                        for (int c = 0; c < curSlots; c++) newOutNxt[nb + c] = 0.0;
                    }
                }
                materialized[p] = newMat;
                sleeping[p] = newSlp;
                oldActCur[p] = newA;
                oldActNxt[p] = 0;
                if (newA != 0) curBits[p >>> 6] |= (1L << p);
            }

            if (newShift != oldShift) {
                this.phase = newPhase;
                this.sleepTick = newSleep;
                this.output[curP] = newOutCur;
                this.output[nxtP] = newOutNxt;
            }
            for (int nc = 0; nc < rem; nc++) {
                int oc = oldSlotForNew[nc];
                slotLocalPat[nc] = slotLocalPat[oc];
                slotGlobalPat[nc] = slotGlobalPat[oc];
                slotOrigCh[nc] = slotOrigCh[oc];
                slotDrive[nc] = slotDrive[oc];
                slotScorer[nc] = slotScorer[oc];
                slotTargetSteps[nc] = slotTargetSteps[oc];
                slotWarmup[nc] = slotWarmup[oc];
                slotTick[nc] = slotTick[oc];
                slotDone[nc] = false;
                slotActCnt[nc] = slotActCnt[oc];
                slotNonStimAwakeCnt[nc] = slotNonStimAwakeCnt[oc];
                slotPrevActCnt[nc] = slotPrevActCnt[oc];
                sharedPhaseVec[nc] = sharedPhaseVec[oc];
            }
            for (int nc = rem; nc < curSlots; nc++) {
                slotDone[nc] = true;
                slotDrive[nc] = null;
                slotScorer[nc] = null;
            }
            this.curSlots = rem;
            this.strideShift = newShift;
            this.activeCols = newActiveCols;
            refreshMasks();
            recomputeTileHasCand(graph);
        }
    }

    private static final class CheckpointBuilder {
        final PatientJob job;
        final PatientScorer scorer;
        final int nodes;
        int completedSteps;
        final double[] sharedPhase = new double[CHANNELS];
        final double[] phase;
        final double[] prevOutput;
        final int[] sleepTick;
        final byte[] nodeState;

        CheckpointBuilder(PatientJob job, PatientScorer scorer, int nodes) {
            this.job = job;
            this.scorer = scorer;
            this.nodes = nodes;
            int len = nodes * CHANNELS;
            this.phase = new double[len];
            this.prevOutput = new double[len];
            this.sleepTick = new int[len];
            this.nodeState = new byte[len];
        }

        CheckpointIO.PatientCheckpoint build() {
            return new CheckpointIO.PatientCheckpoint(
                    job.patientId(), job.group(), nodes, completedSteps, job.steps(), job.warmup(),
                    job.threshold(), job.minimum(), scorer.collectMetrics, job.driveSha256(),
                    sharedPhase, phase, prevOutput, sleepTick, nodeState,
                    scorer.numCandidates, scorer.candToOrig.clone(),
                    scorer.streak.clone(), scorer.qualified.clone(),
                    scorer.collectMetrics ? scorer.firstResponseMs.clone() : null,
                    scorer.collectMetrics ? scorer.episodeCount.clone() : null,
                    scorer.collectMetrics ? scorer.totalDurationMs.clone() : null,
                    scorer.collectMetrics ? scorer.maxOutputAmp.clone() : null);
        }
    }

    private static final class PaddedAtomicInt {
        @SuppressWarnings("unused") long p0, p1, p2, p3, p4, p5, p6, p7;
        final AtomicInteger value = new AtomicInteger(0);
        @SuppressWarnings("unused") long q0, q1, q2, q3, q4, q5, q6, q7;
    }

    /** Executes a group of 1..B patients (28..28*B lanes) as packed 32-lane SIMD super-slabs. */
    private CheckpointIO.PatientCheckpoint[] runSlabGroup(
            PatientJob[] jobs, PatientScorer[] scorers, int threads, int fuseK,
            RunConfig config, TelemetryAccum acc) {
        final int numPats = jobs.length;
        final int nodes = graph.nodes;
        final int bitWords = (nodes + 63) >>> 6;
        final int numTiles = graph.tiles.length;
        final ChannelStepHashObserver hashObs = config.hashObserver();
        final LiveVizHub liveViz = config.liveViz();

        CheckpointBuilder[] ckBuilders = null;
        if (config.exportCheckpoints()) {
            ckBuilders = new CheckpointBuilder[numPats];
            for (int p = 0; p < numPats; p++) {
                ckBuilders[p] = new CheckpointBuilder(jobs[p], scorers[p], nodes);
            }
        }

        // 1. Collect all lanes; immediately fast-path dead channels (zero positive drive from t=0)
        List<LaneSpec> liveLanes = new ArrayList<>(numPats * CHANNELS);
        for (int p = 0; p < numPats; p++) {
            PatientJob job = jobs[p];
            int targetSteps = (config.stopAfterSteps() > 0) ? Math.min(job.steps(), config.stopAfterSteps()) : job.steps();
            double[] drv = job.driveOrig();
            for (int c = 0; c < CHANNELS; c++) {
                int posCnt = 0;
                for (int t = 0; t < targetSteps; t++) {
                    if (drv[t * CHANNELS + c] > 0.0) posCnt++;
                }
                if (job.initialCheckpoint() == null && posCnt == 0) {
                    // Exact O(steps) dead-channel elimination: stimulus never emits positive output
                    double stimPh = 0.0, shPh = 0.0;
                    boolean stimMat = false, stimSlp = false;
                    int stimSlpTick = 0;
                    for (int t = 0; t < targetSteps; t++) {
                        double u = drv[t * CHANNELS + c];
                        if (!stimMat) {
                            if (u != 0.0) {
                                stimMat = true;
                                stimPh = SharedFlyWireGraph.advance(shPh, u);
                            }
                        } else if (u == 0.0) {
                            if (!stimSlp) {
                                stimSlp = true;
                                stimSlpTick = t;
                            }
                        } else {
                            double prev = stimSlp ? SharedFlyWireGraph.advanceZero(stimPh, t - stimSlpTick) : stimPh;
                            stimSlp = false;
                            stimPh = SharedFlyWireGraph.advance(prev, u);
                        }
                        shPh = SharedFlyWireGraph.advance(shPh, 0.0);
                        if (hashObs != null) {
                            double curStimPh = !stimMat ? shPh
                                    : (stimSlp ? SharedFlyWireGraph.advanceZero(stimPh, (t + 1) - stimSlpTick) : stimPh);
                            emitDeadChannelStepHash(hashObs, job.patientIndex(), t, c, curStimPh, shPh);
                        }
                    }
                    acc.deadChannelSteps.addAndGet(targetSteps);
                    if (liveViz != null) {
                        liveViz.updatePatientStep(job.patientIndex(), targetSteps);
                        liveViz.addCompletedSteps(targetSteps);
                    }
                    if (ckBuilders != null) {
                        CheckpointBuilder b = ckBuilders[p];
                        b.completedSteps = Math.max(b.completedSteps, targetSteps);
                        b.sharedPhase[c] = shPh;
                        int stIdx = graph.stimulus * CHANNELS + c;
                        b.phase[stIdx] = stimPh;
                        b.sleepTick[stIdx] = stimSlpTick;
                        b.nodeState[stIdx] = !stimMat ? (byte) 0 : (stimSlp ? (byte) 2 : (byte) 1);
                    }
                } else {
                    liveLanes.add(new LaneSpec(p, job.patientIndex(), c, drv, targetSteps, job.warmup(),
                            scorers[p], job.initialCheckpoint(), (double) posCnt / Math.max(1, targetSteps)));
                }
            }
        }

        if (liveLanes.isEmpty()) {
            if (ckBuilders == null) return null;
            CheckpointIO.PatientCheckpoint[] out = new CheckpointIO.PatientCheckpoint[numPats];
            for (int p = 0; p < numPats; p++) out[p] = ckBuilders[p].build();
            return out;
        }

        // 2. Build slabs: default preserves intra-patient electrode correlation (1 Jaccard-ordered slab per patient,
        //    preventing uncorrelated activeBits inflation across patients!), with optional cross-patient 32-lane mode.
        boolean packAcross = Boolean.getBoolean("rings.multi.packAcrossPatients");
        List<SlabState> slabs = new ArrayList<>();
        if (packAcross) {
            List<LaneSpec> orderedLanes = clusterLanes(liveLanes);
            for (int i = 0; i < orderedLanes.size(); i += 32) {
                slabs.add(new SlabState(graph, orderedLanes.subList(i, Math.min(orderedLanes.size(), i + 32))));
            }
        } else {
            // Group live lanes by local patient, Jaccard-cluster each patient's <=28 correlated channels,
            // and sort patient slabs by mean positive-drive density so fused pairs match activity density!
            @SuppressWarnings("unchecked")
            List<LaneSpec>[] byPat = new List[numPats];
            double[] patDensity = new double[numPats];
            for (LaneSpec ls : liveLanes) {
                int lp = ls.localPatientIdx();
                if (byPat[lp] == null) byPat[lp] = new ArrayList<>(CHANNELS);
                byPat[lp].add(ls);
                patDensity[lp] += ls.posDensity();
            }
            Integer[] patOrder = new Integer[numPats];
            for (int p = 0; p < numPats; p++) patOrder[p] = p;
            Arrays.sort(patOrder, (a, b) -> Double.compare(patDensity[b], patDensity[a]));
            for (int p : patOrder) {
                if (byPat[p] != null && !byPat[p].isEmpty()) {
                    slabs.add(new SlabState(graph, clusterLanes(byPat[p])));
                }
            }
        }

        int wCount = Math.min(threads, numTiles);
        ExecutorService auxPool = (wCount > 1) ? Executors.newFixedThreadPool(wCount - 1, r -> {
            Thread t = new Thread(r, "rings-slab-worker");
            t.setDaemon(true);
            return t;
        }) : null;
        SparseScratch[] sparseScratches = new SparseScratch[wCount]; // allocated lazily only up to active sparse workers

        // Shared adaptive hotTiles state for this slab group
        SharedFlyWireGraph.PackedTile[] hotTiles = null;
        long[] hotBits = new long[bitWords];
        int[] srcHitFreq = new int[nodes];
        int hotWindowCount = 0;
        long[] unionActiveBits = new long[bitWords];

        // Reusable per-worker L2 sum buffers (up to maxFuseK = min(4, fuseK) buffers per worker!)
        int maxFuse = Math.min(4, Math.max(1, fuseK));
        int sumBufLen = graph.tilePow2 << 5;
        double[][][] workerSumBufs = new double[wCount][maxFuse][];
        for (int w = 0; w < wCount; w++) {
            for (int k = 0; k < maxFuse; k++) {
                workerSumBufs[w][k] = new double[sumBufLen + (((w * 4 + k) & 7) << 4)];
            }
        }

        try {
            while (true) {
                // Step A: O(1) silent-tick fast-forward for all completely-silent lanes across all slabs
                for (SlabState slab : slabs) {
                    if (slab.curSlots == 0) continue;
                    int curP = slab.parity;
                    double[] curOut = slab.output[curP];
                    int[] curAct = slab.activePerm[curP];
                    long[] curBits = slab.activeBitsBuf[curP];
                    for (int c = 0; c < slab.curSlots; c++) {
                        if (slab.slotDone[c]) continue;
                        if (slab.slotActCnt[c] == 0 && slab.slotNonStimAwakeCnt[c] == 0) {
                            int skipped = fastForwardSilentLane(slab, c, curOut, curAct, curBits, hashObs, liveViz, acc);
                            if (skipped > 0) acc.skippedSteps.addAndGet(skipped);
                        }
                    }
                }

                // Step B1: Bulk-sleep any lane with actCnt == 0 && awakeCnt > 0
                List<int[]> bulkJobs = new ArrayList<>();
                for (int si = 0; si < slabs.size(); si++) {
                    SlabState slab = slabs.get(si);
                    for (int c = 0; c < slab.curSlots; c++) {
                        if (!slab.slotDone[c] && slab.slotActCnt[c] == 0 && slab.slotNonStimAwakeCnt[c] > 0) {
                            bulkJobs.add(new int[]{si, c});
                        }
                    }
                }
                if (!bulkJobs.isEmpty()) {
                    runBulkSleepJobs(slabs, bulkJobs, wCount, auxPool, hashObs, liveViz, acc);
                }

                // Step B2: Parallel exact outgoing-CSR sparse bursts across ALL sparse lanes of ALL slabs
                List<int[]> sparseJobs = new ArrayList<>();
                for (int si = 0; si < slabs.size(); si++) {
                    SlabState slab = slabs.get(si);
                    for (int c = 0; c < slab.curSlots; c++) {
                        if (!slab.slotDone[c]
                                && slab.slotActCnt[c] <= SPARSE_ACT_LIMIT
                                && slab.slotNonStimAwakeCnt[c] <= SPARSE_AWAKE_LIMIT) {
                            sparseJobs.add(new int[]{si, c});
                        }
                    }
                }
                if (!sparseJobs.isEmpty()) {
                    long spT0 = System.nanoTime();
                    runParallelSparseBursts(slabs, sparseJobs, wCount, auxPool, sparseScratches, hashObs, liveViz, acc);
                    acc.sparseNs.addAndGet(System.nanoTime() - spT0);
                    continue; // Re-evaluate silent skips & newly finished lanes before dense pass!
                }

                // Step C: Compact finished lanes out of slabs & drop empty slabs
                List<SlabState> activeSlabs = new ArrayList<>(slabs.size());
                for (SlabState slab : slabs) {
                    if (slab.curSlots > 0) {
                        slab.compactFinished(graph, ckBuilders);
                        if (slab.curSlots > 0 && slab.hasUnfinishedLanes()) {
                            activeSlabs.add(slab);
                        }
                    }
                }
                if (activeSlabs.isEmpty()) break;

                // Step D: Unified Shared-Edge Multi-Slab Dense Burst (1 Phaser barrier per step for ALL active slabs!)
                int nActSlabs = activeSlabs.size();
                SlabState[] denseArr = activeSlabs.toArray(new SlabState[nActSlabs]);
                int[][][] workerActCnts = new int[wCount][nActSlabs][32];
                int[][][] workerAwCnts = new int[wCount][nActSlabs][32];
                int[][][] workerNeed = new int[wCount][nActSlabs][2];
                long[] workerPushNs = new long[wCount];
                long[] workerNodeNs = new long[wCount];
                long[] workerBarNs = new long[wCount];
                long[] workerUpdates = new long[wCount];

                final SharedFlyWireGraph.PackedTile[][] hotRef = {hotTiles};
                final int[] hotWinRef = {hotWindowCount};
                final boolean[] useHotStep = {false};
                final boolean[] countSparseStep = {false};
                final boolean[] continueDense = {true};
                final int[] burstStep = {0};
                final PaddedAtomicInt workIdx = new PaddedAtomicInt();

                // Prepare step 0 of dense burst
                prepareDenseStep(denseArr, bitWords, unionActiveBits, hotRef[0], hotBits, srcHitFreq,
                        hotWinRef, useHotStep, countSparseStep, burstStep[0], acc);

                Phaser densePhaser = new Phaser(wCount) {
                    @Override
                    protected boolean onAdvance(int phaseNum, int registeredParties) {
                        if (registeredParties == 0) return true;
                        boolean checkedSparse = countSparseStep[0];
                        boolean stopBurst = false;
                        int stepDone = burstStep[0];
                        int totalSparseReady = 0;

                        for (int s = 0; s < nActSlabs; s++) {
                            SlabState sl = denseArr[s];
                            int nextP = 1 - sl.parity;
                            sl.parity = nextP;

                            for (int c = 0; c < sl.curSlots; c++) {
                                if (sl.slotDone[c]) continue;
                                int finishedT = sl.slotTick[c];
                                sl.sharedPhaseVec[c] = SharedFlyWireGraph.advance(sl.sharedPhaseVec[c], 0.0);
                                sl.slotTick[c] = finishedT + 1;

                                if (hashObs != null) {
                                    emitSlotStepHash(hashObs, sl.slotGlobalPat[c], finishedT, c, sl.slotOrigCh[c],
                                            sl.strideShift, sl.output[nextP], sl.phase, sl.sleepTick,
                                            sl.materialized, sl.sleeping, sl.sharedPhaseVec[c]);
                                }
                                if (liveViz != null) {
                                    liveViz.updatePatientStep(sl.slotGlobalPat[c], finishedT + 1);
                                    liveViz.addCompletedSteps(1);
                                    if (liveViz.isWatched(sl.slotGlobalPat[c], sl.slotOrigCh[c], finishedT + 1)) {
                                        liveViz.publishFromDense(sl.slotGlobalPat[c], sl.slotOrigCh[c],
                                                finishedT + 1, sl.slotTargetSteps[c], c, sl.strideShift,
                                                sl.output[nextP], sl.activePerm[nextP], graph.order, nodes);
                                    }
                                }
                                if (sl.slotTick[c] >= sl.slotTargetSteps[c]) {
                                    sl.slotDone[c] = true;
                                    stopBurst = true;
                                }
                            }

                            if (checkedSparse) {
                                for (int c = 0; c < sl.curSlots; c++) {
                                    if (sl.slotDone[c]) continue;
                                    int actTot = 0, awTot = 0;
                                    for (int w = 0; w < wCount; w++) {
                                        actTot += workerActCnts[w][s][c];
                                        awTot += workerAwCnts[w][s][c];
                                        workerActCnts[w][s][c] = 0;
                                        workerAwCnts[w][s][c] = 0;
                                    }
                                    sl.slotPrevActCnt[c] = sl.slotActCnt[c];
                                    sl.slotActCnt[c] = actTot;
                                    sl.slotNonStimAwakeCnt[c] = awTot;
                                    if (actTot <= SPARSE_ACT_LIMIT && awTot <= SPARSE_AWAKE_LIMIT) {
                                        totalSparseReady++;
                                    }
                                }
                            }
                            sl.refreshMasks();
                        }
                        if (checkedSparse && totalSparseReady >= Math.max(1, nActSlabs)) {
                            stopBurst = true;
                        }

                        acc.denseSteps.incrementAndGet();
                        burstStep[0] = stepDone + 1;

                        // Check if hotTiles needs rebuild at window boundary (MUST run even when burst ends at step 64!)
                        if (hotWinRef[0] >= HOT_WINDOW_STEPS) {
                            int hotSrcCnt = 0;
                            Arrays.fill(hotBits, 0L);
                            for (int p = 0; p < nodes; p++) {
                                if (srcHitFreq[p] > 0) {
                                    hotBits[p >>> 6] |= (1L << p);
                                    hotSrcCnt++;
                                    srcHitFreq[p] = 0;
                                }
                            }
                            hotWinRef[0] = 0;
                            if (hotSrcCnt > 0 && hotSrcCnt < (int) (nodes * 0.65)) {
                                SharedFlyWireGraph.PackedTile[] projected = new SharedFlyWireGraph.PackedTile[numTiles];
                                java.util.stream.IntStream.range(0, numTiles).parallel().forEach(t -> {
                                    projected[t] = graph.tiles[t].projectHot(hotBits);
                                });
                                hotRef[0] = projected;
                                acc.hotRebuilds.incrementAndGet();
                            } else {
                                hotRef[0] = null;
                            }
                        }

                        if (stopBurst || burstStep[0] >= MAX_DENSE_BURST) {
                            continueDense[0] = false;
                            return false;
                        }

                        prepareDenseStep(denseArr, bitWords, unionActiveBits, hotRef[0], hotBits, srcHitFreq,
                                hotWinRef, useHotStep, countSparseStep, burstStep[0], acc);
                        workIdx.value.set(0);
                        return false;
                    }
                };

                // Launch dense burst workers (wId = 0 runs on current thread, 1..wCount-1 on auxPool)
                final int effectiveFuse = maxFuse;
                final int tb = graph.tileBits;
                final int dm = graph.dstMask;
                Runnable[] tasks = new Runnable[wCount];
                for (int wid = 0; wid < wCount; wid++) {
                    final int wId = wid;
                    tasks[wid] = () -> {
                        double[][] mySums = workerSumBufs[wId];
                        int[][] myAct = workerActCnts[wId];
                        int[][] myAw = workerAwCnts[wId];
                        int[][] myNeed = workerNeed[wId];
                        long pNs = 0L, nNs = 0L, bNs = 0L, upd = 0L;

                        while (continueDense[0]) {
                            SharedFlyWireGraph.PackedTile[] curTiles = useHotStep[0] ? hotRef[0] : graph.tiles;
                            boolean cntSp = countSparseStep[0];
                            if (cntSp) {
                                for (int s = 0; s < nActSlabs; s++) {
                                    int lm = denseArr[s].liveSlotMask;
                                    myNeed[s][0] = lm;
                                    myNeed[s][1] = lm;
                                }
                            }

                            while (true) {
                                int tid = workIdx.value.getAndIncrement();
                                if (tid >= numTiles) break;
                                SharedFlyWireGraph.PackedTile tile = curTiles[tid];
                                int count = tile.count;
                                int first = tile.first;
                                int stimLocal = tile.stimLocal;
                                boolean packed = tile.edgePack != null;

                                // Tile-outer loop across all active slabs with edge fusion K = 4, 2, or 1!
                                int s = 0;
                                while (s < nActSlabs) {
                                    int ac0 = denseArr[s].activeCols;
                                    if (effectiveFuse >= 4 && packed && s + 3 < nActSlabs
                                            && denseArr[s].canFuseS5(ac0) && denseArr[s + 1].canFuseS5(ac0)
                                            && denseArr[s + 2].canFuseS5(ac0) && denseArr[s + 3].canFuseS5(ac0)) {
                                        SlabState s0 = denseArr[s], s1 = denseArr[s + 1];
                                        SlabState s2 = denseArr[s + 2], s3 = denseArr[s + 3];
                                        int p0 = s0.parity, p1 = s1.parity, p2 = s2.parity, p3 = s3.parity;
                                        long t0 = System.nanoTime();
                                        int anyMask = kernel.pushFused4xS5(
                                                tile.srcsPerm, tile.edgePtr, tile.edgePack, tile.dict, tb, dm, ac0,
                                                s0.activeBitsBuf[p0], s1.activeBitsBuf[p1],
                                                s2.activeBitsBuf[p2], s3.activeBitsBuf[p3],
                                                s0.output[p0], s1.output[p1], s2.output[p2], s3.output[p3],
                                                mySums[0], mySums[1], mySums[2], mySums[3], count);
                                        long t1 = System.nanoTime();
                                        pNs += (t1 - t0);
                                        for (int k = 0; k < 4; k++) {
                                            SlabState sk = denseArr[s + k];
                                            int pk = sk.parity, npk = 1 - pk;
                                            upd += kernel.processTileNodes(
                                                    ((anyMask >>> k) & 1) != 0, sk.tileHasCand[tid],
                                                    first, count, stimLocal, sk.curSlots, sk.liveSlotMask,
                                                    sk.strideShift, sk.activeCols, sk.scoringMask,
                                                    sk.slotDrive, sk.slotTick, sk.slotOrigCh, sk.slotScorer,
                                                    sk.sharedPhaseVec, mySums[k], sk.phase, sk.output[npk],
                                                    sk.sleepTick, sk.materialized, sk.sleeping,
                                                    sk.activePerm[npk], sk.activeBitsBuf[npk],
                                                    cntSp, myAct[s + k], myAw[s + k], myNeed[s + k]);
                                        }
                                        nNs += (System.nanoTime() - t1);
                                        s += 4;
                                    } else if (effectiveFuse >= 2 && packed && s + 1 < nActSlabs
                                            && denseArr[s].canFuseS5(ac0) && denseArr[s + 1].canFuseS5(ac0)) {
                                        SlabState s0 = denseArr[s], s1 = denseArr[s + 1];
                                        int p0 = s0.parity, p1 = s1.parity;
                                        long t0 = System.nanoTime();
                                        int anyMask = kernel.pushFused2xS5(
                                                tile.srcsPerm, tile.edgePtr, tile.edgePack, tile.dict, tb, dm, ac0,
                                                s0.activeBitsBuf[p0], s1.activeBitsBuf[p1],
                                                s0.output[p0], s1.output[p1],
                                                mySums[0], mySums[1], count);
                                        long t1 = System.nanoTime();
                                        pNs += (t1 - t0);
                                        for (int k = 0; k < 2; k++) {
                                            SlabState sk = denseArr[s + k];
                                            int pk = sk.parity, npk = 1 - pk;
                                            upd += kernel.processTileNodes(
                                                    ((anyMask >>> k) & 1) != 0, sk.tileHasCand[tid],
                                                    first, count, stimLocal, sk.curSlots, sk.liveSlotMask,
                                                    sk.strideShift, sk.activeCols, sk.scoringMask,
                                                    sk.slotDrive, sk.slotTick, sk.slotOrigCh, sk.slotScorer,
                                                    sk.sharedPhaseVec, mySums[k], sk.phase, sk.output[npk],
                                                    sk.sleepTick, sk.materialized, sk.sleeping,
                                                    sk.activePerm[npk], sk.activeBitsBuf[npk],
                                                    cntSp, myAct[s + k], myAw[s + k], myNeed[s + k]);
                                        }
                                        nNs += (System.nanoTime() - t1);
                                        s += 2;
                                    } else {
                                        SlabState sk = denseArr[s];
                                        int pk = sk.parity, npk = 1 - pk;
                                        long t0 = System.nanoTime();
                                        boolean any;
                                        if (packed) {
                                            any = kernel.pushTilePacked(
                                                    tile.srcsPerm, tile.edgePtr, tile.edgePack, tile.dict, tb, dm,
                                                    sk.activeBitsBuf[pk], sk.activePerm[pk], sk.output[pk],
                                                    mySums[0], count, sk.strideShift, sk.activeCols);
                                        } else {
                                            any = kernel.pushTileUnpacked(
                                                    tile.srcsPerm, tile.edgePtr, tile.targets, tile.weights, dm,
                                                    sk.activeBitsBuf[pk], sk.activePerm[pk], sk.output[pk],
                                                    mySums[0], count, sk.strideShift, sk.activeCols);
                                        }
                                        long t1 = System.nanoTime();
                                        pNs += (t1 - t0);
                                        upd += kernel.processTileNodes(
                                                any, sk.tileHasCand[tid],
                                                first, count, stimLocal, sk.curSlots, sk.liveSlotMask,
                                                sk.strideShift, sk.activeCols, sk.scoringMask,
                                                sk.slotDrive, sk.slotTick, sk.slotOrigCh, sk.slotScorer,
                                                sk.sharedPhaseVec, mySums[0], sk.phase, sk.output[npk],
                                                sk.sleepTick, sk.materialized, sk.sleeping,
                                                sk.activePerm[npk], sk.activeBitsBuf[npk],
                                                cntSp, myAct[s], myAw[s], myNeed[s]);
                                        nNs += (System.nanoTime() - t1);
                                        s++;
                                    }
                                }
                            }

                            long tb0 = System.nanoTime();
                            densePhaser.arriveAndAwaitAdvance();
                            bNs += (System.nanoTime() - tb0);
                        }
                        workerPushNs[wId] = pNs;
                        workerNodeNs[wId] = nNs;
                        workerBarNs[wId] = bNs;
                        workerUpdates[wId] = upd;
                    };
                }

                if (wCount == 1) {
                    tasks[0].run();
                } else {
                    List<Future<?>> futs = new ArrayList<>(wCount - 1);
                    for (int w = 1; w < wCount; w++) futs.add(auxPool.submit(tasks[w]));
                    tasks[0].run();
                    for (Future<?> f : futs) {
                        try { f.get(); }
                        catch (InterruptedException ie) { Thread.currentThread().interrupt(); throw new RuntimeException(ie); }
                        catch (ExecutionException ee) {
                            Throwable cause = ee.getCause();
                            if (cause instanceof RuntimeException re) throw re;
                            throw new RuntimeException(cause);
                        }
                    }
                }
                hotTiles = hotRef[0];
                hotWindowCount = hotWinRef[0];
                for (int w = 0; w < wCount; w++) {
                    acc.pushNs.addAndGet(workerPushNs[w]);
                    acc.nodeNs.addAndGet(workerNodeNs[w]);
                    acc.barrierNs.addAndGet(workerBarNs[w]);
                    acc.laneUpdates.addAndGet(workerUpdates[w]);
                }
            }
        } finally {
            if (auxPool != null) auxPool.shutdownNow();
        }

        if (ckBuilders == null) return null;
        CheckpointIO.PatientCheckpoint[] result = new CheckpointIO.PatientCheckpoint[numPats];
        for (int p = 0; p < numPats; p++) result[p] = ckBuilders[p].build();
        return result;
    }

    private void prepareDenseStep(SlabState[] denseArr, int bitWords, long[] unionActiveBits,
                                  SharedFlyWireGraph.PackedTile[] hotTiles, long[] hotBits, int[] srcHitFreq,
                                  int[] hotWinRef, boolean[] useHotStep, boolean[] countSparseStep,
                                  int burstStep, TelemetryAccum acc) {
        Arrays.fill(unionActiveBits, 0L);
        for (SlabState sl : denseArr) {
            long[] ab = sl.activeBitsBuf[sl.parity];
            for (int w = 0; w < bitWords; w++) unionActiveBits[w] |= ab[w];
        }
        // Track source hit frequency for hotTiles
        for (int w = 0; w < bitWords; w++) {
            long bits = unionActiveBits[w];
            while (bits != 0L) {
                int b = Long.numberOfTrailingZeros(bits);
                int idx = (w << 6) + b;
                if (idx < graph.nodes) srcHitFreq[idx]++;
                bits &= bits - 1;
            }
        }
        hotWinRef[0]++;

        boolean hotOk = false;
        if (hotTiles != null) {
            hotOk = true;
            for (int w = 0; w < bitWords; w++) {
                if ((unionActiveBits[w] & ~hotBits[w]) != 0L) {
                    hotOk = false;
                    break;
                }
            }
            if (hotOk) acc.hotHits.incrementAndGet();
            else acc.hotMisses.incrementAndGet();
        }
        useHotStep[0] = hotOk;
        countSparseStep[0] = ((burstStep + 1) % SPARSE_CHECK_PERIOD == 0);
    }

    /** Clusters lanes across the batch by positive-drive density + Jaccard co-activity for SIMD packing. */
    private static List<LaneSpec> clusterLanes(List<LaneSpec> lanes) {
        int m = lanes.size();
        if (m <= 4) return lanes;
        // Sort descending by positive drive density so high-activity and low-activity lanes group together!
        List<LaneSpec> sorted = new ArrayList<>(lanes);
        sorted.sort((a, b) -> Double.compare(b.posDensity(), a.posDensity()));
        if (m <= 32) {
            // Within <= 32 lanes (single patient), use Jaccard greedy chain just like eeg-cpu-opt
            int sampleStep = Math.max(1, sorted.get(0).targetSteps() / 500);
            int maxT = 0;
            for (LaneSpec ls : sorted) if (ls.targetSteps() > maxT) maxT = ls.targetSteps();
            int nSamples = (maxT + sampleStep - 1) / sampleStep;
            int[][] co = new int[m][m];
            int[] posCnt = new int[m];
            for (int s = 0; s < nSamples; s++) {
                int t = s * sampleStep;
                int mask = 0;
                for (int i = 0; i < m; i++) {
                    LaneSpec ls = sorted.get(i);
                    if (t < ls.targetSteps() && ls.driveOrig()[t * CHANNELS + ls.origCh()] > 0.0) mask |= (1 << i);
                }
                int aBits = mask;
                while (aBits != 0) {
                    int a = Integer.numberOfTrailingZeros(aBits);
                    aBits &= aBits - 1;
                    posCnt[a]++;
                    int bBits = aBits;
                    while (bBits != 0) {
                        int b = Integer.numberOfTrailingZeros(bBits);
                        bBits &= bBits - 1;
                        co[a][b]++;
                        co[b][a]++;
                    }
                }
            }
            boolean[] used = new boolean[m];
            List<LaneSpec> out = new ArrayList<>(m);
            int cur = 0;
            out.add(sorted.get(0));
            used[0] = true;
            for (int k = 1; k < m; k++) {
                int best = -1;
                double bestSim = -1.0;
                for (int i = 0; i < m; i++) {
                    if (used[i]) continue;
                    int union = posCnt[cur] + posCnt[i] - co[cur][i];
                    double sim = union > 0 ? (double) co[cur][i] / union : 0.0;
                    if (sim > bestSim) { bestSim = sim; best = i; }
                }
                out.add(sorted.get(best));
                used[best] = true;
                cur = best;
            }
            return out;
        }
        return sorted;
    }

    /** O(1) exact silent-tick fast-forward when actCnt == 0 and nonStimAwakeCnt == 0. */
    private int fastForwardSilentLane(SlabState slab, int slot, double[] curOut, int[] curAct, long[] curBits,
                                      ChannelStepHashObserver hashObs, LiveVizHub liveViz, TelemetryAccum acc) {
        int bit = 1 << slot;
        int stimPerm = graph.stimPerm;
        int stimPi = (stimPerm << slab.strideShift) + slot;
        int origC = slab.slotOrigCh[slot];
        int target = slab.slotTargetSteps[slot];
        int warmup = slab.slotWarmup[slot];
        double[] drv = slab.slotDrive[slot];
        PatientScorer sc = slab.slotScorer[slot];
        int stimCand = sc.permToCand[stimPerm];
        int skipped = 0;

        while (slab.slotTick[slot] < target) {
            int t = slab.slotTick[slot];
            double sh = slab.sharedPhaseVec[slot];
            double u = drv[t * CHANNELS + origC];
            double v = 0.0;
            if ((slab.materialized[stimPerm] & bit) == 0) {
                if (u != 0.0) {
                    slab.materialized[stimPerm] |= bit;
                    acc.laneUpdates.incrementAndGet();
                    double a = SharedFlyWireGraph.advance(sh, u);
                    slab.phase[stimPi] = a;
                    v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
                    if (t >= warmup && stimCand >= 0) sc.score(stimCand, origC, t, v);
                }
            } else if (u == 0.0) {
                if ((slab.sleeping[stimPerm] & bit) == 0) {
                    slab.sleeping[stimPerm] |= bit;
                    slab.sleepTick[stimPi] = t;
                    if (t >= warmup && stimCand >= 0) sc.resetStreak(stimCand, origC);
                }
            } else {
                acc.laneUpdates.incrementAndGet();
                double prev = ((slab.sleeping[stimPerm] & bit) != 0)
                        ? SharedFlyWireGraph.advanceZero(slab.phase[stimPi], t - slab.sleepTick[stimPi])
                        : slab.phase[stimPi];
                slab.sleeping[stimPerm] &= ~bit;
                double a = SharedFlyWireGraph.advance(prev, u);
                slab.phase[stimPi] = a;
                v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
                if (t >= warmup && stimCand >= 0) sc.score(stimCand, origC, t, v);
            }

            slab.sharedPhaseVec[slot] = SharedFlyWireGraph.advance(sh, 0.0);
            slab.slotTick[slot] = t + 1;
            skipped++;

            if (v > 0.0) {
                curOut[stimPi] = v;
                curAct[stimPerm] |= bit;
                curBits[stimPerm >>> 6] |= (1L << stimPerm);
                slab.slotActCnt[slot] = 1;
                if (hashObs != null) {
                    emitSlotStepHash(hashObs, slab.slotGlobalPat[slot], t, slot, origC, slab.strideShift,
                            curOut, slab.phase, slab.sleepTick, slab.materialized, slab.sleeping, slab.sharedPhaseVec[slot]);
                }
                if (liveViz != null) {
                    liveViz.updatePatientStep(slab.slotGlobalPat[slot], t + 1);
                    liveViz.addCompletedSteps(1);
                    if (liveViz.isWatched(slab.slotGlobalPat[slot], origC, t + 1)) {
                        liveViz.publishFromSparse(slab.slotGlobalPat[slot], origC, t + 1, target,
                                new int[]{graph.stimulus}, new double[]{v}, 1);
                    }
                }
                break;
            } else {
                if (hashObs != null) {
                    emitSlotStepHash(hashObs, slab.slotGlobalPat[slot], t, slot, origC, slab.strideShift,
                            curOut, slab.phase, slab.sleepTick, slab.materialized, slab.sleeping, slab.sharedPhaseVec[slot]);
                }
                if (liveViz != null) {
                    liveViz.updatePatientStep(slab.slotGlobalPat[slot], t + 1);
                    liveViz.addCompletedSteps(1);
                }
            }
        }
        if (slab.slotTick[slot] >= target) slab.slotDone[slot] = true;
        return skipped;
    }

    /** Bulk-sleeps non-stim awake nodes for zero-active lanes and advances stimulus 1 tick. */
    private void runBulkSleepJobs(List<SlabState> slabs, List<int[]> bulkJobs, int wCount, ExecutorService auxPool,
                                  ChannelStepHashObserver hashObs, LiveVizHub liveViz, TelemetryAccum acc) {
        int stimPerm = graph.stimPerm;
        int nodes = graph.nodes;
        for (int[] pair : bulkJobs) {
            SlabState slab = slabs.get(pair[0]);
            int slot = pair[1];
            int bit = 1 << slot;
            int origC = slab.slotOrigCh[slot];
            int t = slab.slotTick[slot];
            int warmup = slab.slotWarmup[slot];
            int target = slab.slotTargetSteps[slot];
            PatientScorer sc = slab.slotScorer[slot];
            int sh = slab.strideShift;
            int curP = slab.parity;
            double[] curOut = slab.output[curP];
            int[] curAct = slab.activePerm[curP];
            long[] curBits = slab.activeBitsBuf[curP];

            // Put all awake non-stim nodes to sleep at tick t
            for (int perm = 0; perm < nodes; perm++) {
                if (perm == stimPerm) continue;
                if ((slab.materialized[perm] & bit) != 0 && (slab.sleeping[perm] & bit) == 0) {
                    slab.sleeping[perm] |= bit;
                    slab.sleepTick[(perm << sh) + slot] = t;
                    if (t >= warmup) {
                        int ci = sc.permToCand[perm];
                        if (ci >= 0) sc.resetStreak(ci, origC);
                    }
                }
            }
            slab.slotNonStimAwakeCnt[slot] = 0;

            // Advance stimulus 1 tick
            int stimPi = (stimPerm << sh) + slot;
            double u = slab.slotDrive[slot][t * CHANNELS + origC];
            double v = 0.0;
            int stimCand = sc.permToCand[stimPerm];
            if ((slab.materialized[stimPerm] & bit) == 0) {
                if (u != 0.0) {
                    slab.materialized[stimPerm] |= bit;
                    acc.laneUpdates.incrementAndGet();
                    double a = SharedFlyWireGraph.advance(slab.sharedPhaseVec[slot], u);
                    slab.phase[stimPi] = a;
                    v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
                    if (t >= warmup && stimCand >= 0) sc.score(stimCand, origC, t, v);
                }
            } else if (u == 0.0) {
                if ((slab.sleeping[stimPerm] & bit) == 0) {
                    slab.sleeping[stimPerm] |= bit;
                    slab.sleepTick[stimPi] = t;
                    if (t >= warmup && stimCand >= 0) sc.resetStreak(stimCand, origC);
                }
            } else {
                acc.laneUpdates.incrementAndGet();
                double prev = ((slab.sleeping[stimPerm] & bit) != 0)
                        ? SharedFlyWireGraph.advanceZero(slab.phase[stimPi], t - slab.sleepTick[stimPi])
                        : slab.phase[stimPi];
                slab.sleeping[stimPerm] &= ~bit;
                double a = SharedFlyWireGraph.advance(prev, u);
                slab.phase[stimPi] = a;
                v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
                if (t >= warmup && stimCand >= 0) sc.score(stimCand, origC, t, v);
            }
            slab.sharedPhaseVec[slot] = SharedFlyWireGraph.advance(slab.sharedPhaseVec[slot], 0.0);
            slab.slotTick[slot] = t + 1;
            if (v > 0.0) {
                curOut[stimPi] = v;
                curAct[stimPerm] |= bit;
                curBits[stimPerm >>> 6] |= (1L << stimPerm);
                slab.slotActCnt[slot] = 1;
            }
            if (slab.slotTick[slot] >= target) slab.slotDone[slot] = true;
            acc.skippedSteps.incrementAndGet();

            if (hashObs != null) {
                emitSlotStepHash(hashObs, slab.slotGlobalPat[slot], t, slot, origC, sh,
                        curOut, slab.phase, slab.sleepTick, slab.materialized, slab.sleeping, slab.sharedPhaseVec[slot]);
            }
            if (liveViz != null) {
                liveViz.updatePatientStep(slab.slotGlobalPat[slot], t + 1);
                liveViz.addCompletedSteps(1);
            }
        }
    }

    /** Executes sparse bursts in parallel across all eligible sparse lanes across all slabs, then commits race-free. */
    private void runParallelSparseBursts(List<SlabState> slabs, List<int[]> sparseJobs, int wCount,
                                         ExecutorService auxPool, SparseScratch[] scratches,
                                         ChannelStepHashObserver hashObs, LiveVizHub liveViz, TelemetryAccum acc) {
        int nJobs = sparseJobs.size();
        SparseBurstResult[] results = new SparseBurstResult[nJobs];
        int[][] prevActPerms = new int[nJobs][];

        // Extract initial active & awake lists for each sparse job (read-only on slabs)
        for (int j = 0; j < nJobs; j++) {
            SlabState slab = slabs.get(sparseJobs.get(j)[0]);
            int slot = sparseJobs.get(j)[1];
            int bit = 1 << slot;
            int sh = slab.strideShift;
            int curP = slab.parity;
            double[] curOut = slab.output[curP];
            int[] curAct = slab.activePerm[curP];
            SparseBurstResult res = new SparseBurstResult();
            int aCnt = 0, awCnt = 0;
            int[] pAct = new int[Math.max(16, slab.slotActCnt[slot])];
            for (int perm = 0; perm < graph.nodes; perm++) {
                if ((curAct[perm] & bit) != 0) {
                    double v = curOut[(perm << sh) + slot];
                    if (v != 0.0) {
                        res.ensureAct(aCnt + 1);
                        res.actOrig[aCnt] = graph.order[perm];
                        res.actVal[aCnt] = v;
                        if (aCnt == pAct.length) pAct = Arrays.copyOf(pAct, pAct.length << 1);
                        pAct[aCnt] = perm;
                        aCnt++;
                    }
                }
                if (perm != graph.stimPerm && (slab.materialized[perm] & bit) != 0 && (slab.sleeping[perm] & bit) == 0) {
                    res.ensureAwake(awCnt + 1);
                    res.awakeOrig[awCnt++] = graph.order[perm];
                }
            }
            res.actCnt = aCnt;
            res.awakeCnt = awCnt;
            results[j] = res;
            prevActPerms[j] = Arrays.copyOf(pAct, aCnt);
        }

        // Run sparse bursts in parallel across worker threads (100% disjoint per lane!)
        int workers = Math.min(wCount, nJobs);
        for (int w = 0; w < workers; w++) {
            if (scratches[w] == null) scratches[w] = new SparseScratch(graph.nodes);
        }
        AtomicInteger nextJob = new AtomicInteger(0);
        if (workers == 1) {
            for (int j = 0; j < nJobs; j++) {
                SlabState slab = slabs.get(sparseJobs.get(j)[0]);
                int slot = sparseJobs.get(j)[1];
                runOneSparseBurst(slab, slot, scratches[0], results[j], hashObs, liveViz);
            }
        } else {
            List<Future<?>> futs = new ArrayList<>(workers - 1);
            for (int w = 1; w < workers; w++) {
                final SparseScratch scr = scratches[w];
                futs.add(auxPool.submit(() -> {
                    while (true) {
                        int j = nextJob.getAndIncrement();
                        if (j >= nJobs) break;
                        SlabState slab = slabs.get(sparseJobs.get(j)[0]);
                        int slot = sparseJobs.get(j)[1];
                        runOneSparseBurst(slab, slot, scr, results[j], hashObs, liveViz);
                    }
                }));
            }
            while (true) {
                int j = nextJob.getAndIncrement();
                if (j >= nJobs) break;
                SlabState slab = slabs.get(sparseJobs.get(j)[0]);
                int slot = sparseJobs.get(j)[1];
                runOneSparseBurst(slab, slot, scratches[0], results[j], hashObs, liveViz);
            }
            for (Future<?> f : futs) {
                try { f.get(); }
                catch (InterruptedException ie) { Thread.currentThread().interrupt(); throw new RuntimeException(ie); }
                catch (ExecutionException ee) {
                    Throwable cause = ee.getCause();
                    if (cause instanceof RuntimeException re) throw re;
                    throw new RuntimeException(cause);
                }
            }
        }

        // Commit sparse burst results back into slabs cleanly (race-free!)
        boolean[] slabTouched = new boolean[slabs.size()];
        for (int j = 0; j < nJobs; j++) {
            int si = sparseJobs.get(j)[0];
            int slot = sparseJobs.get(j)[1];
            SlabState slab = slabs.get(si);
            SparseBurstResult res = results[j];
            int bit = 1 << slot;
            int invBit = ~bit;
            int sh = slab.strideShift;
            int curP = slab.parity;
            double[] curOut = slab.output[curP];
            int[] curAct = slab.activePerm[curP];

            // Clear previously active entries for this slot
            for (int perm : prevActPerms[j]) {
                curOut[(perm << sh) + slot] = 0.0;
                curAct[perm] &= invBit;
            }
            // Apply mutated materialized/sleeping states
            for (int i = 0; i < res.mutCnt; i++) {
                int perm = res.mutPerm[i];
                byte st = res.mutState[i];
                if (st == 1) {
                    slab.materialized[perm] |= bit;
                    slab.sleeping[perm] &= invBit;
                } else if (st == 2) {
                    slab.materialized[perm] |= bit;
                    slab.sleeping[perm] |= bit;
                }
            }
            // Write new active entries
            for (int i = 0; i < res.actCnt; i++) {
                int perm = graph.invOrder[res.actOrig[i]];
                curOut[(perm << sh) + slot] = res.actVal[i];
                curAct[perm] |= bit;
            }
            slab.slotTick[slot] = res.finalTick;
            slab.sharedPhaseVec[slot] = res.finalSharedPhase;
            slab.slotActCnt[slot] = res.actCnt;
            slab.slotNonStimAwakeCnt[slot] = res.awakeCnt;
            slab.slotDone[slot] = res.done;
            acc.laneUpdates.addAndGet(res.laneUpdates);
            acc.sparseSteps.addAndGet(res.stepsRun);
            slabTouched[si] = true;
        }

        // Rebuild activeBitsBuf[parity] for touched slabs
        for (int si = 0; si < slabs.size(); si++) {
            if (!slabTouched[si]) continue;
            SlabState slab = slabs.get(si);
            int curP = slab.parity;
            int[] curAct = slab.activePerm[curP];
            long[] bits = slab.activeBitsBuf[curP];
            for (int w = 0; w < slab.bitWords; w++) {
                int base = w << 6;
                int lim = Math.min(base + 64, graph.nodes);
                long word = 0L;
                for (int i = base; i < lim; i++) {
                    if (curAct[i] != 0) word |= (1L << (i - base));
                }
                bits[w] = word;
            }
            slab.refreshMasks();
        }
    }

    /** Exact outgoing-CSR sparse burst for one lane (slot) inside a slab. */
    private void runOneSparseBurst(SlabState slab, int slot, SparseScratch scr, SparseBurstResult res,
                                   ChannelStepHashObserver hashObs, LiveVizHub liveViz) {
        final int origC = slab.slotOrigCh[slot];
        final int globalPat = slab.slotGlobalPat[slot];
        final int target = slab.slotTargetSteps[slot];
        final int warmup = slab.slotWarmup[slot];
        final double[] drv = slab.slotDrive[slot];
        final PatientScorer sc = slab.slotScorer[slot];
        final int[] p2c = sc.permToCand;
        final int sh = slab.strideShift;
        final int bit = 1 << slot;
        final int stimulus = graph.stimulus;
        final int[] invOrder = graph.invOrder;
        final int[] outRow = graph.outRow;
        final int[] outDst = graph.outDst;
        final double[] outW = graph.outW;
        final double[] phase = slab.phase;
        final int[] sleepTick = slab.sleepTick;
        final int[] materialized = slab.materialized;
        final int[] sleeping = slab.sleeping;

        double[] sumArr = scr.sum;
        int[] sumStampArr = scr.sumStampArr;
        int[] evalStampArr = scr.evalStampArr;
        int[] touched = scr.touched;
        int[] evalList = scr.evalList;
        int[] mutStampArr = scr.mutStampArr;
        byte[] localState = scr.localState;
        int[] mutList = scr.mutList;

        int burstStamp = ++scr.mutStamp;
        if (burstStamp == Integer.MAX_VALUE) { Arrays.fill(mutStampArr, 0); burstStamp = scr.mutStamp = 1; }
        int mutCnt = 0;

        int[] actOrig = res.actOrig;
        double[] actVal = res.actVal;
        int actCnt = res.actCnt;
        int[] awakeOrig = res.awakeOrig;
        int awakeCnt = res.awakeCnt;
        int[] nextActOrig = new int[Math.max(64, actCnt * 2)];
        double[] nextActVal = new double[nextActOrig.length];
        int[] nextAwakeOrig = new int[Math.max(64, awakeCnt * 2)];

        int t = slab.slotTick[slot];
        double shPhase = slab.sharedPhaseVec[slot];
        long laneUpdates = 0L;
        int stepsRun = 0;

        while (t < target && actCnt <= SPARSE_ACT_LIMIT && awakeCnt <= SPARSE_AWAKE_LIMIT) {
            if (actCnt == 0 && awakeCnt == 0) {
                // O(1) inline silent skip inside sparse burst!
                double u = drv[t * CHANNELS + origC];
                int stimPerm = graph.stimPerm;
                int pi = (stimPerm << sh) + slot;
                byte st = (mutStampArr[stimPerm] == burstStamp) ? localState[stimPerm]
                        : ((materialized[stimPerm] & bit) == 0 ? (byte) 0 : (((sleeping[stimPerm] & bit) != 0) ? (byte) 2 : (byte) 1));
                double v = 0.0;
                int ci = p2c[stimPerm];
                if (st == 0) {
                    if (u != 0.0) {
                        if (mutStampArr[stimPerm] != burstStamp) {
                            mutStampArr[stimPerm] = burstStamp;
                            if (mutCnt == mutList.length) mutList = Arrays.copyOf(mutList, mutList.length << 1);
                            mutList[mutCnt++] = stimPerm;
                        }
                        localState[stimPerm] = 1;
                        laneUpdates++;
                        double a = SharedFlyWireGraph.advance(shPhase, u);
                        phase[pi] = a;
                        v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
                        if (t >= warmup && ci >= 0) sc.score(ci, origC, t, v);
                    }
                } else if (u == 0.0) {
                    if (st == 1) {
                        if (mutStampArr[stimPerm] != burstStamp) {
                            mutStampArr[stimPerm] = burstStamp;
                            if (mutCnt == mutList.length) mutList = Arrays.copyOf(mutList, mutList.length << 1);
                            mutList[mutCnt++] = stimPerm;
                        }
                        localState[stimPerm] = 2;
                        sleepTick[pi] = t;
                        if (t >= warmup && ci >= 0) sc.resetStreak(ci, origC);
                    }
                } else {
                    laneUpdates++;
                    double prev;
                    if (st == 2) {
                        if (mutStampArr[stimPerm] != burstStamp) {
                            mutStampArr[stimPerm] = burstStamp;
                            if (mutCnt == mutList.length) mutList = Arrays.copyOf(mutList, mutList.length << 1);
                            mutList[mutCnt++] = stimPerm;
                        }
                        localState[stimPerm] = 1;
                        prev = SharedFlyWireGraph.advanceZero(phase[pi], t - sleepTick[pi]);
                    } else {
                        prev = phase[pi];
                    }
                    double a = SharedFlyWireGraph.advance(prev, u);
                    phase[pi] = a;
                    v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
                    if (t >= warmup && ci >= 0) sc.score(ci, origC, t, v);
                }
                if (v > 0.0) {
                    if (actOrig.length < 1) { actOrig = new int[16]; actVal = new double[16]; }
                    actOrig[0] = stimulus;
                    actVal[0] = v;
                    actCnt = 1;
                }
                shPhase = SharedFlyWireGraph.advance(shPhase, 0.0);
                if (hashObs != null) {
                    emitSparseBurstStepHash(hashObs, globalPat, t, slot, origC, sh, actOrig, actVal, actCnt,
                            phase, sleepTick, materialized, sleeping, mutStampArr, localState, burstStamp, shPhase);
                }
                if (liveViz != null) {
                    liveViz.updatePatientStep(globalPat, t + 1);
                    liveViz.addCompletedSteps(1);
                    if (actCnt > 0 && liveViz.isWatched(globalPat, origC, t + 1)) {
                        liveViz.publishFromSparse(globalPat, origC, t + 1, target, actOrig, actVal, actCnt);
                    }
                }
                t++;
                stepsRun++;
                continue;
            }

            // Sort active sources by original node ID so outgoing-CSR accumulation matches exact CSR incoming order!
            if (actCnt > 1) sortActByOrig(actOrig, actVal, actCnt);

            int sStamp = ++scr.sumStamp;
            if (sStamp == Integer.MAX_VALUE) { Arrays.fill(sumStampArr, 0); sStamp = scr.sumStamp = 1; }
            int touchedCnt = 0;
            for (int i = 0; i < actCnt; i++) {
                int src = actOrig[i];
                double o = actVal[i];
                for (int e = outRow[src], e1 = outRow[src + 1]; e < e1; e++) {
                    int dst = outDst[e];
                    double prod = outW[e] * o;
                    if (sumStampArr[dst] != sStamp) {
                        sumStampArr[dst] = sStamp;
                        sumArr[dst] = prod;
                        if (touchedCnt == touched.length) touched = Arrays.copyOf(touched, touched.length << 1);
                        touched[touchedCnt++] = dst;
                    } else {
                        sumArr[dst] += prod;
                    }
                }
            }

            int eStamp = ++scr.evalStamp;
            if (eStamp == Integer.MAX_VALUE) { Arrays.fill(evalStampArr, 0); eStamp = scr.evalStamp = 1; }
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
                int pi = (permN << sh) + slot;
                double s = (sumStampArr[origN] == sStamp) ? sumArr[origN] : 0.0;
                double u = (origN == stimulus ? drv[t * CHANNELS + origC] : 0.0) + 0.4 * s;

                byte st;
                if (mutStampArr[permN] == burstStamp) {
                    st = localState[permN];
                } else {
                    int lm = materialized[permN];
                    if ((lm & bit) == 0) st = 0;
                    else st = (byte) (((sleeping[permN] & bit) != 0) ? 2 : 1);
                }

                int ci = p2c[permN];
                if (st == 0) {
                    if (u == 0.0) continue;
                    if (mutStampArr[permN] != burstStamp) {
                        mutStampArr[permN] = burstStamp;
                        if (mutCnt == mutList.length) mutList = Arrays.copyOf(mutList, mutList.length << 1);
                        mutList[mutCnt++] = permN;
                    }
                    localState[permN] = 1;
                    laneUpdates++;
                    double a = SharedFlyWireGraph.advance(shPhase, u);
                    phase[pi] = a;
                    double v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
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
                    if (scoring && ci >= 0) sc.score(ci, origC, t, v);
                } else if (u == 0.0) {
                    if (st == 1) {
                        if (mutStampArr[permN] != burstStamp) {
                            mutStampArr[permN] = burstStamp;
                            if (mutCnt == mutList.length) mutList = Arrays.copyOf(mutList, mutList.length << 1);
                            mutList[mutCnt++] = permN;
                        }
                        localState[permN] = 2;
                        sleepTick[pi] = t;
                        if (scoring && ci >= 0) sc.resetStreak(ci, origC);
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
                        prev = SharedFlyWireGraph.advanceZero(phase[pi], t - sleepTick[pi]);
                    } else {
                        prev = phase[pi];
                    }
                    double a = SharedFlyWireGraph.advance(prev, u);
                    phase[pi] = a;
                    double v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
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
                    if (scoring && ci >= 0) sc.score(ci, origC, t, v);
                }
            }

            shPhase = SharedFlyWireGraph.advance(shPhase, 0.0);
            int[] tAO = actOrig; actOrig = nextActOrig; nextActOrig = tAO;
            double[] tAV = actVal; actVal = nextActVal; nextActVal = tAV;
            int[] tAW = awakeOrig; awakeOrig = nextAwakeOrig; nextAwakeOrig = tAW;
            actCnt = nAct;
            awakeCnt = nAwake;

            if (hashObs != null) {
                emitSparseBurstStepHash(hashObs, globalPat, t, slot, origC, sh, actOrig, actVal, actCnt,
                        phase, sleepTick, materialized, sleeping, mutStampArr, localState, burstStamp, shPhase);
            }
            if (liveViz != null) {
                liveViz.updatePatientStep(globalPat, t + 1);
                liveViz.addCompletedSteps(1);
                if (liveViz.isWatched(globalPat, origC, t + 1)) {
                    liveViz.publishFromSparse(globalPat, origC, t + 1, target, actOrig, actVal, actCnt);
                }
            }
            t++;
            stepsRun++;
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
        res.stepsRun = stepsRun;
        res.done = (t >= target);
    }

    /** Insertion/quicksort pairing actOrig and actVal in strictly ascending orig node order. */
    private static void sortActByOrig(int[] orig, double[] val, int n) {
        if (n <= 32) {
            for (int i = 1; i < n; i++) {
                int ko = orig[i];
                double kv = val[i];
                int j = i - 1;
                while (j >= 0 && orig[j] > ko) {
                    orig[j + 1] = orig[j];
                    val[j + 1] = val[j];
                    j--;
                }
                orig[j + 1] = ko;
                val[j + 1] = kv;
            }
            return;
        }
        quickSortAct(orig, val, 0, n - 1);
    }

    private static void quickSortAct(int[] orig, double[] val, int lo, int hi) {
        if (hi - lo <= 16) {
            for (int i = lo + 1; i <= hi; i++) {
                int ko = orig[i];
                double kv = val[i];
                int j = i - 1;
                while (j >= lo && orig[j] > ko) {
                    orig[j + 1] = orig[j];
                    val[j + 1] = val[j];
                    j--;
                }
                orig[j + 1] = ko;
                val[j + 1] = kv;
            }
            return;
        }
        int pivot = orig[(lo + hi) >>> 1];
        int i = lo, j = hi;
        while (i <= j) {
            while (orig[i] < pivot) i++;
            while (orig[j] > pivot) j--;
            if (i <= j) {
                int to = orig[i]; orig[i] = orig[j]; orig[j] = to;
                double tv = val[i]; val[i] = val[j]; val[j] = tv;
                i++; j--;
            }
        }
        if (lo < j) quickSortAct(orig, val, lo, j);
        if (i < hi) quickSortAct(orig, val, i, hi);
    }

    // =========================================================================
    // SMALL / UNSORTED GRAPH EXACT REFERENCE CSR FALLBACK
    // =========================================================================

    private void runFallbackAll(PatientJob[] jobs, PatientScorer[] scorers, RunConfig config,
                                CheckpointIO.PatientCheckpoint[] finalCkpts,
                                double[] patComputeSecs, TelemetryAccum acc) {
        int nodes = graph.nodes;
        int[] row = graph.row;
        int[] pre = graph.pre;
        double[] weights = graph.weights;
        int stim = graph.stimulus;
        ChannelStepHashObserver hashObs = config.hashObserver();
        LiveVizHub liveViz = config.liveViz();

        for (int p = 0; p < jobs.length; p++) {
            long pt0 = System.nanoTime();
            PatientJob job = jobs[p];
            PatientScorer sc = scorers[p];
            int target = (config.stopAfterSteps() > 0) ? Math.min(job.steps(), config.stopAfterSteps()) : job.steps();
            int startStep = 0;

            double[] phase = new double[nodes * CHANNELS];
            double[] prevOut = new double[nodes * CHANNELS];
            double[] nextOut = new double[nodes * CHANNELS];
            int[] sleepTick = new int[nodes * CHANNELS];
            byte[] state = new byte[nodes * CHANNELS];
            double[] shPhase = new double[CHANNELS];

            if (job.initialCheckpoint() != null) {
                CheckpointIO.PatientCheckpoint ck = job.initialCheckpoint();
                startStep = ck.completedSteps;
                System.arraycopy(ck.sharedPhase, 0, shPhase, 0, CHANNELS);
                System.arraycopy(ck.phase, 0, phase, 0, phase.length);
                System.arraycopy(ck.prevOutput, 0, prevOut, 0, prevOut.length);
                System.arraycopy(ck.sleepTick, 0, sleepTick, 0, sleepTick.length);
                System.arraycopy(ck.nodeState, 0, state, 0, state.length);
            }

            double[] drv = job.driveOrig();
            for (int t = startStep; t < target; t++) {
                boolean scoring = t >= job.warmup();
                for (int n = 0; n < nodes; n++) {
                    int e0 = row[n], e1 = row[n + 1];
                    int nBase = n * CHANNELS;
                    int ci = sc.permToCand[n];
                    for (int c = 0; c < CHANNELS; c++) {
                        double s = 0.0;
                        for (int e = e0; e < e1; e++) {
                            s += weights[e] * prevOut[pre[e] * CHANNELS + c];
                        }
                        double u = (n == stim ? drv[t * CHANNELS + c] : 0.0) + 0.4 * s;
                        int idx = nBase + c;
                        byte st = state[idx];
                        double v = 0.0;
                        if (st == 0) {
                            if (u != 0.0) {
                                state[idx] = 1;
                                double a = SharedFlyWireGraph.advance(shPhase[c], u);
                                phase[idx] = a;
                                v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
                                acc.laneUpdates.incrementAndGet();
                            }
                        } else if (u == 0.0) {
                            if (st == 1) {
                                state[idx] = 2;
                                sleepTick[idx] = t;
                            }
                        } else {
                            double prev = (st == 2) ? SharedFlyWireGraph.advanceZero(phase[idx], t - sleepTick[idx]) : phase[idx];
                            state[idx] = 1;
                            double a = SharedFlyWireGraph.advance(prev, u);
                            phase[idx] = a;
                            v = (Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0) ? u : 0.0;
                            acc.laneUpdates.incrementAndGet();
                        }
                        nextOut[idx] = v;
                        if (scoring && ci >= 0) {
                            if (v > 0.0 || st != 0 || u != 0.0) sc.score(ci, c, t, v);
                            else sc.resetStreak(ci, c);
                        }
                    }
                }
                for (int c = 0; c < CHANNELS; c++) shPhase[c] = SharedFlyWireGraph.advance(shPhase[c], 0.0);
                double[] tmp = prevOut; prevOut = nextOut; nextOut = tmp;
                acc.denseSteps.incrementAndGet();

                if (hashObs != null) {
                    for (int c = 0; c < CHANNELS; c++) {
                        long oH = 0xcbf29ce484222325L, pH = 0xcbf29ce484222325L;
                        double sum = 0.0, max = 0.0;
                        int nnz = 0;
                        for (int n = 0; n < nodes; n++) {
                            int idx = n * CHANNELS + c;
                            double v = prevOut[idx];
                            double ph = (state[idx] == 0) ? shPhase[c]
                                    : (state[idx] == 2 ? SharedFlyWireGraph.advanceZero(phase[idx], (t + 1) - sleepTick[idx]) : phase[idx]);
                            oH = (oH ^ Double.doubleToRawLongBits(v)) * 0x100000001b3L;
                            pH = (pH ^ Double.doubleToRawLongBits(ph)) * 0x100000001b3L;
                            sum += v;
                            if (v > max) max = v;
                            if (v != 0.0) nnz++;
                        }
                        hashObs.onChannelStep(job.patientIndex(), t, c, oH, pH, sum, max, nnz);
                    }
                }
                if (liveViz != null) {
                    liveViz.updatePatientStep(job.patientIndex(), t + 1);
                    liveViz.addCompletedSteps(CHANNELS);
                    for (int c = 0; c < CHANNELS; c++) {
                        if (liveViz.isWatched(job.patientIndex(), c, t + 1)) {
                            int[] aIdx = new int[nodes];
                            double[] aVal = new double[nodes];
                            int cnt = 0;
                            for (int n = 0; n < nodes; n++) {
                                double v = prevOut[n * CHANNELS + c];
                                if (v > 0.0) { aIdx[cnt] = n; aVal[cnt] = v; cnt++; }
                            }
                            liveViz.publishFromSparse(job.patientIndex(), c, t + 1, target, aIdx, aVal, cnt);
                        }
                    }
                }
            }
            if (config.exportCheckpoints()) {
                finalCkpts[p] = new CheckpointIO.PatientCheckpoint(
                        job.patientId(), job.group(), nodes, target, job.steps(), job.warmup(),
                        job.threshold(), job.minimum(), sc.collectMetrics, job.driveSha256(),
                        shPhase, phase, prevOut, sleepTick, state,
                        sc.numCandidates, sc.candToOrig.clone(),
                        sc.streak.clone(), sc.qualified.clone(),
                        sc.collectMetrics ? sc.firstResponseMs.clone() : null,
                        sc.collectMetrics ? sc.episodeCount.clone() : null,
                        sc.collectMetrics ? sc.totalDurationMs.clone() : null,
                        sc.collectMetrics ? sc.maxOutputAmp.clone() : null);
            }
            patComputeSecs[p] = (System.nanoTime() - pt0) * 1e-9;
            if (liveViz != null) liveViz.markPatientDone(job.patientIndex());
        }
    }

    // =========================================================================
    // BITWISE PHASE & AMPLITUDE HASH EMITTERS (IDENTICAL TO eeg-cpu-opt)
    // =========================================================================

    private void emitDeadChannelStepHash(ChannelStepHashObserver obs, int patIdx, int step, int origC,
                                         double stimPhase, double sharedPhase) {
        long outHash = 0xcbf29ce484222325L;
        long phHash = 0xcbf29ce484222325L;
        long zeroBits = Double.doubleToRawLongBits(0.0);
        long shBits = Double.doubleToRawLongBits(sharedPhase);
        long stBits = Double.doubleToRawLongBits(stimPhase);
        for (int origN = 0; origN < graph.nodes; origN++) {
            outHash = (outHash ^ zeroBits) * 0x100000001b3L;
            phHash = (phHash ^ (origN == graph.stimulus ? stBits : shBits)) * 0x100000001b3L;
        }
        obs.onChannelStep(patIdx, step, origC, outHash, phHash, 0.0, 0.0, 0);
    }

    private void emitSlotStepHash(ChannelStepHashObserver obs, int patIdx, int step, int slot, int origC,
                                  int strideShift, double[] outArr, double[] phase, int[] sleepTick,
                                  int[] materialized, int[] sleeping, double sharedPhase) {
        int bit = 1 << slot;
        long outHash = 0xcbf29ce484222325L;
        long phHash = 0xcbf29ce484222325L;
        double sum = 0.0, max = 0.0;
        int nnz = 0;
        for (int origN = 0; origN < graph.nodes; origN++) {
            int p = graph.invOrder[origN];
            int pi = (p << strideShift) + slot;
            double v = outArr[pi];
            double ph;
            if ((materialized[p] & bit) == 0) ph = sharedPhase;
            else if ((sleeping[p] & bit) != 0) ph = SharedFlyWireGraph.advanceZero(phase[pi], (step + 1) - sleepTick[pi]);
            else ph = phase[pi];
            outHash = (outHash ^ Double.doubleToRawLongBits(v)) * 0x100000001b3L;
            phHash = (phHash ^ Double.doubleToRawLongBits(ph)) * 0x100000001b3L;
            sum += v;
            if (v > max) max = v;
            if (v != 0.0) nnz++;
        }
        obs.onChannelStep(patIdx, step, origC, outHash, phHash, sum, max, nnz);
    }

    private void emitSparseBurstStepHash(ChannelStepHashObserver obs, int patIdx, int step, int slot, int origC,
                                         int strideShift, int[] actOrig, double[] actVal, int actCnt,
                                         double[] phase, int[] sleepTick, int[] materialized, int[] sleeping,
                                         int[] mutStampArr, byte[] localState, int burstStamp, double sharedPhase) {
        int bit = 1 << slot;
        double[] denseOut = new double[graph.nodes];
        for (int i = 0; i < actCnt; i++) denseOut[actOrig[i]] = actVal[i];
        long outHash = 0xcbf29ce484222325L;
        long phHash = 0xcbf29ce484222325L;
        double sum = 0.0, max = 0.0;
        int nnz = 0;
        for (int origN = 0; origN < graph.nodes; origN++) {
            int p = graph.invOrder[origN];
            int pi = (p << strideShift) + slot;
            double v = denseOut[origN];
            byte st;
            if (mutStampArr[p] == burstStamp) st = localState[p];
            else if ((materialized[p] & bit) == 0) st = 0;
            else st = (byte) (((sleeping[p] & bit) != 0) ? 2 : 1);
            double ph;
            if (st == 0) ph = sharedPhase;
            else if (st == 2) ph = SharedFlyWireGraph.advanceZero(phase[pi], (step + 1) - sleepTick[pi]);
            else ph = phase[pi];
            outHash = (outHash ^ Double.doubleToRawLongBits(v)) * 0x100000001b3L;
            phHash = (phHash ^ Double.doubleToRawLongBits(ph)) * 0x100000001b3L;
            sum += v;
            if (v > max) max = v;
            if (v != 0.0) nnz++;
        }
        obs.onChannelStep(patIdx, step, origC, outHash, phHash, sum, max, nnz);
    }

    private static long readGcCount() {
        long tot = 0L;
        for (GarbageCollectorMXBean b : ManagementFactory.getGarbageCollectorMXBeans()) {
            long c = b.getCollectionCount();
            if (c > 0) tot += c;
        }
        return tot;
    }

    private static long readGcTimeMs() {
        long tot = 0L;
        for (GarbageCollectorMXBean b : ManagementFactory.getGarbageCollectorMXBeans()) {
            long t = b.getCollectionTime();
            if (t > 0) tot += t;
        }
        return tot;
    }
}
