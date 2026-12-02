import java.io.IOException;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.Phaser;
import java.util.concurrent.atomic.AtomicBoolean;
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
            ChannelStepHashObserver hashObserver,
            RuntimeControls controls
    ) {
        public RunConfig(String mode, int threads, int batchSize, int fuseK,
                         boolean collectMetrics, boolean exportCheckpoints, int stopAfterSteps,
                         LiveVizHub liveViz, ChannelStepHashObserver hashObserver) {
            this(mode, threads, batchSize, fuseK, collectMetrics, exportCheckpoints,
                    stopAfterSteps, liveViz, hashObserver, null);
        }
    }

    /** Optional per-(patient, channel, step) bitwise verifier matching eeg-cpu-opt hashes. */
    @FunctionalInterface
    public interface ChannelStepHashObserver {
        void onChannelStep(int patientIndex, int step, int origChannel,
                           long outHash, long phaseHash, double sum, double max, int nnz);
    }

    /** Invoked the instant an individual patient finishes all 28 channels (for immediate atomic save). */
    @FunctionalInterface
    public interface PatientCompletionListener {
        void onPatientComplete(PatientOutcome outcome) throws IOException;
    }

    /** Invoked when a periodic, pause, cooldown, or interrupt checkpoint is captured. */
    @FunctionalInterface
    public interface CheckpointListener {
        void onCheckpoint(CheckpointIO.PatientCheckpoint checkpoint, String reason) throws IOException;
    }

    /** Live terminal progress snapshot emitted periodically during active computation. */
    public record ProgressSnapshot(
            String label,
            int activePatients,
            int totalPatientsInGroup,
            int cohortDone,
            int cohortTotal,
            int minMs,
            double avgMs,
            int maxMs,
            int totalMs,
            int activeChannels,
            int totalChannels,
            double elapsedSec,
            double speedPatSecPerSec,
            double etaSec,
            double usedHeapMb
    ) {}

    @FunctionalInterface
    public interface ProgressListener {
        void onProgress(ProgressSnapshot snapshot);
    }

    @FunctionalInterface
    public interface StatusListener {
        void onStatus(String message);
    }

    /**
     * Thread-safe runtime controls for immediate per-patient persistence, periodic checkpointing,
     * live progress display, safe pause (wait or exit), Ctrl+C handling, and thermal cooldown.
     */
    public static final class RuntimeControls {
        private static final long POLL_INTERVAL_NS = 200_000_000L; // 200 ms

        public final AtomicBoolean stopRequested;
        public final Path pauseFile;
        public final Path stopFile;
        public final String pauseMode; // "wait" or "exit"
        public final long checkpointEveryNs;
        public final long progressEveryNs;
        public final int cooldownEveryPatients;
        public final long cooldownEveryNs;
        public final int cooldownSeconds;
        public final int cohortDoneBase;
        public final int cohortTotal;
        public final PatientCompletionListener completionListener;
        public final CheckpointListener checkpointListener;
        public final ProgressListener progressListener;
        public final StatusListener statusListener;

        public final AtomicInteger sessionCompleted = new AtomicInteger(0);
        public final AtomicBoolean paused = new AtomicBoolean(false);
        private final AtomicLong lastPollNs = new AtomicLong(0L);
        private volatile boolean cachedPauseExists = false;
        private volatile boolean cachedStopExists = false;
        private final Object ioLock = new Object();
        private final Object pauseBannerLock = new Object();
        private int parkedThreads = 0;

        public RuntimeControls(
                AtomicBoolean stopRequested,
                Path pauseFile,
                Path stopFile,
                String pauseMode,
                long checkpointEverySec,
                long progressEverySec,
                int cooldownEveryPatients,
                int cooldownEveryMinutes,
                int cooldownSeconds,
                int cohortDoneBase,
                int cohortTotal,
                PatientCompletionListener completionListener,
                CheckpointListener checkpointListener,
                ProgressListener progressListener,
                StatusListener statusListener
        ) {
            this.stopRequested = stopRequested != null ? stopRequested : new AtomicBoolean(false);
            this.pauseFile = pauseFile;
            this.stopFile = stopFile;
            this.pauseMode = "exit".equalsIgnoreCase(pauseMode) ? "exit" : "wait";
            this.checkpointEveryNs = Math.max(0L, checkpointEverySec) * 1_000_000_000L;
            this.progressEveryNs = Math.max(0L, progressEverySec) * 1_000_000_000L;
            this.cooldownEveryPatients = Math.max(0, cooldownEveryPatients);
            this.cooldownEveryNs = Math.max(0L, cooldownEveryMinutes) * 60_000_000_000L;
            this.cooldownSeconds = Math.max(0, cooldownSeconds);
            this.cohortDoneBase = Math.max(0, cohortDoneBase);
            this.cohortTotal = Math.max(0, cohortTotal);
            this.completionListener = completionListener;
            this.checkpointListener = checkpointListener;
            this.progressListener = progressListener;
            this.statusListener = statusListener;
        }

        public boolean needsCheckpointBuilders() {
            return checkpointListener != null;
        }

        private void maybePollFiles(long now) {
            if (pauseFile == null && stopFile == null) return;
            long prev = lastPollNs.get();
            if (now - prev >= POLL_INTERVAL_NS && lastPollNs.compareAndSet(prev, now)) {
                cachedPauseExists = (pauseFile != null && Files.exists(pauseFile));
                if (stopFile != null && Files.exists(stopFile)) {
                    cachedStopExists = true;
                    stopRequested.set(true);
                }
            }
        }

        public boolean isStopRequested(long now) {
            if (stopRequested.get()) return true;
            maybePollFiles(now);
            return stopRequested.get() || cachedStopExists;
        }

        public boolean isPauseFilePresent(long now) {
            if (pauseFile == null) return false;
            maybePollFiles(now);
            return cachedPauseExists;
        }

        public boolean isStopOrExitPause(long now) {
            return isStopRequested(now) || ("exit".equals(pauseMode) && isPauseFilePresent(now));
        }

        public boolean isAnyInterrupt(long now) {
            return isStopRequested(now) || isPauseFilePresent(now);
        }

        public void notifyPatientComplete(PatientOutcome outcome) {
            if (completionListener == null) return;
            synchronized (ioLock) {
                try {
                    completionListener.onPatientComplete(outcome);
                } catch (IOException ioe) {
                    throw new RuntimeException("Failed to immediately save completed patient " + outcome.patientId(), ioe);
                }
            }
        }

        public void notifyCheckpoint(CheckpointIO.PatientCheckpoint ck, String reason) {
            if (checkpointListener == null || ck == null) return;
            synchronized (ioLock) {
                try {
                    checkpointListener.onCheckpoint(ck, reason);
                } catch (IOException ioe) {
                    throw new RuntimeException("Failed to write checkpoint for " + ck.patientId, ioe);
                }
            }
        }

        public void emitProgress(ProgressSnapshot snap) {
            if (progressListener == null) return;
            synchronized (ioLock) {
                progressListener.onProgress(snap);
            }
        }

        public void emitStatus(String msg) {
            if (statusListener == null) return;
            synchronized (ioLock) {
                statusListener.onStatus(msg);
            }
        }

        /**
         * Parks at 0% CPU while {@code pauseFile} exists in {@code wait} mode.
         * Returns {@code true} if resumed cleanly, or {@code false} if a stop signal arrived while paused.
         */
        public boolean waitWhilePaused(String contextLabel) {
            long t0 = System.nanoTime();
            boolean printed;
            synchronized (pauseBannerLock) {
                printed = (parkedThreads == 0);
                parkedThreads++;
            }
            if (printed) {
                emitStatus(String.format(Locale.ROOT,
                        "[PAUSED] Pause file detected (%s) during %s - checkpoint saved, CPU parked at 0%%. "
                                + "Delete the PAUSE file to resume, or press Ctrl+C to exit safely.",
                        pauseFile, contextLabel));
            }
            try {
                while (true) {
                    if (stopRequested.get() || (stopFile != null && Files.exists(stopFile))) {
                        stopRequested.set(true);
                        paused.set(true);
                        return false;
                    }
                    if (pauseFile == null || !Files.exists(pauseFile)) {
                        cachedPauseExists = false;
                        lastPollNs.set(System.nanoTime());
                        break;
                    }
                    try {
                        Thread.sleep(500L);
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        stopRequested.set(true);
                        paused.set(true);
                        return false;
                    }
                }
            } finally {
                boolean last;
                synchronized (pauseBannerLock) {
                    parkedThreads--;
                    last = (parkedThreads == 0);
                }
                if (last && !stopRequested.get()) {
                    double waitedSec = (System.nanoTime() - t0) * 1e-9;
                    emitStatus(String.format(Locale.ROOT,
                            "[RESUMED] Pause file removed after %.1fs - resuming computation in RAM.", waitedSec));
                }
            }
            return true;
        }

        /**
         * Thermal cooldown sleep at 0% CPU, checking for stop requests every 500 ms.
         * Returns {@code true} if cooldown finished normally, {@code false} if interrupted by stop request.
         */
        public boolean cooldownSleep(int seconds, String reasonLabel) {
            if (seconds <= 0) return true;
            emitStatus(String.format(Locale.ROOT,
                    "[COOLDOWN] %s - parking CPU at 0%% for %ds...", reasonLabel, seconds));
            long endNs = System.nanoTime() + seconds * 1_000_000_000L;
            long lastLogNs = System.nanoTime();
            while (true) {
                long now = System.nanoTime();
                if (isStopRequested(now)) {
                    paused.set(true);
                    return false;
                }
                long remNs = endNs - now;
                if (remNs <= 0L) break;
                if (now - lastLogNs >= 30_000_000_000L) {
                    emitStatus(String.format(Locale.ROOT,
                            "[COOLDOWN] Remaining: %ds (0%% CPU)...", (remNs + 999_999_999L) / 1_000_000_000L));
                    lastLogNs = now;
                }
                try {
                    Thread.sleep(Math.min(500L, Math.max(50L, remNs / 1_000_000L)));
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    stopRequested.set(true);
                    paused.set(true);
                    return false;
                }
            }
            emitStatus("[COOLDOWN] Cooldown complete - resuming computation.");
            return true;
        }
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

    public record BatchResult(PatientOutcome[] outcomes, EngineTelemetry telemetry, boolean paused) {
        public BatchResult(PatientOutcome[] outcomes, EngineTelemetry telemetry) {
            this(outcomes, telemetry, false);
        }
    }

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

    @FunctionalInterface
    private interface LocalPatientDoneCallback {
        void onLocalDone(int localIdx, CheckpointIO.PatientCheckpoint finalCkpt, double computeSec);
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
        RuntimeControls ctrl = config.controls();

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
                restoreScorerFromCheckpoint(job, scorers[i], job.initialCheckpoint());
            }
            boundSecs[i] = (System.nanoTime() - bt0) * 1e-9;
        }
        double totalBoundSec = (System.nanoTime() - boundT0) * 1e-9;

        // 2. Execute simulation using selected strategy with immediate per-patient save on completion
        long simT0 = System.nanoTime();
        TelemetryAccum acc = new TelemetryAccum();
        PatientOutcome[] outcomes = new PatientOutcome[nPatients];
        AtomicBoolean batchPaused = new AtomicBoolean(false);

        final java.util.function.BiConsumer<Integer, PatientOutcome> recordAndNotify = (idx, oc) -> {
            outcomes[idx] = oc;
            if (config.liveViz() != null) config.liveViz().markPatientDone(jobs[idx].patientIndex());
            if (ctrl != null) {
                ctrl.sessionCompleted.incrementAndGet();
                ctrl.notifyPatientComplete(oc);
            }
        };

        if (!graph.tiledMode) {
            boolean paused = runFallbackAll(jobs, scorers, boundSecs, config, acc, recordAndNotify);
            if (paused) batchPaused.set(true);
        } else if ("sequential".equals(mode)) {
            int doneSinceCool = 0;
            for (int i = 0; i < nPatients; i++) {
                if (ctrl != null) {
                    long now = System.nanoTime();
                    if (ctrl.isStopOrExitPause(now)) {
                        ctrl.paused.set(true);
                        batchPaused.set(true);
                        break;
                    }
                    if (ctrl.isPauseFilePresent(now) && !ctrl.waitWhilePaused("before " + jobs[i].patientId())) {
                        batchPaused.set(true);
                        break;
                    }
                }
                final int idx = i;
                emitGroupStart(ctrl, jobs, scorers, i, i + 1, threads, mode);
                PatientJob[] single = {jobs[i]};
                PatientScorer[] singleSc = {scorers[i]};
                boolean grpPaused = runSlabGroup(single, singleSc, threads, 1, config, acc,
                        (lp, ck, sec) -> recordAndNotify.accept(idx, buildOutcome(jobs[idx], scorers[idx], ck, sec, boundSecs[idx])));
                if (grpPaused) {
                    batchPaused.set(true);
                    break;
                }
                doneSinceCool++;
                if (ctrl != null && ctrl.cooldownEveryPatients > 0 && ctrl.cooldownSeconds > 0
                        && doneSinceCool >= ctrl.cooldownEveryPatients && i + 1 < nPatients) {
                    doneSinceCool = 0;
                    if (!ctrl.cooldownSleep(ctrl.cooldownSeconds,
                            "Completed " + ctrl.cooldownEveryPatients + " patient(s)")) {
                        batchPaused.set(true);
                        break;
                    }
                }
            }
        } else if ("parallel_shared".equals(mode)) {
            boolean paused = runParallelShared(jobs, scorers, boundSecs, threads, batchSize, config, acc, recordAndNotify);
            if (paused) batchPaused.set(true);
        } else if ("batch_fused".equals(mode)) {
            int doneSinceCool = 0;
            for (int start = 0; start < nPatients; start += batchSize) {
                if (ctrl != null) {
                    long now = System.nanoTime();
                    if (ctrl.isStopOrExitPause(now)) {
                        ctrl.paused.set(true);
                        batchPaused.set(true);
                        break;
                    }
                    if (ctrl.isPauseFilePresent(now) && !ctrl.waitWhilePaused("before batch " + jobs[start].patientId())) {
                        batchPaused.set(true);
                        break;
                    }
                }
                int end = Math.min(nPatients, start + batchSize);
                final int fStart = start;
                emitGroupStart(ctrl, jobs, scorers, start, end, threads, mode);
                PatientJob[] waveJobs = Arrays.copyOfRange(jobs, start, end);
                PatientScorer[] waveSc = Arrays.copyOfRange(scorers, start, end);
                boolean grpPaused = runSlabGroup(waveJobs, waveSc, threads, fuseK, config, acc,
                        (lp, ck, sec) -> {
                            int gIdx = fStart + lp;
                            recordAndNotify.accept(gIdx, buildOutcome(jobs[gIdx], scorers[gIdx], ck, sec, boundSecs[gIdx]));
                        });
                if (grpPaused) {
                    batchPaused.set(true);
                    break;
                }
                doneSinceCool += (end - start);
                if (ctrl != null && ctrl.cooldownEveryPatients > 0 && ctrl.cooldownSeconds > 0
                        && doneSinceCool >= ctrl.cooldownEveryPatients && end < nPatients) {
                    int coolBatch = doneSinceCool;
                    doneSinceCool = 0;
                    if (!ctrl.cooldownSleep(ctrl.cooldownSeconds,
                            "Completed " + coolBatch + " wave patient(s)")) {
                        batchPaused.set(true);
                        break;
                    }
                }
            }
        } else {
            throw new IllegalArgumentException("Unknown multi-patient mode: " + mode);
        }

        double simSec = (System.nanoTime() - simT0) * 1e-9;

        long totalPatMs = 0L;
        int completedCount = 0;
        for (int i = 0; i < nPatients; i++) {
            if (outcomes[i] != null) {
                completedCount++;
                PatientJob job = jobs[i];
                double avgStart = job.initialCheckpoint() != null ? job.initialCheckpoint().averageCompletedSteps() : 0.0;
                int targetStep = (config.stopAfterSteps() > 0) ? Math.min(job.steps(), config.stopAfterSteps()) : job.steps();
                totalPatMs += Math.max(0L, Math.round(targetStep - avgStart));
            }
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
                mode, kernel.name(), threads, batchSize, fuseK, completedCount,
                totalPatMs, patEegSec, simSec, totalWallSec, throughput,
                graph.graphLoadSeconds, graph.graphPrepareSeconds, totalBoundSec,
                acc.pushNs.get() * 1e-9, acc.nodeNs.get() * 1e-9, acc.barrierNs.get() * 1e-9,
                acc.sparseNs.get() * 1e-9,
                acc.denseSteps.get(), acc.sparseSteps.get(), acc.skippedSteps.get(), acc.deadChannelSteps.get(),
                acc.hotRebuilds.get(), acc.hotHits.get(), acc.hotMisses.get(), acc.laneUpdates.get(),
                usedMb, maxMb, gcCountDelta, gcTimeDelta);
        return new BatchResult(outcomes, tel, batchPaused.get() || (ctrl != null && ctrl.paused.get()));
    }

    private PatientOutcome buildOutcome(PatientJob job, PatientScorer scorer,
                                        CheckpointIO.PatientCheckpoint ckpt,
                                        double computeSec, double boundSec) {
        return new PatientOutcome(
                job.patientIndex(), job.patientId(), job.group(),
                scorer, scorer.buildQualifiedFlags(), ckpt, computeSec, boundSec);
    }

    private void emitGroupStart(RuntimeControls ctrl, PatientJob[] jobs, PatientScorer[] scorers,
                                int start, int end, int threads, String mode) {
        if (ctrl == null) return;
        int len = end - start;
        int doneNow = ctrl.cohortDoneBase + ctrl.sessionCompleted.get();
        int tot = ctrl.cohortTotal > 0 ? ctrl.cohortTotal : jobs.length;
        if (len == 1) {
            PatientJob j = jobs[start];
            CheckpointIO.PatientCheckpoint ck = j.initialCheckpoint();
            String resInfo = ck != null
                    ? String.format(Locale.ROOT, " (RESUMING from min=%d/avg=%.0f/max=%d ms)",
                    ck.completedSteps, ck.averageCompletedSteps(), ck.maxCompletedSteps())
                    : "";
            ctrl.emitStatus(String.format(Locale.ROOT,
                    "[START %d/%d] %s (%s) steps=%d%s | candidates=%d | mode=%s threads=%d",
                    doneNow + 1, tot, j.patientId(), j.group(), j.steps(), resInfo,
                    scorers[start].bounds.unionCandidateCount(), mode, threads));
        } else {
            StringBuilder ids = new StringBuilder();
            int resumedCnt = 0;
            for (int i = start; i < end; i++) {
                if (i > start) ids.append(',');
                ids.append(jobs[i].patientId());
                if (jobs[i].initialCheckpoint() != null) resumedCnt++;
            }
            ctrl.emitStatus(String.format(Locale.ROOT,
                    "[START %d..%d/%d] batch=%d [%s]%s | mode=%s threads=%d",
                    doneNow + 1, Math.min(tot, doneNow + len), tot, len, ids,
                    resumedCnt > 0 ? (" (resumed=" + resumedCnt + ")") : "", mode, threads));
        }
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

    private void restoreScorerFromCheckpoint(PatientJob job, PatientScorer sc, CheckpointIO.PatientCheckpoint ck) {
        if (!CheckpointIO.isCompatible(ck, graph.nodes, job.patientId(), job.driveSha256(),
                job.steps(), job.warmup(), job.threshold(), job.minimum(), sc.collectMetrics)) {
            throw new IllegalArgumentException("Incompatible checkpoint for patient " + job.patientId()
                    + " (nodes/driveSha/steps/warmup/threshold/minimum/collectMetrics mismatch)");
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

    private boolean runParallelShared(PatientJob[] jobs, PatientScorer[] scorers, double[] boundSecs,
                                      int threads, int batchSize, RunConfig config, TelemetryAccum acc,
                                      java.util.function.BiConsumer<Integer, PatientOutcome> recordAndNotify) {
        int n = jobs.length;
        RuntimeControls ctrl = config.controls();
        int concurrency = Math.min(batchSize, Math.min(n, threads));
        if (concurrency <= 1) {
            for (int i = 0; i < n; i++) {
                if (ctrl != null) {
                    long now = System.nanoTime();
                    if (ctrl.isStopOrExitPause(now)) { ctrl.paused.set(true); return true; }
                    if (ctrl.isPauseFilePresent(now) && !ctrl.waitWhilePaused("before " + jobs[i].patientId())) return true;
                }
                final int idx = i;
                emitGroupStart(ctrl, jobs, scorers, i, i + 1, threads, "parallel_shared");
                boolean grpPaused = runSlabGroup(
                        new PatientJob[]{jobs[i]}, new PatientScorer[]{scorers[i]}, threads, 1, config, acc,
                        (lp, ck, sec) -> recordAndNotify.accept(idx, buildOutcome(jobs[idx], scorers[idx], ck, sec, boundSecs[idx])));
                if (grpPaused) return true;
            }
            return false;
        }

        // Partition the T CPU threads cleanly across the concurrent patient slots
        int baseThreads = threads / concurrency;
        int extraThreads = threads % concurrency;
        AtomicInteger nextJob = new AtomicInteger(0);
        AtomicBoolean anyPaused = new AtomicBoolean(false);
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
                        if (anyPaused.get()) break;
                        if (ctrl != null) {
                            long now = System.nanoTime();
                            if (ctrl.isStopOrExitPause(now)) {
                                ctrl.paused.set(true);
                                anyPaused.set(true);
                                break;
                            }
                            if (ctrl.isPauseFilePresent(now) && !ctrl.waitWhilePaused("parallel_shared queue")) {
                                anyPaused.set(true);
                                break;
                            }
                        }
                        int i = nextJob.getAndIncrement();
                        if (i >= n) break;
                        final int idx = i;
                        emitGroupStart(ctrl, jobs, scorers, i, i + 1, slotThreads, "parallel_shared");
                        boolean grpPaused = runSlabGroup(
                                new PatientJob[]{jobs[i]}, new PatientScorer[]{scorers[i]}, slotThreads, 1, config, acc,
                                (lp, ck, sec) -> recordAndNotify.accept(idx, buildOutcome(jobs[idx], scorers[idx], ck, sec, boundSecs[idx])));
                        if (grpPaused) {
                            anyPaused.set(true);
                            break;
                        }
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
        return anyPaused.get();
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
                    int initTick = ck.channelTick[ls.origCh()];
                    slotTick[c] = initTick;
                    slotDone[c] = initTick >= ls.targetSteps();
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

        /** Extracts one lane's canonical state into a PatientCheckpoint builder buffer (read-only on slab). */
        void exportLaneToBuilder(SharedFlyWireGraph graph, int slot, CheckpointBuilder[] builders) {
            int lp = slotLocalPat[slot];
            int origC = slotOrigCh[slot];
            CheckpointBuilder b = builders[lp];
            if (b == null) return;
            b.channelTick[origC] = slotTick[slot];
            b.sharedPhase[origC] = sharedPhaseVec[slot];
            int bit = 1 << slot;
            double[] curOut = output[parity];
            int[] curAct = activePerm[parity];
            for (int orig = 0; orig < nodes; orig++) {
                int perm = graph.invOrder[orig];
                int pi = (perm << strideShift) + slot;
                int dst = orig * CHANNELS + origC;
                b.phase[dst] = phase[pi];
                b.prevOutput[dst] = ((curAct[perm] & bit) != 0) ? curOut[pi] : 0.0;
                b.sleepTick[dst] = sleepTick[pi];
                if ((materialized[perm] & bit) == 0) b.nodeState[dst] = 0;
                else b.nodeState[dst] = (byte) (((sleeping[perm] & bit) != 0) ? 2 : 1);
            }
        }

        /** Compacts finished lanes out of this slab, shrinking strideShift when possible. */
        void compactFinished(SharedFlyWireGraph graph, CheckpointBuilder[] ckBuilders,
                             int[] finishedChCount, long[] finishedChTicks) {
            int rem = 0;
            for (int c = 0; c < curSlots; c++) if (!slotDone[c]) rem++;
            if (rem == curSlots) {
                refreshMasks();
                return;
            }
            for (int c = 0; c < curSlots; c++) {
                if (slotDone[c]) {
                    int lp = slotLocalPat[c];
                    finishedChCount[lp]++;
                    finishedChTicks[lp] += slotTick[c];
                    if (ckBuilders != null) exportLaneToBuilder(graph, c, ckBuilders);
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
        final int[] channelTick = new int[CHANNELS];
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

        void copyChannelFrom(CheckpointIO.PatientCheckpoint ck, int origC) {
            channelTick[origC] = ck.channelTick[origC];
            sharedPhase[origC] = ck.sharedPhase[origC];
            for (int orig = 0; orig < nodes; orig++) {
                int idx = orig * CHANNELS + origC;
                phase[idx] = ck.phase[idx];
                prevOutput[idx] = ck.prevOutput[idx];
                sleepTick[idx] = ck.sleepTick[idx];
                nodeState[idx] = ck.nodeState[idx];
            }
        }

        CheckpointIO.PatientCheckpoint build() {
            int minT = channelTick[0];
            for (int c = 1; c < CHANNELS; c++) if (channelTick[c] < minT) minT = channelTick[c];
            return new CheckpointIO.PatientCheckpoint(
                    job.patientId(), job.group(), nodes, minT, channelTick.clone(), job.steps(), job.warmup(),
                    job.threshold(), job.minimum(), scorer.collectMetrics, job.driveSha256(),
                    sharedPhase.clone(), phase, prevOutput, sleepTick, nodeState,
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

    /**
     * Executes a group of 1..B patients (28..28*B lanes) as packed 32-lane SIMD super-slabs.
     * Fires {@code onLocalDone} immediately as soon as any individual patient finishes all 28 channels.
     * Returns {@code true} if interrupted/paused before all patients completed (saving exact RINGSCHK v2 checkpoints).
     */
    private boolean runSlabGroup(
            PatientJob[] jobs, PatientScorer[] scorers, int threads, int fuseK,
            RunConfig config, TelemetryAccum acc, LocalPatientDoneCallback onLocalDone) {
        final int numPats = jobs.length;
        final int nodes = graph.nodes;
        final int bitWords = (nodes + 63) >>> 6;
        final int numTiles = graph.tiles.length;
        final ChannelStepHashObserver hashObs = config.hashObserver();
        final LiveVizHub liveViz = config.liveViz();
        final RuntimeControls ctrl = config.controls();
        final long groupStartNs = System.nanoTime();
        final long[] pausedAccumNs = {0L};
        final long[] lastProgressNs = {groupStartNs};
        final long[] lastCkptNs = {groupStartNs};
        final long[] lastCoolNs = {groupStartNs};

        final boolean needBuilders = config.exportCheckpoints() || (ctrl != null && ctrl.needsCheckpointBuilders());
        CheckpointBuilder[] ckBuilders = null;
        if (needBuilders) {
            ckBuilders = new CheckpointBuilder[numPats];
            for (int p = 0; p < numPats; p++) {
                ckBuilders[p] = new CheckpointBuilder(jobs[p], scorers[p], nodes);
            }
        }

        final int[] targetStepsByPat = new int[numPats];
        final int[] finishedChCount = new int[numPats];
        final long[] finishedChTicks = new long[numPats];
        final boolean[] localDoneNotified = new boolean[numPats];
        long initTotalChTicks = 0L;
        long totalTargetChTicks = 0L;

        // 1. Collect all lanes; immediately fast-path already-completed checkpoint lanes & dead channels
        List<LaneSpec> liveLanes = new ArrayList<>(numPats * CHANNELS);
        for (int p = 0; p < numPats; p++) {
            PatientJob job = jobs[p];
            int targetSteps = (config.stopAfterSteps() > 0) ? Math.min(job.steps(), config.stopAfterSteps()) : job.steps();
            targetStepsByPat[p] = targetSteps;
            totalTargetChTicks += (long) targetSteps * CHANNELS;
            double[] drv = job.driveOrig();
            CheckpointIO.PatientCheckpoint initCk = job.initialCheckpoint();
            for (int c = 0; c < CHANNELS; c++) {
                if (initCk != null && initCk.channelTick[c] >= targetSteps) {
                    int doneT = initCk.channelTick[c];
                    finishedChCount[p]++;
                    finishedChTicks[p] += doneT;
                    initTotalChTicks += doneT;
                    if (ckBuilders != null) ckBuilders[p].copyChannelFrom(initCk, c);
                    if (liveViz != null) liveViz.updatePatientStep(job.patientIndex(), doneT);
                    continue;
                }
                int startT = initCk != null ? initCk.channelTick[c] : 0;
                initTotalChTicks += startT;
                int posCnt = 0;
                for (int t = startT; t < targetSteps; t++) {
                    if (drv[t * CHANNELS + c] > 0.0) posCnt++;
                }
                if (initCk == null && posCnt == 0) {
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
                    finishedChCount[p]++;
                    finishedChTicks[p] += targetSteps;
                    if (liveViz != null) {
                        liveViz.updatePatientStep(job.patientIndex(), targetSteps);
                        liveViz.addCompletedSteps(targetSteps);
                    }
                    if (ckBuilders != null) {
                        CheckpointBuilder b = ckBuilders[p];
                        b.channelTick[c] = targetSteps;
                        b.sharedPhase[c] = shPh;
                        int stIdx = graph.stimulus * CHANNELS + c;
                        b.phase[stIdx] = stimPh;
                        b.sleepTick[stIdx] = stimSlpTick;
                        b.nodeState[stIdx] = !stimMat ? (byte) 0 : (stimSlp ? (byte) 2 : (byte) 1);
                    }
                } else {
                    liveLanes.add(new LaneSpec(p, job.patientIndex(), c, drv, targetSteps, job.warmup(),
                            scorers[p], initCk, (double) posCnt / Math.max(1, targetSteps - startT)));
                }
            }
        }

        // Notify any patients that were already 100% complete via dead-channel fast-path or checkpoint
        notifyCompletedPatients(numPats, finishedChCount, localDoneNotified, config.exportCheckpoints(),
                ckBuilders, groupStartNs, pausedAccumNs[0], onLocalDone);

        if (liveLanes.isEmpty()) {
            return false;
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
        SparseScratch[] sparseScratches = new SparseScratch[wCount];

        // Shared adaptive hotTiles state for this slab group
        SharedFlyWireGraph.PackedTile[] hotTiles = null;
        long[] hotBits = new long[bitWords];
        int[] srcHitFreq = new int[nodes];
        int hotWindowCount = 0;
        long[] unionActiveBits = new long[bitWords];

        int maxFuse = Math.min(4, Math.max(1, fuseK));
        int sumBufLen = graph.tilePow2 << 5;
        double[][][] workerSumBufs = new double[wCount][maxFuse][];
        for (int w = 0; w < wCount; w++) {
            for (int k = 0; k < maxFuse; k++) {
                workerSumBufs[w][k] = new double[sumBufLen + (((w * 4 + k) & 7) << 4)];
            }
        }

        final long fInitChTicks = initTotalChTicks;
        final long fTargetChTicks = totalTargetChTicks;
        final CheckpointBuilder[] fCkBuilders = ckBuilders;
        boolean groupPaused = false;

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
                boolean ranSparse = false;
                if (!sparseJobs.isEmpty()) {
                    ranSparse = true;
                    long spT0 = System.nanoTime();
                    long nextDeadline = computeNextEventDeadlineNs(ctrl, lastProgressNs[0], lastCkptNs[0], lastCoolNs[0]);
                    runParallelSparseBursts(slabs, sparseJobs, wCount, auxPool, sparseScratches,
                            hashObs, liveViz, acc, ctrl, nextDeadline);
                    acc.sparseNs.addAndGet(System.nanoTime() - spT0);
                }

                // Step C: Compact finished lanes out of slabs, immediately save any newly completed patient(s)!
                List<SlabState> activeSlabs = new ArrayList<>(slabs.size());
                for (SlabState slab : slabs) {
                    if (slab.curSlots > 0) {
                        slab.compactFinished(graph, fCkBuilders, finishedChCount, finishedChTicks);
                        if (slab.curSlots > 0 && slab.hasUnfinishedLanes()) {
                            activeSlabs.add(slab);
                        }
                    }
                }
                notifyCompletedPatients(numPats, finishedChCount, localDoneNotified, config.exportCheckpoints(),
                        fCkBuilders, groupStartNs, pausedAccumNs[0], onLocalDone);

                if (activeSlabs.isEmpty()) break;

                // Step C2: Handle live progress, periodic checkpointing, safe pause (wait/exit), Ctrl+C, and cooldown!
                if (ctrl != null) {
                    if (handleRuntimeEvents(jobs, activeSlabs, fCkBuilders, finishedChCount, finishedChTicks,
                            localDoneNotified, targetStepsByPat, fInitChTicks, fTargetChTicks,
                            groupStartNs, pausedAccumNs, lastProgressNs, lastCkptNs, lastCoolNs, ctrl)) {
                        groupPaused = true;
                        break;
                    }
                }

                if (ranSparse) {
                    continue; // Re-evaluate silent skips & newly sparse-eligible lanes before dense pass!
                }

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

                        // Live terminal progress & runtime event polling (zero overhead: 1 nanoTime/step!)
                        if (ctrl != null) {
                            long now = System.nanoTime();
                            if (ctrl.progressEveryNs > 0 && now - lastProgressNs[0] >= ctrl.progressEveryNs) {
                                emitGroupProgress(jobs, denseArr, finishedChCount, finishedChTicks,
                                        localDoneNotified, targetStepsByPat, fInitChTicks, fTargetChTicks,
                                        groupStartNs, pausedAccumNs[0], now, ctrl);
                                lastProgressNs[0] = now;
                            }
                            if (ctrl.isAnyInterrupt(now)
                                    || (ctrl.checkpointEveryNs > 0 && now - lastCkptNs[0] >= ctrl.checkpointEveryNs)
                                    || (ctrl.cooldownEveryNs > 0 && ctrl.cooldownSeconds > 0 && now - lastCoolNs[0] >= ctrl.cooldownEveryNs)) {
                                stopBurst = true;
                            }
                        }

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
        return groupPaused;
    }

    private void notifyCompletedPatients(
            int numPats, int[] finishedChCount, boolean[] localDoneNotified,
            boolean exportCkpt, CheckpointBuilder[] ckBuilders,
            long groupStartNs, long pausedAccumNs, LocalPatientDoneCallback onLocalDone) {
        for (int p = 0; p < numPats; p++) {
            if (!localDoneNotified[p] && finishedChCount[p] >= CHANNELS) {
                localDoneNotified[p] = true;
                CheckpointIO.PatientCheckpoint finalCk = (exportCkpt && ckBuilders != null && ckBuilders[p] != null)
                        ? ckBuilders[p].build() : null;
                if (ckBuilders != null) ckBuilders[p] = null; // Free ~81 MB checkpoint buffer immediately!
                double computeSec = Math.max(0.0, (System.nanoTime() - groupStartNs - pausedAccumNs) * 1e-9);
                onLocalDone.onLocalDone(p, finalCk, computeSec);
            }
        }
    }

    private static long computeNextEventDeadlineNs(RuntimeControls ctrl, long lastProgressNs,
                                                   long lastCkptNs, long lastCoolNs) {
        if (ctrl == null) return 0L;
        long best = Long.MAX_VALUE;
        if (ctrl.progressEveryNs > 0) best = Math.min(best, lastProgressNs + ctrl.progressEveryNs);
        if (ctrl.checkpointEveryNs > 0) best = Math.min(best, lastCkptNs + ctrl.checkpointEveryNs);
        if (ctrl.cooldownEveryNs > 0 && ctrl.cooldownSeconds > 0) best = Math.min(best, lastCoolNs + ctrl.cooldownEveryNs);
        return best == Long.MAX_VALUE ? 0L : best;
    }

    private void snapshotActiveSlabsAndEmitCheckpoints(
            List<SlabState> activeSlabs, CheckpointBuilder[] ckBuilders,
            boolean[] localDoneNotified, RuntimeControls ctrl, String reason) {
        if (ckBuilders == null || ctrl == null || ctrl.checkpointListener == null) return;
        for (SlabState slab : activeSlabs) {
            for (int c = 0; c < slab.curSlots; c++) {
                if (!slab.slotDone[c]) {
                    slab.exportLaneToBuilder(graph, c, ckBuilders);
                }
            }
        }
        for (int p = 0; p < ckBuilders.length; p++) {
            if (!localDoneNotified[p] && ckBuilders[p] != null) {
                ctrl.notifyCheckpoint(ckBuilders[p].build(), reason);
            }
        }
    }

    private boolean handleRuntimeEvents(
            PatientJob[] jobs, List<SlabState> activeSlabs, CheckpointBuilder[] ckBuilders,
            int[] finishedChCount, long[] finishedChTicks, boolean[] localDoneNotified,
            int[] targetStepsByPat, long initTotalChTicks, long totalTargetChTicks,
            long groupStartNs, long[] pausedAccumNs,
            long[] lastProgressNs, long[] lastCkptNs, long[] lastCoolNs,
            RuntimeControls ctrl) {
        long now = System.nanoTime();
        if (ctrl.progressEveryNs > 0 && now - lastProgressNs[0] >= ctrl.progressEveryNs) {
            emitGroupProgress(jobs, activeSlabs.toArray(new SlabState[0]), finishedChCount, finishedChTicks,
                    localDoneNotified, targetStepsByPat, initTotalChTicks, totalTargetChTicks,
                    groupStartNs, pausedAccumNs[0], now, ctrl);
            lastProgressNs[0] = now;
        }

        // Priority 1: Ctrl+C / stop sentinel OR PAUSE file in "exit" mode
        if (ctrl.isStopOrExitPause(now)) {
            String reason = ctrl.isStopRequested(now) ? "interrupt" : "pause-exit";
            snapshotActiveSlabsAndEmitCheckpoints(activeSlabs, ckBuilders, localDoneNotified, ctrl, reason);
            ctrl.paused.set(true);
            return true;
        }

        // Priority 2: PAUSE file in "wait" mode (save checkpoint immediately, then park at 0% CPU!)
        if (ctrl.isPauseFilePresent(now)) {
            snapshotActiveSlabsAndEmitCheckpoints(activeSlabs, ckBuilders, localDoneNotified, ctrl, "pause-wait");
            lastCkptNs[0] = System.nanoTime();
            long pauseT0 = System.nanoTime();
            String ctx = jobs.length == 1 ? jobs[0].patientId() : ("batch(" + jobs.length + ")");
            boolean resumed = ctrl.waitWhilePaused(ctx);
            long pauseEnd = System.nanoTime();
            pausedAccumNs[0] += (pauseEnd - pauseT0);
            lastProgressNs[0] = pauseEnd;
            lastCoolNs[0] = pauseEnd;
            if (!resumed) {
                ctrl.paused.set(true);
                return true;
            }
            return false;
        }

        // Priority 3: Periodic mid-recording checkpoint
        if (ctrl.checkpointEveryNs > 0 && now - lastCkptNs[0] >= ctrl.checkpointEveryNs) {
            snapshotActiveSlabsAndEmitCheckpoints(activeSlabs, ckBuilders, localDoneNotified, ctrl, "periodic");
            lastCkptNs[0] = System.nanoTime();
        }

        // Priority 4: Mid-patient time-based thermal cooldown (checkpoint first, then 0% CPU sleep)
        if (ctrl.cooldownEveryNs > 0 && ctrl.cooldownSeconds > 0 && now - lastCoolNs[0] >= ctrl.cooldownEveryNs) {
            snapshotActiveSlabsAndEmitCheckpoints(activeSlabs, ckBuilders, localDoneNotified, ctrl, "cooldown");
            lastCkptNs[0] = System.nanoTime();
            long coolT0 = System.nanoTime();
            boolean resumed = ctrl.cooldownSleep(ctrl.cooldownSeconds,
                    "Periodic thermal cooldown (" + (ctrl.cooldownEveryNs / 60_000_000_000L) + " min elapsed)");
            long coolEnd = System.nanoTime();
            pausedAccumNs[0] += (coolEnd - coolT0);
            lastProgressNs[0] = coolEnd;
            lastCoolNs[0] = coolEnd;
            if (!resumed) {
                ctrl.paused.set(true);
                return true;
            }
        }
        return false;
    }

    private void emitGroupProgress(
            PatientJob[] jobs, SlabState[] slabs, int[] finishedChCount, long[] finishedChTicks,
            boolean[] localDoneNotified, int[] targetStepsByPat,
            long initTotalChTicks, long totalTargetChTicks,
            long groupStartNs, long pausedAccumNs, long now, RuntimeControls ctrl) {
        if (ctrl == null || ctrl.progressListener == null) return;
        int numPats = jobs.length;
        long totalCurChTicks = 0L;
        int activePatients = 0;
        int activeCh = 0;
        int totalChActivePats = 0;
        int minMs = Integer.MAX_VALUE;
        int maxMs = 0;
        long activePatsCurTicks = 0L;
        int totalMsRef = 0;
        String singlePid = null;

        for (int p = 0; p < numPats; p++) {
            totalCurChTicks += finishedChTicks[p];
            if (!localDoneNotified[p]) {
                activePatients++;
                totalChActivePats += CHANNELS;
                activePatsCurTicks += finishedChTicks[p];
                if (finishedChCount[p] > 0 && targetStepsByPat[p] > maxMs) maxMs = targetStepsByPat[p];
                if (targetStepsByPat[p] > totalMsRef) totalMsRef = targetStepsByPat[p];
                if (singlePid == null) singlePid = jobs[p].patientId();
            }
        }
        for (SlabState sl : slabs) {
            for (int c = 0; c < sl.curSlots; c++) {
                int t = sl.slotTick[c];
                totalCurChTicks += t;
                int lp = sl.slotLocalPat[c];
                if (!localDoneNotified[lp]) {
                    activePatsCurTicks += t;
                    if (!sl.slotDone[c]) activeCh++;
                    if (t < minMs) minMs = t;
                    if (t > maxMs) maxMs = t;
                }
            }
        }
        if (minMs == Integer.MAX_VALUE) minMs = maxMs;
        double avgMs = totalChActivePats > 0 ? ((double) activePatsCurTicks / totalChActivePats) : 0.0;
        double elapsedSec = Math.max(1e-6, (now - groupStartNs - pausedAccumNs) * 1e-9);
        double deltaPatSec = Math.max(0.0, (double) (totalCurChTicks - initTotalChTicks) / (CHANNELS * 1000.0));
        double speed = deltaPatSec / elapsedSec;
        double remPatSec = Math.max(0.0, (double) (totalTargetChTicks - totalCurChTicks) / (CHANNELS * 1000.0));
        double etaSec = speed > 1e-9 ? (remPatSec / speed) : -1.0;

        Runtime rt = Runtime.getRuntime();
        double usedMb = (rt.totalMemory() - rt.freeMemory()) / 1048576.0;
        int doneNow = ctrl.cohortDoneBase + ctrl.sessionCompleted.get();
        int tot = ctrl.cohortTotal > 0 ? ctrl.cohortTotal : numPats;
        String label = (activePatients == 1 && singlePid != null)
                ? singlePid
                : ("batch(" + activePatients + "/" + numPats + ")");

        ctrl.emitProgress(new ProgressSnapshot(
                label, activePatients, numPats, doneNow, tot,
                minMs, avgMs, maxMs, totalMsRef, activeCh, totalChActivePats,
                elapsedSec, speed, etaSec, usedMb));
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
                                         ChannelStepHashObserver hashObs, LiveVizHub liveViz, TelemetryAccum acc,
                                         RuntimeControls ctrl, long nextEventDeadlineNs) {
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
                runOneSparseBurst(slab, slot, scratches[0], results[j], hashObs, liveViz, ctrl, nextEventDeadlineNs);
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
                        runOneSparseBurst(slab, slot, scr, results[j], hashObs, liveViz, ctrl, nextEventDeadlineNs);
                    }
                }));
            }
            while (true) {
                int j = nextJob.getAndIncrement();
                if (j >= nJobs) break;
                SlabState slab = slabs.get(sparseJobs.get(j)[0]);
                int slot = sparseJobs.get(j)[1];
                runOneSparseBurst(slab, slot, scratches[0], results[j], hashObs, liveViz, ctrl, nextEventDeadlineNs);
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
                                   ChannelStepHashObserver hashObs, LiveVizHub liveViz,
                                   RuntimeControls ctrl, long nextEventDeadlineNs) {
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
            if (ctrl != null && (stepsRun & 63) == 0 && stepsRun > 0) {
                long now = System.nanoTime();
                if (ctrl.isAnyInterrupt(now) || (nextEventDeadlineNs > 0L && now >= nextEventDeadlineNs)) {
                    break;
                }
            }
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

    private boolean runFallbackAll(PatientJob[] jobs, PatientScorer[] scorers, double[] boundSecs,
                                   RunConfig config, TelemetryAccum acc,
                                   java.util.function.BiConsumer<Integer, PatientOutcome> recordAndNotify) {
        int nodes = graph.nodes;
        int[] row = graph.row;
        int[] pre = graph.pre;
        double[] weights = graph.weights;
        int stim = graph.stimulus;
        ChannelStepHashObserver hashObs = config.hashObserver();
        LiveVizHub liveViz = config.liveViz();
        RuntimeControls ctrl = config.controls();
        int doneSinceCool = 0;

        for (int p = 0; p < jobs.length; p++) {
            if (ctrl != null) {
                long now = System.nanoTime();
                if (ctrl.isStopOrExitPause(now)) { ctrl.paused.set(true); return true; }
                if (ctrl.isPauseFilePresent(now) && !ctrl.waitWhilePaused("before " + jobs[p].patientId())) return true;
            }
            emitGroupStart(ctrl, jobs, scorers, p, p + 1, 1, config.mode());
            long pt0 = System.nanoTime();
            long pausedNs = 0L;
            long lastProgressNs = pt0;
            long lastCkptNs = pt0;
            long lastCoolNs = pt0;
            PatientJob job = jobs[p];
            PatientScorer sc = scorers[p];
            int target = (config.stopAfterSteps() > 0) ? Math.min(job.steps(), config.stopAfterSteps()) : job.steps();

            double[] phase = new double[nodes * CHANNELS];
            double[] prevOut = new double[nodes * CHANNELS];
            double[] nextOut = new double[nodes * CHANNELS];
            int[] sleepTick = new int[nodes * CHANNELS];
            byte[] state = new byte[nodes * CHANNELS];
            double[] shPhase = new double[CHANNELS];
            int[] chTick = new int[CHANNELS];

            if (job.initialCheckpoint() != null) {
                CheckpointIO.PatientCheckpoint ck = job.initialCheckpoint();
                System.arraycopy(ck.channelTick, 0, chTick, 0, CHANNELS);
                System.arraycopy(ck.sharedPhase, 0, shPhase, 0, CHANNELS);
                System.arraycopy(ck.phase, 0, phase, 0, phase.length);
                System.arraycopy(ck.prevOutput, 0, prevOut, 0, prevOut.length);
                System.arraycopy(ck.sleepTick, 0, sleepTick, 0, sleepTick.length);
                System.arraycopy(ck.nodeState, 0, state, 0, state.length);
            }
            int minTick = target;
            long initChTicks = 0L;
            for (int c = 0; c < CHANNELS; c++) {
                if (chTick[c] < minTick) minTick = chTick[c];
                initChTicks += chTick[c];
            }

            double[] drv = job.driveOrig();
            boolean patPaused = false;
            for (int t = minTick; t < target; t++) {
                boolean scoring = t >= job.warmup();
                for (int n = 0; n < nodes; n++) {
                    int e0 = row[n], e1 = row[n + 1];
                    int nBase = n * CHANNELS;
                    int ci = sc.permToCand[n];
                    for (int c = 0; c < CHANNELS; c++) {
                        int idx = nBase + c;
                        if (t < chTick[c]) {
                            nextOut[idx] = prevOut[idx];
                            continue;
                        }
                        double s = 0.0;
                        for (int e = e0; e < e1; e++) {
                            s += weights[e] * prevOut[pre[e] * CHANNELS + c];
                        }
                        double u = (n == stim ? drv[t * CHANNELS + c] : 0.0) + 0.4 * s;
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
                int advancedCh = 0;
                boolean[] chRan = new boolean[CHANNELS];
                for (int c = 0; c < CHANNELS; c++) {
                    if (t >= chTick[c]) {
                        shPhase[c] = SharedFlyWireGraph.advance(shPhase[c], 0.0);
                        chTick[c] = t + 1;
                        chRan[c] = true;
                        advancedCh++;
                    }
                }
                double[] tmp = prevOut; prevOut = nextOut; nextOut = tmp;
                acc.denseSteps.incrementAndGet();

                if (hashObs != null) {
                    for (int c = 0; c < CHANNELS; c++) {
                        if (!chRan[c]) continue;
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
                    liveViz.addCompletedSteps(advancedCh);
                    for (int c = 0; c < CHANNELS; c++) {
                        if (chRan[c] && liveViz.isWatched(job.patientIndex(), c, t + 1)) {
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

                if (ctrl != null && t + 1 < target) {
                    long now = System.nanoTime();
                    if (ctrl.progressEveryNs > 0 && now - lastProgressNs >= ctrl.progressEveryNs) {
                        long curChTicks = 0L;
                        int mn = target, mx = 0;
                        for (int c = 0; c < CHANNELS; c++) {
                            curChTicks += chTick[c];
                            if (chTick[c] < mn) mn = chTick[c];
                            if (chTick[c] > mx) mx = chTick[c];
                        }
                        double elSec = Math.max(1e-6, (now - pt0 - pausedNs) * 1e-9);
                        double spd = Math.max(0.0, (curChTicks - initChTicks) / (CHANNELS * 1000.0)) / elSec;
                        double eta = spd > 1e-9 ? (((long) target * CHANNELS - curChTicks) / (CHANNELS * 1000.0)) / spd : -1.0;
                        Runtime rt = Runtime.getRuntime();
                        double usedMb = (rt.totalMemory() - rt.freeMemory()) / 1048576.0;
                        ctrl.emitProgress(new ProgressSnapshot(
                                job.patientId(), 1, 1,
                                ctrl.cohortDoneBase + ctrl.sessionCompleted.get(),
                                ctrl.cohortTotal > 0 ? ctrl.cohortTotal : jobs.length,
                                mn, (double) curChTicks / CHANNELS, mx, target,
                                CHANNELS, CHANNELS, elSec, spd, eta, usedMb));
                        lastProgressNs = now;
                    }
                    if (ctrl.isStopOrExitPause(now)) {
                        ctrl.notifyCheckpoint(buildFallbackCheckpoint(job, sc, nodes, chTick, shPhase, phase, prevOut, sleepTick, state),
                                ctrl.isStopRequested(now) ? "interrupt" : "pause-exit");
                        ctrl.paused.set(true);
                        patPaused = true;
                        break;
                    }
                    if (ctrl.isPauseFilePresent(now)) {
                        ctrl.notifyCheckpoint(buildFallbackCheckpoint(job, sc, nodes, chTick, shPhase, phase, prevOut, sleepTick, state),
                                "pause-wait");
                        lastCkptNs = System.nanoTime();
                        long p0 = System.nanoTime();
                        boolean resumed = ctrl.waitWhilePaused(job.patientId());
                        long p1 = System.nanoTime();
                        pausedNs += (p1 - p0);
                        lastProgressNs = p1;
                        lastCoolNs = p1;
                        if (!resumed) { patPaused = true; break; }
                    } else if (ctrl.checkpointEveryNs > 0 && now - lastCkptNs >= ctrl.checkpointEveryNs) {
                        ctrl.notifyCheckpoint(buildFallbackCheckpoint(job, sc, nodes, chTick, shPhase, phase, prevOut, sleepTick, state),
                                "periodic");
                        lastCkptNs = System.nanoTime();
                    }
                    if (ctrl.cooldownEveryNs > 0 && ctrl.cooldownSeconds > 0 && now - lastCoolNs >= ctrl.cooldownEveryNs) {
                        ctrl.notifyCheckpoint(buildFallbackCheckpoint(job, sc, nodes, chTick, shPhase, phase, prevOut, sleepTick, state),
                                "cooldown");
                        lastCkptNs = System.nanoTime();
                        long c0 = System.nanoTime();
                        boolean resumed = ctrl.cooldownSleep(ctrl.cooldownSeconds,
                                "Periodic thermal cooldown (" + (ctrl.cooldownEveryNs / 60_000_000_000L) + " min elapsed)");
                        long c1 = System.nanoTime();
                        pausedNs += (c1 - c0);
                        lastProgressNs = c1;
                        lastCoolNs = c1;
                        if (!resumed) { patPaused = true; break; }
                    }
                }
            }
            if (patPaused) return true;

            CheckpointIO.PatientCheckpoint finalCk = config.exportCheckpoints()
                    ? buildFallbackCheckpoint(job, sc, nodes, chTick, shPhase, phase, prevOut, sleepTick, state)
                    : null;
            double compSec = Math.max(0.0, (System.nanoTime() - pt0 - pausedNs) * 1e-9);
            recordAndNotify.accept(p, buildOutcome(job, sc, finalCk, compSec, boundSecs[p]));
            doneSinceCool++;
            if (ctrl != null && ctrl.cooldownEveryPatients > 0 && ctrl.cooldownSeconds > 0
                    && doneSinceCool >= ctrl.cooldownEveryPatients && p + 1 < jobs.length) {
                int coolBatch = doneSinceCool;
                doneSinceCool = 0;
                if (!ctrl.cooldownSleep(ctrl.cooldownSeconds, "Completed " + coolBatch + " patient(s)")) {
                    return true;
                }
            }
        }
        return false;
    }

    private CheckpointIO.PatientCheckpoint buildFallbackCheckpoint(
            PatientJob job, PatientScorer sc, int nodes, int[] chTick,
            double[] shPhase, double[] phase, double[] prevOut, int[] sleepTick, byte[] state) {
        int minT = chTick[0];
        for (int c = 1; c < CHANNELS; c++) if (chTick[c] < minT) minT = chTick[c];
        return new CheckpointIO.PatientCheckpoint(
                job.patientId(), job.group(), nodes, minT, chTick.clone(), job.steps(), job.warmup(),
                job.threshold(), job.minimum(), sc.collectMetrics, job.driveSha256(),
                shPhase.clone(), phase, prevOut, sleepTick, state,
                sc.numCandidates, sc.candToOrig.clone(),
                sc.streak.clone(), sc.qualified.clone(),
                sc.collectMetrics ? sc.firstResponseMs.clone() : null,
                sc.collectMetrics ? sc.episodeCount.clone() : null,
                sc.collectMetrics ? sc.totalDurationMs.clone() : null,
                sc.collectMetrics ? sc.maxOutputAmp.clone() : null);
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
