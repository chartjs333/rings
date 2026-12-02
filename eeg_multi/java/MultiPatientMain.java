import java.io.BufferedInputStream;
import java.io.BufferedWriter;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * CLI runner for the RINGS Multi-Patient Java CPU Engine.
 *
 * <p>Supports loading a single shared immutable FlyWire graph once and running multiple patients
 * via either a TSV batch manifest of RINGSEEG drive files ({@code --batch-tsv}) or zero-temp-file
 * in-memory streaming over stdin ({@code --stream-stdin}), with immediate atomic per-patient saving,
 * periodic mid-recording {@code RINGSCHK} v2 checkpointing, real-time terminal progress, safe pause
 * ({@code PAUSE} sentinel or {@code Ctrl+C}), and thermal cooldowns.
 */
public final class MultiPatientMain {
    public static final int EXIT_PAUSED = 42;
    private static final int CHANNELS = SharedFlyWireGraph.CHANNELS;
    private static final String[] DEFAULT_CHANNELS = {
            "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
            "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8",
            "Fz", "Cz", "Pz", "FC1", "FC2", "CP1", "CP2", "FC5",
            "FC6", "CP5", "CP6", "Fcz"
    };

    private static final Set<String> VALUE_OPTS = Set.of(
            "--graph", "--stimulus", "--batch-tsv", "--mode", "--threads", "--batch-size",
            "--fuse-k", "--threshold", "--min-duration-ms", "--warmup-ms", "--jit-warmup-steps",
            "--out-dir", "--checkpoint-dir", "--checkpoint-every-sec", "--stop-after-steps",
            "--step-hashes-dir", "--telemetry-json", "--live-port", "--live-sample-ms",
            "--live-max-points", "--repeat",
            "--progress-every-sec", "--pause-file", "--stop-file", "--pause-mode",
            "--cooldown-every-patients", "--cooldown-every-minutes", "--cooldown-seconds",
            "--cohort-done", "--cohort-total"
    );
    private static final Set<String> FLAG_OPTS = Set.of(
            "--stream-stdin", "--collect-metrics", "--no-save-maps", "--save-candidate-ids",
            "--delete-ckpt-on-complete", "--quiet-progress", "--help"
    );

    private record JobMeta(
            int index, String patientId, String group,
            int startMs, int endMs, String driveSha256,
            Path drivePath, Path ckptInPath
    ) {}

    public static void main(String[] args) {
        AtomicBoolean shutdownTriggered = new AtomicBoolean(false);
        try {
            int exitCode = execute(args, shutdownTriggered);
            if (exitCode != 0 && !shutdownTriggered.get()) {
                System.exit(exitCode);
            }
        } catch (Exception e) {
            System.err.println("MultiPatientMain ERROR: " + e);
            e.printStackTrace(System.err);
            if (!shutdownTriggered.get()) {
                System.exit(1);
            }
        }
    }

    private static Map<String, String> parseOpts(String[] args) {
        Map<String, String> m = new HashMap<>();
        for (int i = 0; i < args.length; i++) {
            String k = args[i];
            if (FLAG_OPTS.contains(k)) {
                m.put(k, "true");
            } else if (VALUE_OPTS.contains(k) && i + 1 < args.length) {
                m.put(k, args[++i]);
            } else {
                throw new IllegalArgumentException("Unknown or incomplete option: " + k);
            }
        }
        return m;
    }

    private static int execute(String[] args, AtomicBoolean shutdownTriggered) throws Exception {
        Map<String, String> opts = parseOpts(args);
        if (opts.containsKey("--help") || !opts.containsKey("--graph") || !opts.containsKey("--stimulus")) {
            System.out.println("""
                    java MultiPatientMain --graph GRAPH --stimulus ROOT_ID
                        (--batch-tsv FILE | --stream-stdin)
                        [--mode sequential|parallel_shared|batch_fused]
                        [--threads 16] [--batch-size 8] [--fuse-k 2]
                        [--threshold 0.001] [--min-duration-ms 5] [--warmup-ms 0]
                        [--jit-warmup-steps 0] [--collect-metrics] [--save-candidate-ids]
                        [--out-dir DIR] [--no-save-maps]
                        [--checkpoint-dir DIR] [--checkpoint-every-sec 0] [--delete-ckpt-on-complete]
                        [--stop-after-steps K] [--progress-every-sec 5] [--quiet-progress]
                        [--pause-file PATH] [--stop-file PATH] [--pause-mode wait|exit]
                        [--cooldown-every-patients 0] [--cooldown-every-minutes 0] [--cooldown-seconds 0]
                        [--cohort-done 0] [--cohort-total 0]
                        [--step-hashes-dir DIR] [--telemetry-json PATH]
                        [--live-port PORT] [--live-sample-ms 5] [--repeat 1]
                    """);
            return 0;
        }

        Path graphPath = Path.of(opts.get("--graph"));
        long stimulusId = Long.parseUnsignedLong(opts.get("--stimulus"));
        String mode = opts.getOrDefault("--mode", "batch_fused");
        int threadsReq = Integer.parseInt(opts.getOrDefault("--threads", "0"));
        int threads = threadsReq <= 0
                ? Math.max(1, Math.min(Runtime.getRuntime().availableProcessors(), 16))
                : threadsReq;
        int batchSize = Integer.parseInt(opts.getOrDefault("--batch-size", "8"));
        int fuseK = Integer.parseInt(opts.getOrDefault("--fuse-k", "2"));
        double threshold = Double.parseDouble(opts.getOrDefault("--threshold", "0.001"));
        int minimum = Integer.parseInt(opts.getOrDefault("--min-duration-ms", "5"));
        int warmup = Integer.parseInt(opts.getOrDefault("--warmup-ms", "0"));
        int jitWarmupSteps = Integer.parseInt(opts.getOrDefault("--jit-warmup-steps", "0"));
        boolean collectMetrics = opts.containsKey("--collect-metrics");
        boolean saveCandidateIds = opts.containsKey("--save-candidate-ids");
        boolean noSaveMaps = opts.containsKey("--no-save-maps");
        boolean deleteCkptOnComplete = opts.containsKey("--delete-ckpt-on-complete");
        boolean quietProgress = opts.containsKey("--quiet-progress");
        Path outDir = opts.containsKey("--out-dir") ? Path.of(opts.get("--out-dir")) : null;
        Path ckptDir = opts.containsKey("--checkpoint-dir") ? Path.of(opts.get("--checkpoint-dir")) : null;
        long ckptEverySec = Long.parseLong(opts.getOrDefault("--checkpoint-every-sec", "0"));
        long progressEverySec = quietProgress ? 0L : Long.parseLong(opts.getOrDefault("--progress-every-sec", "5"));
        Path pauseFile = opts.containsKey("--pause-file") ? Path.of(opts.get("--pause-file")) : null;
        Path stopFile = opts.containsKey("--stop-file") ? Path.of(opts.get("--stop-file")) : null;
        String pauseMode = opts.getOrDefault("--pause-mode", "wait");
        int cooldownEveryPatients = Integer.parseInt(opts.getOrDefault("--cooldown-every-patients", "0"));
        int cooldownEveryMinutes = Integer.parseInt(opts.getOrDefault("--cooldown-every-minutes", "0"));
        int cooldownSeconds = Integer.parseInt(opts.getOrDefault("--cooldown-seconds", "0"));
        int cohortDoneBase = Integer.parseInt(opts.getOrDefault("--cohort-done", "0"));
        int cohortTotalOpt = Integer.parseInt(opts.getOrDefault("--cohort-total", "0"));
        int stopAfterSteps = Integer.parseInt(opts.getOrDefault("--stop-after-steps", "0"));
        Path hashDir = opts.containsKey("--step-hashes-dir") ? Path.of(opts.get("--step-hashes-dir")) : null;
        Path telemetryPath = opts.containsKey("--telemetry-json") ? Path.of(opts.get("--telemetry-json")) : null;
        int livePort = Integer.parseInt(opts.getOrDefault("--live-port", "-1"));
        int liveSampleMs = Integer.parseInt(opts.getOrDefault("--live-sample-ms", "5"));
        int liveMaxPts = Integer.parseInt(opts.getOrDefault("--live-max-points", "32768"));
        int repeat = Math.max(1, Integer.parseInt(opts.getOrDefault("--repeat", "1")));

        // 1. Load the SINGLE shared immutable FlyWire graph ONCE
        SharedFlyWireGraph graph = SharedFlyWireGraph.load(graphPath, stimulusId);
        MultiPatientEngine engine = new MultiPatientEngine(graph);

        // 2. Load patient jobs (either from TSV drive files or zero-disk stdin stream)
        List<JobMeta> metas = new ArrayList<>();
        MultiPatientEngine.PatientJob[] jobs;
        if (opts.containsKey("--stream-stdin")) {
            jobs = readJobsFromStdin(metas, warmup, threshold, minimum);
        } else if (opts.containsKey("--batch-tsv")) {
            jobs = readJobsFromTsv(Path.of(opts.get("--batch-tsv")), metas, warmup, threshold, minimum);
        } else {
            throw new IllegalArgumentException("Specify either --batch-tsv or --stream-stdin");
        }
        int cohortTotal = cohortTotalOpt > 0 ? cohortTotalOpt : (cohortDoneBase + jobs.length);

        // 3. Optional JIT warmup before timed measurement
        double jitWarmupSec = 0.0;
        if (jitWarmupSteps > 0) {
            jitWarmupSec = engine.jitWarmup(jitWarmupSteps, threads, mode, fuseK);
        }

        // 4. Optional Live Visualization Hub
        LiveVizHub liveViz = null;
        if (livePort >= 0) {
            String[] ids = new String[jobs.length];
            String[] grps = new String[jobs.length];
            int[] totSteps = new int[jobs.length];
            for (int i = 0; i < jobs.length; i++) {
                ids[i] = jobs[i].patientId();
                grps[i] = jobs[i].group();
                totSteps[i] = (stopAfterSteps > 0) ? Math.min(jobs[i].steps(), stopAfterSteps) : jobs[i].steps();
            }
            liveViz = new LiveVizHub(livePort, ids, grps, totSteps, DEFAULT_CHANNELS, threshold, liveSampleMs, liveMaxPts);
            System.out.println("LIVE_VIZ_URL=http://127.0.0.1:" + liveViz.port());
            System.out.flush();
        }

        // 5. Optional per-(patient, channel, step) bitwise hash recorder
        long[][][] outHashes = null;
        long[][][] phHashes = null;
        double[][][] sums = null;
        double[][][] maxs = null;
        int[][][] nnzs = null;
        MultiPatientEngine.ChannelStepHashObserver hashObs = null;
        if (hashDir != null) {
            Files.createDirectories(hashDir);
            outHashes = new long[jobs.length][][];
            phHashes = new long[jobs.length][][];
            sums = new double[jobs.length][][];
            maxs = new double[jobs.length][][];
            nnzs = new int[jobs.length][][];
            for (int i = 0; i < jobs.length; i++) {
                int s = (stopAfterSteps > 0) ? Math.min(jobs[i].steps(), stopAfterSteps) : jobs[i].steps();
                outHashes[i] = new long[s][CHANNELS];
                phHashes[i] = new long[s][CHANNELS];
                sums[i] = new double[s][CHANNELS];
                maxs[i] = new double[s][CHANNELS];
                nnzs[i] = new int[s][CHANNELS];
            }
            final long[][][] fOut = outHashes, fPh = phHashes;
            final double[][][] fSum = sums, fMax = maxs;
            final int[][][] fNnz = nnzs;
            hashObs = (patIdx, step, origC, oH, pH, sum, max, nnz) -> {
                fOut[patIdx][step][origC] = oH;
                fPh[patIdx][step][origC] = pH;
                fSum[patIdx][step][origC] = sum;
                fMax[patIdx][step][origC] = max;
                fNnz[patIdx][step][origC] = nnz;
            };
        }

        // 6. Runtime controls: immediate atomic save, periodic RINGSCHK v2 checkpointing, live progress,
        //    safe PAUSE / Ctrl+C handling, and thermal cooldowns
        if (outDir != null && !noSaveMaps) Files.createDirectories(outDir);
        if (ckptDir != null) Files.createDirectories(ckptDir);

        final AtomicBoolean stopRequested = new AtomicBoolean(false);
        final AtomicBoolean engineFinished = new AtomicBoolean(false);
        final CountDownLatch safeStopLatch = new CountDownLatch(1);
        Thread shutdownHook = new Thread(() -> {
            if (!engineFinished.get()) {
                shutdownTriggered.set(true);
                stopRequested.set(true);
                System.err.println("\n[STOP] Interrupt received - finishing current step and saving exact checkpoint...");
                System.err.flush();
                try {
                    safeStopLatch.await(45, TimeUnit.SECONDS);
                } catch (InterruptedException ignored) {
                }
            }
        }, "rings-graceful-shutdown");
        Runtime.getRuntime().addShutdownHook(shutdownHook);

        final long sessionT0 = System.nanoTime();
        final AtomicInteger savedInSession = new AtomicInteger(0);
        final boolean[] alreadySaved = new boolean[jobs.length];

        MultiPatientEngine.PatientCompletionListener completionListener = (oc) -> {
            int i = oc.patientIndex();
            JobMeta jm = metas.get(i);
            MultiPatientEngine.PatientJob job = jobs[i];
            int targetStep = (stopAfterSteps > 0) ? Math.min(job.steps(), stopAfterSteps) : job.steps();
            int scored = Math.max(0, targetStep - warmup);
            if (outDir != null && !noSaveMaps) {
                Path mapFile = outDir.resolve(oc.patientId() + ".responses.bin");
                PatientScorer.writeResponseMap(mapFile, oc.qualifiedFlags(), scored, minimum, threshold);
                Path sumFile = outDir.resolve(oc.patientId() + ".summary.json");
                writePatientSummaryJson(sumFile, jm, job, oc, saveCandidateIds);
            }
            boolean cleanedCkpt = false;
            if (ckptDir != null) {
                Path ckFile = ckptDir.resolve(oc.patientId() + ".ckpt.bin");
                if (deleteCkptOnComplete && stopAfterSteps <= 0) {
                    cleanedCkpt = Files.deleteIfExists(ckFile);
                    Files.deleteIfExists(ckptDir.resolve(oc.patientId() + ".ckpt.bin.tmp"));
                } else if (oc.finalCheckpoint() != null) {
                    CheckpointIO.write(ckFile, oc.finalCheckpoint());
                }
            }
            alreadySaved[i] = true;
            int doneSess = savedInSession.incrementAndGet();
            if (!quietProgress) {
                int doneAll = cohortDoneBase + doneSess;
                double sessionElSec = (System.nanoTime() - sessionT0) * 1e-9;
                int remAll = Math.max(0, cohortTotal - doneAll);
                double avgSecPerPat = sessionElSec / doneSess;
                double etaCohortSec = remAll * avgSecPerPat;
                int nResp = oc.scorer().collectResponderDetails().length;
                int nCand = oc.scorer().bounds.unionCandidateCount();
                System.err.printf(Locale.ROOT,
                        "[SAVED %d/%d] %s (%s) responders=%d candidates=%d compute=%s%s | session=%s | cohort_ETA=%s%n",
                        doneAll, cohortTotal, oc.patientId(), oc.group(), nResp, nCand,
                        fmtDur(oc.computeSeconds()),
                        cleanedCkpt ? " | ckpt cleaned" : "",
                        fmtDur(sessionElSec),
                        remAll > 0 ? fmtDur(etaCohortSec) : "0s");
                System.err.flush();
            }
        };

        MultiPatientEngine.CheckpointListener checkpointListener = (ckptDir != null) ? (ck, reason) -> {
            long t0 = System.nanoTime();
            Path ckFile = ckptDir.resolve(ck.patientId + ".ckpt.bin");
            CheckpointIO.write(ckFile, ck);
            double wrSec = (System.nanoTime() - t0) * 1e-9;
            if (!quietProgress) {
                double pct = ck.totalSteps > 0 ? (100.0 * ck.averageCompletedSteps() / ck.totalSteps) : 0.0;
                double mb = Files.exists(ckFile) ? (Files.size(ckFile) / 1048576.0) : (ck.estimatedBytes() / 1048576.0);
                System.err.printf(Locale.ROOT,
                        "[CKPT %s] %s min=%d/avg=%.0f/max=%d / %d ms (%.1f%%, %.1f MB in %.2fs) -> %s%n",
                        reason, ck.patientId, ck.completedSteps, ck.averageCompletedSteps(), ck.maxCompletedSteps(),
                        ck.totalSteps, pct, mb, wrSec, ckFile.getFileName());
                System.err.flush();
            }
        } : null;

        MultiPatientEngine.ProgressListener progressListener = (!quietProgress && progressEverySec > 0) ? (snap) -> {
            double pct = snap.totalMs() > 0 ? (100.0 * snap.avgMs() / snap.totalMs()) : 0.0;
            String etaStr = snap.etaSec() >= 0.0 ? fmtDur(snap.etaSec()) : "?";
            System.err.printf(Locale.ROOT,
                    "[PROGRESS %d/%d] %s | %.0f/%d ms (%.1f%%, min=%d max=%d, actCh=%d/%d) | elapsed=%s | speed=%.4f pat-s/s | ETA=%s | heap=%.0f MB%n",
                    snap.cohortDone(), snap.cohortTotal(), snap.label(),
                    snap.avgMs(), snap.totalMs(), pct, snap.minMs(), snap.maxMs(),
                    snap.activeChannels(), snap.totalChannels(),
                    fmtDur(snap.elapsedSec()), snap.speedPatSecPerSec(), etaStr, snap.usedHeapMb());
            System.err.flush();
        } : null;

        MultiPatientEngine.StatusListener statusListener = (!quietProgress) ? (msg) -> {
            System.err.println(msg);
            System.err.flush();
        } : null;

        // 7. Execute (optionally repeated for benchmark statistics)
        MultiPatientEngine.BatchResult lastResult = null;
        List<MultiPatientEngine.EngineTelemetry> allRuns = new ArrayList<>(repeat);
        boolean exportFinalCkpt = (ckptDir != null) && (!deleteCkptOnComplete || stopAfterSteps > 0);
        try {
            for (int r = 0; r < repeat; r++) {
                boolean isFinalRepeat = (r == repeat - 1);
                MultiPatientEngine.RuntimeControls controls = isFinalRepeat
                        ? new MultiPatientEngine.RuntimeControls(
                                stopRequested, pauseFile, stopFile, pauseMode,
                                ckptEverySec, progressEverySec,
                                cooldownEveryPatients, cooldownEveryMinutes, cooldownSeconds,
                                cohortDoneBase, cohortTotal,
                                completionListener, checkpointListener, progressListener, statusListener)
                        : null;
                MultiPatientEngine.RunConfig cfg = new MultiPatientEngine.RunConfig(
                        mode, threads, batchSize, fuseK, collectMetrics,
                        isFinalRepeat && exportFinalCkpt,
                        stopAfterSteps, liveViz, isFinalRepeat ? hashObs : null, controls);
                lastResult = engine.runBatch(jobs, cfg);
                allRuns.add(lastResult.telemetry());
                if (lastResult.paused()) break;
            }
            if (liveViz != null) liveViz.markFinished();
        } finally {
            if (liveViz != null) liveViz.close();
            engineFinished.set(true);
            safeStopLatch.countDown();
            if (!shutdownTriggered.get()) {
                try {
                    Runtime.getRuntime().removeShutdownHook(shutdownHook);
                } catch (IllegalStateException ignored) {
                }
            }
        }

        boolean paused = lastResult != null && lastResult.paused();

        // 8. Save step hashes if requested (for completed patients)
        if (hashDir != null && outHashes != null && lastResult != null) {
            for (int i = 0; i < jobs.length; i++) {
                if (lastResult.outcomes()[i] == null) continue;
                Path hf = hashDir.resolve(jobs[i].patientId() + ".hashes.tsv");
                try (BufferedWriter bw = Files.newBufferedWriter(hf, StandardCharsets.UTF_8)) {
                    bw.write("step\tchannel\tout_hash\tphase_hash\tsum\tmax\tnnz\n");
                    int sLen = outHashes[i].length;
                    for (int t = 0; t < sLen; t++) {
                        for (int c = 0; c < CHANNELS; c++) {
                            bw.write(String.format(Locale.ROOT, "%d\t%d\t%016x\t%016x\t%.17g\t%.17g\t%d%n",
                                    t, c, outHashes[i][t][c], phHashes[i][t][c],
                                    sums[i][t][c], maxs[i][t][c], nnzs[i][t][c]));
                        }
                    }
                }
            }
        }

        // 9. Emit structured telemetry JSON
        String telJson = formatTelemetryJson(allRuns, jitWarmupSec, graph, paused);
        if (telemetryPath != null) {
            if (telemetryPath.getParent() != null) Files.createDirectories(telemetryPath.getParent());
            Path tmp = telemetryPath.resolveSibling(telemetryPath.getFileName().toString() + ".tmp");
            Files.writeString(tmp, telJson, StandardCharsets.UTF_8);
            Files.move(tmp, telemetryPath, StandardCopyOption.REPLACE_EXISTING);
        }
        System.out.println(telJson);
        System.out.flush();
        if (paused && !quietProgress) {
            System.err.println("[PAUSED] Safe stop complete. Re-run the same command to automatically resume from saved checkpoint(s).");
            System.err.flush();
        }
        return paused ? EXIT_PAUSED : 0;
    }

    private static String fmtDur(double sec) {
        if (!Double.isFinite(sec) || sec < 0.0) return "?";
        long s = Math.round(sec);
        long h = s / 3600;
        long m = (s % 3600) / 60;
        long r = s % 60;
        if (h > 0) return String.format(Locale.ROOT, "%dh%02dm%02ds", h, m, r);
        if (m > 0) return String.format(Locale.ROOT, "%dm%02ds", m, r);
        return String.format(Locale.ROOT, "%.1fs", sec);
    }

    private static MultiPatientEngine.PatientJob[] readJobsFromTsv(
            Path tsvPath, List<JobMeta> metas, int warmup, double threshold, int minimum) throws Exception {
        List<String> lines = Files.readAllLines(tsvPath, StandardCharsets.UTF_8);
        List<MultiPatientEngine.PatientJob> jobs = new ArrayList<>();
        int idx = 0;
        for (String raw : lines) {
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("#") || line.startsWith("patient_id\t")) continue;
            String[] parts = line.split("\t", -1);
            if (parts.length < 3) throw new IllegalArgumentException("Bad batch TSV line: " + line);
            String pid = parts[0].trim();
            String grp = parts[1].trim();
            Path drvPath = Path.of(parts[2].trim());
            int startMs = parts.length > 3 && !parts[3].isBlank() ? Integer.parseInt(parts[3].trim()) : 0;
            int endMs = parts.length > 4 && !parts[4].isBlank() ? Integer.parseInt(parts[4].trim()) : 0;
            String sha = parts.length > 5 && !parts[5].isBlank() ? parts[5].trim() : sha256File(drvPath);
            Path ckPath = parts.length > 6 && !parts[6].isBlank() ? Path.of(parts[6].trim()) : null;

            double[] drive = readRingseegDrive(drvPath);
            int steps = drive.length / CHANNELS;
            if (endMs <= startMs) endMs = startMs + steps;
            CheckpointIO.PatientCheckpoint ck = (ckPath != null && Files.isRegularFile(ckPath))
                    ? CheckpointIO.read(ckPath) : null;
            metas.add(new JobMeta(idx, pid, grp, startMs, endMs, sha, drvPath, ckPath));
            jobs.add(new MultiPatientEngine.PatientJob(idx, pid, grp, sha, drive, steps, warmup, threshold, minimum, ck));
            idx++;
        }
        if (jobs.isEmpty()) throw new IllegalArgumentException("No patient rows found in " + tsvPath);
        return jobs.toArray(new MultiPatientEngine.PatientJob[0]);
    }

    /** Reads zero-disk-temp RINGSMDV binary pack directly from System.in. */
    private static MultiPatientEngine.PatientJob[] readJobsFromStdin(
            List<JobMeta> metas, int warmup, double threshold, int minimum) throws Exception {
        DataInputStream in = new DataInputStream(new BufferedInputStream(System.in, 1 << 20));
        byte[] magic = new byte[8];
        in.readFully(magic);
        if (!Arrays.equals(magic, "RINGSMDV".getBytes(StandardCharsets.US_ASCII))) {
            throw new IOException("Expected RINGSMDV magic on stdin");
        }
        int numPatients = Integer.reverseBytes(in.readInt());
        if (numPatients < 1) throw new IOException("Invalid RINGSMDV patient count: " + numPatients);
        MultiPatientEngine.PatientJob[] jobs = new MultiPatientEngine.PatientJob[numPatients];
        for (int i = 0; i < numPatients; i++) {
            String pid = readLenUtf8(in);
            String grp = readLenUtf8(in);
            String sha = readLenUtf8(in);
            int startMs = Integer.reverseBytes(in.readInt());
            int endMs = Integer.reverseBytes(in.readInt());
            int steps = Integer.reverseBytes(in.readInt());
            int ch = Integer.reverseBytes(in.readInt());
            String ckStr = readLenUtf8(in);
            if (ch != CHANNELS || steps < 1) {
                throw new IOException("Invalid RINGSMDV dimensions for " + pid);
            }
            int total = steps * CHANNELS;
            double[] drive = new double[total];
            byte[] raw = new byte[total * 8];
            in.readFully(raw);
            ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer().get(drive);
            Path ckPath = ckStr.isEmpty() ? null : Path.of(ckStr);
            CheckpointIO.PatientCheckpoint ck = (ckPath != null && Files.isRegularFile(ckPath))
                    ? CheckpointIO.read(ckPath) : null;
            metas.add(new JobMeta(i, pid, grp, startMs, endMs, sha, null, ckPath));
            jobs[i] = new MultiPatientEngine.PatientJob(i, pid, grp, sha, drive, steps, warmup, threshold, minimum, ck);
        }
        return jobs;
    }

    private static String readLenUtf8(DataInputStream in) throws IOException {
        int len = Integer.reverseBytes(in.readInt());
        if (len < 0 || len > 1_000_000) throw new IOException("Invalid UTF-8 length: " + len);
        if (len == 0) return "";
        byte[] b = new byte[len];
        in.readFully(b);
        return new String(b, StandardCharsets.UTF_8);
    }

    private static double[] readRingseegDrive(Path path) throws IOException {
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = ch.size();
            if (size < 16) throw new IOException("Truncated RINGSEEG drive: " + path);
            ByteBuffer hdr = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
            while (hdr.hasRemaining()) if (ch.read(hdr) < 0) throw new IOException("EOF");
            hdr.flip();
            byte[] magic = new byte[8];
            hdr.get(magic);
            if (!Arrays.equals(magic, "RINGSEEG".getBytes(StandardCharsets.US_ASCII))) {
                throw new IOException("Expected RINGSEEG header in " + path);
            }
            int samples = hdr.getInt();
            int channels = hdr.getInt();
            if (channels != CHANNELS || samples < 1 || size != 16L + 8L * samples * channels) {
                throw new IOException("Invalid RINGSEEG dimensions in " + path);
            }
            int total = samples * channels;
            double[] drive = new double[total];
            ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
            int rem = total, idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                while (buf.hasRemaining()) if (ch.read(buf) < 0) throw new IOException("EOF");
                buf.flip();
                buf.asDoubleBuffer().get(drive, idx, take);
                idx += take;
                rem -= take;
            }
            return drive;
        }
    }

    private static String sha256File(Path path) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        byte[] buf = new byte[65536];
        try (var in = Files.newInputStream(path)) {
            int n;
            while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
        }
        StringBuilder sb = new StringBuilder(64);
        for (byte b : md.digest()) sb.append(String.format("%02x", b & 0xFF));
        return sb.toString();
    }

    private static void writePatientSummaryJson(
            Path file, JobMeta jm, MultiPatientEngine.PatientJob job,
            MultiPatientEngine.PatientOutcome oc, boolean saveCandidateIds) throws IOException {
        PatientScorer sc = oc.scorer();
        SharedFlyWireGraph.PatientBounds pb = sc.bounds;
        PatientScorer.ResponderDetail[] details = sc.collectResponderDetails();
        int[] respByCh = new int[CHANNELS];
        for (PatientScorer.ResponderDetail d : details) respByCh[d.channel()]++;
        double[] maxQualAmp = sc.maxQualifiedAmplitudeByChannel();
        double[] maxCandAmp = sc.maxCandidateAmplitudeByChannel();

        StringBuilder sb = new StringBuilder(65536);
        sb.append("{\n");
        sb.append("  \"patient_id\": \"").append(esc(oc.patientId())).append("\",\n");
        sb.append("  \"group\": \"").append(esc(oc.group())).append("\",\n");
        sb.append("  \"window_start_ms\": ").append(jm.startMs()).append(",\n");
        sb.append("  \"window_end_ms\": ").append(jm.endMs()).append(",\n");
        sb.append("  \"steps\": ").append(job.steps()).append(",\n");
        sb.append("  \"warmup_ms\": ").append(job.warmup()).append(",\n");
        sb.append("  \"threshold\": ").append(job.threshold()).append(",\n");
        sb.append("  \"min_duration_ms\": ").append(job.minimum()).append(",\n");
        sb.append("  \"drive_sha256\": \"").append(esc(jm.driveSha256())).append("\",\n");
        sb.append("  \"collect_metrics\": ").append(sc.collectMetrics).append(",\n");
        sb.append("  \"compute_seconds\": ").append(String.format(Locale.ROOT, "%.6f", oc.computeSeconds())).append(",\n");
        sb.append("  \"bound_verify_seconds\": ").append(String.format(Locale.ROOT, "%.6f", oc.boundVerifySeconds())).append(",\n");
        sb.append("  \"all_channels_bound_verified\": ").append(pb.allChannelsVerified()).append(",\n");
        sb.append("  \"patient_max_pos_drive\": ").append(String.format(Locale.ROOT, "%.12g", pb.patientMaxPosDrive())).append(",\n");
        sb.append("  \"union_potential_candidates\": ").append(pb.unionCandidateCount()).append(",\n");
        sb.append("  \"total_responders_across_28ch\": ").append(details.length).append(",\n");

        sb.append("  \"channels\": [\n");
        for (int c = 0; c < CHANNELS; c++) {
            SharedFlyWireGraph.ChannelBound cb = pb.channels()[c];
            sb.append("    {");
            sb.append("\"channel_index\": ").append(c)
              .append(", \"channel_name\": \"").append(DEFAULT_CHANNELS[c]).append('"')
              .append(", \"bound_verified\": ").append(cb.verified())
              .append(", \"max_pos_drive\": ").append(String.format(Locale.ROOT, "%.12g", cb.maxPosDrive()))
              .append(", \"potential_candidates\": ").append(cb.candidateCount())
              .append(", \"actual_responders\": ").append(respByCh[c])
              .append(", \"max_qualified_output_amp\": ").append(String.format(Locale.ROOT, "%.12g", maxQualAmp[c]))
              .append(", \"max_candidate_output_amp\": ").append(String.format(Locale.ROOT, "%.12g", maxCandAmp[c]));
            if (saveCandidateIds && cb.candidateFlywireIds() != null) {
                sb.append(", \"potential_candidate_flywire_ids\": [");
                long[] fw = cb.candidateFlywireIds();
                for (int k = 0; k < fw.length; k++) {
                    if (k > 0) sb.append(',');
                    sb.append(fw[k]);
                }
                sb.append(']');
            }
            sb.append('}').append(c + 1 < CHANNELS ? ",\n" : "\n");
        }
        sb.append("  ],\n");

        sb.append("  \"responders\": [\n");
        for (int k = 0; k < details.length; k++) {
            PatientScorer.ResponderDetail d = details[k];
            sb.append("    {")
              .append("\"ch\": ").append(d.channel())
              .append(", \"node\": ").append(d.origNode())
              .append(", \"flywire_id\": ").append(d.flywireId())
              .append(", \"first_ms\": ").append(d.firstResponseMs())
              .append(", \"episodes\": ").append(d.episodeCount())
              .append(", \"duration_ms\": ").append(d.totalDurationMs())
              .append(", \"max_amp\": ").append(String.format(Locale.ROOT, "%.10g", d.maxOutputAmp()))
              .append('}').append(k + 1 < details.length ? ",\n" : "\n");
        }
        sb.append("  ]\n");
        sb.append("}\n");

        Path tmp = file.resolveSibling(file.getFileName().toString() + ".tmp");
        Files.writeString(tmp, sb.toString(), StandardCharsets.UTF_8);
        Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING);
    }

    private static String formatTelemetryJson(List<MultiPatientEngine.EngineTelemetry> runs,
                                              double jitWarmupSec, SharedFlyWireGraph graph,
                                              boolean paused) {
        MultiPatientEngine.EngineTelemetry last = runs.get(runs.size() - 1);
        double[] tps = new double[runs.size()];
        double[] walls = new double[runs.size()];
        for (int i = 0; i < runs.size(); i++) {
            tps[i] = runs.get(i).throughputPatientSecPerSec();
            walls[i] = runs.get(i).totalWallSeconds();
        }
        Arrays.sort(tps);
        Arrays.sort(walls);
        double medTp = tps[tps.length / 2];
        double medWall = walls[walls.length / 2];

        StringBuilder sb = new StringBuilder(4096);
        sb.append("{\n");
        sb.append("  \"mode\": \"").append(esc(last.mode())).append("\",\n");
        sb.append("  \"kernel\": \"").append(esc(last.kernelName())).append("\",\n");
        sb.append("  \"paused\": ").append(paused).append(",\n");
        sb.append("  \"nodes\": ").append(graph.nodes).append(",\n");
        sb.append("  \"edges\": ").append(graph.totalEdges).append(",\n");
        sb.append("  \"tiles\": ").append(graph.tiledMode ? graph.tiles.length : 0).append(",\n");
        sb.append("  \"tile_bits\": ").append(graph.tileBits).append(",\n");
        sb.append("  \"threads\": ").append(last.threads()).append(",\n");
        sb.append("  \"batch_size\": ").append(last.batchSize()).append(",\n");
        sb.append("  \"fuse_k\": ").append(last.fuseK()).append(",\n");
        sb.append("  \"num_patients\": ").append(last.numPatients()).append(",\n");
        sb.append("  \"repeats\": ").append(runs.size()).append(",\n");
        sb.append("  \"jit_warmup_seconds\": ").append(fmt(jitWarmupSec)).append(",\n");
        sb.append("  \"graph_load_seconds\": ").append(fmt(last.graphLoadSeconds())).append(",\n");
        sb.append("  \"graph_prepare_seconds\": ").append(fmt(last.graphPrepareSeconds())).append(",\n");
        sb.append("  \"median_wall_seconds\": ").append(fmt(medWall)).append(",\n");
        sb.append("  \"median_throughput_patient_sec_per_sec\": ").append(fmt(medTp)).append(",\n");
        sb.append("  \"runs\": [\n");
        for (int i = 0; i < runs.size(); i++) {
            MultiPatientEngine.EngineTelemetry r = runs.get(i);
            sb.append("    {");
            sb.append("\"total_patient_eeg_seconds\": ").append(fmt(r.totalPatientEegSeconds()))
              .append(", \"simulation_seconds\": ").append(fmt(r.simulationSeconds()))
              .append(", \"total_wall_seconds\": ").append(fmt(r.totalWallSeconds()))
              .append(", \"throughput\": ").append(fmt(r.throughputPatientSecPerSec()))
              .append(", \"bound_verify_seconds\": ").append(fmt(r.boundVerifySeconds()))
              .append(", \"push_thread_seconds\": ").append(fmt(r.pushSeconds()))
              .append(", \"node_phase_thread_seconds\": ").append(fmt(r.nodePhaseSeconds()))
              .append(", \"barrier_thread_seconds\": ").append(fmt(r.barrierSeconds()))
              .append(", \"sparse_wall_seconds\": ").append(fmt(r.sparseSeconds()))
              .append(", \"dense_steps\": ").append(r.denseSteps())
              .append(", \"sparse_steps\": ").append(r.sparseSteps())
              .append(", \"skipped_steps\": ").append(r.skippedSteps())
              .append(", \"dead_channel_steps\": ").append(r.deadChannelSteps())
              .append(", \"hot_tiles_rebuilds\": ").append(r.hotTilesRebuilds())
              .append(", \"hot_tiles_hits\": ").append(r.hotTilesHits())
              .append(", \"hot_tiles_misses\": ").append(r.hotTilesMisses())
              .append(", \"lane_updates\": ").append(r.laneUpdates())
              .append(", \"used_heap_mb\": ").append(String.format(Locale.ROOT, "%.1f", r.usedHeapAfterMb()))
              .append(", \"max_heap_mb\": ").append(String.format(Locale.ROOT, "%.1f", r.maxHeapMb()))
              .append(", \"gc_count\": ").append(r.gcCountDelta())
              .append(", \"gc_time_seconds\": ").append(fmt(r.gcTimeSecondsDelta()));
            sb.append('}').append(i + 1 < runs.size() ? ",\n" : "\n");
        }
        sb.append("  ]\n");
        sb.append("}\n");
        return sb.toString();
    }

    private static String fmt(double v) {
        return String.format(Locale.ROOT, "%.6f", v);
    }

    private static String esc(String s) {
        return s == null ? "" : s.replace("\\", "\\\\").replace("\"", "\\\"");
    }
}
