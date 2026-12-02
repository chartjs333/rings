import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileStore;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;

/**
 * Exact mid-recording binary state checkpoint/resume ({@code RINGSCHK} v2) with explicit
 * pre-write free-disk-space verification.
 *
 * <p>Stores dynamic state in canonical {@code (origNode, origChannel)} order along with exact
 * per-channel clocks {@code channelTick[28]}, so an active simulation with independent channel
 * clocks can be checkpointed at any step boundary (periodically or on safe pause / Ctrl+C) and
 * resumed 100% bit-identically in the same or any other execution mode.
 */
public final class CheckpointIO {
    private static final byte[] MAGIC = "RINGSCHK".getBytes(StandardCharsets.US_ASCII);
    private static final int VERSION_1 = 1;
    private static final int VERSION_2 = 2;
    private static final long MIN_FREE_MARGIN_BYTES = 256L * 1024L * 1024L;

    /** Canonical per-patient dynamic + scoring state at exact per-channel ticks {@code channelTick[28]}. */
    public static final class PatientCheckpoint {
        public final String patientId;
        public final String group;
        public final int nodes;
        /** Minimum completed tick across all 28 channels (for display/legacy compatibility). */
        public final int completedSteps;
        /** Exact completed tick per original channel {@code 0..27}. */
        public final int[] channelTick;
        public final int totalSteps;
        public final int warmup;
        public final double threshold;
        public final int minimum;
        public final boolean collectMetrics;
        public final String driveSha256;

        // Per-channel [28]
        public final double[] sharedPhase;
        // Per-(origNode * 28 + origCh)
        public final double[] phase;
        public final double[] prevOutput;
        public final int[] sleepTick;
        public final byte[] nodeState; // 0 = unmaterialized, 1 = awake, 2 = sleeping

        // Per-candidate scoring state
        public final int numCandidates;
        public final int[] candToOrig;
        public final int[] streak;
        public final byte[] qualified;
        public final int[] firstResponseMs;
        public final int[] episodeCount;
        public final int[] totalDurationMs;
        public final double[] maxOutputAmp;

        public PatientCheckpoint(String patientId, String group, int nodes, int completedSteps,
                                 int[] channelTick, int totalSteps, int warmup, double threshold, int minimum,
                                 boolean collectMetrics, String driveSha256,
                                 double[] sharedPhase, double[] phase, double[] prevOutput,
                                 int[] sleepTick, byte[] nodeState,
                                 int numCandidates, int[] candToOrig,
                                 int[] streak, byte[] qualified,
                                 int[] firstResponseMs, int[] episodeCount,
                                 int[] totalDurationMs, double[] maxOutputAmp) {
            this.patientId = patientId;
            this.group = group;
            this.nodes = nodes;
            this.channelTick = channelTick != null ? channelTick : uniformTicks(completedSteps);
            int minT = this.channelTick[0];
            for (int c = 1; c < SharedFlyWireGraph.CHANNELS; c++) {
                if (this.channelTick[c] < minT) minT = this.channelTick[c];
            }
            this.completedSteps = minT;
            this.totalSteps = totalSteps;
            this.warmup = warmup;
            this.threshold = threshold;
            this.minimum = minimum;
            this.collectMetrics = collectMetrics;
            this.driveSha256 = driveSha256;
            this.sharedPhase = sharedPhase;
            this.phase = phase;
            this.prevOutput = prevOutput;
            this.sleepTick = sleepTick;
            this.nodeState = nodeState;
            this.numCandidates = numCandidates;
            this.candToOrig = candToOrig;
            this.streak = streak;
            this.qualified = qualified;
            this.firstResponseMs = firstResponseMs;
            this.episodeCount = episodeCount;
            this.totalDurationMs = totalDurationMs;
            this.maxOutputAmp = maxOutputAmp;
        }

        private static int[] uniformTicks(int steps) {
            int[] arr = new int[SharedFlyWireGraph.CHANNELS];
            Arrays.fill(arr, steps);
            return arr;
        }

        public double averageCompletedSteps() {
            long sum = 0L;
            for (int t : channelTick) sum += t;
            return (double) sum / SharedFlyWireGraph.CHANNELS;
        }

        public int maxCompletedSteps() {
            int m = channelTick[0];
            for (int c = 1; c < SharedFlyWireGraph.CHANNELS; c++) if (channelTick[c] > m) m = channelTick[c];
            return m;
        }

        public long estimatedBytes() {
            long perNodeCh = (long) nodes * SharedFlyWireGraph.CHANNELS;
            long base = 256L + perNodeCh * (8 + 8 + 4 + 1);
            long cand = (long) numCandidates * (4L + SharedFlyWireGraph.CHANNELS * (4 + 1 + (collectMetrics ? 20 : 0)));
            return base + cand;
        }
    }

    /** Checks that the destination filesystem has enough usable space for {@code bytesNeeded + margin}. */
    public static void ensureDiskSpace(Path targetFile, long bytesNeeded) throws IOException {
        Path parent = targetFile.toAbsolutePath().getParent();
        if (parent != null) Files.createDirectories(parent);
        Path probe = (parent != null && Files.exists(parent)) ? parent : Path.of(".").toAbsolutePath();
        FileStore store = Files.getFileStore(probe);
        long usable = store.getUsableSpace();
        long margin = (bytesNeeded < (16L << 20)) ? Math.max(16L << 20, bytesNeeded * 2L) : MIN_FREE_MARGIN_BYTES;
        long required = bytesNeeded + margin;
        if (usable < required) {
            throw new IOException(String.format(
                    "Insufficient free disk space on %s for %s: need %.1f MB (+%.0f MB margin), available %.1f MB",
                    store.name(), targetFile, bytesNeeded / 1048576.0, margin / 1048576.0, usable / 1048576.0));
        }
    }

    public static void write(Path file, PatientCheckpoint ckpt) throws IOException {
        ensureDiskSpace(file, ckpt.estimatedBytes());
        Path tmp = file.resolveSibling(file.getFileName().toString() + ".tmp");
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(tmp), 256 * 1024))) {
            out.write(MAGIC);
            out.writeInt(VERSION_2);
            out.writeUTF(ckpt.patientId);
            out.writeUTF(ckpt.group);
            out.writeUTF(ckpt.driveSha256 != null ? ckpt.driveSha256 : "");
            out.writeInt(ckpt.nodes);
            out.writeInt(ckpt.completedSteps);
            for (int c = 0; c < SharedFlyWireGraph.CHANNELS; c++) out.writeInt(ckpt.channelTick[c]);
            out.writeInt(ckpt.totalSteps);
            out.writeInt(ckpt.warmup);
            out.writeDouble(ckpt.threshold);
            out.writeInt(ckpt.minimum);
            out.writeBoolean(ckpt.collectMetrics);

            for (int c = 0; c < SharedFlyWireGraph.CHANNELS; c++) out.writeDouble(ckpt.sharedPhase[c]);
            int len = ckpt.nodes * SharedFlyWireGraph.CHANNELS;
            for (int i = 0; i < len; i++) out.writeDouble(ckpt.phase[i]);
            for (int i = 0; i < len; i++) out.writeDouble(ckpt.prevOutput[i]);
            for (int i = 0; i < len; i++) out.writeInt(ckpt.sleepTick[i]);
            out.write(ckpt.nodeState, 0, len);

            out.writeInt(ckpt.numCandidates);
            for (int i = 0; i < ckpt.numCandidates; i++) out.writeInt(ckpt.candToOrig[i]);
            int cLen = ckpt.numCandidates * SharedFlyWireGraph.CHANNELS;
            for (int i = 0; i < cLen; i++) out.writeInt(ckpt.streak[i]);
            out.write(ckpt.qualified, 0, cLen);
            if (ckpt.collectMetrics) {
                for (int i = 0; i < cLen; i++) out.writeInt(ckpt.firstResponseMs[i]);
                for (int i = 0; i < cLen; i++) out.writeInt(ckpt.episodeCount[i]);
                for (int i = 0; i < cLen; i++) out.writeInt(ckpt.totalDurationMs[i]);
                for (int i = 0; i < cLen; i++) out.writeDouble(ckpt.maxOutputAmp[i]);
            }
        }
        Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING);
    }

    public static PatientCheckpoint read(Path file) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(file), 256 * 1024))) {
            byte[] magic = new byte[8];
            in.readFully(magic);
            if (!Arrays.equals(magic, MAGIC)) {
                throw new IOException("Invalid checkpoint magic in " + file);
            }
            int ver = in.readInt();
            if (ver != VERSION_1 && ver != VERSION_2) {
                throw new IOException("Unsupported checkpoint version: " + ver);
            }
            String patientId = in.readUTF();
            String group = in.readUTF();
            String driveSha = in.readUTF();
            int nodes = in.readInt();
            int completedSteps = in.readInt();
            int[] channelTick = new int[SharedFlyWireGraph.CHANNELS];
            if (ver >= VERSION_2) {
                for (int c = 0; c < SharedFlyWireGraph.CHANNELS; c++) channelTick[c] = in.readInt();
            } else {
                Arrays.fill(channelTick, completedSteps);
            }
            int totalSteps = in.readInt();
            int warmup = in.readInt();
            double threshold = in.readDouble();
            int minimum = in.readInt();
            boolean collectMetrics = in.readBoolean();

            double[] sharedPhase = new double[SharedFlyWireGraph.CHANNELS];
            for (int c = 0; c < SharedFlyWireGraph.CHANNELS; c++) sharedPhase[c] = in.readDouble();
            int len = nodes * SharedFlyWireGraph.CHANNELS;
            double[] phase = new double[len];
            for (int i = 0; i < len; i++) phase[i] = in.readDouble();
            double[] prevOutput = new double[len];
            for (int i = 0; i < len; i++) prevOutput[i] = in.readDouble();
            int[] sleepTick = new int[len];
            for (int i = 0; i < len; i++) sleepTick[i] = in.readInt();
            byte[] nodeState = new byte[len];
            in.readFully(nodeState);

            int numCand = in.readInt();
            int[] candToOrig = new int[numCand];
            for (int i = 0; i < numCand; i++) candToOrig[i] = in.readInt();
            int cLen = numCand * SharedFlyWireGraph.CHANNELS;
            int[] streak = new int[cLen];
            for (int i = 0; i < cLen; i++) streak[i] = in.readInt();
            byte[] qualified = new byte[cLen];
            in.readFully(qualified);

            int[] firstMs = null, episodes = null, totalDur = null;
            double[] maxAmp = null;
            if (collectMetrics) {
                firstMs = new int[cLen];
                episodes = new int[cLen];
                totalDur = new int[cLen];
                maxAmp = new double[cLen];
                for (int i = 0; i < cLen; i++) firstMs[i] = in.readInt();
                for (int i = 0; i < cLen; i++) episodes[i] = in.readInt();
                for (int i = 0; i < cLen; i++) totalDur[i] = in.readInt();
                for (int i = 0; i < cLen; i++) maxAmp[i] = in.readDouble();
            }
            return new PatientCheckpoint(
                    patientId, group, nodes, completedSteps, channelTick, totalSteps, warmup, threshold, minimum,
                    collectMetrics, driveSha, sharedPhase, phase, prevOutput, sleepTick, nodeState,
                    numCand, candToOrig, streak, qualified, firstMs, episodes, totalDur, maxAmp);
        }
    }

    /** Returns true iff {@code ck} strictly matches the job's graph, drive SHA-256, and scoring settings. */
    public static boolean isCompatible(PatientCheckpoint ck, int nodes, String patientId, String driveSha256,
                                       int totalSteps, int warmup, double threshold, int minimum,
                                       boolean collectMetrics) {
        if (ck == null) return false;
        if (ck.nodes != nodes) return false;
        if (!ck.patientId.equals(patientId)) return false;
        if (driveSha256 != null && !driveSha256.isEmpty() && !ck.driveSha256.isEmpty()
                && !ck.driveSha256.equalsIgnoreCase(driveSha256)) {
            return false;
        }
        return ck.totalSteps == totalSteps
                && ck.warmup == warmup
                && Double.doubleToRawLongBits(ck.threshold) == Double.doubleToRawLongBits(threshold)
                && ck.minimum == minimum
                && ck.collectMetrics == collectMetrics;
    }
}
