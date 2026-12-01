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

/**
 * Exact mid-recording binary state checkpoint/resume ({@code RINGSCHK}) with explicit
 * pre-write free-disk-space verification.
 *
 * <p>Stores dynamic state in canonical {@code (origNode, origChannel)} order so a simulation
 * checkpointed in any mode ({@code sequential}, {@code parallel_shared}, {@code batch_fused})
 * can be resumed bit-identically in the same or any other mode.
 */
public final class CheckpointIO {
    private static final byte[] MAGIC = "RINGSCHK".getBytes(StandardCharsets.US_ASCII);
    private static final int VERSION = 1;
    private static final long MIN_FREE_MARGIN_BYTES = 256L * 1024L * 1024L;

    /** Canonical per-patient dynamic + scoring state at an exact synchronized millisecond {@code completedSteps}. */
    public static final class PatientCheckpoint {
        public final String patientId;
        public final String group;
        public final int nodes;
        public final int completedSteps;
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

        // Per-candidate scoring state (indexed by origNode * 28 + origCh only for active/nonzero candidates,
        // or stored densely per candidate index matching PatientBounds)
        public final int numCandidates;
        public final int[] candToOrig;
        public final int[] streak;
        public final byte[] qualified;
        public final int[] firstResponseMs;
        public final int[] episodeCount;
        public final int[] totalDurationMs;
        public final double[] maxOutputAmp;

        public PatientCheckpoint(String patientId, String group, int nodes, int completedSteps,
                                 int totalSteps, int warmup, double threshold, int minimum,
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
            this.completedSteps = completedSteps;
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

        public long estimatedBytes() {
            long perNodeCh = (long) nodes * SharedFlyWireGraph.CHANNELS;
            long base = 128L + perNodeCh * (8 + 8 + 4 + 1);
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
        long required = bytesNeeded + MIN_FREE_MARGIN_BYTES;
        if (usable < required) {
            throw new IOException(String.format(
                    "Insufficient free disk space on %s for checkpoint %s: need %.1f MB (+256 MB margin), available %.1f MB",
                    store.name(), targetFile, bytesNeeded / 1048576.0, usable / 1048576.0));
        }
    }

    public static void write(Path file, PatientCheckpoint ckpt) throws IOException {
        ensureDiskSpace(file, ckpt.estimatedBytes());
        Path tmp = file.resolveSibling(file.getFileName().toString() + ".tmp");
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(tmp), 256 * 1024))) {
            out.write(MAGIC);
            out.writeInt(VERSION);
            out.writeUTF(ckpt.patientId);
            out.writeUTF(ckpt.group);
            out.writeUTF(ckpt.driveSha256 != null ? ckpt.driveSha256 : "");
            out.writeInt(ckpt.nodes);
            out.writeInt(ckpt.completedSteps);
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
            if (!java.util.Arrays.equals(magic, MAGIC)) {
                throw new IOException("Invalid checkpoint magic in " + file);
            }
            int ver = in.readInt();
            if (ver != VERSION) throw new IOException("Unsupported checkpoint version: " + ver);
            String patientId = in.readUTF();
            String group = in.readUTF();
            String driveSha = in.readUTF();
            int nodes = in.readInt();
            int completedSteps = in.readInt();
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
                    patientId, group, nodes, completedSteps, totalSteps, warmup, threshold, minimum,
                    collectMetrics, driveSha, sharedPhase, phase, prevOutput, sleepTick, nodeState,
                    numCand, candToOrig, streak, qualified, firstMs, episodes, totalDur, maxAmp);
        }
    }
}
