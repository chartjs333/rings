import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

/**
 * Per-patient verified candidate scoring and optional non-intrusive extended response metrics.
 *
 * <p>Every scoring array is strictly indexed by {@code candIdx * 28 + origChannel}, making
 * concurrent updates across different channels of the same patient 100% data-race free.
 * Enabling {@code collectMetrics} never alters neural dynamics or the boolean qualification map.
 */
public final class PatientScorer {
    public static final int CHANNELS = SharedFlyWireGraph.CHANNELS;

    public final int patientIndex;
    public final String patientId;
    public final String group;
    public final SharedFlyWireGraph graph;
    public final SharedFlyWireGraph.PatientBounds bounds;
    public final int numCandidates;
    public final int[] permToCand;
    public final int[] candToOrig;
    public final double threshold;
    public final int minimum;
    public final int warmup;
    public final boolean collectMetrics;

    // Indexed by candIdx * CHANNELS + origC (strictly disjoint per origC!)
    public final int[] streak;
    public final byte[] qualified;

    // Optional extended metrics (allocated only when collectMetrics == true)
    public final int[] firstResponseMs;
    public final int[] episodeCount;
    public final int[] totalDurationMs;
    public final double[] maxOutputAmp;

    public PatientScorer(int patientIndex, String patientId, String group,
                         SharedFlyWireGraph graph, SharedFlyWireGraph.PatientBounds bounds,
                         double threshold, int minimum, int warmup, boolean collectMetrics) {
        this.patientIndex = patientIndex;
        this.patientId = patientId;
        this.group = group;
        this.graph = graph;
        this.bounds = bounds;
        this.numCandidates = bounds.unionCandidateCount();
        this.permToCand = bounds.permToCand();
        this.candToOrig = bounds.candToOrig();
        this.threshold = threshold;
        this.minimum = minimum;
        this.warmup = warmup;
        this.collectMetrics = collectMetrics;

        int total = numCandidates * CHANNELS;
        this.streak = new int[total];
        this.qualified = new byte[total];
        if (collectMetrics) {
            this.firstResponseMs = new int[total];
            Arrays.fill(this.firstResponseMs, -1);
            this.episodeCount = new int[total];
            this.totalDurationMs = new int[total];
            this.maxOutputAmp = new double[total];
        } else {
            this.firstResponseMs = null;
            this.episodeCount = null;
            this.totalDurationMs = null;
            this.maxOutputAmp = null;
        }
    }

    /** Records one scored millisecond {@code tick >= warmup} for candidate {@code candIdx}, channel {@code origC}. */
    public void score(int candIdx, int origC, int tick, double v) {
        int ci = candIdx * CHANNELS + origC;
        if (!collectMetrics) {
            if (qualified[ci] == 0) {
                if (v > threshold) {
                    if (++streak[ci] == minimum) qualified[ci] = 1;
                } else if (streak[ci] != 0) {
                    streak[ci] = 0;
                }
            }
            return;
        }
        if (v > maxOutputAmp[ci]) maxOutputAmp[ci] = v;
        if (v > threshold) {
            int s = ++streak[ci];
            if (s == minimum) {
                qualified[ci] = 1;
                if (firstResponseMs[ci] < 0) {
                    firstResponseMs[ci] = (tick - warmup) + 1;
                }
                episodeCount[ci]++;
                totalDurationMs[ci] += minimum;
            } else if (s > minimum) {
                totalDurationMs[ci]++;
            }
        } else if (streak[ci] != 0) {
            streak[ci] = 0;
        }
    }

    /** Clears streak on zero output (entering sleep or zero input); leaves maxOutputAmp/episodes intact. */
    public void resetStreak(int candIdx, int origC) {
        int ci = candIdx * CHANNELS + origC;
        if (streak[ci] != 0) streak[ci] = 0;
    }

    /** Builds the canonical 28-bit response flags array indexed by original graph node {@code 0..nodes-1}. */
    public int[] buildQualifiedFlags() {
        int[] flags = new int[graph.nodes];
        for (int ci = 0; ci < numCandidates; ci++) {
            int mask = 0;
            int base = ci * CHANNELS;
            for (int c = 0; c < CHANNELS; c++) {
                if (qualified[base + c] != 0) mask |= (1 << c);
            }
            if (mask != 0) flags[candToOrig[ci]] = mask;
        }
        return flags;
    }

    /** Writes standard RINGSEGR binary map matching eeg2/engine.py and eeg2_java/RingsCpuMain.java. */
    public static void writeResponseMap(Path file, int[] flags, int scoredSteps, int minimum, double threshold)
            throws IOException {
        Path tmp = file.resolveSibling(file.getFileName().toString() + ".tmp");
        try (OutputStream out = new BufferedOutputStream(Files.newOutputStream(tmp), 128 * 1024)) {
            ByteBuffer header = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN);
            header.put("RINGSEGR".getBytes(StandardCharsets.US_ASCII));
            header.putInt(flags.length).putInt(CHANNELS).putInt(scoredSteps).putInt(minimum).putDouble(threshold);
            out.write(header.array());
            byte[] chBuf = new byte[flags.length];
            for (int bit = 0; bit < CHANNELS; bit++) {
                for (int n = 0; n < flags.length; n++) {
                    chBuf[n] = (byte) ((flags[n] >>> bit) & 1);
                }
                out.write(chBuf);
            }
        }
        Files.move(tmp, file, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
    }

    /** Summary metrics per responder (origNode, flywireId, channel, timing, episodes, duration, maxAmp). */
    public record ResponderDetail(
            int origNode, long flywireId, int channel,
            int firstResponseMs, int episodeCount, int totalDurationMs, double maxOutputAmp
    ) {}

    /** Collects compact summary of all qualified responders (sorted by channel, then origNode). */
    public ResponderDetail[] collectResponderDetails() {
        int count = 0;
        for (int i = 0; i < qualified.length; i++) if (qualified[i] != 0) count++;
        ResponderDetail[] out = new ResponderDetail[count];
        int k = 0;
        for (int c = 0; c < CHANNELS; c++) {
            for (int ci = 0; ci < numCandidates; ci++) {
                int idx = ci * CHANNELS + c;
                if (qualified[idx] != 0) {
                    int orig = candToOrig[ci];
                    out[k++] = new ResponderDetail(
                            orig,
                            graph.flywireIds[orig],
                            c,
                            collectMetrics ? firstResponseMs[idx] : -1,
                            collectMetrics ? episodeCount[idx] : -1,
                            collectMetrics ? totalDurationMs[idx] : -1,
                            collectMetrics ? maxOutputAmp[idx] : -1.0
                    );
                }
            }
        }
        return out;
    }

    /** Returns max output amplitude across all registered (qualified) candidates per channel, or 0 if none. */
    public double[] maxQualifiedAmplitudeByChannel() {
        double[] maxByCh = new double[CHANNELS];
        if (!collectMetrics) return maxByCh;
        for (int ci = 0; ci < numCandidates; ci++) {
            int base = ci * CHANNELS;
            for (int c = 0; c < CHANNELS; c++) {
                if (qualified[base + c] != 0) {
                    double a = maxOutputAmp[base + c];
                    if (a > maxByCh[c]) maxByCh[c] = a;
                }
            }
        }
        return maxByCh;
    }

    /** Returns max output amplitude across ALL potential candidates (qualified or not) per channel. */
    public double[] maxCandidateAmplitudeByChannel() {
        double[] maxByCh = new double[CHANNELS];
        if (!collectMetrics) return maxByCh;
        for (int ci = 0; ci < numCandidates; ci++) {
            int base = ci * CHANNELS;
            for (int c = 0; c < CHANNELS; c++) {
                double a = maxOutputAmp[base + c];
                if (a > maxByCh[c]) maxByCh[c] = a;
            }
        }
        return maxByCh;
    }
}
