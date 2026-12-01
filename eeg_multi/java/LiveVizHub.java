import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Locale;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Optional, zero-blocking asynchronous live visualization hub for multi-brain streaming.
 *
 * <p>Uses bounded single-slot lock-free {@link AtomicReference} buffers per watched viewport
 * (at most 8 simultaneous brains). Simulation threads NEVER block on the UI or HTTP client and
 * NEVER write full trajectories to disk; if rendering lags, intermediate graphical frames are
 * overwritten cleanly without skipping any model steps.
 */
public final class LiveVizHub implements AutoCloseable {
    public static final int MAX_WATCHED_SLOTS = 8;

    public record FrameSnapshot(int patientIdx, int channelIdx, int stepMs, int totalSteps,
                                float maxAmp, int count, int[] nodeOrig, float[] amps) {}

    private static final class PatientMeta {
        final int index;
        final String id;
        final String group;
        final int totalSteps;
        volatile int currentStep;
        volatile boolean done;

        PatientMeta(int index, String id, String group, int totalSteps) {
            this.index = index;
            this.id = id;
            this.group = group;
            this.totalSteps = totalSteps;
        }
    }

    private final HttpServer server;
    private final int port;
    private final String[] channelNames;
    private final double threshold;
    private final int sampleEveryMs;
    private final int maxActivePoints;
    private final PatientMeta[] patients;
    private final AtomicInteger completedPatients = new AtomicInteger(0);
    private final AtomicLong totalSimStepsCompleted = new AtomicLong(0);
    private final long startedNs = System.nanoTime();
    private volatile boolean finished = false;

    // Fast lock-free watch bitmask per patient (bit c set iff (p, c) is currently watched by UI)
    private final int[] watchedChannelMask;
    // Bounded snapshot store: latest snapshot per (p, c) allocated lazily only for watched pairs
    @SuppressWarnings("unchecked")
    private final AtomicReference<FrameSnapshot>[][] latestFrames;

    // Reusable per-slot extraction cap so snapshots remain bounded in RAM
    @SuppressWarnings("unchecked")
    public LiveVizHub(int port, String[] patientIds, String[] groups, int[] totalSteps,
                      String[] channelNames, double threshold, int sampleEveryMs, int maxActivePoints)
            throws IOException {
        this.channelNames = channelNames;
        this.threshold = threshold;
        this.sampleEveryMs = Math.max(1, sampleEveryMs);
        this.maxActivePoints = Math.max(256, maxActivePoints);
        int n = patientIds.length;
        this.patients = new PatientMeta[n];
        this.watchedChannelMask = new int[n];
        this.latestFrames = new AtomicReference[n][SharedFlyWireGraph.CHANNELS];
        for (int i = 0; i < n; i++) {
            patients[i] = new PatientMeta(i, patientIds[i], groups[i], totalSteps[i]);
            for (int c = 0; c < SharedFlyWireGraph.CHANNELS; c++) {
                latestFrames[i][c] = new AtomicReference<>();
            }
        }
        // Default watch: first Wildtype and first Heterozygous on channel 0 (side-by-side comparison!)
        int firstWt = -1, firstHet = -1;
        for (int i = 0; i < n; i++) {
            if (firstWt < 0 && "Wildtype".equalsIgnoreCase(groups[i])) firstWt = i;
            if (firstHet < 0 && "Heterozygous".equalsIgnoreCase(groups[i])) firstHet = i;
        }
        if (firstWt >= 0) watchedChannelMask[firstWt] |= 1;
        if (firstHet >= 0) watchedChannelMask[firstHet] |= 1;
        if (firstWt < 0 && firstHet < 0 && n > 0) {
            watchedChannelMask[0] |= 1;
            if (n > 1) watchedChannelMask[1] |= 1;
        }

        this.server = HttpServer.create(new InetSocketAddress("127.0.0.1", port), 16);
        this.port = server.getAddress().getPort();
        server.createContext("/live/info", this::handleInfo);
        server.createContext("/live/frame", this::handleFrame);
        server.createContext("/live/watch", this::handleWatch);
        server.setExecutor(Executors.newFixedThreadPool(2, r -> {
            Thread t = new Thread(r, "rings-live-viz-http");
            t.setDaemon(true);
            return t;
        }));
        server.start();
    }

    public int port() {
        return port;
    }

    public int sampleEveryMs() {
        return sampleEveryMs;
    }

    /** Ultra-cheap check called by compute engine; returns true ONLY if (patientIdx, origC) is watched. */
    public boolean isWatched(int patientIdx, int origC, int stepMs) {
        if (patientIdx < 0 || patientIdx >= watchedChannelMask.length) return false;
        if ((watchedChannelMask[patientIdx] & (1 << origC)) == 0) return false;
        return (stepMs % sampleEveryMs) == 0;
    }

    /** Non-blocking bounded publication from a dense slab buffer; never blocks or writes to disk. */
    public void publishFromDense(int patientIdx, int origC, int stepMs, int totalSteps,
                                 int slot, int strideShift, double[] outBuf, int[] activeMask,
                                 int[] order, int nodes) {
        if (!isWatched(patientIdx, origC, stepMs)) return;
        int bit = 1 << slot;
        int cap = Math.min(nodes, maxActivePoints);
        int[] idx = new int[Math.min(256, cap)];
        float[] amp = new float[idx.length];
        int cnt = 0;
        float maxA = 0.0f;
        for (int p = 0; p < nodes; p++) {
            if ((activeMask[p] & bit) == 0) continue;
            double v = outBuf[(p << strideShift) + slot];
            if (v > 0.0) {
                float fv = (float) v;
                if (fv > maxA) maxA = fv;
                if (cnt < cap) {
                    if (cnt == idx.length) {
                        int nc = Math.min(cap, idx.length << 1);
                        idx = Arrays.copyOf(idx, nc);
                        amp = Arrays.copyOf(amp, nc);
                    }
                    idx[cnt] = (order != null) ? order[p] : p;
                    amp[cnt] = fv;
                    cnt++;
                }
            }
        }
        latestFrames[patientIdx][origC].set(new FrameSnapshot(
                patientIdx, origC, stepMs, totalSteps, maxA, cnt, idx, amp));
    }

    /** Non-blocking publication from a sparse active list. */
    public void publishFromSparse(int patientIdx, int origC, int stepMs, int totalSteps,
                                  int[] actOrig, double[] actVal, int actCnt) {
        if (!isWatched(patientIdx, origC, stepMs)) return;
        int cnt = Math.min(actCnt, maxActivePoints);
        int[] idx = new int[cnt];
        float[] amp = new float[cnt];
        float maxA = 0.0f;
        for (int i = 0; i < cnt; i++) {
            idx[i] = actOrig[i];
            float fv = (float) actVal[i];
            amp[i] = fv;
            if (fv > maxA) maxA = fv;
        }
        latestFrames[patientIdx][origC].set(new FrameSnapshot(
                patientIdx, origC, stepMs, totalSteps, maxA, cnt, idx, amp));
    }

    public void updatePatientStep(int patientIdx, int stepMs) {
        if (patientIdx >= 0 && patientIdx < patients.length) {
            PatientMeta pm = patients[patientIdx];
            if (stepMs > pm.currentStep) pm.currentStep = stepMs;
        }
    }

    public void addCompletedSteps(long delta) {
        totalSimStepsCompleted.addAndGet(delta);
    }

    public void markPatientDone(int patientIdx) {
        if (patientIdx >= 0 && patientIdx < patients.length) {
            PatientMeta pm = patients[patientIdx];
            if (!pm.done) {
                pm.done = true;
                pm.currentStep = pm.totalSteps;
                completedPatients.incrementAndGet();
            }
        }
    }

    public void markFinished() {
        finished = true;
    }

    private void handleInfo(HttpExchange ex) throws IOException {
        double elapsed = Math.max(1e-6, (System.nanoTime() - startedNs) * 1e-9);
        double patientSecDone = totalSimStepsCompleted.get() / (1000.0 * SharedFlyWireGraph.CHANNELS);
        double throughput = patientSecDone / elapsed;

        StringBuilder sb = new StringBuilder(2048);
        sb.append("{\"live\":true,\"finished\":").append(finished)
          .append(",\"threshold\":").append(threshold)
          .append(",\"total_patients\":").append(patients.length)
          .append(",\"completed_patients\":").append(completedPatients.get())
          .append(",\"elapsed_seconds\":").append(String.format(Locale.ROOT, "%.3f", elapsed))
          .append(",\"throughput_patient_sec_per_sec\":").append(String.format(Locale.ROOT, "%.4f", throughput))
          .append(",\"channels\":[");
        for (int c = 0; c < channelNames.length; c++) {
            if (c > 0) sb.append(',');
            sb.append('"').append(escapeJson(channelNames[c])).append('"');
        }
        sb.append("],\"patients\":[");
        for (int i = 0; i < patients.length; i++) {
            PatientMeta p = patients[i];
            if (i > 0) sb.append(',');
            sb.append("{\"index\":").append(p.index)
              .append(",\"id\":\"").append(escapeJson(p.id)).append('"')
              .append(",\"group\":\"").append(escapeJson(p.group)).append('"')
              .append(",\"current_ms\":").append(p.currentStep)
              .append(",\"total_ms\":").append(p.totalSteps)
              .append(",\"done\":").append(p.done)
              .append('}');
        }
        sb.append("]}");
        sendBytes(ex, 200, "application/json; charset=utf-8", sb.toString().getBytes(StandardCharsets.UTF_8));
    }

    private void handleWatch(HttpExchange ex) throws IOException {
        String query = ex.getRequestURI().getRawQuery();
        int[] nextMasks = new int[patients.length];
        int watchedCount = 0;
        if (query != null) {
            for (String part : query.split("&")) {
                if (part.startsWith("slots=")) {
                    String val = part.substring(6);
                    for (String pair : val.split(",")) {
                        if (watchedCount >= MAX_WATCHED_SLOTS) break;
                        String[] pc = pair.split(":");
                        if (pc.length == 2) {
                            try {
                                int p = Integer.parseInt(pc[0]);
                                int c = Integer.parseInt(pc[1]);
                                if (p >= 0 && p < patients.length && c >= 0 && c < SharedFlyWireGraph.CHANNELS) {
                                    nextMasks[p] |= (1 << c);
                                    watchedCount++;
                                }
                            } catch (NumberFormatException ignored) {}
                        }
                    }
                }
            }
        }
        System.arraycopy(nextMasks, 0, watchedChannelMask, 0, patients.length);
        sendBytes(ex, 200, "application/json", ("{\"ok\":true,\"watched\":" + watchedCount + "}").getBytes(StandardCharsets.UTF_8));
    }

    private void handleFrame(HttpExchange ex) throws IOException {
        String query = ex.getRequestURI().getRawQuery();
        int p = 0, c = 0;
        if (query != null) {
            for (String part : query.split("&")) {
                if (part.startsWith("p=")) p = Integer.parseInt(part.substring(2));
                else if (part.startsWith("c=")) c = Integer.parseInt(part.substring(2));
            }
        }
        if (p < 0 || p >= patients.length || c < 0 || c >= SharedFlyWireGraph.CHANNELS) {
            sendBytes(ex, 400, "text/plain", "Invalid p or c".getBytes(StandardCharsets.UTF_8));
            return;
        }
        watchedChannelMask[p] |= (1 << c);
        FrameSnapshot snap = latestFrames[p][c].get();
        if (snap == null) {
            ByteBuffer bb = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
            bb.putInt(patients[p].currentStep).putInt(0).putInt(patients[p].totalSteps).putFloat(0.0f);
            sendBytes(ex, 200, "application/octet-stream", bb.array());
            return;
        }
        int cnt = snap.count();
        ByteBuffer bb = ByteBuffer.allocate(16 + cnt * 8).order(ByteOrder.LITTLE_ENDIAN);
        bb.putInt(snap.stepMs()).putInt(cnt).putInt(snap.totalSteps()).putFloat(snap.maxAmp());
        int[] nIdx = snap.nodeOrig();
        float[] amps = snap.amps();
        for (int i = 0; i < cnt; i++) {
            bb.putInt(nIdx[i]);
            bb.putFloat(amps[i]);
        }
        sendBytes(ex, 200, "application/octet-stream", bb.array());
    }

    private static void sendBytes(HttpExchange ex, int status, String contentType, byte[] data) throws IOException {
        ex.getResponseHeaders().set("Content-Type", contentType);
        ex.getResponseHeaders().set("Cache-Control", "no-store");
        ex.getResponseHeaders().set("Access-Control-Allow-Origin", "*");
        ex.sendResponseHeaders(status, data.length);
        try (OutputStream os = ex.getResponseBody()) {
            os.write(data);
        }
    }

    private static String escapeJson(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    @Override
    public void close() {
        server.stop(0);
    }
}
