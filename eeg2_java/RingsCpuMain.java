import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * CLI for the EEG2 CPU maps engine. All three binary formats match
 * eeg2/engine.py.
 */
public final class RingsCpuMain {
    private static final int CHANNELS = 28;
    private static final int BUFFER_SIZE = 128 * 1024;
    private static final Set<String> OPTIONS = Set.of(
            "--graph", "--drive", "--stimulus", "--output", "--threshold",
            "--min-duration-ms", "--warmup-ms", "--threads", "--jit-warmup-steps",
            "--step-hashes");
    private static final String USAGE = """
            java RingsCpuMain --graph GRAPH --drive DRIVE --stimulus ROOT_ID --output PREFIX
                [--threads 0] [--threshold 0.001] [--min-duration-ms 5]
                [--warmup-ms 0] [--jit-warmup-steps 100] [--all-phases]
                [--step-hashes PATH]
            --threads 0 uses available CPU processors (capped at 16).
            --warmup-ms advances model state before scoring.
            --jit-warmup-steps runs a separate disposable simulation before timing.
            """;

    private record Graph(int[] row, int[] pre, double[] weights, int stimulus) {
    }

    public static void main(String[] args) {
        if (Arrays.asList(args).contains("--help")) {
            System.out.print(USAGE);
            return;
        }
        try {
            execute(args);
        } catch (Exception error) {
            System.err.println("RingsCpu: " + error);
            System.exit(1);
        }
    }

    private static Map<String, String> options(String[] args) {
        Map<String, String> opts = new HashMap<>();
        for (int i = 0; i < args.length; i++) {
            String key = args[i];
            if (opts.containsKey(key)) {
                throw new IllegalArgumentException("Repeated option " + key);
            }
            if (key.equals("--all-phases")) {
                opts.put(key, "true");
            } else if (OPTIONS.contains(key) && i + 1 < args.length && !args[i + 1].startsWith("--")) {
                opts.put(key, args[++i]);
            } else {
                throw new IllegalArgumentException("Unknown option or missing value: " + key);
            }
        }
        for (String key : new String[] { "--graph", "--drive", "--stimulus", "--output" }) {
            if (!opts.containsKey(key)) {
                throw new IllegalArgumentException("Missing " + key);
            }
        }
        return opts;
    }

    private static void readFully(FileChannel ch, ByteBuffer buf) throws IOException {
        while (buf.hasRemaining()) {
            if (ch.read(buf) < 0)
                throw new IOException("Unexpected EOF in binary input");
        }
    }

    private static Graph readGraph(Path path, long stimulusId) throws IOException {
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = ch.size();
            if (size < 24)
                throw new IOException("Truncated graph header");
            ByteBuffer hdr = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, hdr);
            hdr.flip();
            byte[] magic = new byte[8];
            hdr.get(magic);
            if (!Arrays.equals(magic, "RINGSCSR".getBytes(StandardCharsets.US_ASCII))) {
                throw new IOException("Expected RINGSCSR header");
            }
            long nodes = hdr.getLong();
            long edges = hdr.getLong();
            if (nodes < 1 || nodes > Integer.MAX_VALUE / CHANNELS || edges < 0 ||
                    edges > Integer.MAX_VALUE - 8 || size != 32 + 16 * nodes + 12 * edges) {
                throw new IOException("Invalid or unsupported graph dimensions or length");
            }
            int n = (int) nodes;
            int m = (int) edges;
            ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);

            int stimulus = -1;
            int remaining = n, idx = 0;
            while (remaining > 0) {
                int take = Math.min(remaining, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                for (int k = 0; k < take; k++, idx++) {
                    if (buf.getLong() == stimulusId) {
                        if (stimulus >= 0)
                            throw new IOException("Duplicate stimulus root");
                        stimulus = idx;
                    }
                }
                remaining -= take;
            }
            if (stimulus == -1)
                throw new IOException("Stimulus root absent from graph");

            int[] row = new int[n + 1];
            remaining = n + 1;
            idx = 0;
            while (remaining > 0) {
                int take = Math.min(remaining, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                for (int k = 0; k < take; k++, idx++) {
                    long offset = buf.getLong();
                    if (offset < 0 || offset > m || (idx == 0 ? offset != 0 : offset < row[idx - 1])) {
                        throw new IOException("Invalid CSR row offset at index " + idx);
                    }
                    row[idx] = (int) offset;
                }
                remaining -= take;
            }
            if (row[n] != m)
                throw new IOException("Last CSR offset differs from edge count");

            int[] pre = new int[m];
            remaining = m;
            idx = 0;
            while (remaining > 0) {
                int take = Math.min(remaining, buf.capacity() / 4);
                buf.clear().limit(take * 4);
                readFully(ch, buf);
                buf.flip();
                buf.asIntBuffer().get(pre, idx, take);
                for (int k = idx; k < idx + take; k++) {
                    if (pre[k] < 0 || pre[k] >= n)
                        throw new IOException("Invalid presynaptic node at edge " + k);
                }
                idx += take;
                remaining -= take;
            }

            double[] weights = new double[m];
            remaining = m;
            idx = 0;
            while (remaining > 0) {
                int take = Math.min(remaining, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                buf.asDoubleBuffer().get(weights, idx, take);
                for (int k = idx; k < idx + take; k++) {
                    if (!Double.isFinite(weights[k]))
                        throw new IOException("Nonfinite value in binary input");
                }
                idx += take;
                remaining -= take;
            }
            return new Graph(row, pre, weights, stimulus);
        }
    }

    private static double[] readDrive(Path path) throws IOException {
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = ch.size();
            if (size < 16)
                throw new IOException("Truncated EEG header");
            ByteBuffer hdr = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, hdr);
            hdr.flip();
            byte[] magic = new byte[8];
            hdr.get(magic);
            if (!Arrays.equals(magic, "RINGSEEG".getBytes(StandardCharsets.US_ASCII))) {
                throw new IOException("Expected RINGSEEG header");
            }
            int samples = hdr.getInt();
            int channels = hdr.getInt();
            if (samples < 1 || samples > (Integer.MAX_VALUE - 8) / CHANNELS || channels != CHANNELS ||
                    size != 16 + 8L * samples * channels) {
                throw new IOException("Invalid EEG dimensions or length");
            }
            int total = samples * channels;
            double[] drive = new double[total];
            ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
            int remaining = total, idx = 0;
            while (remaining > 0) {
                int take = Math.min(remaining, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                buf.asDoubleBuffer().get(drive, idx, take);
                for (int k = idx; k < idx + take; k++) {
                    if (!Double.isFinite(drive[k]))
                        throw new IOException("Nonfinite value in binary input");
                }
                idx += take;
                remaining -= take;
            }
            return drive;
        }
    }

    private static void writeMap(Path file, int[] flags, int scored, int minimum, double threshold)
            throws IOException {
        try (OutputStream out = new BufferedOutputStream(Files.newOutputStream(file), BUFFER_SIZE)) {
            ByteBuffer header = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN);
            header.put("RINGSEGR".getBytes(StandardCharsets.US_ASCII));
            header.putInt(flags.length).putInt(CHANNELS).putInt(scored).putInt(minimum).putDouble(threshold);
            out.write(header.array());
            byte[] channel = new byte[flags.length];
            for (int bit = 0; bit < CHANNELS; bit++) {
                for (int n = 0; n < flags.length; n++) {
                    channel[n] = (byte) ((flags[n] >>> bit) & 1);
                }
                out.write(channel);
            }
        }
    }

    private static double secondsSince(long started) {
        return (System.nanoTime() - started) * 1e-9;
    }

    private static void execute(String[] args) throws Exception {
        Map<String, String> opts = options(args);
        boolean allPhases = opts.containsKey("--all-phases");
        long stimulusId = Long.parseUnsignedLong(opts.get("--stimulus"));
        int threadsRequested = Integer.parseInt(opts.getOrDefault("--threads", "0"));
        int threads = threadsRequested == 0
                ? Math.max(1, Math.min(Runtime.getRuntime().availableProcessors(), 16))
                : threadsRequested;
        int minimum = Integer.parseInt(opts.getOrDefault("--min-duration-ms", "5"));
        int warmup = Integer.parseInt(opts.getOrDefault("--warmup-ms", "0"));
        int jitRequested = Integer.parseInt(opts.getOrDefault("--jit-warmup-steps", "100"));
        double threshold = Double.parseDouble(opts.getOrDefault("--threshold", "0.001"));
        if (threadsRequested < 0 || threads < 1 || minimum < 1 || warmup < 0 || jitRequested < 0 ||
                !(threshold >= 0) || !Double.isFinite(threshold)) {
            throw new IllegalArgumentException("Invalid threads, threshold, duration or warmup");
        }
        Path stepHashesPath = opts.containsKey("--step-hashes")
                ? Path.of(opts.get("--step-hashes")).toAbsolutePath()
                : null;
        Path prefix = Path.of(opts.get("--output")).toAbsolutePath();
        Path map = Path.of(prefix + ".responses.bin");
        Path timing = Path.of(prefix + ".timing.json");
        if (Files.exists(map) || Files.exists(timing)) {
            throw new IOException("Output already exists, choose a new prefix: " + prefix);
        }
        Files.createDirectories(prefix.getParent());
        long started = System.nanoTime();
        Graph graph = readGraph(Path.of(opts.get("--graph")), stimulusId);
        int graphNodes = graph.row.length - 1;
        int graphEdges = graph.pre.length;
        RingsCpu engine = new RingsCpu(graph.row, graph.pre, graph.weights, graph.stimulus, threads);
        graph = null; // Allow CSR input buffers to be collected before simulation when tiled.
        double graphSeconds = secondsSince(started);
        double[] drive = readDrive(Path.of(opts.get("--drive")));
        int steps = drive.length / CHANNELS;
        if (warmup >= steps) {
            throw new IllegalArgumentException("Model warmup must leave at least one scored step");
        }
        int jitSteps = Math.min(jitRequested, steps);
        double jitSeconds = 0;
        if (jitSteps > 0) {
            started = System.nanoTime();
            double[] prefixDrive = jitSteps == steps ? drive : Arrays.copyOf(drive, jitSteps * CHANNELS);
            engine.run(prefixDrive, 0, threshold, minimum, allPhases);
            jitSeconds = secondsSince(started);
        }
        StringBuilder hashOut = stepHashesPath != null ? new StringBuilder() : null;
        RingsCpu.StepObserver observer = stepHashesPath == null ? null : (step, outArr, phArr) -> {
            long outHash = 0xcbf29ce484222325L;
            long phHash = 0xcbf29ce484222325L;
            double sum = 0.0, max = 0.0;
            int nnz = 0;
            for (int i = 0; i < outArr.length; i++) {
                double v = outArr[i];
                long vb = Double.doubleToRawLongBits(v);
                long pb = Double.doubleToRawLongBits(phArr[i]);
                outHash = (outHash ^ vb) * 0x100000001b3L;
                phHash = (phHash ^ pb) * 0x100000001b3L;
                sum += v;
                if (v > max)
                    max = v;
                if (v != 0.0)
                    nnz++;
            }
            hashOut.append(String.format(Locale.ROOT,
                    "{\"step\":%d,\"out_hash\":\"%016x\",\"phase_hash\":\"%016x\",\"sum\":%.17g,\"max\":%.17g,\"nnz\":%d}%n",
                    step, outHash, phHash, sum, max, nnz));
        };
        started = System.nanoTime();
        RingsCpu.Result result = engine.run(drive, warmup, threshold, minimum, allPhases, observer);
        double simulationSeconds = secondsSince(started);
        if (stepHashesPath != null) {
            Files.createDirectories(stepHashesPath.getParent());
            Files.writeString(stepHashesPath, hashOut.toString(), StandardCharsets.UTF_8);
        }
        String json = String.format(Locale.ROOT,
                """
                        {"backend":"java-cpu-events","simd_kernel":"%s","phase_mode":"%s","threads":%d,"nodes":%d,"edges":%d,"channels":%d,"steps":%d,"scored_steps":%d,"model_warmup_ms":%d,"jit_warmup_steps":%d,"graph_setup_seconds":%.9f,"jit_warmup_seconds":%.9f,"simulation_seconds":%.9f,"materialized_lanes":%d,"neuron_lane_updates":%d}
                        """,
                engine.kernelName(), allPhases ? "all" : "shared", threads, graphNodes, graphEdges, CHANNELS, steps,
                steps - warmup, warmup,
                jitSteps, graphSeconds, jitSeconds, simulationSeconds, result.materializedLanes(),
                result.neuronLaneUpdates());

        Path stagedMap = Files.createTempFile(prefix.getParent(), ".rings-map-", ".tmp");
        try {
            writeMap(stagedMap, result.qualified(), steps - warmup, minimum, threshold);
            Path stagedTiming = Files.createTempFile(prefix.getParent(), ".rings-timing-", ".tmp");
            try {
                Files.writeString(stagedTiming, json, StandardCharsets.UTF_8);
                Files.move(stagedMap, map);
                try {
                    Files.move(stagedTiming, timing);
                } catch (IOException error) {
                    Files.deleteIfExists(map);
                    throw error;
                }
            } finally {
                Files.deleteIfExists(stagedTiming);
            }
        } finally {
            Files.deleteIfExists(stagedMap);
        }
        System.out.print(json);
    }
}
