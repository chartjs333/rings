import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/** CLI for the EEG2 CPU maps engine. All three binary formats match eeg2/engine.py. */
public final class RingsCpuMain {
    private static final int CHANNELS = 28;
    private static final int BUFFER_SIZE = 128 * 1024;
    private static final Set<String> OPTIONS = Set.of(
            "--graph", "--drive", "--stimulus", "--output", "--threshold",
            "--min-duration-ms", "--warmup-ms", "--threads", "--jit-warmup-steps");
    private static final String USAGE = """
            java RingsCpuMain --graph GRAPH --drive DRIVE --stimulus ROOT_ID --output PREFIX
                [--threads 4] [--threshold 0.001] [--min-duration-ms 5]
                [--warmup-ms 0] [--jit-warmup-steps 100] [--all-phases]
            --warmup-ms advances model state before scoring.
            --jit-warmup-steps runs a separate disposable simulation before timing.
            """;

    private record Graph(int[] row, int[] pre, double[] weights, int stimulus) {}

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
        for (String key : new String[] {"--graph", "--drive", "--stimulus", "--output"}) {
            if (!opts.containsKey(key)) {
                throw new IllegalArgumentException("Missing " + key);
            }
        }
        return opts;
    }

    private static DataInputStream input(Path path) throws IOException {
        return new DataInputStream(new BufferedInputStream(Files.newInputStream(path), BUFFER_SIZE));
    }

    private static void expectMagic(DataInputStream in, String magic) throws IOException {
        if (!Arrays.equals(in.readNBytes(8), magic.getBytes(StandardCharsets.US_ASCII))) {
            throw new IOException("Expected " + magic + " header");
        }
    }

    private static long readLong(DataInputStream in) throws IOException {
        return Long.reverseBytes(in.readLong());
    }

    private static int readInt(DataInputStream in) throws IOException {
        return Integer.reverseBytes(in.readInt());
    }

    private static double readFiniteDouble(DataInputStream in) throws IOException {
        double value = Double.longBitsToDouble(readLong(in));
        if (!Double.isFinite(value)) {
            throw new IOException("Nonfinite value in binary input");
        }
        return value;
    }

    private static Graph readGraph(Path path, long stimulusId) throws IOException {
        try (DataInputStream in = input(path)) {
            expectMagic(in, "RINGSCSR");
            long nodes = readLong(in);
            long edges = readLong(in);
            if (nodes < 1 || nodes > Integer.MAX_VALUE / CHANNELS || edges < 0 ||
                    edges > Integer.MAX_VALUE - 8 || Files.size(path) != 32 + 16 * nodes + 12 * edges) {
                throw new IOException("Invalid or unsupported graph dimensions or length");
            }
            int n = (int) nodes;
            int m = (int) edges;
            int stimulus = -1;
            for (int i = 0; i < n; i++) {
                if (readLong(in) == stimulusId) {
                    if (stimulus >= 0) {
                        throw new IOException("Duplicate stimulus root");
                    }
                    stimulus = i;
                }
            }
            if (stimulus == -1) {
                throw new IOException("Stimulus root absent from graph");
            }
            int[] row = new int[n + 1];
            for (int i = 0; i < row.length; i++) {
                long offset = readLong(in);
                if (offset < 0 || offset > m || (i == 0 ? offset != 0 : offset < row[i - 1])) {
                    throw new IOException("Invalid CSR row offset at index " + i);
                }
                row[i] = (int) offset;
            }
            if (row[n] != m) {
                throw new IOException("Last CSR offset differs from edge count");
            }
            int[] pre = new int[m];
            for (int i = 0; i < m; i++) {
                pre[i] = readInt(in);
                if (pre[i] < 0 || pre[i] >= n) {
                    throw new IOException("Invalid presynaptic node at edge " + i);
                }
            }
            double[] weights = new double[m];
            for (int i = 0; i < m; i++) {
                weights[i] = readFiniteDouble(in);
            }
            return new Graph(row, pre, weights, stimulus);
        }
    }

    private static double[] readDrive(Path path) throws IOException {
        try (DataInputStream in = input(path)) {
            expectMagic(in, "RINGSEEG");
            int samples = readInt(in);
            int channels = readInt(in);
            if (samples < 1 || samples > (Integer.MAX_VALUE - 8) / CHANNELS || channels != CHANNELS ||
                    Files.size(path) != 16 + 8L * samples * channels) {
                throw new IOException("Invalid EEG dimensions or length");
            }
            double[] drive = new double[samples * channels];
            for (int i = 0; i < drive.length; i++) {
                drive[i] = readFiniteDouble(in);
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
        int threads = Integer.parseInt(opts.getOrDefault("--threads", "4"));
        int minimum = Integer.parseInt(opts.getOrDefault("--min-duration-ms", "5"));
        int warmup = Integer.parseInt(opts.getOrDefault("--warmup-ms", "0"));
        int jitRequested = Integer.parseInt(opts.getOrDefault("--jit-warmup-steps", "100"));
        double threshold = Double.parseDouble(opts.getOrDefault("--threshold", "0.001"));
        if (threads < 1 || minimum < 1 || warmup < 0 || jitRequested < 0 ||
                !(threshold >= 0) || !Double.isFinite(threshold)) {
            throw new IllegalArgumentException("Invalid threads, threshold, duration or warmup");
        }
        Path prefix = Path.of(opts.get("--output")).toAbsolutePath();
        Path map = Path.of(prefix + ".responses.bin");
        Path timing = Path.of(prefix + ".timing.json");
        if (Files.exists(map) || Files.exists(timing)) {
            throw new IOException("Output already exists, choose a new prefix: " + prefix);
        }
        Files.createDirectories(prefix.getParent());
        long started = System.nanoTime();
        Graph graph = readGraph(Path.of(opts.get("--graph")), stimulusId);
        RingsCpu engine = new RingsCpu(graph.row, graph.pre, graph.weights, graph.stimulus, threads);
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
        started = System.nanoTime();
        RingsCpu.Result result = engine.run(drive, warmup, threshold, minimum, allPhases);
        double simulationSeconds = secondsSince(started);
        String json = String.format(Locale.ROOT, """
                {"backend":"java-cpu-events","phase_mode":"%s","threads":%d,"nodes":%d,"edges":%d,"channels":%d,"steps":%d,"scored_steps":%d,"model_warmup_ms":%d,"jit_warmup_steps":%d,"graph_setup_seconds":%.9f,"jit_warmup_seconds":%.9f,"simulation_seconds":%.9f,"materialized_lanes":%d,"neuron_lane_updates":%d}
                """, allPhases ? "all" : "shared", threads, graph.row.length - 1, graph.pre.length, CHANNELS, steps, steps - warmup, warmup,
                jitSteps, graphSeconds, jitSeconds, simulationSeconds, result.materializedLanes(), result.neuronLaneUpdates());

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
