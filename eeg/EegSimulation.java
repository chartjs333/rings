/*
 * Java 21 EEG runner. Uses unchanged RingsBenchmark.Network (float64, 1 ms).
 * Each of 28 drive columns starts an independent network from zero state.
 * Outputs have little-endian headers and payloads; CSV channels are zero-based.
 */
import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

public final class EegSimulation {
    static final int CHANNELS = 28;
    static final int DRIVE_BATCH = 4096;
    static final ByteOrder LE = ByteOrder.LITTLE_ENDIAN;

    static final class Drive implements AutoCloseable {
        final FileChannel file;
        final long samples;
        final ByteBuffer block = ByteBuffer.allocate(DRIVE_BATCH * CHANNELS * 8).order(LE);
        long firstBuffered = -1;
        Drive(Path path) throws IOException {
            file = FileChannel.open(path, StandardOpenOption.READ);
            try {
                ByteBuffer h = ByteBuffer.allocate(16).order(LE);
                readAt(file, h, 0); h.flip();
                byte[] magic = new byte[8]; h.get(magic);
                samples = Integer.toUnsignedLong(h.getInt());
                long channels = Integer.toUnsignedLong(h.getInt());
                if (!Arrays.equals(magic, "RINGSEEG".getBytes(StandardCharsets.US_ASCII))
                        || samples < 1 || channels != CHANNELS)
                    throw new IOException("Expected RINGSEEG, positive samples and 28 channels");
                long size = Math.addExact(16, Math.multiplyExact(Math.multiplyExact(samples, CHANNELS), 8));
                if (file.size() != size) throw new IOException("Drive file size mismatch");
                // Validate the whole recording before any output becomes visible.
                for (long sample = 0; sample < samples; sample++)
                    for (int channel = 0; channel < CHANNELS; channel++)
                        if (!Double.isFinite(get(sample, channel)))
                            throw new IOException("Nonfinite drive at sample " + sample + ", channel " + channel);
            } catch (IOException | RuntimeException | Error error) { file.close(); throw error; }
        }
        double get(long sample, int channel) throws IOException {
            long first = sample / DRIVE_BATCH * DRIVE_BATCH;
            if (first != firstBuffered) {
                int count = (int) Math.min(DRIVE_BATCH, samples - first);
                block.clear().limit(count * CHANNELS * 8);
                readAt(file, block, 16 + first * CHANNELS * 8);
                block.flip();
                firstBuffered = first;
            }
            return block.getDouble((int) ((sample - first) * CHANNELS + channel) * 8);
        }
        @Override public void close() throws IOException { file.close(); }
    }

    static void readAt(FileChannel file, ByteBuffer buffer, long position) throws IOException {
        while (buffer.hasRemaining()) {
            int count = file.read(buffer, position);
            if (count < 0) throw new EOFException("Truncated file");
            position += count;
        }
    }
    static void writeAll(FileChannel file, ByteBuffer buffer) throws IOException {
        while (buffer.hasRemaining()) file.write(buffer);
    }
    static void writeIntLE(DataOutputStream out, int value) throws IOException {
        out.writeInt(Integer.reverseBytes(value));
    }
    static void writeDoubleLE(DataOutputStream out, double value) throws IOException {
        out.writeLong(Long.reverseBytes(Double.doubleToRawLongBits(value)));
    }

    // Optional JNI backend. The host retains the original metric and output code.
    private static native long cudaCreate(long[] row, int[] pre, double[] weight);
    private static native void cudaStep(long context, int stimulus, double input,
            double increment, double gain, double dt, double coupling, double width,
            double[] activity, double[] phase, byte[] gate);
    private static native void cudaFree(long context);

    static final class Stepper implements AutoCloseable {
        final RingsBenchmark.Config config = RingsBenchmark.Config.defaults();
        final RingsBenchmark.Network cpu;
        final long device;
        final int stimulus;
        final double[] external;
        double[] activity, phase;
        byte[] gate;

        Stepper(RingsBenchmark.Graph graph, int stimulus, int threads, boolean trace) {
            this.stimulus = stimulus;
            if (System.getProperty("rings.eeg.cuda") == null) {
                cpu = new RingsBenchmark.Network(graph, config, threads, "platform");
                external = new double[graph.size()];
                device = 0;
            } else {
                graph.validate();
                cpu = null;
                external = null;
                activity = new double[graph.size()];
                phase = trace ? new double[graph.size()] : null;
                gate = trace ? new byte[graph.size()] : null;
                device = cudaCreate(graph.row(), graph.pre(), graph.weight());
            }
        }
        void step(double input) {
            if (cpu != null) {
                external[stimulus] = input;
                cpu.step(external);
                activity = cpu.activity; phase = cpu.phase; gate = cpu.gate;
            } else {
                cudaStep(device, stimulus, input, 2 * RingsBenchmark.PI * config.hz() * config.dt(),
                        config.gain(), config.dt(), config.coupling(), config.width(), activity, phase, gate);
            }
        }
        public void close() {
            if (cpu != null) cpu.close();
            else cudaFree(device);
        }
    }

    static final class CellMetrics {
        final double[] peak;
        final long[] peakStep, firstQualified, aboveMs;
        final int[] run, longest;
        final byte[] qualified;
        final double threshold;
        final int minimum;
        CellMetrics(int nodes, double threshold, int minimum) {
            peak = new double[nodes]; peakStep = new long[nodes];
            firstQualified = new long[nodes]; aboveMs = new long[nodes];
            run = new int[nodes]; longest = new int[nodes]; qualified = new byte[nodes];
            this.threshold = threshold; this.minimum = minimum;
        }
        void accept(int node, double activity, long step) {
            if (activity > peak[node]) { peak[node] = activity; peakStep[node] = step; }
            if (activity > threshold) {
                aboveMs[node]++;
                // Duration tracking is saturated only beyond 2,147,483,647 ms.
                if (run[node] < Integer.MAX_VALUE) run[node]++;
                if (run[node] > longest[node]) longest[node] = run[node];
                if (run[node] >= minimum && qualified[node] == 0) {
                    qualified[node] = 1; firstQualified[node] = step;
                }
            } else run[node] = 0;
        }
    }

    static int stimulus(RingsBenchmark.Graph graph, String unsignedId) {
        long id = Long.parseUnsignedLong(unsignedId);
        for (int i = 0; i < graph.size(); i++) if (graph.ids()[i] == id) return i;
        throw new IllegalArgumentException("Stimulus root ID missing from graph");
    }

    static int[] traceIndices(RingsBenchmark.Graph graph, Path path) throws IOException {
        if (path == null) return new int[0];
        LinkedHashSet<Long> ids = new LinkedHashSet<>();
        for (String line : Files.readAllLines(path, StandardCharsets.UTF_8)) {
            String value = line.strip();
            if (value.isEmpty() || value.startsWith("#")) continue;
            if (!value.matches("[0-9]+") || !ids.add(Long.parseUnsignedLong(value)))
                throw new IOException("Invalid or duplicate trace root ID");
        }
        if (ids.isEmpty()) throw new IOException("Trace ID list is empty");
        Map<Long,Integer> indices = new HashMap<>();
        for (int i = 0; i < graph.size(); i++) indices.put(graph.ids()[i], i);
        int[] result = new int[ids.size()]; int count = 0;
        for (long id : ids) {
            Integer index = indices.get(id);
            if (index == null) throw new IOException("Trace root ID missing: " + Long.toUnsignedString(id));
            result[count++] = index;
        }
        return result;
    }

    static Path suffix(Path prefix, String suffix) { return Path.of(prefix.toString() + suffix); }

    static void transposeActivity(Path channelMajor, Path destination, long samples) throws IOException {
        try (FileChannel input = FileChannel.open(channelMajor, StandardOpenOption.READ);
             FileChannel output = FileChannel.open(destination, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            ByteBuffer header = ByteBuffer.allocate(16).order(LE);
            header.put("RINGSEGA".getBytes(StandardCharsets.US_ASCII));
            header.putInt((int) samples).putInt(CHANNELS).flip();
            writeAll(output, header);
            final int batch = 4096;
            ByteBuffer column = ByteBuffer.allocate(batch * 8).order(LE);
            ByteBuffer rows = ByteBuffer.allocate(batch * CHANNELS * 8).order(LE);
            for (long first = 0; first < samples; first += batch) {
                int count = (int) Math.min(batch, samples - first);
                rows.clear().limit(count * CHANNELS * 8);
                for (int channel = 0; channel < CHANNELS; channel++) {
                    column.clear().limit(count * 8);
                    readAt(input, column, (channel * samples + first) * 8);
                    column.flip();
                    for (int j = 0; j < count; j++)
                        rows.putDouble((j * CHANNELS + channel) * 8, column.getDouble());
                }
                writeAll(output, rows);
            }
        }
    }

    static void publish(Path staged, Path target) throws IOException {
        Path parent = target.toAbsolutePath().getParent();
        Files.createDirectories(parent);
        try { Files.move(staged, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE); }
        catch (AtomicMoveNotSupportedException unsupported) {
            Files.move(staged, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    static void run(RingsBenchmark.Graph graph, Drive drive, int stimulus, int threads,
                    double threshold, int minimum, Path prefix, Path respondersPath,
                    Path tracePath, int[] traced) throws Exception {
        prefix = prefix.toAbsolutePath().normalize();
        if (respondersPath != null) respondersPath = respondersPath.toAbsolutePath().normalize();
        if (tracePath != null) tracePath = tracePath.toAbsolutePath().normalize();
        Files.createDirectories(prefix.getParent());
        LinkedHashSet<Path> targets = new LinkedHashSet<>();
        targets.add(suffix(prefix, ".responses.bin"));
        targets.add(suffix(prefix, ".activity.bin"));
        targets.add(suffix(prefix, ".metrics.csv"));
        if (respondersPath != null && !targets.add(respondersPath.toAbsolutePath()))
            throw new IllegalArgumentException("Overlapping output paths");
        if (tracePath != null && !targets.add(tracePath.toAbsolutePath()))
            throw new IllegalArgumentException("Overlapping output paths");
        for (Path target : targets)
            if (Files.isDirectory(target)) throw new IOException("Output path is a directory: " + target);
        Path temp = Files.createTempDirectory(prefix.getParent(), ".eeg-stage-");
        Path response = temp.resolve("responses.bin"), columns = temp.resolve("activity.columns"),
                activity = temp.resolve("activity.bin"), metrics = temp.resolve("metrics.csv"),
                responders = temp.resolve("responders.csv"), trace = temp.resolve("trace.csv");
        try {
            try (DataOutputStream responseOut = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(response)));
                 DataOutputStream sums = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(columns), 1 << 20));
                 BufferedWriter summary = Files.newBufferedWriter(metrics, StandardCharsets.UTF_8);
                 BufferedWriter responderOut = respondersPath == null ? null : Files.newBufferedWriter(responders, StandardCharsets.UTF_8);
                 BufferedWriter traceOut = tracePath == null ? null : Files.newBufferedWriter(trace, StandardCharsets.UTF_8)) {
                responseOut.write("RINGSEGR".getBytes(StandardCharsets.US_ASCII));
                writeIntLE(responseOut, graph.size()); writeIntLE(responseOut, CHANNELS);
                writeIntLE(responseOut, (int) drive.samples); writeIntLE(responseOut, minimum);
                writeDoubleLE(responseOut, threshold);
                summary.write("channel,samples,qualifying_nodes,peak_aggregate_activity,peak_aggregate_step_ms,integrated_activity_seconds,nonzero_activity_samples,above_threshold_samples,final_aggregate_activity,simulation_seconds\n");
                if (responderOut != null)
                    responderOut.write("channel,root_id,peak_activity,peak_step_ms,first_qualified_step_ms,above_threshold_ms,longest_run_ms,final_activity\n");
                if (traceOut != null) traceOut.write("channel,step_ms,root_id,activity,phase,gate\n");
                for (int channel = 0; channel < CHANNELS; channel++) {
                    System.err.printf(Locale.ROOT, "EEG channel %d/%d, %d ms%n", channel + 1, CHANNELS, drive.samples);
                    CellMetrics cells = new CellMetrics(graph.size(), threshold, minimum);
                    double peakSum = 0, integrated = 0, finalSum = 0;
                    long peakSumStep = 0, nonzeroSamples = 0, aboveSamples = 0;
                    long start = System.nanoTime();
                    try (Stepper net = new Stepper(graph, stimulus, threads, traceOut != null)) {
                        for (long sample = 0; sample < drive.samples; sample++) {
                            long step = sample + 1;
                            net.step(drive.get(sample, channel));
                            double sum = 0; boolean anyAbove = false;
                            for (int i = 0; i < graph.size(); i++) {
                                double value = net.activity[i];
                                cells.accept(i, value, step);
                                sum += value;
                                anyAbove |= value > threshold;
                            }
                            if (!Double.isFinite(sum)) throw new ArithmeticException("Nonfinite aggregate activity");
                            finalSum = sum;
                            if (sum > peakSum) { peakSum = sum; peakSumStep = step; }
                            integrated += sum * .001;
                            if (!Double.isFinite(integrated)) throw new ArithmeticException("Nonfinite activity integral");
                            if (sum > 0) nonzeroSamples++;
                            if (anyAbove) aboveSamples++;
                            writeDoubleLE(sums, sum);
                            if (traceOut != null) {
                                for (int i : traced) {
                                    traceOut.write(channel + "," + step + "," + Long.toUnsignedString(graph.ids()[i])
                                            + "," + Double.toString(net.activity[i]) + "," + Double.toString(net.phase[i])
                                            + "," + net.gate[i] + "\n");
                                }
                            }
                        }
                        responseOut.write(cells.qualified);
                        int qualified = 0;
                        for (int i = 0; i < graph.size(); i++) if (cells.qualified[i] != 0) {
                            qualified++;
                            if (responderOut != null)
                                responderOut.write(channel + "," + Long.toUnsignedString(graph.ids()[i]) + ","
                                        + Double.toString(cells.peak[i]) + "," + cells.peakStep[i] + ","
                                        + cells.firstQualified[i] + "," + cells.aboveMs[i] + "," + cells.longest[i]
                                        + "," + Double.toString(net.activity[i]) + "\n");
                        }
                        double seconds = (System.nanoTime() - start) * 1e-9;
                        summary.write(channel + "," + drive.samples + "," + qualified + "," + Double.toString(peakSum)
                                + "," + peakSumStep + "," + Double.toString(integrated) + "," + nonzeroSamples
                                + "," + aboveSamples + "," + Double.toString(finalSum) + "," + Double.toString(seconds) + "\n");
                        summary.flush();
                    }
                }
            }
            transposeActivity(columns, activity, drive.samples);
            publish(activity, suffix(prefix, ".activity.bin"));
            publish(metrics, suffix(prefix, ".metrics.csv"));
            if (respondersPath != null) publish(responders, respondersPath);
            if (tracePath != null) publish(trace, tracePath);
            // The response file is published last, after all recording outputs exist.
            publish(response, suffix(prefix, ".responses.bin"));
            System.out.printf(Locale.ROOT,
                    "{\"completed\":true,\"nodes\":%d,\"channels\":28,\"samples\":%d,\"threshold\":%.17g,\"min_duration_ms\":%d}%n",
                    graph.size(), drive.samples, threshold, minimum);
        } finally {
            try (var paths = Files.list(temp)) {
                for (Path path : paths.toList()) Files.deleteIfExists(path);
            }
            Files.deleteIfExists(temp);
        }
    }

    static void selfTest() throws Exception {
        CellMetrics strict = new CellMetrics(1, .5, 2);
        strict.accept(0, .5, 1); strict.accept(0, .6, 2); strict.accept(0, 0, 3);
        strict.accept(0, .7, 4); strict.accept(0, .8, 5);
        if (strict.qualified[0] != 1 || strict.firstQualified[0] != 5
                || strict.aboveMs[0] != 3 || strict.longest[0] != 2)
            throw new AssertionError("Strict threshold/consecutive duration test failed");
        Path directory = Files.createTempDirectory(Path.of("."), ".rings-eeg-test-");
        try {
            Path drivePath = directory.resolve("drive.bin");
            try (DataOutputStream out = new DataOutputStream(Files.newOutputStream(drivePath))) {
                out.write("RINGSEEG".getBytes(StandardCharsets.US_ASCII));
                writeIntLE(out, 8); writeIntLE(out, CHANNELS);
                for (int t = 0; t < 8; t++)
                    for (int c = 0; c < CHANNELS; c++)
                        writeDoubleLE(out, c == 0 && t < 2 ? 1 : c == 1 && (t == 0 || t == 3) ? 1 : c == 2 ? -1 : 0);
            }
            RingsBenchmark.Graph graph = new RingsBenchmark.Graph(new long[]{11,12}, new long[]{0,0,1},
                    new int[]{0}, new double[]{1});
            Path prefix = directory.resolve("recording"), traces = directory.resolve("trace.csv");
            try (Drive drive = new Drive(drivePath)) {
                run(graph, drive, 0, 1, .1, 2, prefix, directory.resolve("responders.csv"), traces, new int[]{0,1});
            }
            byte[] flags = Files.readAllBytes(suffix(prefix, ".responses.bin"));
            if (flags.length != 32 + 28 * 2 || flags[32] != 1 || flags[33] != 1)
                throw new AssertionError("Response layout/qualifications");
            for (int i = 34; i < flags.length; i++) if (flags[i] != 0)
                throw new AssertionError("Independent states or duration threshold");
            ByteBuffer sums = ByteBuffer.wrap(Files.readAllBytes(suffix(prefix, ".activity.bin"))).order(LE);
            if (sums.capacity() != 16 + 8 * 28 * 8 || sums.getInt(8) != 8 || sums.getInt(12) != 28)
                throw new AssertionError("Aggregate header");
            if (sums.getDouble(16) != 1 || sums.getDouble(16 + 8) != 1 || sums.getDouble(16 + 16) != 0
                    || sums.getDouble(16 + 28 * 8) != 1.4)
                throw new AssertionError("Signed input/row-major aggregate");
            if (Files.readAllLines(traces).size() != 1 + 8 * 28 * 2)
                throw new AssertionError("Trace completeness");
            // Model defaults remain zero-input activity=0; phases may still change.
            System.out.println("{\"eeg_self_test\":true,\"cases\":\"signed_28_independent_channels_strict_consecutive_response_binary_trace\"}");
        } finally {
            try (var files = Files.list(directory)) { for (Path file : files.toList()) Files.delete(file); }
            Files.delete(directory);
        }
    }

    public static void main(String[] args) throws Exception {
        String library = System.getProperty("rings.eeg.cuda");
        if (library != null) System.load(library);
        if (args.length == 1 && args[0].equals("--self-test")) { selfTest(); return; }
        Map<String,String> options = new HashMap<>();
        Set<String> allowed = Set.of("--graph","--drive","--stimulus","--threads","--threshold",
                "--min-duration-ms","--output","--responders-csv","--trace","--trace-ids");
        for (int i = 0; i < args.length; i += 2)
            if (!allowed.contains(args[i]) || i + 1 >= args.length || options.put(args[i], args[i + 1]) != null)
                throw new IllegalArgumentException("Unknown, duplicate or missing option: " + args[i]);
        for (String required : new String[]{"--graph","--drive","--output"})
            if (!options.containsKey(required)) throw new IllegalArgumentException("Missing " + required);
        int threads = Integer.parseInt(options.getOrDefault("--threads","4"));
        int minimum = Integer.parseInt(options.getOrDefault("--min-duration-ms","5"));
        double threshold = Double.parseDouble(options.getOrDefault("--threshold","0.001"));
        if (threads < 1 || threads > 1024 || minimum < 1 || !Double.isFinite(threshold) || threshold < 0)
            throw new IllegalArgumentException("Invalid threads, threshold or duration");
        boolean tracing = options.containsKey("--trace");
        if (tracing != options.containsKey("--trace-ids"))
            throw new IllegalArgumentException("--trace and --trace-ids must be specified together");
        List<Path> inputs = new ArrayList<>();
        for (String key : new String[]{"--graph","--drive","--trace-ids"})
            if (options.containsKey(key)) inputs.add(Path.of(options.get(key)).toAbsolutePath().normalize());
        Path prefix = Path.of(options.get("--output")).toAbsolutePath().normalize();
        List<Path> outputs = new ArrayList<>();
        for (String extension : new String[]{".responses.bin",".activity.bin",".metrics.csv"})
            outputs.add(suffix(prefix, extension));
        for (String key : new String[]{"--responders-csv","--trace"})
            if (options.containsKey(key)) outputs.add(Path.of(options.get(key)).toAbsolutePath().normalize());
        for (Path output : outputs) for (Path input : inputs)
            if (output.equals(input) || Files.exists(output) && Files.exists(input) && Files.isSameFile(output, input))
                throw new IllegalArgumentException("Output would overwrite an input: " + output);
        RingsBenchmark.Graph graph = RingsBenchmark.loadGraph(Path.of(options.get("--graph")));
        int stimulus = stimulus(graph, options.getOrDefault("--stimulus","720575940624963786"));
        int[] traces = traceIndices(graph, tracing ? Path.of(options.get("--trace-ids")) : null);
        try (Drive drive = new Drive(Path.of(options.get("--drive")))) {
            run(graph, drive, stimulus, threads, threshold, minimum, Path.of(options.get("--output")),
                    options.containsKey("--responders-csv") ? Path.of(options.get("--responders-csv")) : null,
                    tracing ? Path.of(options.get("--trace")) : null, traces);
        }
    }
}

