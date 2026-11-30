import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.TreeMap;

/** Runs independent MIDI pitches through the tiled CPU engine and emits the existing MIDI2 formats. */
public final class MidiCpu {
    private static final int CHANNELS = RingsCpu.CHANNELS;

    private record Interval(int from, int to) {}
    private record Model(RingsCpu engine, int nodes, int stimulus) {}

    private static Model loadModel(Path path, long root, int threads) throws IOException {
        var graph = RingsBenchmark.loadGraph(path);
        int stimulus = -1;
        for (int i = 0; i < graph.size(); i++) {
            if (graph.ids()[i] == root) {
                if (stimulus >= 0) throw new IOException("Duplicate stimulus root ID");
                stimulus = i;
            }
        }
        if (stimulus < 0) throw new IOException("Stimulus root ID missing from graph");
        int[] row = new int[graph.row().length];
        for (int i = 0; i < row.length; i++) row[i] = Math.toIntExact(graph.row()[i]);
        return new Model(new RingsCpu(row, graph.pre(), graph.weight(), stimulus, threads),
                graph.size(), stimulus);
    }

    private static TreeMap<Integer, List<Interval>> readScore(Path path, int duration) throws IOException {
        var notes = new TreeMap<Integer, List<Interval>>();
        try (var reader = Files.newBufferedReader(path)) {
            if (reader.readLine() == null) throw new IOException("Empty score");
            String line;
            while ((line = reader.readLine()) != null) {
                String[] parts = line.split(" ");
                int pitch = Integer.parseInt(parts[0]);
                long from = Long.parseLong(parts[1]);
                long to = Math.min(duration, Long.parseLong(parts[2]));
                if (pitch < 0 || pitch > 127 || from < 0) throw new IOException("Invalid MIDI note");
                if (from < to) notes.computeIfAbsent(pitch, k -> new ArrayList<>())
                        .add(new Interval((int) from, (int) to));
            }
        }
        if (notes.isEmpty()) notes.put(0, List.of()); // Same placeholder lane as the silent GPU render.
        return notes;
    }

    /** One reusable variable-size frame. Counts precede the payload in both track and journal formats. */
    private static final class Frame implements AutoCloseable {
        final OutputStream stream;
        final boolean journal;
        final int headerSize;
        ByteBuffer buffer;

        Frame(Path path, boolean journal) throws IOException {
            this.journal = journal;
            headerSize = journal ? 12 : 8;
            buffer = ByteBuffer.allocate(4096).order(journal ? ByteOrder.LITTLE_ENDIAN : ByteOrder.BIG_ENDIAN);
            buffer.position(headerSize);
            stream = new BufferedOutputStream(Files.newOutputStream(path), 128 * 1024);
        }

        void append(int index, double amplitude) {
            if (buffer.remaining() < 16) {
                var larger = ByteBuffer.allocate(Math.multiplyExact(buffer.capacity(), 2)).order(buffer.order());
                buffer.flip();
                larger.put(buffer);
                buffer = larger;
            }
            if (journal) buffer.putLong(index);
            else buffer.putInt(index);
            buffer.putDouble(amplitude);
        }

        void finishStep(int step) throws IOException {
            int size = buffer.position();
            if (size == headerSize) return;
            buffer.putInt(0, step);
            if (journal) buffer.putLong(4, (size - headerSize) / 16);
            else buffer.putInt(4, (size - headerSize) / 12);
            stream.write(buffer.array(), 0, size);
            buffer.position(headerSize);
        }

        @Override public void close() throws IOException { stream.close(); }
    }

    private static final class Recorder implements RingsCpu.OutputObserver, AutoCloseable {
        final byte[] seen;
        final double threshold;
        final int[] internalLane = new int[CHANNELS];
        final Frame journal;
        final Frame[] tracks;

        Recorder(Path folder, Path trackDir, int[] pitches, byte[] seen, int duration, double threshold)
                throws IOException {
            this.seen = seen;
            this.threshold = threshold;
            tracks = new Frame[pitches.length];
            journal = new Frame(folder.resolve("amplitudes.bin"), true);
            try {
                var header = ByteBuffer.allocate(28).order(ByteOrder.LITTLE_ENDIAN);
                header.put("EEG2AM01".getBytes(StandardCharsets.US_ASCII));
                header.putInt(seen.length).putInt(CHANNELS).putInt(duration).putDouble(threshold);
                journal.stream.write(header.array());
                for (int i = 0; i < pitches.length; i++)
                    tracks[i] = new Frame(trackDir.resolve("pitch-" + pitches[i] + ".bin"), false);
            } catch (IOException error) {
                try { close(); } catch (IOException suppressed) { error.addSuppressed(suppressed); }
                throw error;
            }
        }

        @Override public void onStep(int t, double[] previous, double[] output, int[] previousMasks,
                int[] nonzeroMasks, int stride, int[] nodeOrder, int[] channelOrder) {
            if (t == 0) {
                for (int i = 0; i < CHANNELS; i++) internalLane[channelOrder[i]] = i;
            }
            // Original CSR node order is shared by the journal, graph coordinates and pitch tracks.
            for (int node = 0; node < seen.length; node++) {
                int internal = nodeOrder[node];
                int candidates = nonzeroMasks[internal] | previousMasks[internal];
                if (candidates == 0) continue;
                int base = internal * stride;
                int changes = 0;
                while (candidates != 0) {
                    int bit = Integer.numberOfTrailingZeros(candidates);
                    candidates &= candidates - 1;
                    int lane = channelOrder[bit];
                    double value = output[base + bit];
                    double old = previous[base + bit];
                    if (value > threshold) {
                        tracks[lane].append(node, value);
                        seen[node] = 1;
                    }
                    if (value != old && (value > threshold || old > threshold)) changes |= 1 << lane;
                }
                // The existing amplitude journal uses increasing (original node, original lane) slots.
                while (changes != 0) {
                    int lane = Integer.numberOfTrailingZeros(changes);
                    changes &= changes - 1;
                    journal.append(node * CHANNELS + lane, output[base + internalLane[lane]]);
                }
            }
            try {
                journal.finishStep(t + 1);
                for (Frame track : tracks) track.finishStep(t + 1);
            } catch (IOException error) {
                throw new UncheckedIOException(error);
            }
        }

        @Override public void close() throws IOException {
            IOException failure = null;
            for (Frame track : tracks) {
                if (track == null) continue;
                try { track.close(); } catch (IOException error) {
                    if (failure == null) failure = error;
                    else failure.addSuppressed(error);
                }
            }
            try { journal.close(); } catch (IOException error) {
                if (failure == null) failure = error;
                else failure.addSuppressed(error);
            }
            if (failure != null) throw failure;
        }
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 9) throw new IllegalArgumentException(
                "Expected GRAPH SCORE DURATION_MS STIMULUS_ROOT_ID THRESHOLD THREADS TRACKS RESULT SEEN");
        int duration = Integer.parseInt(args[2]);
        long root = Long.parseUnsignedLong(args[3]);
        double threshold = Double.parseDouble(args[4]);
        int threads = Integer.parseInt(args[5]);
        if (threads == 0) threads = Math.min(16, Runtime.getRuntime().availableProcessors());
        if (duration < 1 || !Double.isFinite(threshold) || threshold < 0 || threads < 1)
            throw new IllegalArgumentException("Invalid duration, threshold or threads");
        Path tracks = Path.of(args[6]), result = Path.of(args[7]);
        var notes = readScore(Path.of(args[1]), duration);
        int[] pitches = notes.keySet().stream().mapToInt(Integer::intValue).toArray();
        long start = System.nanoTime();
        var model = loadModel(Path.of(args[0]), root, threads);
        double setupSeconds = (System.nanoTime() - start) * 1e-9;
        byte[] seen = new byte[model.nodes];
        List<String> batches = new ArrayList<>();
        double simulationSeconds = 0;
        for (int off = 0; off < pitches.length; off += CHANNELS) {
            int[] batch = Arrays.copyOfRange(pitches, off, Math.min(off + CHANNELS, pitches.length));
            double[] drive = new double[Math.multiplyExact(duration, CHANNELS)];
            for (int lane = 0; lane < batch.length; lane++) {
                for (var interval : notes.get(batch[lane])) {
                    for (int t = interval.from; t < interval.to; t++) drive[t * CHANNELS + lane] = 1.0;
                }
            }
            int number = 1 + off / CHANNELS;
            Path folder = result.resolve(String.format(Locale.ROOT, "voices-%02d", number));
            System.out.printf(Locale.ROOT, "MIDI CPU batch %d: %d pitches, %d steps, %s%n",
                    number, batch.length, duration, model.engine.kernelName());
            start = System.nanoTime();
            try (var recorder = new Recorder(folder, tracks, batch, seen, duration, threshold)) {
                model.engine.runOutputs(drive, recorder);
            }
            double seconds = (System.nanoTime() - start) * 1e-9;
            batches.add(String.format(Locale.ROOT, "{\"pitches\":%s,\"simulation_seconds\":%.9f}",
                    Arrays.toString(batch), seconds));
            simulationSeconds += seconds;
        }
        Files.write(Path.of(args[8]), seen);
        Files.writeString(result.resolve("cpu-timing.json"), String.format(Locale.ROOT,
                "{\"backend\":\"java-cpu\",\"simd_kernel\":\"%s\",\"threads\":%d,\"stimulus_index\":%d,"
                + "\"graph_setup_seconds\":%.9f,\"simulation_seconds\":%.9f,\"voice_batches\":%d,\"batches\":[%s]}%n",
                model.engine.kernelName(), threads, model.stimulus, setupSeconds, simulationSeconds,
                batches.size(), String.join(",", batches)));
    }
}
