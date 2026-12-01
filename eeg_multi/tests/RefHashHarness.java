import java.io.BufferedWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Locale;

/**
 * Tiny test-only harness that runs the untouched eeg2_java/RingsCpu reference engine with
 * runWithChannelStepHashes so multi-patient tests can compare per-channel bitwise phase &
 * amplitude FNV-1a hashes directly against eeg-cpu-opt without modifying eeg2_java/.
 */
public final class RefHashHarness {
    public static void main(String[] args) throws Exception {
        Path graphPath = Path.of(args[0]);
        long stimId = Long.parseUnsignedLong(args[1]);
        Path drivePath = Path.of(args[2]);
        int threads = Integer.parseInt(args[3]);
        double threshold = Double.parseDouble(args[4]);
        int minimum = Integer.parseInt(args[5]);
        Path outHashes = Path.of(args[6]);

        int[] row;
        int[] pre;
        double[] weights;
        int stim = -1;
        try (FileChannel ch = FileChannel.open(graphPath, StandardOpenOption.READ)) {
            ByteBuffer hdr = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, hdr);
            hdr.flip();
            hdr.position(8);
            int n = (int) hdr.getLong();
            int m = (int) hdr.getLong();
            ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
            int rem = n, idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                for (int k = 0; k < take; k++, idx++) if (buf.getLong() == stimId) stim = idx;
                rem -= take;
            }
            row = new int[n + 1];
            rem = n + 1; idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                for (int k = 0; k < take; k++, idx++) row[idx] = (int) buf.getLong();
                rem -= take;
            }
            pre = new int[m];
            rem = m; idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 4);
                buf.clear().limit(take * 4);
                readFully(ch, buf);
                buf.flip();
                buf.asIntBuffer().get(pre, idx, take);
                idx += take; rem -= take;
            }
            weights = new double[m];
            rem = m; idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                buf.asDoubleBuffer().get(weights, idx, take);
                idx += take; rem -= take;
            }
        }

        double[] drive;
        int steps;
        try (FileChannel ch = FileChannel.open(drivePath, StandardOpenOption.READ)) {
            ByteBuffer hdr = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, hdr);
            hdr.flip();
            hdr.position(8);
            steps = hdr.getInt();
            int channels = hdr.getInt();
            drive = new double[steps * channels];
            ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
            int rem = drive.length, idx = 0;
            while (rem > 0) {
                int take = Math.min(rem, buf.capacity() / 8);
                buf.clear().limit(take * 8);
                readFully(ch, buf);
                buf.flip();
                buf.asDoubleBuffer().get(drive, idx, take);
                idx += take; rem -= take;
            }
        }

        long[][] oH = new long[steps][28];
        long[][] pH = new long[steps][28];
        double[][] sm = new double[steps][28];
        double[][] mx = new double[steps][28];
        int[][] nz = new int[steps][28];
        RingsCpu cpu = new RingsCpu(row, pre, weights, stim, threads);
        cpu.runWithChannelStepHashes(drive, 0, threshold, minimum, (step, c, outHash, phHash, sum, max, nnz) -> {
            oH[step][c] = outHash;
            pH[step][c] = phHash;
            sm[step][c] = sum;
            mx[step][c] = max;
            nz[step][c] = nnz;
        });

        try (BufferedWriter bw = Files.newBufferedWriter(outHashes, StandardCharsets.UTF_8)) {
            bw.write("step\tchannel\tout_hash\tphase_hash\tsum\tmax\tnnz\n");
            for (int t = 0; t < steps; t++) {
                for (int c = 0; c < 28; c++) {
                    bw.write(String.format(Locale.ROOT, "%d\t%d\t%016x\t%016x\t%.17g\t%.17g\t%d%n",
                            t, c, oH[t][c], pH[t][c], sm[t][c], mx[t][c], nz[t][c]));
                }
            }
        }
    }

    private static void readFully(FileChannel ch, ByteBuffer buf) throws Exception {
        while (buf.hasRemaining()) if (ch.read(buf) < 0) throw new RuntimeException("EOF");
    }
}
