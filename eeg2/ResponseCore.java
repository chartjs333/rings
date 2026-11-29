// CPU feasibility check for threshold flags from zero initial state and a single stimulus.
// Uses Java 21 strict binary64 operations, preserving the ordered CUDA CSR sum (--fmad=false).
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Locale;

class ResponseCore {
    public static void main(String[] args) throws Exception {
        if (args.length != 4) throw new IllegalArgumentException("graph stimulus max_positive_drive threshold");
        long root = Long.parseUnsignedLong(args[1]);
        double drive = Double.parseDouble(args[2]);
        double threshold = Double.parseDouble(args[3]);
        if (!Double.isFinite(drive) || drive < 0 || !Double.isFinite(threshold) || threshold < 0)
            throw new IllegalArgumentException("Invalid drive bound or threshold");
        int n, m, stimulus = -1;
        int[] row, pre;
        double[] weight;
        try (var file = FileChannel.open(Path.of(args[0]), StandardOpenOption.READ)) {
            ByteBuffer b = file.map(FileChannel.MapMode.READ_ONLY, 0, file.size()).order(ByteOrder.LITTLE_ENDIAN);
            byte[] magic = new byte[8];
            b.get(magic);
            if (!Arrays.equals(magic, "RINGSCSR".getBytes(java.nio.charset.StandardCharsets.US_ASCII)))
                throw new IllegalArgumentException("Invalid graph signature");
            n = Math.toIntExact(b.getLong());
            m = Math.toIntExact(b.getLong());
            if (n < 1 || m < 0 || file.size() != 32L + 16L*n + 12L*m)
                throw new IllegalArgumentException("Invalid graph dimensions");
            for (int i = 0; i < n; i++) if (b.getLong() == root) stimulus = i;
            if (stimulus < 0) throw new IllegalArgumentException("Stimulus missing from graph");
            row = new int[n+1];
            for (int i = 0; i <= n; i++) {
                row[i] = Math.toIntExact(b.getLong());
                if ((i == 0 && row[i] != 0) || (i > 0 && row[i] < row[i-1]) || row[i] > m)
                    throw new IllegalArgumentException("Invalid CSR offsets");
            }
            if (row[n] != m) throw new IllegalArgumentException("Invalid final CSR offset");
            pre = new int[m];
            for (int k = 0; k < m; k++) {
                pre[k] = b.getInt();
                if (pre[k] < 0 || pre[k] >= n) throw new IllegalArgumentException("Invalid source index");
            }
            weight = new double[m];
            for (int k = 0; k < m; k++) {
                weight[k] = b.getDouble();
                if (!Double.isFinite(weight[k])) throw new IllegalArgumentException("Nonfinite weight");
            }
        }

        // Activity is nonnegative. Every newly positive nonstimulus node needs a positive incoming edge.
        boolean[] reachable = new boolean[n];
        reachable[stimulus] = true;
        boolean changed;
        do {
            changed = false;
            for (int i = 0; i < n; i++) {
                if (reachable[i]) continue;
                for (int k = row[i]; k < row[i+1]; k++) {
                    if (weight[k] > 0 && reachable[pre[k]]) {
                        reachable[i] = true;
                        changed = true;
                        break;
                    }
                }
            }
        } while (changed);

        double[] upper = new double[n], next = new double[n];
        double initial = 2 * drive;
        if (!Double.isFinite(initial)) throw new IllegalArgumentException("Drive too large");
        for (int i = 0; i < n; i++) if (reachable[i]) upper[i] = initial;
        for (int pass = 0; pass < 24; pass++) {
            for (int i = 0; i < n; i++) {
                if (!reachable[i]) continue;
                double sum = 0;
                for (int k = row[i]; k < row[i+1]; k++)
                    if (weight[k] > 0) sum += weight[k] * upper[pre[k]];
                next[i] = (i == stimulus ? drive : 0) + 0.4 * sum;
                // A verified upper solution bounds *all* future steps. Its successive images do as well.
                if (!(next[i] <= upper[i])) throw new IllegalArgumentException("Upper bound failed for this graph");
            }
            double[] swap = upper; upper = next; next = swap;
        }

        // Follow all signed dependencies backwards. A subthreshold source may still affect a responder.
        boolean[] keep = new boolean[n];
        int[] queue = new int[n];
        int tail = 0;
        for (int i = 0; i < n; i++) if (upper[i] > threshold) {
            keep[i] = true;
            queue[tail++] = i;
        }
        int candidates = tail;
        long edges = 0;
        for (int head = 0; head < tail; head++) {
            int i = queue[head];
            for (int k = row[i]; k < row[i+1]; k++) {
                int j = pre[k];
                if (weight[k] == 0 || !reachable[j]) continue;
                edges++;
                if (!keep[j]) {
                    keep[j] = true;
                    queue[tail++] = j;
                }
            }
        }
        System.out.printf(Locale.ROOT, "possible responders: %d / %d%nrequired upstream nodes: %d / %d%n", candidates,n,tail,n);
        System.out.printf(Locale.ROOT, "retained edges: %d / %d (%.2f%%)%n", edges,m,m == 0 ? 0.0 : 100.0*edges/m);
    }
}
