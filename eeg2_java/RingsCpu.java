import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.Phaser;

/** Synchronous, time-stepped RINGS maps. Each of the 28 EEG columns has independent state. */
public final class RingsCpu {
    public static final int CHANNELS = 28;
    private static final int ALL = (1 << CHANNELS) - 1;
    private static final double TAU = 2.0 * Math.PI;
    private final int[] row, pre, wordOffset;
    private final double[] weights;
    private final int nodes, stimulus;
    private final Partition[] partitions;

    public record Result(int[] qualified, long materializedLanes, long neuronLaneUpdates) {}

    /** The input arrays are CSR in reference summation order and must remain unchanged. */
    public RingsCpu(int[] row, int[] pre, double[] weights, int stimulus, int workers) {
        nodes = row.length - 1;
        if (nodes < 1 || (long) nodes * CHANNELS > Integer.MAX_VALUE || workers < 1 ||
            stimulus < 0 || stimulus >= nodes || row[0] != 0 || row[nodes] != pre.length ||
            weights.length != pre.length)
            throw new IllegalArgumentException("Invalid graph dimensions, stimulus or workers");
        int count = Math.min(workers, nodes);
        if (count > 65535) throw new IllegalArgumentException("A Phaser supports at most 65535 workers");
        this.row = row;
        this.pre = pre;
        this.weights = weights;
        this.stimulus = stimulus;
        wordOffset = new int[nodes + 1];
        for (int n = 0; n < nodes; n++) {
            if (row[n + 1] < row[n]) throw new IllegalArgumentException("Decreasing CSR offsets");
            long degree = (long) row[n + 1] - row[n];
            wordOffset[n + 1] = Math.addExact(wordOffset[n], (int) ((degree + 63) / 64));
        }
        for (int e = 0; e < pre.length; e++)
            if (pre[e] < 0 || pre[e] >= nodes || !Double.isFinite(weights[e]))
                throw new IllegalArgumentException("Invalid CSR edge " + e);
        partitions = new Partition[count];
        for (int w = 0; w < count; w++)
            partitions[w] = new Partition((int) ((long) w * nodes / count),
                                          (int) ((long) (w + 1) * nodes / count));
    }

    // A worker owns the target rows of these outgoing edges. No two workers write the
    // same dirty flags, occupied-edge word, phase, streak, or output sample.
    private final class Partition {
        final int first, limit;
        final int[] offsets, targets, edges;
        Partition(int first, int limit) {
            this.first = first;
            this.limit = limit;
            offsets = new int[nodes + 1];
            for (int e = row[first]; e < row[limit]; e++) offsets[pre[e] + 1]++;
            for (int n = 0; n < nodes; n++) offsets[n + 1] += offsets[n];
            int[] cursor = offsets.clone();
            targets = new int[offsets[nodes]];
            edges = new int[offsets[nodes]];
            for (int n = first; n < limit; n++) {
                for (int e = row[n]; e < row[n + 1]; e++) {
                    int j = cursor[pre[e]]++;
                    targets[j] = n;
                    edges[j] = e;
                }
            }
        }
    }

    private static double advance(double previous, double input) {
        // Mirror eeg2/matrix.cu with contraction disabled. Multiply by the same rounded inverse.
        double raw = previous + (TAU * 10.0 * .001) + input * .001;
        if (!Double.isFinite(raw)) throw new ArithmeticException("Nonfinite RINGS phase");
        double a = Math.abs(raw) <= 1048576.0
            ? raw - TAU * Math.floor((raw + Math.PI) * (1.0 / TAU))
            : Math.IEEEremainder(raw, TAU);
        if (a < -Math.PI) a += TAU;
        if (a >= Math.PI) a -= TAU;
        return a;
    }

    private static final class Events {
        final int[] sources, changes;
        final byte[] transitions;
        int size;
        Events(int capacity) {
            sources = new int[capacity];
            changes = new int[capacity];
            transitions = new byte[capacity];
        }
        void add(int source, int mask, int before, int after) {
            sources[size] = source;
            changes[size] = mask;
            transitions[size] = (byte) (before == 0 ? 1 : after == 0 ? -1 : 0);
            size++;
        }
    }

    private final class State {
        final double[] phase, cached;
        final double[][] output;
        final int[] materialized, qualified, dirty, streak;
        final int[][] active;
        final long[] occupied;
        final boolean[] scheduled;
        State() {
            int slots = nodes * CHANNELS;
            phase = new double[slots];
            cached = new double[slots];
            output = new double[][]{new double[slots], new double[slots]};
            active = new int[][]{new int[nodes], new int[nodes]};
            materialized = new int[nodes];
            qualified = new int[nodes];
            dirty = new int[nodes];
            streak = new int[slots];
            occupied = new long[wordOffset[nodes]];
            scheduled = new boolean[nodes];
        }
    }

    private final class Worker {
        final Partition part;
        final State state;
        final int[] scheduledNodes;
        final Events[] events;
        int scheduledCount;
        long laneUpdates;

        Worker(Partition part, State state, boolean allPhases) {
            this.part = part;
            this.state = state;
            int capacity = part.limit - part.first;
            scheduledNodes = new int[capacity];
            events = new Events[]{new Events(capacity), new Events(capacity)};
            if (allPhases) {
                Arrays.fill(state.materialized, part.first, part.limit, ALL);
                for (int n = part.first; n < part.limit; n++) schedule(n);
            } else if (part.first <= stimulus && stimulus < part.limit) {
                schedule(stimulus);
            }
        }

        void schedule(int n) {
            if (!state.scheduled[n]) {
                state.scheduled[n] = true;
                scheduledNodes[scheduledCount++] = n;
            }
        }

        void deliver(Events published) {
            for (int i = 0; i < published.size; i++) {
                int source = published.sources[i];
                int changes = published.changes[i];
                byte transition = published.transitions[i];
                for (int j = part.offsets[source]; j < part.offsets[source + 1]; j++) {
                    int n = part.targets[j];
                    state.dirty[n] |= changes;
                    schedule(n);
                    if (transition != 0) {
                        int relative = part.edges[j] - row[n];
                        int word = wordOffset[n] + (relative >>> 6);
                        long bit = 1L << (relative & 63);
                        if (transition > 0) state.occupied[word] |= bit;
                        else state.occupied[word] &= ~bit;
                    }
                }
            }
        }

        void refresh(int n, int mask, double[] old, int[] active) {
            int base = n * CHANNELS;
            for (int lanes = mask; lanes != 0; lanes &= lanes - 1)
                state.cached[base + Integer.numberOfTrailingZeros(lanes)] = 0.0;
            // Walk set bits in increasing CSR order, preserving each sum's arithmetic.
            int edgeBase = row[n];
            for (int w = wordOffset[n]; w < wordOffset[n + 1]; w++, edgeBase += 64) {
                for (long bits = state.occupied[w]; bits != 0; bits &= bits - 1) {
                    int e = edgeBase + Long.numberOfTrailingZeros(bits);
                    int src = pre[e];
                    int srcBase = src * CHANNELS;
                    double weight = weights[e];
                    int lanes = active[src] & mask;
                    if (lanes == ALL) {
                        for (int c = 0; c < CHANNELS; c++)
                            state.cached[base + c] += weight * old[srcBase + c];
                    } else {
                        while (lanes != 0) {
                            int c = Integer.numberOfTrailingZeros(lanes);
                            state.cached[base + c] += weight * old[srcBase + c];
                            lanes &= lanes - 1;
                        }
                    }
                }
            }
        }

        void tick(int t, double[] drive, int warmup, double threshold, int minimum, double sharedPhase) {
            int which = t & 1;
            double[] old = state.output[which], next = state.output[1 - which];
            int[] oldActive = state.active[which], nextActive = state.active[1 - which];
            Events published = events[1 - which];
            published.size = 0;
            for (int j = 0; j < scheduledCount; j++) {
                int n = scheduledNodes[j];
                int dirty = state.dirty[n];
                if (dirty != 0) {
                    refresh(n, dirty, old, oldActive);
                    state.dirty[n] = 0;
                }
                int live = state.materialized[n];
                int evaluate = n == stimulus ? ALL : live | dirty;
                int changed = 0, active = 0, qualified = state.qualified[n];
                int base = n * CHANNELS;
                while (evaluate != 0) {
                    int c = Integer.numberOfTrailingZeros(evaluate);
                    int bit = 1 << c;
                    evaluate &= evaluate - 1;
                    int i = base + c;
                    double external = n == stimulus ? drive[t * CHANNELS + c] : 0.0;
                    double u = external + .4 * state.cached[i];
                    double previous;
                    if ((live & bit) == 0) {
                        if (u == 0.0) continue;
                        previous = sharedPhase;
                        live |= bit;
                    } else previous = state.phase[i];
                    double a = advance(previous, u);
                    state.phase[i] = a;
                    double value = Math.abs(a) <= Math.PI / 2 && u > 0.0 ? u : 0.0;
                    next[i] = value;
                    if (value != old[i]) changed |= bit;
                    if (value != 0.0) active |= bit;
                    if (t >= warmup && (qualified & bit) == 0) {
                        if (value > threshold) {
                            if (++state.streak[i] == minimum) qualified |= bit;
                        } else state.streak[i] = 0;
                    }
                }
                laneUpdates += Integer.bitCount(live);
                state.materialized[n] = live;
                state.qualified[n] = qualified;
                nextActive[n] = active;
                if (changed != 0) published.add(n, changed, oldActive[n], active);
            }
        }

        void simulate(Worker[] peers, Phaser barrier, double[] drive, int warmup, double threshold, int minimum) {
            double sharedPhase = 0.0;
            int steps = drive.length / CHANNELS;
            try {
                for (int t = 0; t < steps; t++) {
                    // Previous-tick event lists and outputs remain read-only until the next barrier.
                    if (t != 0)
                        for (Worker peer : peers) deliver(peer.events[t & 1]);
                    tick(t, drive, warmup, threshold, minimum, sharedPhase);
                    sharedPhase = advance(sharedPhase, 0.0);
                    if (peers.length > 1 && barrier.arriveAndAwaitAdvance() < 0) return;
                }
            } catch (RuntimeException | Error e) {
                barrier.forceTermination();
                throw e;
            }
        }
    }

    public Result run(double[] drive, int warmup, double threshold, int minimum) {
        return run(drive, warmup, threshold, minimum, false);
    }

    /** Each invocation starts from zero. allPhases controls eager versus shared silent phase. */
    public Result run(double[] drive, int warmup, double threshold, int minimum, boolean allPhases) {
        int steps = drive.length / CHANNELS;
        if (drive.length % CHANNELS != 0 || warmup < 0 || warmup >= steps || minimum < 1 ||
            !Double.isFinite(threshold) || threshold < 0)
            throw new IllegalArgumentException("Invalid drive dimensions or scoring parameters");
        for (double u : drive) if (!Double.isFinite(u)) throw new IllegalArgumentException("Nonfinite drive");
        State state = new State();
        Worker[] team = new Worker[partitions.length];
        for (int w = 0; w < team.length; w++) team[w] = new Worker(partitions[w], state, allPhases);
        Phaser barrier = new Phaser(team.length);
        if (team.length == 1) {
            team[0].simulate(team, barrier, drive, warmup, threshold, minimum);
        } else {
            ExecutorService pool = Executors.newFixedThreadPool(team.length);
            try {
                List<Future<?>> jobs = new ArrayList<>();
                for (Worker w : team)
                    jobs.add(pool.submit(() -> w.simulate(team, barrier, drive, warmup, threshold, minimum)));
                for (Future<?> job : jobs) job.get();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Simulation interrupted", e);
            } catch (ExecutionException e) {
                if (e.getCause() instanceof Error error) throw error;
                throw new IllegalStateException("Simulation worker failed", e.getCause());
            } finally {
                barrier.forceTermination();
                pool.shutdownNow();
            }
        }
        long materialized = 0, updates = 0;
        for (int mask : state.materialized) materialized += Integer.bitCount(mask);
        for (Worker w : team) updates += w.laneUpdates;
        return new Result(state.qualified, materialized, updates);
    }
}
