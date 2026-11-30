import java.util.Arrays;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Optional AVX2/SIMD Vector API kernel for RingsCpu.
 * Compiled when `--add-modules jdk.incubator.vector` is available (JDK 21/25+); RingsCpu falls back
 * transparently to its pure Java 21 ScalarKernel when this class is not compiled or loaded.
 *
 * Uses strictly separate mul + add (no FMA) so results remain bit-identical to -XX:-UseFMA / --fmad=false.
 */
public final class RingsVectorKernels implements RingsCpu.Kernel {
    private static final VectorSpecies<Double> S256 = DoubleVector.SPECIES_256;
    private static final DoubleVector V_ZERO = DoubleVector.zero(S256);
    private static final DoubleVector V_COUPLING = DoubleVector.broadcast(S256, 0.4);
    private static final DoubleVector V_OMEGA_DT = DoubleVector.broadcast(S256, RingsCpu.OMEGA_DT);
    private static final DoubleVector V_DT = DoubleVector.broadcast(S256, 0.001);
    private static final DoubleVector V_SAFE = DoubleVector.broadcast(S256, 3.14);
    private static final DoubleVector V_HALF_PI = DoubleVector.broadcast(S256, RingsCpu.HALF_PI);

    @Override
    public String name() {
        return "vector-256";
    }

    private static void push4(char[] targets, double[] weights, int s0, int s1, int act,
                              double[] old, int ob, double[] sumTile, int[] touched, int dstMask, int off) {
        DoubleVector o0 = DoubleVector.fromArray(S256, old, ob + off);
        for (int j = s0; j < s1; j++) {
            int dst = targets[j] & dstMask;
            touched[dst] |= act;
            int db = (dst << 5) + off;
            DoubleVector vw = DoubleVector.broadcast(S256, weights[j]);
            DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
        }
    }

    private static void push8(char[] targets, double[] weights, int s0, int s1, int act,
                              double[] old, int ob, double[] sumTile, int[] touched, int dstMask, int off) {
        DoubleVector o0 = DoubleVector.fromArray(S256, old, ob + off);
        DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + off + 4);
        for (int j = s0; j < s1; j++) {
            int dst = targets[j] & dstMask;
            touched[dst] |= act;
            int db = (dst << 5) + off;
            DoubleVector vw = DoubleVector.broadcast(S256, weights[j]);
            DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
            DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
        }
    }

    private static void push12(char[] targets, double[] weights, int s0, int s1, int act,
                               double[] old, int ob, double[] sumTile, int[] touched, int dstMask, int off) {
        DoubleVector o0 = DoubleVector.fromArray(S256, old, ob + off);
        DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + off + 4);
        DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + off + 8);
        for (int j = s0; j < s1; j++) {
            int dst = targets[j] & dstMask;
            touched[dst] |= act;
            int db = (dst << 5) + off;
            DoubleVector vw = DoubleVector.broadcast(S256, weights[j]);
            DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
            DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
            DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
        }
    }

    private static void push16(char[] targets, double[] weights, int s0, int s1, int act,
                               double[] old, int ob, double[] sumTile, int[] touched, int dstMask, int off) {
        DoubleVector o0 = DoubleVector.fromArray(S256, old, ob + off);
        DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + off + 4);
        DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + off + 8);
        DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + off + 12);
        for (int j = s0; j < s1; j++) {
            int dst = targets[j] & dstMask;
            touched[dst] |= act;
            int db = (dst << 5) + off;
            DoubleVector vw = DoubleVector.broadcast(S256, weights[j]);
            DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
            DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
            DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
            DoubleVector.fromArray(S256, sumTile, db + 12).add(o3.mul(vw)).intoArray(sumTile, db + 12);
        }
    }

    private static void push20(char[] targets, double[] weights, int s0, int s1, int act,
                               double[] old, int ob, double[] sumTile, int[] touched, int dstMask, int off) {
        DoubleVector o0 = DoubleVector.fromArray(S256, old, ob + off);
        DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + off + 4);
        DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + off + 8);
        DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + off + 12);
        DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + off + 16);
        for (int j = s0; j < s1; j++) {
            int dst = targets[j] & dstMask;
            touched[dst] |= act;
            int db = (dst << 5) + off;
            DoubleVector vw = DoubleVector.broadcast(S256, weights[j]);
            DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
            DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
            DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
            DoubleVector.fromArray(S256, sumTile, db + 12).add(o3.mul(vw)).intoArray(sumTile, db + 12);
            DoubleVector.fromArray(S256, sumTile, db + 16).add(o4.mul(vw)).intoArray(sumTile, db + 16);
        }
    }

    private static void push24(char[] targets, double[] weights, int s0, int s1, int act,
                               double[] old, int ob, double[] sumTile, int[] touched, int dstMask, int off) {
        DoubleVector o0 = DoubleVector.fromArray(S256, old, ob + off);
        DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + off + 4);
        DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + off + 8);
        DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + off + 12);
        DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + off + 16);
        DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + off + 20);
        for (int j = s0; j < s1; j++) {
            int dst = targets[j] & dstMask;
            touched[dst] |= act;
            int db = (dst << 5) + off;
            DoubleVector vw = DoubleVector.broadcast(S256, weights[j]);
            DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
            DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
            DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
            DoubleVector.fromArray(S256, sumTile, db + 12).add(o3.mul(vw)).intoArray(sumTile, db + 12);
            DoubleVector.fromArray(S256, sumTile, db + 16).add(o4.mul(vw)).intoArray(sumTile, db + 16);
            DoubleVector.fromArray(S256, sumTile, db + 20).add(o5.mul(vw)).intoArray(sumTile, db + 20);
        }
    }

    private static void push28(char[] targets, double[] weights, int s0, int s1, int act,
                               double[] old, int ob, double[] sumTile, int[] touched, int dstMask) {
        DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
        DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
        DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
        DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
        DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
        DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + 20);
        DoubleVector o6 = DoubleVector.fromArray(S256, old, ob + 24);
        for (int j = s0; j < s1; j++) {
            int dst = targets[j] & dstMask;
            touched[dst] |= act;
            int db = dst << 5;
            DoubleVector vw = DoubleVector.broadcast(S256, weights[j]);
            DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
            DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
            DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
            DoubleVector.fromArray(S256, sumTile, db + 12).add(o3.mul(vw)).intoArray(sumTile, db + 12);
            DoubleVector.fromArray(S256, sumTile, db + 16).add(o4.mul(vw)).intoArray(sumTile, db + 16);
            DoubleVector.fromArray(S256, sumTile, db + 20).add(o5.mul(vw)).intoArray(sumTile, db + 20);
            DoubleVector.fromArray(S256, sumTile, db + 24).add(o6.mul(vw)).intoArray(sumTile, db + 24);
        }
    }

    @Override
    public boolean pushTile(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                            int[] oldActive, double[] old, double[] sumTile, int[] touched,
                            int count, int dstMask) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            int act = oldActive[srcP];
            if (act == 0) continue;
            if (!any) {
                Arrays.fill(touched, 0, count, 0);
                Arrays.fill(sumTile, 0, count * RingsCpu.STRIDE, 0.0);
                any = true;
            }
            int s0 = edgePtr[si], s1 = edgePtr[si + 1];
            int ob = srcP << 5;
            int lo4 = Integer.numberOfTrailingZeros(act) >>> 2;
            int hi4 = (31 - Integer.numberOfLeadingZeros(act)) >>> 2;
            switch (hi4 - lo4 + 1) {
                case 1 -> push4(targets, weights, s0, s1, act, old, ob, sumTile, touched, dstMask, lo4 << 2);
                case 2 -> push8(targets, weights, s0, s1, act, old, ob, sumTile, touched, dstMask, lo4 << 2);
                case 3 -> push12(targets, weights, s0, s1, act, old, ob, sumTile, touched, dstMask, lo4 << 2);
                case 4 -> push16(targets, weights, s0, s1, act, old, ob, sumTile, touched, dstMask, lo4 << 2);
                case 5 -> push20(targets, weights, s0, s1, act, old, ob, sumTile, touched, dstMask, lo4 << 2);
                case 6 -> push24(targets, weights, s0, s1, act, old, ob, sumTile, touched, dstMask, lo4 << 2);
                default -> push28(targets, weights, s0, s1, act, old, ob, sumTile, touched, dstMask);
            }
        }
        return any;
    }

    private volatile double cachedThreshold = Double.NaN;
    private volatile DoubleVector cachedVThresh = V_ZERO;

    @Override
    public int phaseFastPath(int eval, int fullNibbles, boolean allPhases, boolean hasSum,
                             double[] sumTile, int sBase, double[] phase, double[] next,
                             int base32, int base28, boolean scoring, double threshold, int minimum,
                             int[] streak, int[] outState) {
        int activeNow = outState[0];
        int qual = outState[1];
        int hst = outState[2];
        DoubleVector vThresh = cachedVThresh;
        if (threshold != cachedThreshold) {
            vThresh = DoubleVector.broadcast(S256, threshold);
            cachedVThresh = vThresh;
            cachedThreshold = threshold;
        }

        for (int nibs = fullNibbles; nibs != 0; nibs &= nibs - 1) {
            int c0 = Integer.numberOfTrailingZeros(nibs);
            DoubleVector vu = hasSum ? DoubleVector.fromArray(S256, sumTile, sBase + c0).mul(V_COUPLING) : V_ZERO;
            if (!allPhases && vu.compare(VectorOperators.EQ, V_ZERO).anyTrue()) continue;
            DoubleVector vph = DoubleVector.fromArray(S256, phase, base32 + c0);
            DoubleVector vraw = vph.add(V_OMEGA_DT).add(vu.mul(V_DT));
            if (!vraw.abs().compare(VectorOperators.LE, V_SAFE).allTrue()) continue;

            vraw.intoArray(phase, base32 + c0);
            VectorMask<Double> open = vraw.abs().compare(VectorOperators.LE, V_HALF_PI)
                .and(vu.compare(VectorOperators.GT, V_ZERO));
            DoubleVector vval = V_ZERO.blend(vu, open);
            vval.intoArray(next, base32 + c0);
            activeNow |= ((int) open.toLong()) << c0;

            if (scoring && ((qual >>> c0) & 0xF) != 0xF) {
                if (vval.compare(VectorOperators.GT, vThresh).anyTrue() || ((hst >>> c0) & 0xF) != 0) {
                    for (int k = 0; k < 4; k++) {
                        int c = c0 + k, bit = 1 << c;
                        if ((qual & bit) == 0) {
                            if (next[base32 + c] > threshold) {
                                hst |= bit;
                                if (++streak[base28 + c] == minimum) { qual |= bit; hst &= ~bit; }
                            } else if ((hst & bit) != 0) {
                                streak[base28 + c] = 0;
                                hst &= ~bit;
                            }
                        }
                    }
                }
            }
            eval &= ~(0xF << c0);
        }
        outState[0] = activeNow;
        outState[1] = qual;
        outState[2] = hst;
        return eval;
    }
}
