import java.util.Arrays;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Optional AVX2/SIMD Vector API kernel for MidiCpu.
 * Compiled when `--add-modules jdk.incubator.vector` is available (JDK 21/25+); MidiCpu falls back
 * transparently to its pure Java 21 scalar kernel when this class is not compiled or loaded.
 *
 * Uses strictly separate mul + add (no FMA) so results remain bit-identical to -XX:-UseFMA / --fmad=false.
 * Specializes TILE_BITS == 10 (DST_MASK == 1023) and constant power-of-2 strides so every edge
 * unpacks with single-cycle immediate shifts instead of variable-count x86 shifts.
 */
public final class MidiVectorKernels implements MidiCpu.Kernel {
    private static final VectorSpecies<Double> S256 = DoubleVector.SPECIES_256;
    private static final DoubleVector V_ZERO = DoubleVector.zero(S256);
    private static final DoubleVector V_COUPLING = DoubleVector.broadcast(S256, 0.4);
    private static final DoubleVector V_OMEGA_DT = DoubleVector.broadcast(S256, MidiCpu.OMEGA_DT);
    private static final DoubleVector V_DT = DoubleVector.broadcast(S256, 0.001);
    private static final DoubleVector V_SAFE = DoubleVector.broadcast(S256, 3.14);
    private static final DoubleVector V_HALF_PI = DoubleVector.broadcast(S256, MidiCpu.HALF_PI);

    @Override
    public String name() {
        return "vector-256";
    }

    // ---- Specialized constant-shift packed kernels for tileBits == 10 (dstMask == 1023) ----

    private static boolean push10_1(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                    long[] oldActiveBits, double[] old, double[] sumTile, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count, 0.0); any = true; }
            double o0 = old[srcP];
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                sumTile[e & 1023] += dict[e >>> 10] * o0;
            }
        }
        return any;
    }

    private static boolean push10_2(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                    long[] oldActiveBits, double[] old, double[] sumTile, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << 1, 0.0); any = true; }
            int ob = srcP << 1;
            double o0 = old[ob], o1 = old[ob + 1];
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                int db = (e & 1023) << 1;
                double w = dict[e >>> 10];
                sumTile[db] += w * o0;
                sumTile[db + 1] += w * o1;
            }
        }
        return any;
    }

    private static boolean push10_4(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                    long[] oldActiveBits, double[] old, double[] sumTile, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << 2, 0.0); any = true; }
            DoubleVector o0 = DoubleVector.fromArray(S256, old, srcP << 2);
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                int db = (e & 1023) << 2;
                DoubleVector vw = DoubleVector.broadcast(S256, dict[e >>> 10]);
                DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
            }
        }
        return any;
    }

    private static boolean push10_8(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                    long[] oldActiveBits, double[] old, double[] sumTile, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << 3, 0.0); any = true; }
            int ob = srcP << 3;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                int db = (e & 1023) << 3;
                DoubleVector vw = DoubleVector.broadcast(S256, dict[e >>> 10]);
                DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
                DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
            }
        }
        return any;
    }

    private static boolean push10_12(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                     long[] oldActiveBits, double[] old, double[] sumTile, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << 4, 0.0); any = true; }
            int ob = srcP << 4;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                int db = (e & 1023) << 4;
                DoubleVector vw = DoubleVector.broadcast(S256, dict[e >>> 10]);
                DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
                DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
                DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
            }
        }
        return any;
    }

    private static boolean push10_16(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                     long[] oldActiveBits, double[] old, double[] sumTile, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << 4, 0.0); any = true; }
            int ob = srcP << 4;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                int db = (e & 1023) << 4;
                DoubleVector vw = DoubleVector.broadcast(S256, dict[e >>> 10]);
                DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
                DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
                DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
                DoubleVector.fromArray(S256, sumTile, db + 12).add(o3.mul(vw)).intoArray(sumTile, db + 12);
            }
        }
        return any;
    }

    private static boolean push10_20(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                     long[] oldActiveBits, double[] old, double[] sumTile, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << 5, 0.0); any = true; }
            int ob = srcP << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                int db = (e & 1023) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, dict[e >>> 10]);
                DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
                DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
                DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
                DoubleVector.fromArray(S256, sumTile, db + 12).add(o3.mul(vw)).intoArray(sumTile, db + 12);
                DoubleVector.fromArray(S256, sumTile, db + 16).add(o4.mul(vw)).intoArray(sumTile, db + 16);
            }
        }
        return any;
    }

    private static boolean push10_24(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                     long[] oldActiveBits, double[] old, double[] sumTile, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << 5, 0.0); any = true; }
            int ob = srcP << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + 20);
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                int db = (e & 1023) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, dict[e >>> 10]);
                DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
                DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
                DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
                DoubleVector.fromArray(S256, sumTile, db + 12).add(o3.mul(vw)).intoArray(sumTile, db + 12);
                DoubleVector.fromArray(S256, sumTile, db + 16).add(o4.mul(vw)).intoArray(sumTile, db + 16);
                DoubleVector.fromArray(S256, sumTile, db + 20).add(o5.mul(vw)).intoArray(sumTile, db + 20);
            }
        }
        return any;
    }

    private static boolean push10_28(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                     long[] oldActiveBits, double[] old, double[] sumTile, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << 5, 0.0); any = true; }
            int ob = srcP << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + 20);
            DoubleVector o6 = DoubleVector.fromArray(S256, old, ob + 24);
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                int db = (e & 1023) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, dict[e >>> 10]);
                DoubleVector.fromArray(S256, sumTile, db).add(o0.mul(vw)).intoArray(sumTile, db);
                DoubleVector.fromArray(S256, sumTile, db + 4).add(o1.mul(vw)).intoArray(sumTile, db + 4);
                DoubleVector.fromArray(S256, sumTile, db + 8).add(o2.mul(vw)).intoArray(sumTile, db + 8);
                DoubleVector.fromArray(S256, sumTile, db + 12).add(o3.mul(vw)).intoArray(sumTile, db + 12);
                DoubleVector.fromArray(S256, sumTile, db + 16).add(o4.mul(vw)).intoArray(sumTile, db + 16);
                DoubleVector.fromArray(S256, sumTile, db + 20).add(o5.mul(vw)).intoArray(sumTile, db + 20);
                DoubleVector.fromArray(S256, sumTile, db + 24).add(o6.mul(vw)).intoArray(sumTile, db + 24);
            }
        }
        return any;
    }

    private static boolean pushGenericPacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                             long[] oldActiveBits, double[] old, double[] sumTile,
                                             int count, int activeSlots, int strideShift, int tileBits, int dstMask) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        int vecEnd = activeSlots & ~3;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << strideShift, 0.0); any = true; }
            int ob = srcP << strideShift;
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int e = edgePack[j];
                int db = (e & dstMask) << strideShift;
                double w = dict[e >>> tileBits];
                DoubleVector vw = DoubleVector.broadcast(S256, w);
                for (int c = 0; c < vecEnd; c += 4) {
                    DoubleVector vo = DoubleVector.fromArray(S256, old, ob + c);
                    DoubleVector.fromArray(S256, sumTile, db + c).add(vo.mul(vw)).intoArray(sumTile, db + c);
                }
                for (int c = vecEnd; c < activeSlots; c++) sumTile[db + c] += w * old[ob + c];
            }
        }
        return any;
    }

    @Override
    public boolean pushTilePacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                  long[] oldActiveBits, double[] old, double[] sumTile,
                                  int count, int activeSlots, int strideShift, int tileBits, int dstMask) {
        if (tileBits == 10) {
            if (activeSlots == 1 && strideShift == 0) {
                return push10_1(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile, count);
            } else if (activeSlots <= 2 && strideShift == 1) {
                return push10_2(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile, count);
            } else if (activeSlots <= 4 && strideShift == 2) {
                return push10_4(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile, count);
            } else if (activeSlots <= 8 && strideShift == 3) {
                return push10_8(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile, count);
            } else if (activeSlots <= 12 && strideShift == 4) {
                return push10_12(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile, count);
            } else if (activeSlots <= 16 && strideShift == 4) {
                return push10_16(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile, count);
            } else if (activeSlots <= 20 && strideShift == 5) {
                return push10_20(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile, count);
            } else if (activeSlots <= 24 && strideShift == 5) {
                return push10_24(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile, count);
            } else if (strideShift == 5) {
                return push10_28(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile, count);
            }
        }
        return pushGenericPacked(srcsPerm, edgePtr, edgePack, dict, oldActiveBits, old, sumTile,
                                 count, activeSlots, strideShift, tileBits, dstMask);
    }

    @Override
    public boolean pushTileUnpacked(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                                    long[] oldActiveBits, double[] old, double[] sumTile,
                                    int count, int activeSlots, int strideShift, int dstMask) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        int vecEnd = activeSlots & ~3;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((oldActiveBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) {
                Arrays.fill(sumTile, 0, count << strideShift, 0.0);
                any = true;
            }
            int ob = srcP << strideShift;
            for (int j = edgePtr[si], s1 = edgePtr[si + 1]; j < s1; j++) {
                int db = (targets[j] & dstMask) << strideShift;
                double w = weights[j];
                DoubleVector vw = DoubleVector.broadcast(S256, w);
                for (int c = 0; c < vecEnd; c += 4) {
                    DoubleVector vo = DoubleVector.fromArray(S256, old, ob + c);
                    DoubleVector.fromArray(S256, sumTile, db + c).add(vo.mul(vw)).intoArray(sumTile, db + c);
                }
                for (int c = vecEnd; c < activeSlots; c++) {
                    sumTile[db + c] += w * old[ob + c];
                }
            }
        }
        return any;
    }

    @Override
    public int phaseFastPath(int eval, int fullNibbles, int pairOff, double[] sumTile, int sBase,
                             double[] phase, double[] next, int bBase, int[] outActiveNow) {
        int activeNow = outActiveNow[0];
        for (int nibs = fullNibbles; nibs != 0; nibs &= nibs - 1) {
            int c0 = Integer.numberOfTrailingZeros(nibs);
            DoubleVector vu = DoubleVector.fromArray(S256, sumTile, sBase + c0).mul(V_COUPLING);
            if (vu.compare(VectorOperators.EQ, V_ZERO).anyTrue()) continue;
            DoubleVector vph = DoubleVector.fromArray(S256, phase, bBase + c0);
            DoubleVector vraw = vph.add(V_OMEGA_DT).add(vu.mul(V_DT));
            if (!vraw.abs().compare(VectorOperators.LE, V_SAFE).allTrue()) continue;

            vraw.intoArray(phase, bBase + c0);
            VectorMask<Double> open = vraw.abs().compare(VectorOperators.LE, V_HALF_PI)
                .and(vu.compare(VectorOperators.GT, V_ZERO));
            V_ZERO.blend(vu, open).intoArray(next, bBase + c0);
            activeNow |= ((int) open.toLong()) << c0;
            eval &= ~(0xF << c0);
        }
        outActiveNow[0] = activeNow;
        return eval;
    }
}
