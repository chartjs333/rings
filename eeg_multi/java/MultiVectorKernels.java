import java.util.Arrays;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * AVX2/SIMD Vector API kernel ({@code SPECIES_256} only) for the RINGS Multi-Patient Engine.
 *
 * <p>Uses strictly separate {@code mul} + {@code add} (zero FMA contraction) so results remain
 * bit-identical to {@code -XX:-UseFMA} / {@code eeg-cpu-opt}. Provides full 32-lane single-slab
 * pushers (zero padding waste when packing lanes across patients) as well as true edge-fused
 * 2-slab (64-lane) and 4-slab (128-lane) pushers that decode each 4-byte packed edge and weight
 * dictionary entry once across multiple independent neural states.
 */
public final class MultiVectorKernels implements MultiKernel {
    private static final VectorSpecies<Double> S256 = DoubleVector.SPECIES_256;
    private static final DoubleVector V_ZERO = DoubleVector.zero(S256);
    private static final DoubleVector V_COUPLING = DoubleVector.broadcast(S256, 0.4);
    private static final DoubleVector V_OMEGA_DT = DoubleVector.broadcast(S256, SharedFlyWireGraph.OMEGA_DT);
    private static final DoubleVector V_DT = DoubleVector.broadcast(S256, 0.001);
    private static final DoubleVector V_SAFE = DoubleVector.broadcast(S256, 3.14);
    private static final DoubleVector V_HALF_PI = DoubleVector.broadcast(S256, SharedFlyWireGraph.HALF_PI);

    private static volatile boolean warmedUp = false;

    public MultiVectorKernels() {
        if (!warmedUp) {
            warmupKernels();
            warmedUp = true;
        }
    }

    private void warmupKernels() {
        int count = 64;
        int[] srcs = new int[16];
        int[] ptr = new int[17];
        int[] ep10 = new int[64];
        int[] ep9 = new int[64];
        double[] dict = new double[8];
        for (int i = 0; i < 8; i++) dict[i] = (i % 2 == 0 ? 0.1 : -0.1) * (i + 1);
        for (int i = 0; i < 16; i++) {
            srcs[i] = i;
            ptr[i] = i * 4;
            for (int k = 0; k < 4; k++) {
                ep10[i * 4 + k] = ((k & 7) << 10) | ((i * 4 + k) & 63);
                ep9[i * 4 + k] = ((k & 7) << 9) | ((i * 4 + k) & 63);
            }
        }
        ptr[16] = 64;
        long[] abMix0 = {0xAAAAL};
        long[] abMix1 = {0xCCCAL};
        long[] abMix2 = {0xF0F0L};
        long[] abMix3 = {0xFF00L};
        long[] abZero = {0L};
        int[] oldAct = new int[count];
        for (int i = 0; i < 16; i += 2) oldAct[i + 1] = -1;
        double[] old0 = new double[count << 5];
        double[] old1 = new double[count << 5];
        double[] old2 = new double[count << 5];
        double[] old3 = new double[count << 5];
        Arrays.fill(old0, 0.05);
        Arrays.fill(old1, 0.04);
        Arrays.fill(old2, 0.03);
        Arrays.fill(old3, 0.02);
        double[] sum0 = new double[1024 << 5];
        double[] sum1 = new double[1024 << 5];
        double[] sum2 = new double[1024 << 5];
        double[] sum3 = new double[1024 << 5];

        int[] shifts = {2, 3, 4, 4, 5, 5, 5, 5};
        int[] cols = {4, 8, 12, 16, 20, 24, 28, 32};
        for (int m = 0; m < shifts.length; m++) {
            int sh = shifts[m], ac = cols[m];
            for (int it = 0; it < 2000; it++) {
                pushTilePacked(srcs, ptr, ep10, dict, 10, 1023, (it == 0 ? abZero : abMix0),
                        oldAct, old0, sum0, count, sh, ac);
                pushTilePacked(srcs, ptr, ep9, dict, 9, 511, (it == 0 ? abZero : abMix0),
                        oldAct, old0, sum0, count, sh, ac);
            }
        }
        for (int it = 0; it < 2000; it++) {
            long[] b0 = (it == 0 ? abZero : abMix0);
            long[] b1 = (it == 0 ? abZero : abMix1);
            long[] b2 = (it == 0 ? abZero : abMix2);
            long[] b3 = (it == 0 ? abZero : abMix3);
            pushFused2xS5(srcs, ptr, ep10, dict, 10, 1023, 28, b0, b1, old0, old1, sum0, sum1, count);
            pushFused2xS5(srcs, ptr, ep10, dict, 10, 1023, 32, b0, b1, old0, old1, sum0, sum1, count);
            pushFused2xS5(srcs, ptr, ep9, dict, 9, 511, 28, b0, b1, old0, old1, sum0, sum1, count);
            pushFused4xS5(srcs, ptr, ep10, dict, 10, 1023, 28, b0, b1, b2, b3, old0, old1, old2, old3, sum0, sum1, sum2, sum3, count);
            pushFused4xS5(srcs, ptr, ep10, dict, 10, 1023, 32, b0, b1, b2, b3, old0, old1, old2, old3, sum0, sum1, sum2, sum3, count);
        }

        // Warm evalNibblesVec across all 32-bit mask patterns (including -1 = all 32 bits set!)
        int[] vecOut = new int[4];
        int[] warmMasks = {-1, 0x0FFFFFFF, 0x00FFFFFF, 0x003FFFFF, 0x0F0F0F0F, 0x0000001F, 0x0000000F, 0x00000007};
        double[] warmSum = new double[64];
        double[] warmPh = new double[64];
        double[] warmNxt = new double[64];
        double[] shVec = new double[32];
        for (int it = 0; it < 4000; it++) {
            int wm = warmMasks[it % warmMasks.length];
            int ac = (it % 8 + 1) * 4;
            int liveM = (it & 3) == 0 ? 0 : ((it & 3) == 1 ? wm : (wm & 0x0F0F0F0F));
            int slpM = (it & 4) == 0 ? 0 : (liveM & 0x00FF00FF);
            for (int c = 0; c < ac; c++) {
                int k = (it + c) & 7;
                warmSum[c] = (k == 0) ? 0.0 : (k == 1 ? 10000.0 : (k == 2 ? -0.15 : 0.12));
                warmPh[c] = (k == 3) ? 3.12 : 0.1;
            }
            evalNibblesVec(ac, wm, liveM, slpM, warmSum, 0, warmPh, warmNxt, shVec, 0, vecOut);
        }
    }

    @Override
    public String name() {
        return "vector-256";
    }

    // =========================================================================
    // SINGLE-SLAB FLAT PACKED PUSHERS (tileBits=10 and tileBits=9, up to 32 cols)
    // =========================================================================

    private static boolean pushFlat10_4_s2(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                           long[] activeBits, double[] old, double[] sum, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 2, 0.0); any = true; }
            int ob = s << 2;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & 1023) << 2;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                DoubleVector.fromArray(S256, sum, db).add(o0.mul(vw)).intoArray(sum, db);
            }
        }
        return any;
    }

    private static boolean pushFlat10_8_s3(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                           long[] activeBits, double[] old, double[] sum, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 3, 0.0); any = true; }
            int ob = s << 3;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & 1023) << 3;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                DoubleVector.fromArray(S256, sum, db    ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db + 4).add(o1.mul(vw)).intoArray(sum, db + 4);
            }
        }
        return any;
    }

    private static boolean pushFlat10_12_s4(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                            long[] activeBits, double[] old, double[] sum, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 4, 0.0); any = true; }
            int ob = s << 4;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & 1023) << 4;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                DoubleVector.fromArray(S256, sum, db    ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db + 4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db + 8).add(o2.mul(vw)).intoArray(sum, db + 8);
            }
        }
        return any;
    }

    private static boolean pushFlat10_16_s4(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                            long[] activeBits, double[] old, double[] sum, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 4, 0.0); any = true; }
            int ob = s << 4;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & 1023) << 4;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
            }
        }
        return any;
    }

    private static boolean pushFlat10_20_s5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                            long[] activeBits, double[] old, double[] sum, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 5, 0.0); any = true; }
            int ob = s << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & 1023) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
                DoubleVector.fromArray(S256, sum, db + 16).add(o4.mul(vw)).intoArray(sum, db + 16);
            }
        }
        return any;
    }

    private static boolean pushFlat10_24_s5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                            long[] activeBits, double[] old, double[] sum, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 5, 0.0); any = true; }
            int ob = s << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + 20);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & 1023) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
                DoubleVector.fromArray(S256, sum, db + 16).add(o4.mul(vw)).intoArray(sum, db + 16);
                DoubleVector.fromArray(S256, sum, db + 20).add(o5.mul(vw)).intoArray(sum, db + 20);
            }
        }
        return any;
    }

    private static boolean pushFlat_4_s2(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                         int tb, int dm, long[] activeBits, double[] old, double[] sum, int count) {
        if (tb == 10 && dm == 1023) return pushFlat10_4_s2(srcsPerm, edgePtr, ep, d, activeBits, old, sum, count);
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 2, 0.0); any = true; }
            int ob = s << 2;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 2;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                DoubleVector.fromArray(S256, sum, db).add(o0.mul(vw)).intoArray(sum, db);
            }
        }
        return any;
    }

    private static boolean pushFlat_8_s3(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                         int tb, int dm, long[] activeBits, double[] old, double[] sum, int count) {
        if (tb == 10 && dm == 1023) return pushFlat10_8_s3(srcsPerm, edgePtr, ep, d, activeBits, old, sum, count);
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 3, 0.0); any = true; }
            int ob = s << 3;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 3;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                DoubleVector.fromArray(S256, sum, db    ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db + 4).add(o1.mul(vw)).intoArray(sum, db + 4);
            }
        }
        return any;
    }

    private static boolean pushFlat_12_s4(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                          int tb, int dm, long[] activeBits, double[] old, double[] sum, int count) {
        if (tb == 10 && dm == 1023) return pushFlat10_12_s4(srcsPerm, edgePtr, ep, d, activeBits, old, sum, count);
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 4, 0.0); any = true; }
            int ob = s << 4;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 4;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                DoubleVector.fromArray(S256, sum, db    ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db + 4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db + 8).add(o2.mul(vw)).intoArray(sum, db + 8);
            }
        }
        return any;
    }

    private static boolean pushFlat_16_s4(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                          int tb, int dm, long[] activeBits, double[] old, double[] sum, int count) {
        if (tb == 10 && dm == 1023) return pushFlat10_16_s4(srcsPerm, edgePtr, ep, d, activeBits, old, sum, count);
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 4, 0.0); any = true; }
            int ob = s << 4;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 4;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
            }
        }
        return any;
    }

    private static boolean pushFlat_20_s5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                          int tb, int dm, long[] activeBits, double[] old, double[] sum, int count) {
        if (tb == 10 && dm == 1023) return pushFlat10_20_s5(srcsPerm, edgePtr, ep, d, activeBits, old, sum, count);
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 5, 0.0); any = true; }
            int ob = s << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
                DoubleVector.fromArray(S256, sum, db + 16).add(o4.mul(vw)).intoArray(sum, db + 16);
            }
        }
        return any;
    }

    private static boolean pushFlat_24_s5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                          int tb, int dm, long[] activeBits, double[] old, double[] sum, int count) {
        if (tb == 10 && dm == 1023) return pushFlat10_24_s5(srcsPerm, edgePtr, ep, d, activeBits, old, sum, count);
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 5, 0.0); any = true; }
            int ob = s << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + 20);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
                DoubleVector.fromArray(S256, sum, db + 16).add(o4.mul(vw)).intoArray(sum, db + 16);
                DoubleVector.fromArray(S256, sum, db + 20).add(o5.mul(vw)).intoArray(sum, db + 20);
            }
        }
        return any;
    }

    private static boolean pushFlat10_28_s5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                            long[] activeBits, double[] old, double[] sum, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 5, 0.0); any = true; }
            int ob = s << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + 20);
            DoubleVector o6 = DoubleVector.fromArray(S256, old, ob + 24);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & 1023) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
                DoubleVector.fromArray(S256, sum, db + 16).add(o4.mul(vw)).intoArray(sum, db + 16);
                DoubleVector.fromArray(S256, sum, db + 20).add(o5.mul(vw)).intoArray(sum, db + 20);
                DoubleVector.fromArray(S256, sum, db + 24).add(o6.mul(vw)).intoArray(sum, db + 24);
            }
        }
        return any;
    }

    private static boolean pushFlat9_28_s5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                           long[] activeBits, double[] old, double[] sum, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 5, 0.0); any = true; }
            int ob = s << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + 20);
            DoubleVector o6 = DoubleVector.fromArray(S256, old, ob + 24);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & 511) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 9]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
                DoubleVector.fromArray(S256, sum, db + 16).add(o4.mul(vw)).intoArray(sum, db + 16);
                DoubleVector.fromArray(S256, sum, db + 20).add(o5.mul(vw)).intoArray(sum, db + 20);
                DoubleVector.fromArray(S256, sum, db + 24).add(o6.mul(vw)).intoArray(sum, db + 24);
            }
        }
        return any;
    }

    private static boolean pushFlat_28_s5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                          int tb, int dm, long[] activeBits, double[] old, double[] sum, int count) {
        if (tb == 10 && dm == 1023) return pushFlat10_28_s5(srcsPerm, edgePtr, ep, d, activeBits, old, sum, count);
        if (tb == 9 && dm == 511) return pushFlat9_28_s5(srcsPerm, edgePtr, ep, d, activeBits, old, sum, count);
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 5, 0.0); any = true; }
            int ob = s << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + 20);
            DoubleVector o6 = DoubleVector.fromArray(S256, old, ob + 24);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
                DoubleVector.fromArray(S256, sum, db + 16).add(o4.mul(vw)).intoArray(sum, db + 16);
                DoubleVector.fromArray(S256, sum, db + 20).add(o5.mul(vw)).intoArray(sum, db + 20);
                DoubleVector.fromArray(S256, sum, db + 24).add(o6.mul(vw)).intoArray(sum, db + 24);
            }
        }
        return any;
    }

    private static boolean pushFlat_32_s5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                          int tb, int dm, long[] activeBits, double[] old, double[] sum, int count) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sum, 0, count << 5, 0.0); any = true; }
            int ob = s << 5;
            DoubleVector o0 = DoubleVector.fromArray(S256, old, ob);
            DoubleVector o1 = DoubleVector.fromArray(S256, old, ob + 4);
            DoubleVector o2 = DoubleVector.fromArray(S256, old, ob + 8);
            DoubleVector o3 = DoubleVector.fromArray(S256, old, ob + 12);
            DoubleVector o4 = DoubleVector.fromArray(S256, old, ob + 16);
            DoubleVector o5 = DoubleVector.fromArray(S256, old, ob + 20);
            DoubleVector o6 = DoubleVector.fromArray(S256, old, ob + 24);
            DoubleVector o7 = DoubleVector.fromArray(S256, old, ob + 28);
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                DoubleVector.fromArray(S256, sum, db     ).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db +  4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db +  8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
                DoubleVector.fromArray(S256, sum, db + 16).add(o4.mul(vw)).intoArray(sum, db + 16);
                DoubleVector.fromArray(S256, sum, db + 20).add(o5.mul(vw)).intoArray(sum, db + 20);
                DoubleVector.fromArray(S256, sum, db + 24).add(o6.mul(vw)).intoArray(sum, db + 24);
                DoubleVector.fromArray(S256, sum, db + 28).add(o7.mul(vw)).intoArray(sum, db + 28);
            }
        }
        return any;
    }

    @Override
    public boolean pushTilePacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                  int tileBits, int dstMask, long[] activeBits, int[] oldActive,
                                  double[] old, double[] sumTile, int count, int strideShift, int activeCols) {
        if (strideShift == 5) {
            if (activeCols == 32) return pushFlat_32_s5(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count);
            if (activeCols == 28) return pushFlat_28_s5(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count);
            if (activeCols == 24) return pushFlat_24_s5(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count);
            if (activeCols == 20) return pushFlat_20_s5(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count);
        } else if (strideShift == 4) {
            if (activeCols == 16) return pushFlat_16_s4(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count);
            if (activeCols == 12) return pushFlat_12_s4(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count);
        } else if (strideShift == 3 && activeCols == 8) {
            return pushFlat_8_s3(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count);
        } else if (strideShift == 2 && activeCols == 4) {
            return pushFlat_4_s2(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count);
        }
        return pushPackedGeneric(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count, strideShift, activeCols);
    }

    private static boolean pushPackedGeneric(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                             int tileBits, int dstMask, long[] activeBits,
                                             double[] old, double[] sumTile, int count, int strideShift, int activeCols) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << strideShift, 0.0); any = true; }
            int ob = s << strideShift;
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = edgePack[j];
                int db = (p & dstMask) << strideShift;
                DoubleVector vw = DoubleVector.broadcast(S256, dict[p >>> tileBits]);
                for (int c = 0; c < activeCols; c += 4) {
                    DoubleVector o = DoubleVector.fromArray(S256, old, ob + c);
                    DoubleVector.fromArray(S256, sumTile, db + c).add(o.mul(vw)).intoArray(sumTile, db + c);
                }
            }
        }
        return any;
    }

    @Override
    public boolean pushTileUnpacked(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                                    int dstMask, long[] activeBits, int[] oldActive,
                                    double[] old, double[] sumTile, int count, int strideShift, int activeCols) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            if ((activeBits[s >>> 6] & (1L << s)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << strideShift, 0.0); any = true; }
            int ob = s << strideShift;
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int db = (targets[j] & dstMask) << strideShift;
                DoubleVector vw = DoubleVector.broadcast(S256, weights[j]);
                for (int c = 0; c < activeCols; c += 4) {
                    DoubleVector o = DoubleVector.fromArray(S256, old, ob + c);
                    DoubleVector.fromArray(S256, sumTile, db + c).add(o.mul(vw)).intoArray(sumTile, db + c);
                }
            }
        }
        return any;
    }

    // =========================================================================
    // TRUE EDGE-FUSED MULTI-SLAB AVX2 PUSHERS — ZERO DoubleVector METHOD ARGS
    // (100% inline vector ops => ZERO heap boxing, ZERO GC, compile-time shifts!)
    // =========================================================================

    @Override
    public int pushFused2xS5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                             int tb, int dm, int activeCols,
                             long[] bits0, long[] bits1,
                             double[] old0, double[] old1,
                             double[] sum0, double[] sum1, int count) {
        if (tb == 10 && dm == 1023) {
            if (activeCols == 28) {
                return pushFused2x28_10(srcsPerm, edgePtr, ep, d, bits0, bits1, old0, old1, sum0, sum1, count);
            }
            if (activeCols == 32) {
                return pushFused2x32_10(srcsPerm, edgePtr, ep, d, bits0, bits1, old0, old1, sum0, sum1, count);
            }
        } else if (tb == 9 && dm == 511 && activeCols == 28) {
            return pushFused2x28_9(srcsPerm, edgePtr, ep, d, bits0, bits1, old0, old1, sum0, sum1, count);
        }
        return pushFused2xGen(srcsPerm, edgePtr, ep, d, tb, dm, activeCols, bits0, bits1, old0, old1, sum0, sum1, count);
    }

    private static int pushFused2x28_10(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                        long[] bits0, long[] bits1,
                                        double[] old0, double[] old1,
                                        double[] sum0, double[] sum1, int count) {
        int any = 0;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            int wIdx = s >>> 6;
            long bit = 1L << s;
            boolean a0 = (bits0[wIdx] & bit) != 0L;
            boolean a1 = (bits1[wIdx] & bit) != 0L;
            if (!a0 && !a1) continue;
            if (a0 && (any & 1) == 0) { Arrays.fill(sum0, 0, count << 5, 0.0); any |= 1; }
            if (a1 && (any & 2) == 0) { Arrays.fill(sum1, 0, count << 5, 0.0); any |= 2; }
            int ob = s << 5;
            int j0 = edgePtr[si], j1 = edgePtr[si + 1];
            if (a0 && a1) {
                DoubleVector o00 = DoubleVector.fromArray(S256, old0, ob);
                DoubleVector o01 = DoubleVector.fromArray(S256, old0, ob + 4);
                DoubleVector o02 = DoubleVector.fromArray(S256, old0, ob + 8);
                DoubleVector o03 = DoubleVector.fromArray(S256, old0, ob + 12);
                DoubleVector o04 = DoubleVector.fromArray(S256, old0, ob + 16);
                DoubleVector o05 = DoubleVector.fromArray(S256, old0, ob + 20);
                DoubleVector o06 = DoubleVector.fromArray(S256, old0, ob + 24);
                for (int j = j0; j < j1; j++) {
                    int p = ep[j];
                    int db = (p & 1023) << 5;
                    DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                    DoubleVector.fromArray(S256, sum0, db     ).add(o00.mul(vw)).intoArray(sum0, db     );
                    DoubleVector.fromArray(S256, sum0, db +  4).add(o01.mul(vw)).intoArray(sum0, db +  4);
                    DoubleVector.fromArray(S256, sum0, db +  8).add(o02.mul(vw)).intoArray(sum0, db +  8);
                    DoubleVector.fromArray(S256, sum0, db + 12).add(o03.mul(vw)).intoArray(sum0, db + 12);
                    DoubleVector.fromArray(S256, sum0, db + 16).add(o04.mul(vw)).intoArray(sum0, db + 16);
                    DoubleVector.fromArray(S256, sum0, db + 20).add(o05.mul(vw)).intoArray(sum0, db + 20);
                    DoubleVector.fromArray(S256, sum0, db + 24).add(o06.mul(vw)).intoArray(sum0, db + 24);
                    DoubleVector.fromArray(S256, sum1, db     ).add(DoubleVector.fromArray(S256, old1, ob     ).mul(vw)).intoArray(sum1, db     );
                    DoubleVector.fromArray(S256, sum1, db +  4).add(DoubleVector.fromArray(S256, old1, ob +  4).mul(vw)).intoArray(sum1, db +  4);
                    DoubleVector.fromArray(S256, sum1, db +  8).add(DoubleVector.fromArray(S256, old1, ob +  8).mul(vw)).intoArray(sum1, db +  8);
                    DoubleVector.fromArray(S256, sum1, db + 12).add(DoubleVector.fromArray(S256, old1, ob + 12).mul(vw)).intoArray(sum1, db + 12);
                    DoubleVector.fromArray(S256, sum1, db + 16).add(DoubleVector.fromArray(S256, old1, ob + 16).mul(vw)).intoArray(sum1, db + 16);
                    DoubleVector.fromArray(S256, sum1, db + 20).add(DoubleVector.fromArray(S256, old1, ob + 20).mul(vw)).intoArray(sum1, db + 20);
                    DoubleVector.fromArray(S256, sum1, db + 24).add(DoubleVector.fromArray(S256, old1, ob + 24).mul(vw)).intoArray(sum1, db + 24);
                }
            } else {
                double[] oArr = a0 ? old0 : old1;
                double[] sArr = a0 ? sum0 : sum1;
                DoubleVector o0 = DoubleVector.fromArray(S256, oArr, ob);
                DoubleVector o1 = DoubleVector.fromArray(S256, oArr, ob + 4);
                DoubleVector o2 = DoubleVector.fromArray(S256, oArr, ob + 8);
                DoubleVector o3 = DoubleVector.fromArray(S256, oArr, ob + 12);
                DoubleVector o4 = DoubleVector.fromArray(S256, oArr, ob + 16);
                DoubleVector o5 = DoubleVector.fromArray(S256, oArr, ob + 20);
                DoubleVector o6 = DoubleVector.fromArray(S256, oArr, ob + 24);
                for (int j = j0; j < j1; j++) {
                    int p = ep[j];
                    int db = (p & 1023) << 5;
                    DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                    DoubleVector.fromArray(S256, sArr, db     ).add(o0.mul(vw)).intoArray(sArr, db     );
                    DoubleVector.fromArray(S256, sArr, db +  4).add(o1.mul(vw)).intoArray(sArr, db +  4);
                    DoubleVector.fromArray(S256, sArr, db +  8).add(o2.mul(vw)).intoArray(sArr, db +  8);
                    DoubleVector.fromArray(S256, sArr, db + 12).add(o3.mul(vw)).intoArray(sArr, db + 12);
                    DoubleVector.fromArray(S256, sArr, db + 16).add(o4.mul(vw)).intoArray(sArr, db + 16);
                    DoubleVector.fromArray(S256, sArr, db + 20).add(o5.mul(vw)).intoArray(sArr, db + 20);
                    DoubleVector.fromArray(S256, sArr, db + 24).add(o6.mul(vw)).intoArray(sArr, db + 24);
                }
            }
        }
        return any;
    }

    private static int pushFused2x28_9(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                       long[] bits0, long[] bits1,
                                       double[] old0, double[] old1,
                                       double[] sum0, double[] sum1, int count) {
        int any = 0;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            int wIdx = s >>> 6;
            long bit = 1L << s;
            boolean a0 = (bits0[wIdx] & bit) != 0L;
            boolean a1 = (bits1[wIdx] & bit) != 0L;
            if (!a0 && !a1) continue;
            if (a0 && (any & 1) == 0) { Arrays.fill(sum0, 0, count << 5, 0.0); any |= 1; }
            if (a1 && (any & 2) == 0) { Arrays.fill(sum1, 0, count << 5, 0.0); any |= 2; }
            int ob = s << 5;
            int j0 = edgePtr[si], j1 = edgePtr[si + 1];
            if (a0 && a1) {
                DoubleVector o00 = DoubleVector.fromArray(S256, old0, ob);
                DoubleVector o01 = DoubleVector.fromArray(S256, old0, ob + 4);
                DoubleVector o02 = DoubleVector.fromArray(S256, old0, ob + 8);
                DoubleVector o03 = DoubleVector.fromArray(S256, old0, ob + 12);
                DoubleVector o04 = DoubleVector.fromArray(S256, old0, ob + 16);
                DoubleVector o05 = DoubleVector.fromArray(S256, old0, ob + 20);
                DoubleVector o06 = DoubleVector.fromArray(S256, old0, ob + 24);
                for (int j = j0; j < j1; j++) {
                    int p = ep[j];
                    int db = (p & 511) << 5;
                    DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 9]);
                    DoubleVector.fromArray(S256, sum0, db     ).add(o00.mul(vw)).intoArray(sum0, db     );
                    DoubleVector.fromArray(S256, sum0, db +  4).add(o01.mul(vw)).intoArray(sum0, db +  4);
                    DoubleVector.fromArray(S256, sum0, db +  8).add(o02.mul(vw)).intoArray(sum0, db +  8);
                    DoubleVector.fromArray(S256, sum0, db + 12).add(o03.mul(vw)).intoArray(sum0, db + 12);
                    DoubleVector.fromArray(S256, sum0, db + 16).add(o04.mul(vw)).intoArray(sum0, db + 16);
                    DoubleVector.fromArray(S256, sum0, db + 20).add(o05.mul(vw)).intoArray(sum0, db + 20);
                    DoubleVector.fromArray(S256, sum0, db + 24).add(o06.mul(vw)).intoArray(sum0, db + 24);
                    DoubleVector.fromArray(S256, sum1, db     ).add(DoubleVector.fromArray(S256, old1, ob     ).mul(vw)).intoArray(sum1, db     );
                    DoubleVector.fromArray(S256, sum1, db +  4).add(DoubleVector.fromArray(S256, old1, ob +  4).mul(vw)).intoArray(sum1, db +  4);
                    DoubleVector.fromArray(S256, sum1, db +  8).add(DoubleVector.fromArray(S256, old1, ob +  8).mul(vw)).intoArray(sum1, db +  8);
                    DoubleVector.fromArray(S256, sum1, db + 12).add(DoubleVector.fromArray(S256, old1, ob + 12).mul(vw)).intoArray(sum1, db + 12);
                    DoubleVector.fromArray(S256, sum1, db + 16).add(DoubleVector.fromArray(S256, old1, ob + 16).mul(vw)).intoArray(sum1, db + 16);
                    DoubleVector.fromArray(S256, sum1, db + 20).add(DoubleVector.fromArray(S256, old1, ob + 20).mul(vw)).intoArray(sum1, db + 20);
                    DoubleVector.fromArray(S256, sum1, db + 24).add(DoubleVector.fromArray(S256, old1, ob + 24).mul(vw)).intoArray(sum1, db + 24);
                }
            } else {
                double[] oArr = a0 ? old0 : old1;
                double[] sArr = a0 ? sum0 : sum1;
                DoubleVector o0 = DoubleVector.fromArray(S256, oArr, ob);
                DoubleVector o1 = DoubleVector.fromArray(S256, oArr, ob + 4);
                DoubleVector o2 = DoubleVector.fromArray(S256, oArr, ob + 8);
                DoubleVector o3 = DoubleVector.fromArray(S256, oArr, ob + 12);
                DoubleVector o4 = DoubleVector.fromArray(S256, oArr, ob + 16);
                DoubleVector o5 = DoubleVector.fromArray(S256, oArr, ob + 20);
                DoubleVector o6 = DoubleVector.fromArray(S256, oArr, ob + 24);
                for (int j = j0; j < j1; j++) {
                    int p = ep[j];
                    int db = (p & 511) << 5;
                    DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 9]);
                    DoubleVector.fromArray(S256, sArr, db     ).add(o0.mul(vw)).intoArray(sArr, db     );
                    DoubleVector.fromArray(S256, sArr, db +  4).add(o1.mul(vw)).intoArray(sArr, db +  4);
                    DoubleVector.fromArray(S256, sArr, db +  8).add(o2.mul(vw)).intoArray(sArr, db +  8);
                    DoubleVector.fromArray(S256, sArr, db + 12).add(o3.mul(vw)).intoArray(sArr, db + 12);
                    DoubleVector.fromArray(S256, sArr, db + 16).add(o4.mul(vw)).intoArray(sArr, db + 16);
                    DoubleVector.fromArray(S256, sArr, db + 20).add(o5.mul(vw)).intoArray(sArr, db + 20);
                    DoubleVector.fromArray(S256, sArr, db + 24).add(o6.mul(vw)).intoArray(sArr, db + 24);
                }
            }
        }
        return any;
    }

    private static int pushFused2x32_10(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                        long[] bits0, long[] bits1,
                                        double[] old0, double[] old1,
                                        double[] sum0, double[] sum1, int count) {
        int any = 0;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            int wIdx = s >>> 6;
            long bit = 1L << s;
            boolean a0 = (bits0[wIdx] & bit) != 0L;
            boolean a1 = (bits1[wIdx] & bit) != 0L;
            if (!a0 && !a1) continue;
            if (a0 && (any & 1) == 0) { Arrays.fill(sum0, 0, count << 5, 0.0); any |= 1; }
            if (a1 && (any & 2) == 0) { Arrays.fill(sum1, 0, count << 5, 0.0); any |= 2; }
            int ob = s << 5;
            int j0 = edgePtr[si], j1 = edgePtr[si + 1];
            if (a0 && a1) {
                for (int j = j0; j < j1; j++) {
                    int p = ep[j];
                    int db = (p & 1023) << 5;
                    DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                    for (int c = 0; c < 32; c += 4) {
                        DoubleVector.fromArray(S256, sum0, db + c).add(DoubleVector.fromArray(S256, old0, ob + c).mul(vw)).intoArray(sum0, db + c);
                        DoubleVector.fromArray(S256, sum1, db + c).add(DoubleVector.fromArray(S256, old1, ob + c).mul(vw)).intoArray(sum1, db + c);
                    }
                }
            } else {
                double[] oArr = a0 ? old0 : old1;
                double[] sArr = a0 ? sum0 : sum1;
                for (int j = j0; j < j1; j++) {
                    int p = ep[j];
                    int db = (p & 1023) << 5;
                    DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> 10]);
                    for (int c = 0; c < 32; c += 4) {
                        DoubleVector.fromArray(S256, sArr, db + c).add(DoubleVector.fromArray(S256, oArr, ob + c).mul(vw)).intoArray(sArr, db + c);
                    }
                }
            }
        }
        return any;
    }

    private static int pushFused2xGen(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                                      int tb, int dm, int activeCols,
                                      long[] bits0, long[] bits1,
                                      double[] old0, double[] old1,
                                      double[] sum0, double[] sum1, int count) {
        int any = 0;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            int wIdx = s >>> 6;
            long bit = 1L << s;
            boolean a0 = (bits0[wIdx] & bit) != 0L;
            boolean a1 = (bits1[wIdx] & bit) != 0L;
            if (!a0 && !a1) continue;
            if (a0 && (any & 1) == 0) { Arrays.fill(sum0, 0, count << 5, 0.0); any |= 1; }
            if (a1 && (any & 2) == 0) { Arrays.fill(sum1, 0, count << 5, 0.0); any |= 2; }
            int ob = s << 5;
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                if (a0) {
                    for (int c = 0; c < activeCols; c += 4) {
                        DoubleVector.fromArray(S256, sum0, db + c).add(DoubleVector.fromArray(S256, old0, ob + c).mul(vw)).intoArray(sum0, db + c);
                    }
                }
                if (a1) {
                    for (int c = 0; c < activeCols; c += 4) {
                        DoubleVector.fromArray(S256, sum1, db + c).add(DoubleVector.fromArray(S256, old1, ob + c).mul(vw)).intoArray(sum1, db + c);
                    }
                }
            }
        }
        return any;
    }

    @Override
    public int pushFused4xS5(int[] srcsPerm, int[] edgePtr, int[] ep, double[] d,
                             int tb, int dm, int activeCols,
                             long[] bits0, long[] bits1, long[] bits2, long[] bits3,
                             double[] old0, double[] old1, double[] old2, double[] old3,
                             double[] sum0, double[] sum1, double[] sum2, double[] sum3, int count) {
        int any = 0;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int s = srcsPerm[si];
            int wIdx = s >>> 6;
            long bit = 1L << s;
            int m = ((bits0[wIdx] & bit) != 0L ? 1 : 0)
                  | ((bits1[wIdx] & bit) != 0L ? 2 : 0)
                  | ((bits2[wIdx] & bit) != 0L ? 4 : 0)
                  | ((bits3[wIdx] & bit) != 0L ? 8 : 0);
            if (m == 0) continue;
            if ((m & 1) != 0 && (any & 1) == 0) { Arrays.fill(sum0, 0, count << 5, 0.0); any |= 1; }
            if ((m & 2) != 0 && (any & 2) == 0) { Arrays.fill(sum1, 0, count << 5, 0.0); any |= 2; }
            if ((m & 4) != 0 && (any & 4) == 0) { Arrays.fill(sum2, 0, count << 5, 0.0); any |= 4; }
            if ((m & 8) != 0 && (any & 8) == 0) { Arrays.fill(sum3, 0, count << 5, 0.0); any |= 8; }
            int ob = s << 5;
            for (int j = edgePtr[si], j1 = edgePtr[si + 1]; j < j1; j++) {
                int p = ep[j];
                int db = (p & dm) << 5;
                DoubleVector vw = DoubleVector.broadcast(S256, d[p >>> tb]);
                if ((m & 1) != 0) {
                    for (int c = 0; c < activeCols; c += 4) {
                        DoubleVector.fromArray(S256, sum0, db + c).add(DoubleVector.fromArray(S256, old0, ob + c).mul(vw)).intoArray(sum0, db + c);
                    }
                }
                if ((m & 2) != 0) {
                    for (int c = 0; c < activeCols; c += 4) {
                        DoubleVector.fromArray(S256, sum1, db + c).add(DoubleVector.fromArray(S256, old1, ob + c).mul(vw)).intoArray(sum1, db + c);
                    }
                }
                if ((m & 4) != 0) {
                    for (int c = 0; c < activeCols; c += 4) {
                        DoubleVector.fromArray(S256, sum2, db + c).add(DoubleVector.fromArray(S256, old2, ob + c).mul(vw)).intoArray(sum2, db + c);
                    }
                }
                if ((m & 8) != 0) {
                    for (int c = 0; c < activeCols; c += 4) {
                        DoubleVector.fromArray(S256, sum3, db + c).add(DoubleVector.fromArray(S256, old3, ob + c).mul(vw)).intoArray(sum3, db + c);
                    }
                }
            }
        }
        return any;
    }

    // =========================================================================
    // TINY PURE-VECTOR NIBBLE EVALUATOR + PURE-SCALAR TILE NODE UPDATE
    // =========================================================================

    private static int evalNibblesVec(int activeCols, int slotMask,
                                      int live, int slp, double[] sumTile, int sBase,
                                      double[] phase, double[] nextBuf, double[] sharedPhaseVec,
                                      int base, int[] vecOut) {
        int awake = live & ~slp;
        int activeNow = 0;
        int handledMask = 0;
        int eval = 0;
        int updates = 0;
        for (int c0 = 0; c0 < activeCols; c0 += 4) {
            int nibValid = (slotMask >>> c0) & 0xF;
            if (nibValid == 0) continue;
            DoubleVector vs = DoubleVector.fromArray(S256, sumTile, sBase + c0);
            int nz = ((int) vs.compare(VectorOperators.NE, V_ZERO).toLong()) & nibValid;
            int nibAwake = (awake >>> c0) & nibValid;
            int nibEval = nz | nibAwake;
            if (nibEval == 0) continue;

            if (nibValid == 0xF && nibAwake == 0xF && nz == 0xF) {
                DoubleVector vu = vs.mul(V_COUPLING);
                if (!vu.compare(VectorOperators.EQ, V_ZERO).anyTrue()) {
                    DoubleVector vph = DoubleVector.fromArray(S256, phase, base + c0);
                    DoubleVector vraw = vph.add(V_OMEGA_DT).add(vu.mul(V_DT));
                    if (vraw.abs().compare(VectorOperators.LE, V_SAFE).allTrue()) {
                        vraw.intoArray(phase, base + c0);
                        VectorMask<Double> open = vraw.abs().compare(VectorOperators.LE, V_HALF_PI)
                                .and(vu.compare(VectorOperators.GT, V_ZERO));
                        V_ZERO.blend(vu, open).intoArray(nextBuf, base + c0);
                        activeNow |= ((int) open.toLong()) << c0;
                        handledMask |= (0xF << c0);
                        updates += 4;
                        continue;
                    }
                }
            } else if (nibValid == 0xF && ((live >>> c0) & 0xF) == 0 && nz == 0xF) {
                DoubleVector vu = vs.mul(V_COUPLING);
                if (!vu.compare(VectorOperators.EQ, V_ZERO).anyTrue()) {
                    DoubleVector vsh = DoubleVector.fromArray(S256, sharedPhaseVec, c0);
                    DoubleVector vraw = vsh.add(V_OMEGA_DT).add(vu.mul(V_DT));
                    if (vraw.abs().compare(VectorOperators.LE, V_SAFE).allTrue()) {
                        live |= (0xF << c0);
                        vraw.intoArray(phase, base + c0);
                        VectorMask<Double> open = vraw.abs().compare(VectorOperators.LE, V_HALF_PI)
                                .and(vu.compare(VectorOperators.GT, V_ZERO));
                        V_ZERO.blend(vu, open).intoArray(nextBuf, base + c0);
                        activeNow |= ((int) open.toLong()) << c0;
                        handledMask |= (0xF << c0);
                        updates += 4;
                        continue;
                    }
                }
            }
            eval |= (nibEval << c0);
        }
        vecOut[0] = activeNow;
        vecOut[1] = handledMask;
        vecOut[2] = live;
        vecOut[3] = updates;
        return eval;
    }

    @Override
    public long processTileNodes(boolean anyPushed, boolean tileHasCandidates,
                                 int first, int count, int stimLocal,
                                 int curSlots, int slotMask, int strideShift, int activeCols, int scoringMask,
                                 double[][] laneDrives, int[] tickSnap, int[] origChSnap,
                                 PatientScorer[] laneScorers, double[] sharedPhaseVec,
                                 double[] sumTile, double[] phase, double[] nextBuf,
                                 int[] sleepTick, int[] materialized, int[] sleeping,
                                 int[] nextActive, long[] nextActiveBits,
                                 boolean countSparse, int[] localActCnt, int[] localAwCnt, int[] needMasks) {
        if (!anyPushed) {
            return processTileNoPush(tileHasCandidates, first, count, stimLocal,
                    slotMask, strideShift, scoringMask, laneDrives, tickSnap, origChSnap, laneScorers,
                    sharedPhaseVec, phase, nextBuf, sleepTick, materialized, sleeping,
                    nextActive, nextActiveBits, countSparse, localActCnt, localAwCnt, needMasks);
        }
        int needAct = countSparse ? needMasks[0] : 0;
        int needAw = countSparse ? needMasks[1] : 0;
        long laneUpdates = 0L;
        int wordIdx = first >>> 6;
        long curWord = 0L;
        int bitInWord = first & 63;
        int[] vecOut = new int[4];

        for (int r = 0; r < count; r++) {
            int permN = first + r;
            boolean isStim = (r == stimLocal);
            int origLive = materialized[permN];
            int origSlp = sleeping[permN];
            int live = origLive;
            int slp = origSlp;
            int staleMask = nextActive[permN];
            int base = permN << strideShift;
            int sBase = r << strideShift;
            int activeNow = 0;
            int handledMask = 0;
            int eval;

            if (!isStim) {
                eval = evalNibblesVec(activeCols, slotMask, live, slp,
                        sumTile, sBase, phase, nextBuf, sharedPhaseVec, base, vecOut);
                activeNow = vecOut[0];
                handledMask = vecOut[1];
                live = vecOut[2];
                laneUpdates += vecOut[3];
                if (tileHasCandidates) {
                    int sc = handledMask & scoringMask;
                    while (sc != 0) {
                        int c = Integer.numberOfTrailingZeros(sc);
                        sc &= sc - 1;
                        PatientScorer ps = laneScorers[c];
                        int ci = ps.permToCand[permN];
                        if (ci >= 0) ps.score(ci, origChSnap[c], tickSnap[c], nextBuf[base + c]);
                    }
                }
            } else {
                eval = slotMask;
            }

            while (eval != 0) {
                int c = Integer.numberOfTrailingZeros(eval);
                int bit = 1 << c;
                eval &= eval - 1;
                int pi = base + c;
                double s = sumTile[sBase + c];
                double u = (isStim ? laneDrives[c][tickSnap[c] * SharedFlyWireGraph.CHANNELS + origChSnap[c]] : 0.0)
                         + 0.4 * s;
                if ((live & bit) == 0) {
                    if (u == 0.0) continue;
                    live |= bit;
                    laneUpdates++;
                    double a = SharedFlyWireGraph.advance(sharedPhaseVec[c], u);
                    phase[pi] = a;
                    double v = Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0 ? u : 0.0;
                    nextBuf[pi] = v;
                    handledMask |= bit;
                    if (v != 0.0) activeNow |= bit;
                    if (tileHasCandidates && ((scoringMask >>> c) & 1) != 0) {
                        PatientScorer ps = laneScorers[c];
                        int ci = ps.permToCand[permN];
                        if (ci >= 0) ps.score(ci, origChSnap[c], tickSnap[c], v);
                    }
                } else if (u == 0.0) {
                    if ((slp & bit) == 0) {
                        slp |= bit;
                        sleepTick[pi] = tickSnap[c];
                        nextBuf[pi] = 0.0;
                        handledMask |= bit;
                        if (tileHasCandidates && ((scoringMask >>> c) & 1) != 0) {
                            PatientScorer ps = laneScorers[c];
                            int ci = ps.permToCand[permN];
                            if (ci >= 0) ps.resetStreak(ci, origChSnap[c]);
                        }
                    } else {
                        nextBuf[pi] = 0.0;
                        handledMask |= bit;
                    }
                } else {
                    laneUpdates++;
                    double prev;
                    if ((slp & bit) != 0) {
                        slp &= ~bit;
                        prev = SharedFlyWireGraph.advanceZero(phase[pi], tickSnap[c] - sleepTick[pi]);
                    } else {
                        prev = phase[pi];
                    }
                    double a = SharedFlyWireGraph.advance(prev, u);
                    phase[pi] = a;
                    double v = Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0 ? u : 0.0;
                    nextBuf[pi] = v;
                    handledMask |= bit;
                    if (v != 0.0) activeNow |= bit;
                    if (tileHasCandidates && ((scoringMask >>> c) & 1) != 0) {
                        PatientScorer ps = laneScorers[c];
                        int ci = ps.permToCand[permN];
                        if (ci >= 0) ps.score(ci, origChSnap[c], tickSnap[c], v);
                    }
                }
            }

            int needClear = staleMask & ~handledMask;
            while (needClear != 0) {
                nextBuf[base + Integer.numberOfTrailingZeros(needClear)] = 0.0;
                needClear &= needClear - 1;
            }
            if (live != origLive) materialized[permN] = live;
            if (slp != origSlp) sleeping[permN] = slp;
            if (activeNow != staleMask) nextActive[permN] = activeNow;

            if (activeNow != 0) {
                curWord |= (1L << bitInWord);
                int toCountAct = activeNow & needAct;
                while (toCountAct != 0) {
                    int c = Integer.numberOfTrailingZeros(toCountAct);
                    if (++localActCnt[c] > MultiPatientEngine.SPARSE_ACT_LIMIT) needAct &= ~(1 << c);
                    toCountAct &= toCountAct - 1;
                }
            }
            if (countSparse && !isStim) {
                int toCountAw = (live & ~slp) & needAw;
                while (toCountAw != 0) {
                    int c = Integer.numberOfTrailingZeros(toCountAw);
                    if (++localAwCnt[c] > MultiPatientEngine.SPARSE_AWAKE_LIMIT) needAw &= ~(1 << c);
                    toCountAw &= toCountAw - 1;
                }
            }

            if (++bitInWord == 64) {
                nextActiveBits[wordIdx++] = curWord;
                curWord = 0L;
                bitInWord = 0;
            }
        }
        if (bitInWord != 0) nextActiveBits[wordIdx] = curWord;
        if (countSparse) {
            needMasks[0] = needAct;
            needMasks[1] = needAw;
        }
        return laneUpdates;
    }

    private static long processTileNoPush(boolean tileHasCandidates,
                                          int first, int count, int stimLocal,
                                          int slotMask, int strideShift, int scoringMask,
                                          double[][] laneDrives, int[] tickSnap, int[] origChSnap,
                                          PatientScorer[] laneScorers, double[] sharedPhaseVec,
                                          double[] phase, double[] nextBuf,
                                          int[] sleepTick, int[] materialized, int[] sleeping,
                                          int[] nextActive, long[] nextActiveBits,
                                          boolean countSparse, int[] localActCnt, int[] localAwCnt, int[] needMasks) {
        int needAct = countSparse ? needMasks[0] : 0;
        int needAw = countSparse ? needMasks[1] : 0;
        long laneUpdates = 0L;
        int wordIdx = first >>> 6;
        long curWord = 0L;
        int bitInWord = first & 63;

        for (int r = 0; r < count; r++) {
            int permN = first + r;
            boolean isStim = (r == stimLocal);
            int origLive = materialized[permN];
            int origSlp = sleeping[permN];
            int live = origLive;
            int slp = origSlp;
            int staleMask = nextActive[permN];
            int activeNow = 0;

            if (!isStim) {
                int awake = (live & ~slp) & slotMask;
                if (awake == 0) {
                    if (staleMask != 0) {
                        int base = permN << strideShift;
                        while (staleMask != 0) {
                            nextBuf[base + Integer.numberOfTrailingZeros(staleMask)] = 0.0;
                            staleMask &= staleMask - 1;
                        }
                        nextActive[permN] = 0;
                    }
                } else {
                    int base = permN << strideShift;
                    slp |= awake;
                    int m = awake;
                    while (m != 0) {
                        int c = Integer.numberOfTrailingZeros(m);
                        sleepTick[base + c] = tickSnap[c];
                        nextBuf[base + c] = 0.0;
                        if (tileHasCandidates && ((scoringMask >>> c) & 1) != 0) {
                            PatientScorer ps = laneScorers[c];
                            int ci = ps.permToCand[permN];
                            if (ci >= 0) ps.resetStreak(ci, origChSnap[c]);
                        }
                        m &= m - 1;
                    }
                    int needClear = staleMask & ~awake;
                    while (needClear != 0) {
                        nextBuf[base + Integer.numberOfTrailingZeros(needClear)] = 0.0;
                        needClear &= needClear - 1;
                    }
                    sleeping[permN] = slp;
                    nextActive[permN] = 0;
                }
            } else {
                int base = permN << strideShift;
                int eval = slotMask;
                int handledMask = 0;
                while (eval != 0) {
                    int c = Integer.numberOfTrailingZeros(eval);
                    int bit = 1 << c;
                    eval &= eval - 1;
                    int pi = base + c;
                    double u = laneDrives[c][tickSnap[c] * SharedFlyWireGraph.CHANNELS + origChSnap[c]];
                    if ((live & bit) == 0) {
                        if (u == 0.0) continue;
                        live |= bit;
                        laneUpdates++;
                        double a = SharedFlyWireGraph.advance(sharedPhaseVec[c], u);
                        phase[pi] = a;
                        double v = Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0 ? u : 0.0;
                        nextBuf[pi] = v;
                        handledMask |= bit;
                        if (v != 0.0) activeNow |= bit;
                        if (tileHasCandidates && ((scoringMask >>> c) & 1) != 0) {
                            PatientScorer ps = laneScorers[c];
                            int ci = ps.permToCand[permN];
                            if (ci >= 0) ps.score(ci, origChSnap[c], tickSnap[c], v);
                        }
                    } else if (u == 0.0) {
                        if ((slp & bit) == 0) {
                            slp |= bit;
                            sleepTick[pi] = tickSnap[c];
                            nextBuf[pi] = 0.0;
                            handledMask |= bit;
                            if (tileHasCandidates && ((scoringMask >>> c) & 1) != 0) {
                                PatientScorer ps = laneScorers[c];
                                int ci = ps.permToCand[permN];
                                if (ci >= 0) ps.resetStreak(ci, origChSnap[c]);
                            }
                        } else {
                            nextBuf[pi] = 0.0;
                            handledMask |= bit;
                        }
                    } else {
                        laneUpdates++;
                        double prev = ((slp & bit) != 0)
                                ? SharedFlyWireGraph.advanceZero(phase[pi], tickSnap[c] - sleepTick[pi])
                                : phase[pi];
                        slp &= ~bit;
                        double a = SharedFlyWireGraph.advance(prev, u);
                        phase[pi] = a;
                        double v = Math.abs(a) <= SharedFlyWireGraph.HALF_PI && u > 0.0 ? u : 0.0;
                        nextBuf[pi] = v;
                        handledMask |= bit;
                        if (v != 0.0) activeNow |= bit;
                        if (tileHasCandidates && ((scoringMask >>> c) & 1) != 0) {
                            PatientScorer ps = laneScorers[c];
                            int ci = ps.permToCand[permN];
                            if (ci >= 0) ps.score(ci, origChSnap[c], tickSnap[c], v);
                        }
                    }
                }
                int needClear = staleMask & ~handledMask;
                while (needClear != 0) {
                    nextBuf[base + Integer.numberOfTrailingZeros(needClear)] = 0.0;
                    needClear &= needClear - 1;
                }
                materialized[permN] = live;
                sleeping[permN] = slp;
                nextActive[permN] = activeNow;
            }

            if (activeNow != 0) {
                curWord |= (1L << bitInWord);
                int toCountAct = activeNow & needAct;
                while (toCountAct != 0) {
                    int c = Integer.numberOfTrailingZeros(toCountAct);
                    if (++localActCnt[c] > MultiPatientEngine.SPARSE_ACT_LIMIT) needAct &= ~(1 << c);
                    toCountAct &= toCountAct - 1;
                }
            }
            if (countSparse && !isStim) {
                int toCountAw = (live & ~slp) & needAw;
                while (toCountAw != 0) {
                    int c = Integer.numberOfTrailingZeros(toCountAw);
                    if (++localAwCnt[c] > MultiPatientEngine.SPARSE_AWAKE_LIMIT) needAw &= ~(1 << c);
                    toCountAw &= toCountAw - 1;
                }
            }

            if (++bitInWord == 64) {
                nextActiveBits[wordIdx++] = curWord;
                curWord = 0L;
                bitInWord = 0;
            }
        }
        if (bitInWord != 0) nextActiveBits[wordIdx] = curWord;
        if (countSparse) {
            needMasks[0] = needAct;
            needMasks[1] = needAw;
        }
        return laneUpdates;
    }
}
