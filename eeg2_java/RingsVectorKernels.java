import java.util.Arrays;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Optional AVX2/SIMD Vector API kernel for RingsCpu (SPECIES_256 only, never SPECIES_128).
 * Compiled when `--add-modules jdk.incubator.vector` is available (JDK 21/25+); RingsCpu falls back
 * transparently to its pure Java 21 ScalarKernel when this class is not compiled or loaded.
 *
 * Uses strictly separate mul + add (no FMA) so results remain bit-identical to -XX:-UseFMA / --fmad=false.
 * Every hot push loop is a flat, branch-free, single-method specialization for compile-time constant
 * tileBits=10 (mask 1023), strideShift in {2,3,4,5}, and activeCols in {4,8,12,16,20,24,28} with ZERO
 * per-source oldActive reads or indirect switch dispatch, and ZERO DoubleVector phi-merges (zero boxing).
 */
public final class RingsVectorKernels implements RingsCpu.Kernel {
    private static final VectorSpecies<Double> S256 = DoubleVector.SPECIES_256;
    private static final DoubleVector V_ZERO = DoubleVector.zero(S256);
    private static final DoubleVector V_COUPLING = DoubleVector.broadcast(S256, 0.4);
    private static final DoubleVector V_OMEGA_DT = DoubleVector.broadcast(S256, RingsCpu.OMEGA_DT);
    private static final DoubleVector V_DT = DoubleVector.broadcast(S256, 0.001);
    private static final DoubleVector V_SAFE = DoubleVector.broadcast(S256, 3.14);
    private static final DoubleVector V_HALF_PI = DoubleVector.broadcast(S256, RingsCpu.HALF_PI);

    private static volatile boolean warmedUp = false;

    public RingsVectorKernels() {
        if (!warmedUp) {
            warmupKernels();
            warmedUp = true;
        }
    }

    /**
     * Triggers Tier-4 C2 compilation of every flat pushFlat10_* specialization and processTileNodes
     * on a tiny L1-resident synthetic tile with mixed active/inactive sources and mixed phase states
     * so stride transitions never hit uncommon_trap deoptimizations.
     */
    private void warmupKernels() {
        int count = 64;
        int[] srcs = new int[16];
        int[] ptr = new int[17];
        int[] ep = new int[64];
        double[] dict = new double[8];
        for (int i = 0; i < 8; i++) dict[i] = (i % 2 == 0 ? 0.1 : -0.1) * (i + 1);
        for (int i = 0; i < 16; i++) {
            srcs[i] = i;
            ptr[i] = i * 4;
            for (int k = 0; k < 4; k++) ep[i * 4 + k] = ((k & 7) << 10) | ((i * 4 + k) & 63);
        }
        ptr[16] = 64;
        long[] abMix = {0xAAAAL}; // alternating active & inactive sources -> no unstable_if trap!
        long[] abZero = {0L};
        int[] oldAct = new int[count];
        for (int i = 0; i < 16; i += 2) oldAct[i + 1] = RingsCpu.ALL;
        double[] oldBuf = new double[count << 5];
        double[] sumTile = new double[1024 << 5];
        Arrays.fill(oldBuf, 0.05);

        int[] shifts = {2, 3, 4, 4, 5, 5, 5};
        int[] cols = {4, 8, 12, 16, 20, 24, 28};
        for (int m = 0; m < shifts.length; m++) {
            int sh = shifts[m], ac = cols[m];
            for (int it = 0; it < 2000; it++) {
                pushTilePacked(srcs, ptr, ep, dict, 10, 1023, (it == 0 ? abZero : abMix),
                    oldAct, oldBuf, sumTile, count, sh, ac);
            }
        }
        double[] drive = new double[128 * RingsCpu.CHANNELS];
        for (int i = 0; i < drive.length; i++) {
            int r = i % 3;
            drive[i] = r == 0 ? 0.2 : (r == 1 ? -0.15 : 0.0);
        }
        int[] tickSnap = new int[RingsCpu.CHANNELS];
        int[] origSnap = new int[RingsCpu.CHANNELS];
        for (int c = 0; c < RingsCpu.CHANNELS; c++) origSnap[c] = c;
        double[] shVec = new double[32];
        double[] phase = new double[count << 5];
        double[] nextBuf = new double[count << 5];
        int[] sleepTick = new int[count << 5];
        int[] mat = new int[count];
        int[] slp = new int[count];
        int[] nAct = new int[count];
        long[] nBits = new long[1];
        int[] p2c = new int[count];
        Arrays.fill(p2c, -1);
        p2c[0] = 0;
        p2c[1] = 1;
        int[] streak = new int[2 * RingsCpu.CHANNELS];
        byte[] qual = new byte[2 * RingsCpu.CHANNELS];
        int[] hst = new int[2];
        int[] lAct = new int[RingsCpu.CHANNELS];
        int[] lAw = new int[RingsCpu.CHANNELS];
        int[] need = new int[2];
        // Warm up tiny pure-vector evalNibblesVec directly across ALL branches (full/partial/gap slotMask,
        // live/unmaterialized/sleeping states, zero/pos/neg/wrap-overflow sums, allPhases true/false)
        // so it compiles to Tier-4 C2 once with ZERO uncommon traps and ZERO DoubleVector heap boxing.
        int[] vecOut = new int[4];
        int[] warmMasks = {RingsCpu.ALL, 0x00FFFFFF, 0x003FFFFF, 0x000F0F0F, 0x0000001F, 0x0000000F, 0x00000007};
        double[] warmSum = new double[64];
        double[] warmPh = new double[64];
        double[] warmNxt = new double[64];
        for (int it = 0; it < 4000; it++) {
            int wm = warmMasks[it % warmMasks.length];
            int ac = (it % 7 + 1) * 4;
            int liveM = (it & 3) == 0 ? 0 : ((it & 3) == 1 ? wm : (wm & 0x0F0F0F0F));
            int slpM = (it & 4) == 0 ? 0 : (liveM & 0x00FF00FF);
            for (int c = 0; c < ac; c++) {
                int k = (it + c) & 7;
                warmSum[c] = (k == 0) ? 0.0 : (k == 1 ? 10000.0 : (k == 2 ? -0.15 : 0.12));
                warmPh[c] = (k == 3) ? 3.12 : 0.1;
            }
            evalNibblesVec(ac, wm, (it & 15) == 0, liveM, slpM, warmSum, 0, warmPh, warmNxt, shVec, 0, vecOut);
        }

        for (int m = 0; m < shifts.length; m++) {
            int sh = shifts[m], ac = cols[m];
            int sMask = (ac == 28) ? RingsCpu.ALL : ((1 << ac) - 1);
            Arrays.fill(mat, 0);
            Arrays.fill(slp, 0);
            Arrays.fill(phase, 0.0);
            Arrays.fill(nAct, 0);
            Arrays.fill(sumTile, 0, count << sh, 0.0);
            for (int r = 0; r < count; r += 2) {
                int sBase = r << sh;
                for (int c = 0; c < ac; c++) {
                    sumTile[sBase + c] = ((r + c) & 3) == 0 ? 0.0 : (((r & 4) == 0) ? 0.12 : -0.08);
                }
            }
            for (int it = 0; it < 120; it++) {
                need[0] = sMask; need[1] = sMask;
                int t = it & 127;
                for (int c = 0; c < ac; c++) tickSnap[c] = t;
                processTileNodes((it & 31) == 0, (it & 15) != 0, (it & 3) == 0, 0, count, (it & 1) == 0 ? 0 : -1,
                    ac, (it & 7) == 0 ? (sMask & ~1) : sMask, sh, ac, sMask,
                    drive, tickSnap, origSnap, shVec, sumTile, phase, nextBuf, sleepTick, mat, slp,
                    nAct, nBits, p2c, 0.001, 5, streak, qual, hst, (it & 1) == 0, lAct, lAw, need);
            }
        }
    }

    @Override
    public String name() {
        return "vector-256";
    }

    // =========================================================================
    // FLAT, BRANCH-FREE PACKED EDGE PUSHERS (tileBits=10, mask 1023)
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
                DoubleVector.fromArray(S256, sum, db).add(o0.mul(vw)).intoArray(sum, db);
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
                DoubleVector.fromArray(S256, sum, db).add(o0.mul(vw)).intoArray(sum, db);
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
                DoubleVector.fromArray(S256, sum, db).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db + 4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db + 8).add(o2.mul(vw)).intoArray(sum, db + 8);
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
                DoubleVector.fromArray(S256, sum, db).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db + 4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db + 8).add(o2.mul(vw)).intoArray(sum, db + 8);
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
                DoubleVector.fromArray(S256, sum, db).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db + 4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db + 8).add(o2.mul(vw)).intoArray(sum, db + 8);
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
                DoubleVector.fromArray(S256, sum, db).add(o0.mul(vw)).intoArray(sum, db);
                DoubleVector.fromArray(S256, sum, db + 4).add(o1.mul(vw)).intoArray(sum, db + 4);
                DoubleVector.fromArray(S256, sum, db + 8).add(o2.mul(vw)).intoArray(sum, db + 8);
                DoubleVector.fromArray(S256, sum, db + 12).add(o3.mul(vw)).intoArray(sum, db + 12);
                DoubleVector.fromArray(S256, sum, db + 16).add(o4.mul(vw)).intoArray(sum, db + 16);
                DoubleVector.fromArray(S256, sum, db + 20).add(o5.mul(vw)).intoArray(sum, db + 20);
                DoubleVector.fromArray(S256, sum, db + 24).add(o6.mul(vw)).intoArray(sum, db + 24);
            }
        }
        return any;
    }

    @Override
    public boolean pushTilePacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                  int tileBits, int dstMask, long[] activeBits, int[] oldActive,
                                  double[] old, double[] sumTile, int count, int strideShift, int activeCols) {
        if (tileBits == 10) {
            if (strideShift == 2) return pushFlat10_4_s2(srcsPerm, edgePtr, edgePack, dict, activeBits, old, sumTile, count);
            if (strideShift == 3) return pushFlat10_8_s3(srcsPerm, edgePtr, edgePack, dict, activeBits, old, sumTile, count);
            if (strideShift == 4) {
                if (activeCols <= 12) return pushFlat10_12_s4(srcsPerm, edgePtr, edgePack, dict, activeBits, old, sumTile, count);
                return pushFlat10_16_s4(srcsPerm, edgePtr, edgePack, dict, activeBits, old, sumTile, count);
            }
            if (strideShift == 5) {
                if (activeCols <= 20) return pushFlat10_20_s5(srcsPerm, edgePtr, edgePack, dict, activeBits, old, sumTile, count);
                if (activeCols <= 24) return pushFlat10_24_s5(srcsPerm, edgePtr, edgePack, dict, activeBits, old, sumTile, count);
                return pushFlat10_28_s5(srcsPerm, edgePtr, edgePack, dict, activeBits, old, sumTile, count);
            }
        }
        return pushTileGeneric(srcsPerm, edgePtr, edgePack, dict, tileBits, dstMask, activeBits, old, sumTile, count, strideShift, activeCols);
    }

    private static boolean pushTileGeneric(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                           int tileBits, int dstMask, long[] activeBits,
                                           double[] old, double[] sumTile, int count, int strideShift, int activeCols) {
        boolean any = false;
        int nSrc = srcsPerm.length;
        for (int si = 0; si < nSrc; si++) {
            int srcP = srcsPerm[si];
            if ((activeBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << strideShift, 0.0); any = true; }
            int s0 = edgePtr[si], s1 = edgePtr[si + 1];
            int ob = srcP << strideShift;
            for (int j = s0; j < s1; j++) {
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
            int srcP = srcsPerm[si];
            if ((activeBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
            if (!any) { Arrays.fill(sumTile, 0, count << strideShift, 0.0); any = true; }
            int s0 = edgePtr[si], s1 = edgePtr[si + 1];
            int ob = srcP << strideShift;
            for (int j = s0; j < s1; j++) {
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
    // TINY PURE-VECTOR NIBBLE EVALUATOR + PURE-SCALAR TILE NODE UPDATE
    // Separating Vector API ops into a tiny (< 250 bytecode) leaf method guarantees
    // instant Tier-4 C2 compilation, zero uncommon-trap deopts, and zero DoubleVector boxing.
    // =========================================================================

    private static int evalNibblesVec(int activeCols, int slotMask, boolean allPhases,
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
            int nibEval = allPhases ? nibValid : (nz | nibAwake);
            if (nibEval == 0) continue;

            if (nibValid == 0xF && (allPhases || (nibAwake == 0xF && nz == 0xF))) {
                DoubleVector vu = vs.mul(V_COUPLING);
                if (allPhases || !vu.compare(VectorOperators.EQ, V_ZERO).anyTrue()) {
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
            } else if (!allPhases && nibValid == 0xF && ((live >>> c0) & 0xF) == 0 && nz == 0xF) {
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
    public long processTileNodes(boolean allPhases, boolean anyPushed, boolean tileHasCandidates,
                                 int first, int count, int stimLocal,
                                 int curSlots, int slotMask, int strideShift, int activeCols, int scoringMask,
                                 double[] driveOrig, int[] tickSnap, int[] origSnap, double[] sharedPhaseVec,
                                 double[] sumTile, double[] phase, double[] nextBuf,
                                 int[] sleepTick, int[] materialized, int[] sleeping,
                                 int[] nextActive, long[] nextActiveBits,
                                 int[] permToCand, double threshold, int minimum,
                                 int[] streak, byte[] qualifiedCand, int[] hasStreakCand,
                                 boolean countSparse, int[] localActCnt, int[] localAwCnt, int[] needMasks) {
        if (!anyPushed) {
            return processTileNoPush(allPhases, tileHasCandidates, first, count, stimLocal,
                slotMask, strideShift, scoringMask, driveOrig, tickSnap, origSnap, sharedPhaseVec,
                phase, nextBuf, sleepTick, materialized, sleeping, nextActive, nextActiveBits,
                permToCand, threshold, minimum, streak, qualifiedCand, hasStreakCand,
                countSparse, localActCnt, localAwCnt, needMasks);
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
            int candIdx = tileHasCandidates ? permToCand[permN] : -1;
            boolean canQual = (candIdx >= 0);

            int base = permN << strideShift;
            int sBase = r << strideShift;
            int activeNow = 0;
            int handledMask = 0;
            int eval;

            if (!isStim) {
                eval = evalNibblesVec(activeCols, slotMask, allPhases, live, slp,
                    sumTile, sBase, phase, nextBuf, sharedPhaseVec, base, vecOut);
                activeNow = vecOut[0];
                handledMask = vecOut[1];
                live = vecOut[2];
                laneUpdates += vecOut[3];
                if (canQual) {
                    int sc = handledMask & scoringMask;
                    while (sc != 0) {
                        int c = Integer.numberOfTrailingZeros(sc);
                        sc &= sc - 1;
                        RingsCpu.scoreCandidate(candIdx, origSnap[c], nextBuf[base + c], threshold, minimum,
                            streak, qualifiedCand, hasStreakCand);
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
                double u = (isStim ? driveOrig[tickSnap[c] * RingsCpu.CHANNELS + origSnap[c]] : 0.0) + 0.4 * s;
                if (!allPhases && (live & bit) == 0) {
                    if (u == 0.0) continue;
                    live |= bit;
                    laneUpdates++;
                    double a = RingsCpu.advance(sharedPhaseVec[c], u);
                    phase[pi] = a;
                    double v = Math.abs(a) <= RingsCpu.HALF_PI && u > 0.0 ? u : 0.0;
                    nextBuf[pi] = v;
                    handledMask |= bit;
                    if (v != 0.0) activeNow |= bit;
                    if (canQual && ((scoringMask >>> c) & 1) != 0) {
                        RingsCpu.scoreCandidate(candIdx, origSnap[c], v, threshold, minimum,
                            streak, qualifiedCand, hasStreakCand);
                    }
                } else if (!allPhases && u == 0.0) {
                    if ((slp & bit) == 0) {
                        slp |= bit;
                        sleepTick[pi] = tickSnap[c];
                        nextBuf[pi] = 0.0;
                        handledMask |= bit;
                        if (canQual && ((scoringMask >>> c) & 1) != 0) {
                            int origC = origSnap[c];
                            int ci = candIdx * RingsCpu.CHANNELS + origC;
                            if (streak[ci] != 0) {
                                streak[ci] = 0;
                                hasStreakCand[candIdx] &= ~(1 << origC);
                            }
                        }
                    } else {
                        nextBuf[pi] = 0.0;
                        handledMask |= bit;
                    }
                } else {
                    laneUpdates++;
                    double prev;
                    if (!allPhases && (slp & bit) != 0) {
                        slp &= ~bit;
                        prev = RingsCpu.advanceZero(phase[pi], tickSnap[c] - sleepTick[pi]);
                    } else {
                        prev = phase[pi];
                    }
                    double a = RingsCpu.advance(prev, u);
                    phase[pi] = a;
                    double v = Math.abs(a) <= RingsCpu.HALF_PI && u > 0.0 ? u : 0.0;
                    nextBuf[pi] = v;
                    handledMask |= bit;
                    if (v != 0.0) activeNow |= bit;
                    if (canQual && ((scoringMask >>> c) & 1) != 0) {
                        RingsCpu.scoreCandidate(candIdx, origSnap[c], v, threshold, minimum,
                            streak, qualifiedCand, hasStreakCand);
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
                    if (++localActCnt[c] > RingsCpu.SPARSE_ACT_LIMIT) needAct &= ~(1 << c);
                    toCountAct &= toCountAct - 1;
                }
            }
            if (countSparse && !isStim) {
                int toCountAw = (live & ~slp) & needAw;
                while (toCountAw != 0) {
                    int c = Integer.numberOfTrailingZeros(toCountAw);
                    if (++localAwCnt[c] > RingsCpu.SPARSE_AWAKE_LIMIT) needAw &= ~(1 << c);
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

    /** Pure scalar fast-path when no active source pushed into this tile (zero Vector API objects in scope). */
    private static long processTileNoPush(boolean allPhases, boolean tileHasCandidates,
                                          int first, int count, int stimLocal,
                                          int slotMask, int strideShift, int scoringMask,
                                          double[] driveOrig, int[] tickSnap, int[] origSnap, double[] sharedPhaseVec,
                                          double[] phase, double[] nextBuf,
                                          int[] sleepTick, int[] materialized, int[] sleeping,
                                          int[] nextActive, long[] nextActiveBits,
                                          int[] permToCand, double threshold, int minimum,
                                          int[] streak, byte[] qualifiedCand, int[] hasStreakCand,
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
            int candIdx = tileHasCandidates ? permToCand[permN] : -1;
            boolean canQual = (candIdx >= 0);
            int activeNow = 0;

            if (!allPhases && !isStim) {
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
                        if (canQual && ((scoringMask >>> c) & 1) != 0) {
                            int origC = origSnap[c];
                            int ci = candIdx * RingsCpu.CHANNELS + origC;
                            if (streak[ci] != 0) {
                                streak[ci] = 0;
                                hasStreakCand[candIdx] &= ~(1 << origC);
                            }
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
                    double u = isStim ? driveOrig[tickSnap[c] * RingsCpu.CHANNELS + origSnap[c]] : 0.0;
                    if (!allPhases && (live & bit) == 0) {
                        if (u == 0.0) continue;
                        live |= bit;
                        laneUpdates++;
                        double a = RingsCpu.advance(sharedPhaseVec[c], u);
                        phase[pi] = a;
                        double v = Math.abs(a) <= RingsCpu.HALF_PI && u > 0.0 ? u : 0.0;
                        nextBuf[pi] = v;
                        handledMask |= bit;
                        if (v != 0.0) activeNow |= bit;
                        if (canQual && ((scoringMask >>> c) & 1) != 0) {
                            RingsCpu.scoreCandidate(candIdx, origSnap[c], v, threshold, minimum,
                                streak, qualifiedCand, hasStreakCand);
                        }
                    } else if (!allPhases && u == 0.0) {
                        if ((slp & bit) == 0) {
                            slp |= bit;
                            sleepTick[pi] = tickSnap[c];
                            nextBuf[pi] = 0.0;
                            handledMask |= bit;
                            if (canQual && ((scoringMask >>> c) & 1) != 0) {
                                int origC = origSnap[c];
                                int ci = candIdx * RingsCpu.CHANNELS + origC;
                                if (streak[ci] != 0) {
                                    streak[ci] = 0;
                                    hasStreakCand[candIdx] &= ~(1 << origC);
                                }
                            }
                        } else {
                            nextBuf[pi] = 0.0;
                            handledMask |= bit;
                        }
                    } else {
                        laneUpdates++;
                        double prev = (!allPhases && (slp & bit) != 0)
                            ? RingsCpu.advanceZero(phase[pi], tickSnap[c] - sleepTick[pi]) : phase[pi];
                        if (!allPhases) slp &= ~bit;
                        double a = RingsCpu.advance(prev, u);
                        phase[pi] = a;
                        double v = Math.abs(a) <= RingsCpu.HALF_PI && u > 0.0 ? u : 0.0;
                        nextBuf[pi] = v;
                        handledMask |= bit;
                        if (v != 0.0) activeNow |= bit;
                        if (canQual && ((scoringMask >>> c) & 1) != 0) {
                            RingsCpu.scoreCandidate(candIdx, origSnap[c], v, threshold, minimum,
                                streak, qualifiedCand, hasStreakCand);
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
                    if (++localActCnt[c] > RingsCpu.SPARSE_ACT_LIMIT) needAct &= ~(1 << c);
                    toCountAct &= toCountAct - 1;
                }
            }
            if (countSparse && !isStim) {
                int toCountAw = (live & ~slp) & needAw;
                while (toCountAw != 0) {
                    int c = Integer.numberOfTrailingZeros(toCountAw);
                    if (++localAwCnt[c] > RingsCpu.SPARSE_AWAKE_LIMIT) needAw &= ~(1 << c);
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

    private static void scoreNibble(int candIdx, int c0, int scoringMask, int[] origSnap,
                                    double[] nextBuf, int base, double threshold, int minimum,
                                    int[] streak, byte[] qualifiedCand, int[] hasStreakCand) {
        int candBase = candIdx * RingsCpu.CHANNELS;
        int hst = hasStreakCand[candIdx];
        for (int k = 0; k < 4; k++) {
            int c = c0 + k;
            if (((scoringMask >>> c) & 1) == 0) continue;
            int origC = origSnap[c];
            int origBit = 1 << origC;
            int ci = candBase + origC;
            if (qualifiedCand[ci] == 0) {
                if (nextBuf[base + c] > threshold) {
                    hst |= origBit;
                    if (++streak[ci] == minimum) {
                        qualifiedCand[ci] = 1;
                        hst &= ~origBit;
                    }
                } else if ((hst & origBit) != 0) {
                    streak[ci] = 0;
                    hst &= ~origBit;
                }
            }
        }
        hasStreakCand[candIdx] = hst;
    }
}
