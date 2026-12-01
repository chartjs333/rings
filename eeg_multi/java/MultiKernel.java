import java.util.Arrays;

/**
 * Hot-loop kernel interface for the RINGS Multi-Patient Engine, with pure Java 21 scalar
 * implementation and optional AVX2 Vector API acceleration ({@code MultiVectorKernels}).
 *
 * <p>Supports single-slab widths 4..32 (full 32-lane AVX2 occupancy with zero padding waste)
 * as well as true edge-fused multi-slab kernels ({@code pushFused2x32} and {@code pushFused4x32})
 * that decode each 4-byte packed edge and weight dictionary entry once across 64 or 128 lanes.
 */
public interface MultiKernel {
    String name();

    boolean pushTilePacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                           int tileBits, int dstMask, long[] activeBits, int[] oldActive,
                           double[] old, double[] sumTile, int count, int strideShift, int activeCols);

    boolean pushTileUnpacked(int[] srcsPerm, int[] edgePtr, char[] targets, double[] weights,
                             int dstMask, long[] activeBits, int[] oldActive,
                             double[] old, double[] sumTile, int count, int strideShift, int activeCols);

    /**
     * Edge-fused 2-slab packed push for strideShift==5 slabs with activeCols in {28, 32}: loads
     * {@code p = ep[j]}, {@code dst}, and {@code w = dict[p >>> tileBits]} ONCE per edge whenever
     * both slabs have an active source. Returns bitmask: bit 0 for slab 0, bit 1 for slab 1.
     */
    int pushFused2xS5(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                      int tileBits, int dstMask, int activeCols,
                      long[] bits0, long[] bits1,
                      double[] old0, double[] old1,
                      double[] sum0, double[] sum1, int count);

    /**
     * Edge-fused 4-slab packed push for strideShift==5 slabs with activeCols in {28, 32}: loads
     * each packed edge and weight ONCE across up to 4 concurrent slabs. Returns 4-bit mask.
     */
    int pushFused4xS5(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                      int tileBits, int dstMask, int activeCols,
                      long[] bits0, long[] bits1, long[] bits2, long[] bits3,
                      double[] old0, double[] old1, double[] old2, double[] old3,
                      double[] sum0, double[] sum1, double[] sum2, double[] sum3, int count);

    /**
     * Evaluates phase recurrence, amplitude output, sleep/wake transitions, and exact per-patient
     * candidate scoring for all {@code count} nodes in one tile across a slab of up to 32 lanes.
     *
     * <p>Lanes inside a slab may belong to DIFFERENT patients ({@code laneScorers[c]} +
     * {@code laneDrives[c]} + {@code laneOrigCh[c]}). Zero interaction occurs between lanes.
     */
    long processTileNodes(boolean anyPushed, boolean tileHasCandidates,
                          int first, int count, int stimLocal,
                          int curSlots, int slotMask, int strideShift, int activeCols, int scoringMask,
                          double[][] laneDrives, int[] tickSnap, int[] origChSnap,
                          PatientScorer[] laneScorers, double[] sharedPhaseVec,
                          double[] sumTile, double[] phase, double[] nextBuf,
                          int[] sleepTick, int[] materialized, int[] sleeping,
                          int[] nextActive, long[] nextActiveBits,
                          boolean countSparse, int[] localActCnt, int[] localAwCnt, int[] needMasks);

    static MultiKernel load() {
        if (!Boolean.getBoolean("rings.multi.scalar")) {
            try {
                Class<?> cls = Class.forName("MultiVectorKernels");
                return (MultiKernel) cls.getDeclaredConstructor().newInstance();
            } catch (Throwable ignored) {
                // Clean pure Java 21 fallback when Vector API module is absent.
            }
        }
        return new ScalarKernel();
    }

    /** Pure Java 21 reference scalar kernel (zero incubator dependencies, strict float64). */
    final class ScalarKernel implements MultiKernel {
        @Override
        public String name() {
            return "scalar";
        }

        @Override
        public boolean pushTilePacked(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                      int tileBits, int dstMask, long[] activeBits, int[] oldActive,
                                      double[] old, double[] sumTile, int count, int strideShift, int activeCols) {
            boolean any = false;
            int nSrc = srcsPerm.length;
            for (int si = 0; si < nSrc; si++) {
                int srcP = srcsPerm[si];
                if ((activeBits[srcP >>> 6] & (1L << srcP)) == 0L) continue;
                int act = oldActive[srcP];
                if (act == 0) continue;
                if (!any) {
                    Arrays.fill(sumTile, 0, count << strideShift, 0.0);
                    any = true;
                }
                int s0 = edgePtr[si], s1 = edgePtr[si + 1];
                int ob = srcP << strideShift;
                int lo = Integer.numberOfTrailingZeros(act);
                int hi = Math.min(activeCols, 32 - Integer.numberOfLeadingZeros(act));
                for (int j = s0; j < s1; j++) {
                    int p = edgePack[j];
                    int db = (p & dstMask) << strideShift;
                    double w = dict[p >>> tileBits];
                    for (int c = lo; c < hi; c++) {
                        sumTile[db + c] += old[ob + c] * w;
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
                int act = oldActive[srcP];
                if (act == 0) continue;
                if (!any) {
                    Arrays.fill(sumTile, 0, count << strideShift, 0.0);
                    any = true;
                }
                int s0 = edgePtr[si], s1 = edgePtr[si + 1];
                int ob = srcP << strideShift;
                int lo = Integer.numberOfTrailingZeros(act);
                int hi = Math.min(activeCols, 32 - Integer.numberOfLeadingZeros(act));
                for (int j = s0; j < s1; j++) {
                    int db = (targets[j] & dstMask) << strideShift;
                    double w = weights[j];
                    for (int c = lo; c < hi; c++) {
                        sumTile[db + c] += old[ob + c] * w;
                    }
                }
            }
            return any;
        }

        @Override
        public int pushFused2xS5(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                 int tileBits, int dstMask, int activeCols,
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
                        int p = edgePack[j];
                        int db = (p & dstMask) << 5;
                        double w = dict[p >>> tileBits];
                        for (int c = 0; c < activeCols; c++) {
                            sum0[db + c] += old0[ob + c] * w;
                            sum1[db + c] += old1[ob + c] * w;
                        }
                    }
                } else if (a0) {
                    for (int j = j0; j < j1; j++) {
                        int p = edgePack[j];
                        int db = (p & dstMask) << 5;
                        double w = dict[p >>> tileBits];
                        for (int c = 0; c < activeCols; c++) sum0[db + c] += old0[ob + c] * w;
                    }
                } else {
                    for (int j = j0; j < j1; j++) {
                        int p = edgePack[j];
                        int db = (p & dstMask) << 5;
                        double w = dict[p >>> tileBits];
                        for (int c = 0; c < activeCols; c++) sum1[db + c] += old1[ob + c] * w;
                    }
                }
            }
            return any;
        }

        @Override
        public int pushFused4xS5(int[] srcsPerm, int[] edgePtr, int[] edgePack, double[] dict,
                                 int tileBits, int dstMask, int activeCols,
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
                    int p = edgePack[j];
                    int db = (p & dstMask) << 5;
                    double w = dict[p >>> tileBits];
                    if ((m & 1) != 0) for (int c = 0; c < activeCols; c++) sum0[db + c] += old0[ob + c] * w;
                    if ((m & 2) != 0) for (int c = 0; c < activeCols; c++) sum1[db + c] += old1[ob + c] * w;
                    if ((m & 4) != 0) for (int c = 0; c < activeCols; c++) sum2[db + c] += old2[ob + c] * w;
                    if ((m & 8) != 0) for (int c = 0; c < activeCols; c++) sum3[db + c] += old3[ob + c] * w;
                }
            }
            return any;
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
            int needAct = countSparse ? needMasks[0] : 0;
            int needAw = countSparse ? needMasks[1] : 0;
            long laneUpdates = 0L;
            int wordIdx = first >>> 6;
            long curWord = 0L;
            int bitInWord = first & 63;

            for (int r = 0; r < count; r++) {
                int permN = first + r;
                boolean isStim = (r == stimLocal);
                int live = materialized[permN];
                int slp = sleeping[permN];
                int staleMask = nextActive[permN];
                int activeNow = 0;

                if (!isStim && !anyPushed) {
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
                                PatientScorer sc = laneScorers[c];
                                int ci = sc.permToCand[permN];
                                if (ci >= 0) sc.resetStreak(ci, origChSnap[c]);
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
                    int sBase = r << strideShift;
                    int eval;
                    if (isStim) {
                        eval = slotMask;
                    } else {
                        int nz = 0;
                        if (anyPushed) {
                            int m = slotMask;
                            while (m != 0) {
                                int c = Integer.numberOfTrailingZeros(m);
                                if (sumTile[sBase + c] != 0.0) nz |= (1 << c);
                                m &= m - 1;
                            }
                        }
                        eval = nz | ((live & ~slp) & slotMask);
                    }
                    int handledMask = 0;
                    while (eval != 0) {
                        int c = Integer.numberOfTrailingZeros(eval);
                        int bit = 1 << c;
                        eval &= eval - 1;
                        int pi = base + c;
                        double s = anyPushed ? sumTile[sBase + c] : 0.0;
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
                                PatientScorer sc = laneScorers[c];
                                int ci = sc.permToCand[permN];
                                if (ci >= 0) sc.score(ci, origChSnap[c], tickSnap[c], v);
                            }
                        } else if (u == 0.0) {
                            if ((slp & bit) == 0) {
                                slp |= bit;
                                sleepTick[pi] = tickSnap[c];
                                nextBuf[pi] = 0.0;
                                handledMask |= bit;
                                if (tileHasCandidates && ((scoringMask >>> c) & 1) != 0) {
                                    PatientScorer sc = laneScorers[c];
                                    int ci = sc.permToCand[permN];
                                    if (ci >= 0) sc.resetStreak(ci, origChSnap[c]);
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
                                PatientScorer sc = laneScorers[c];
                                int ci = sc.permToCand[permN];
                                if (ci >= 0) sc.score(ci, origChSnap[c], tickSnap[c], v);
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
}
