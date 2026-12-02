#pragma once

#include "rings_gpu_common.hpp"
#include "rings_gpu_graph.hpp"
#include <cuda_runtime.h>

namespace rings {

static constexpr int SPARSE_ACT_LIMIT = 512;
static constexpr int SPARSE_AWAKE_LIMIT = 4096;
static constexpr int SPARSE_MAX_ACT = 2048;
static constexpr int SPARSE_MAX_AWAKE = 8192;
static constexpr int HOT_WINDOW_STEPS = 64;

// Strict IEEE-754 non-FMA device phase recurrence matching SharedFlyWireGraph.advance bit-for-bit
__device__ __forceinline__ double dev_advance(double previous, double input, int32_t* invalidFlag) {
    const double pi = __longlong_as_double((long long)PI_BITS);
    const double tau = __longlong_as_double((long long)TAU_BITS);
    const double omega_dt = __longlong_as_double((long long)OMEGA_DT_BITS);
    const double inv_tau = __longlong_as_double((long long)INV_TAU_BITS);

    double raw = __dadd_rn(__dadd_rn(previous, omega_dt), __dmul_rn(input, 0.001));
    if (raw >= -3.14 && raw <= 3.14) return raw;
    if (!isfinite(raw)) {
        if (invalidFlag) atomicExch(invalidFlag, 1);
        return __longlong_as_double(0x7ff8000000000000LL);
    }
    double a;
    if (fabs(raw) <= 1048576.0) {
        double q = floor(__dmul_rn(__dadd_rn(raw, pi), inv_tau));
        a = __dsub_rn(raw, __dmul_rn(tau, q));
    } else {
        a = remainder(raw, tau);
    }
    if (a < -pi) a = __dadd_rn(a, tau);
    if (a >= pi) a = __dsub_rn(a, tau);
    return a;
}

__device__ __forceinline__ double dev_advance_zero(double phi, int32_t k) {
    const double pi = __longlong_as_double((long long)PI_BITS);
    const double tau = __longlong_as_double((long long)TAU_BITS);
    const double omega_dt = __longlong_as_double((long long)OMEGA_DT_BITS);
    const double inv_tau = __longlong_as_double((long long)INV_TAU_BITS);

    for (int32_t m = 0; m < k; m++) {
        double raw = __dadd_rn(phi, omega_dt);
        if (raw >= -3.14 && raw <= 3.14) {
            phi = raw;
        } else {
            double q = floor(__dmul_rn(__dadd_rn(raw, pi), inv_tau));
            double a = __dsub_rn(raw, __dmul_rn(tau, q));
            if (a < -pi) a = __dadd_rn(a, tau);
            if (a >= pi) a = __dsub_rn(a, tau);
            phi = a;
        }
    }
    return phi;
}

__device__ __forceinline__ uint32_t dev_read_wid18(const uint16_t* __restrict__ widLo,
                                                   const uint32_t* __restrict__ widHi2,
                                                   size_t idx) {
    uint32_t lo = (uint32_t)__ldg(&widLo[idx]);
    uint32_t hi = (__ldg(&widHi2[idx >> 4]) >> ((idx & 15) * 2)) & 3u;
    return (hi << 16) | lo;
}

struct DeviceScorerView {
    const int32_t* origToCand;
    const int32_t* patCandBase;
    int32_t* streak;
    uint8_t* qualified;
    int32_t* firstResponseMs;
    int32_t* episodeCount;
    int32_t* totalDurationMs;
    double* maxOutputAmp;
    double threshold;
    int32_t minimum;
    int32_t warmup;
    int32_t collectMetrics;
};

__device__ __forceinline__ void dev_score_candidate(const DeviceScorerView& sc,
                                                    int32_t patIdx, int32_t origC,
                                                    int32_t candIdx, int32_t tick, double v) {
    int32_t idx = sc.patCandBase[patIdx] + candIdx * CHANNELS + origC;
    if (!sc.collectMetrics) {
        if (sc.qualified[idx] == 0) {
            if (v > sc.threshold) {
                int32_t s = sc.streak[idx] + 1;
                sc.streak[idx] = s;
                if (s == sc.minimum) sc.qualified[idx] = 1;
            } else if (sc.streak[idx] != 0) {
                sc.streak[idx] = 0;
            }
        }
        return;
    }
    if (v > sc.maxOutputAmp[idx]) sc.maxOutputAmp[idx] = v;
    if (v > sc.threshold) {
        int32_t s = sc.streak[idx] + 1;
        sc.streak[idx] = s;
        if (s == sc.minimum) {
            sc.qualified[idx] = 1;
            if (sc.firstResponseMs[idx] < 0) sc.firstResponseMs[idx] = (tick - sc.warmup) + 1;
            sc.episodeCount[idx] += 1;
            sc.totalDurationMs[idx] += sc.minimum;
        } else if (s > sc.minimum) {
            sc.totalDurationMs[idx] += 1;
        }
    } else if (sc.streak[idx] != 0) {
        sc.streak[idx] = 0;
    }
}

__device__ __forceinline__ void dev_reset_streak(const DeviceScorerView& sc,
                                                 int32_t patIdx, int32_t origC, int32_t candIdx) {
    int32_t idx = sc.patCandBase[patIdx] + candIdx * CHANNELS + origC;
    if (sc.streak[idx] != 0) sc.streak[idx] = 0;
}

// Slab-major state view: [numSlabs][nodes][32] for 100% coalesced 256-byte warp loads + per-slab independent parity!
struct WaveDeviceView {
    int32_t nodes;
    int32_t nWords;
    int32_t stimulus;
    int32_t numSlabs;
    int32_t totalLanes;

    double* phase;
    double* out[2];
    int32_t* sleepState;          // -1 = unmaterialized, -2 = awake, >= 0 = sleeping since tick
    uint32_t* actMask[2];         // [numSlabs][nodes]
    uint32_t* actBits[2];         // [numSlabs][nWords]

    int32_t* slabSlotCount;       // [numSlabs]
    uint32_t* slabLiveMask;       // [numSlabs]
    int32_t* slabParity;          // [numSlabs]: independent 0 or 1 per slab!

    int32_t* lanePat;
    int32_t* laneOrigCh;
    int32_t* laneTick;
    int32_t* laneTarget;
    int32_t* laneDone;
    int32_t* laneActCnt;
    int32_t* laneAwakeCnt;
    double* laneSharedPhase;

    const double* allDrives;
    const int64_t* patDriveOffset;

    int32_t* invalidFlag;
    uint64_t* telemetry;          // [4]: skippedSteps, sparseSteps, denseSlabSteps, reserved
};

__device__ __forceinline__ void dev_eval_neuron(
        const WaveDeviceView& wv, const DeviceScorerView& sc,
        int32_t slab, int32_t slot, int32_t dst, int32_t tick, double shPh, double u,
        int32_t patIdx, int32_t origC, int32_t candIdx,
        double& outVal, bool& isAwakeNonStim) {
    const double halfPi = __longlong_as_double((long long)HALF_PI_BITS);
    size_t pi = ((size_t)slab * (size_t)wv.nodes + (size_t)dst) * 32ULL + (size_t)slot;
    int32_t ss = wv.sleepState[pi];
    bool scoring = (tick >= sc.warmup);
    outVal = 0.0;

    if (ss == -1) {
        if (u == 0.0) { isAwakeNonStim = false; return; }
        wv.sleepState[pi] = -2;
        double a = dev_advance(shPh, u, wv.invalidFlag);
        wv.phase[pi] = a;
        double v = (fabs(a) <= halfPi && u > 0.0) ? u : 0.0;
        outVal = v;
        isAwakeNonStim = (dst != wv.stimulus);
        if (scoring && candIdx >= 0) dev_score_candidate(sc, patIdx, origC, candIdx, tick, v);
    } else if (u == 0.0) {
        if (ss == -2) {
            wv.sleepState[pi] = tick;
            if (scoring && candIdx >= 0) dev_reset_streak(sc, patIdx, origC, candIdx);
        }
        isAwakeNonStim = false;
    } else {
        double prev;
        if (ss >= 0) {
            wv.sleepState[pi] = -2;
            prev = dev_advance_zero(wv.phase[pi], tick - ss);
        } else {
            prev = wv.phase[pi];
        }
        double a = dev_advance(prev, u, wv.invalidFlag);
        wv.phase[pi] = a;
        double v = (fabs(a) <= halfPi && u > 0.0) ? u : 0.0;
        outVal = v;
        isAwakeNonStim = (dst != wv.stimulus);
        if (scoring && candIdx >= 0) dev_score_candidate(sc, patIdx, origC, candIdx, tick, v);
    }
}

// ============================================================================
// 1. O(1) SILENT-TICK FAST-FORWARD KERNEL
// ============================================================================
__global__ void silent_skip_kernel(WaveDeviceView wv, DeviceScorerView sc, int32_t maxStepsPerCall) {
    int32_t gLane = blockIdx.x * blockDim.x + threadIdx.x;
    if (gLane >= wv.numSlabs * 32) return;
    int32_t slab = gLane >> 5;
    int32_t slot = gLane & 31;
    if (slot >= wv.slabSlotCount[slab]) return;
    if (wv.laneDone[gLane]) return;
    if (wv.laneActCnt[gLane] != 0 || wv.laneAwakeCnt[gLane] != 0) return;

    const double halfPi = __longlong_as_double((long long)HALF_PI_BITS);
    int32_t par = wv.slabParity[slab];
    int32_t patIdx = wv.lanePat[gLane];
    int32_t origC = wv.laneOrigCh[gLane];
    int32_t tick = wv.laneTick[gLane];
    int32_t target = wv.laneTarget[gLane];
    double shPh = wv.laneSharedPhase[gLane];
    int64_t drvBase = wv.patDriveOffset[patIdx];
    int32_t stim = wv.stimulus;
    int32_t stimCand = sc.origToCand[(size_t)patIdx * (size_t)wv.nodes + (size_t)stim];
    size_t stimPi = ((size_t)slab * (size_t)wv.nodes + (size_t)stim) * 32ULL + (size_t)slot;

    int32_t stepsLimit = (maxStepsPerCall > 0) ? min(target - tick, maxStepsPerCall) : (target - tick);
    int32_t skipped = 0;

    while (skipped < stepsLimit) {
        double u = wv.allDrives[drvBase + (int64_t)tick * CHANNELS + origC];
        int32_t ss = wv.sleepState[stimPi];
        double v = 0.0;
        bool scoring = (tick >= sc.warmup);

        if (ss == -1) {
            if (u != 0.0) {
                wv.sleepState[stimPi] = -2;
                double a = dev_advance(shPh, u, wv.invalidFlag);
                wv.phase[stimPi] = a;
                v = (fabs(a) <= halfPi && u > 0.0) ? u : 0.0;
                if (scoring && stimCand >= 0) dev_score_candidate(sc, patIdx, origC, stimCand, tick, v);
            }
        } else if (u == 0.0) {
            if (ss == -2) {
                wv.sleepState[stimPi] = tick;
                if (scoring && stimCand >= 0) dev_reset_streak(sc, patIdx, origC, stimCand);
            }
        } else {
            double prev = (ss >= 0) ? dev_advance_zero(wv.phase[stimPi], tick - ss) : wv.phase[stimPi];
            wv.sleepState[stimPi] = -2;
            double a = dev_advance(prev, u, wv.invalidFlag);
            wv.phase[stimPi] = a;
            v = (fabs(a) <= halfPi && u > 0.0) ? u : 0.0;
            if (scoring && stimCand >= 0) dev_score_candidate(sc, patIdx, origC, stimCand, tick, v);
        }

        shPh = dev_advance(shPh, 0.0, wv.invalidFlag);
        tick++;
        skipped++;

        if (v > 0.0) {
            wv.out[par][stimPi] = v;
            atomicOr(&wv.actMask[par][(size_t)slab * (size_t)wv.nodes + (size_t)stim], 1u << slot);
            atomicOr(&wv.actBits[par][(size_t)slab * (size_t)wv.nWords + (size_t)(stim >> 5)], 1u << (stim & 31));
            wv.laneActCnt[gLane] = 1;
            break;
        }
    }

    wv.laneTick[gLane] = tick;
    wv.laneSharedPhase[gLane] = shPh;
    if (tick >= target) {
        wv.laneDone[gLane] = 1;
        atomicAnd(&wv.slabLiveMask[slab], ~(1u << slot));
    }
    if (skipped > 0) atomicAdd((unsigned long long*)&wv.telemetry[0], (unsigned long long)skipped);
}

// ============================================================================
// 2. GPU BULK-SLEEP KERNEL
// ============================================================================
__global__ void bulk_sleep_nodes_kernel(WaveDeviceView wv, DeviceScorerView sc,
                                        const int32_t* bulkLanes, int32_t numBulk) {
    int32_t bi = blockIdx.y;
    if (bi >= numBulk) return;
    int32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= wv.nodes || node == wv.stimulus) return;

    int32_t gLane = bulkLanes[bi];
    int32_t slab = gLane >> 5;
    int32_t slot = gLane & 31;
    size_t pi = ((size_t)slab * (size_t)wv.nodes + (size_t)node) * 32ULL + (size_t)slot;
    if (wv.sleepState[pi] == -2) {
        int32_t tick = wv.laneTick[gLane];
        wv.sleepState[pi] = tick;
        if (tick >= sc.warmup) {
            int32_t patIdx = wv.lanePat[gLane];
            int32_t ci = sc.origToCand[(size_t)patIdx * (size_t)wv.nodes + (size_t)node];
            if (ci >= 0) dev_reset_streak(sc, patIdx, wv.laneOrigCh[gLane], ci);
        }
    }
}

__global__ void bulk_sleep_finish_kernel(WaveDeviceView wv, const int32_t* bulkLanes, int32_t numBulk) {
    int32_t bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= numBulk) return;
    wv.laneAwakeCnt[bulkLanes[bi]] = 0;
}

// ============================================================================
// 3. GPU EXACT-ORDER SPARSE BURST KERNELS (17 KB SMEM Active Bitset!)
// ============================================================================
struct SparseWorkspaceDevice {
    int32_t maxSlots;
    int32_t* laneList;
    int32_t* actList[2];
    int32_t* awakeList[2];
    int32_t* actCnt;
    int32_t* awakeCnt;
    int32_t* evalList;
    double* evalOut;
    int32_t* touchStamp;
    int32_t* evalStamp;
    int32_t* curStamp;
};

__global__ void sparse_extract_kernel(WaveDeviceView wv, SparseWorkspaceDevice sp, int32_t numSlots) {
    int32_t si = blockIdx.x;
    if (si >= numSlots) return;
    int32_t gLane = sp.laneList[si];
    int32_t slab = gLane >> 5;
    int32_t slot = gLane & 31;
    int32_t par = wv.slabParity[slab];
    uint32_t bit = 1u << slot;
    int32_t N = wv.nodes;

    __shared__ int32_t s_actCnt, s_awCnt;
    if (threadIdx.x == 0) { s_actCnt = 0; s_awCnt = 0; }
    __syncthreads();

    int32_t* myAct = sp.actList[0] + (size_t)si * SPARSE_MAX_ACT;
    int32_t* myAw = sp.awakeList[0] + (size_t)si * SPARSE_MAX_AWAKE;
    const uint32_t* maskArr = wv.actMask[par] + (size_t)slab * (size_t)N;
    const double* outArr = wv.out[par] + (size_t)slab * (size_t)N * 32ULL;
    const int32_t* slpArr = wv.sleepState + (size_t)slab * (size_t)N * 32ULL;

    for (int32_t n = threadIdx.x; n < N; n += blockDim.x) {
        if (maskArr[n] & bit) {
            if (outArr[(size_t)n * 32ULL + (size_t)slot] != 0.0) {
                int32_t pos = atomicAdd(&s_actCnt, 1);
                if (pos < SPARSE_MAX_ACT) myAct[pos] = n;
            }
        }
        if (n != wv.stimulus && slpArr[(size_t)n * 32ULL + (size_t)slot] == -2) {
            int32_t pos = atomicAdd(&s_awCnt, 1);
            if (pos < SPARSE_MAX_AWAKE) myAw[pos] = n;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { sp.actCnt[si] = s_actCnt; sp.awakeCnt[si] = s_awCnt; }
}

__global__ void sparse_burst_kernel(
        WaveDeviceView wv, DeviceScorerView sc, SparseWorkspaceDevice sp,
        int32_t numSlots, int32_t maxBurstSteps, int32_t packedMode,
        const int32_t* __restrict__ outRow, const int32_t* __restrict__ outDst,
        const int32_t* __restrict__ origToWarp,
        const int32_t* __restrict__ sortedRow, const int32_t* __restrict__ sortedPre,
        const uint16_t* __restrict__ sortedWidLo, const uint32_t* __restrict__ sortedWidHi2,
        const double* __restrict__ globalDict,
        const int32_t* __restrict__ row, const int32_t* __restrict__ pre,
        const double* __restrict__ weights) {
    extern __shared__ uint32_t s_actBits[]; // [nWords]
    int32_t si = blockIdx.x;
    if (si >= numSlots) return;

    int32_t gLane = sp.laneList[si];
    int32_t slab = gLane >> 5;
    int32_t slot = gLane & 31;
    int32_t par = wv.slabParity[slab];
    uint32_t bit = 1u << slot;
    uint32_t invBit = ~bit;
    int32_t N = wv.nodes;
    int32_t nWords = wv.nWords;
    int32_t stim = wv.stimulus;
    int32_t patIdx = wv.lanePat[gLane];
    int32_t origC = wv.laneOrigCh[gLane];
    int32_t target = wv.laneTarget[gLane];
    int64_t drvBase = wv.patDriveOffset[patIdx];

    int32_t* myEvalList = sp.evalList + (size_t)si * (size_t)N;
    double* myEvalOut = sp.evalOut + (size_t)si * (size_t)N;
    int32_t* myTouchStamp = sp.touchStamp + (size_t)si * (size_t)N;
    int32_t* myEvalStamp = sp.evalStamp + (size_t)si * (size_t)N;
    double* outArr = wv.out[par] + (size_t)slab * (size_t)N * 32ULL;
    uint32_t* maskArr = wv.actMask[par] + (size_t)slab * (size_t)N;

    __shared__ int32_t s_tick, s_actCnt, s_awCnt, s_evalCnt, s_nextActCnt, s_nextAwCnt, s_stamp, s_curBuf, s_stepsRun;
    __shared__ double s_shPh;

    if (threadIdx.x == 0) {
        s_tick = wv.laneTick[gLane];
        s_shPh = wv.laneSharedPhase[gLane];
        s_actCnt = sp.actCnt[si];
        s_awCnt = sp.awakeCnt[si];
        s_stamp = sp.curStamp[si];
        s_curBuf = 0;
        s_stepsRun = 0;
    }
    __syncthreads();

    while (s_stepsRun < maxBurstSteps && s_tick < target &&
           s_actCnt > 0 && s_actCnt <= SPARSE_ACT_LIMIT && s_awCnt <= SPARSE_AWAKE_LIMIT) {
        int32_t curBuf = s_curBuf, nxtBuf = 1 - curBuf;
        int32_t* curAct = sp.actList[curBuf] + (size_t)si * SPARSE_MAX_ACT;
        int32_t* curAw = sp.awakeList[curBuf] + (size_t)si * SPARSE_MAX_AWAKE;
        int32_t* nxtAct = sp.actList[nxtBuf] + (size_t)si * SPARSE_MAX_ACT;
        int32_t* nxtAw = sp.awakeList[nxtBuf] + (size_t)si * SPARSE_MAX_AWAKE;

        for (int32_t w = threadIdx.x; w < nWords; w += blockDim.x) s_actBits[w] = 0u;
        if (threadIdx.x == 0) {
            int32_t st = s_stamp + 1;
            if (st >= 2000000000) st = 1;
            s_stamp = st;
            myEvalList[0] = stim;
            myEvalStamp[stim] = st;
            s_evalCnt = 1;
            s_nextActCnt = 0;
            s_nextAwCnt = 0;
        }
        __syncthreads();
        if (s_stamp == 1) {
            for (int32_t n = threadIdx.x; n < N; n += blockDim.x) {
                myTouchStamp[n] = 0;
                myEvalStamp[n] = (n == stim) ? 1 : 0;
            }
            __syncthreads();
        }

        int32_t actCnt = s_actCnt, awCnt = s_awCnt, stamp = s_stamp;
        for (int32_t i = threadIdx.x; i < actCnt; i += blockDim.x) {
            int32_t src = curAct[i];
            atomicOr(&s_actBits[src >> 5], 1u << (src & 31));
        }
        __syncthreads();

        for (int32_t i = 0; i < actCnt; i++) {
            int32_t src = curAct[i];
            for (int32_t e = outRow[src] + threadIdx.x; e < outRow[src + 1]; e += blockDim.x) {
                int32_t dst = outDst[e];
                myTouchStamp[dst] = stamp;
                if (atomicExch(&myEvalStamp[dst], stamp) != stamp) {
                    int32_t pos = atomicAdd(&s_evalCnt, 1);
                    myEvalList[pos] = dst;
                }
            }
        }
        for (int32_t i = threadIdx.x; i < awCnt; i += blockDim.x) {
            int32_t dst = curAw[i];
            if (atomicExch(&myEvalStamp[dst], stamp) != stamp) {
                int32_t pos = atomicAdd(&s_evalCnt, 1);
                myEvalList[pos] = dst;
            }
        }
        __syncthreads();

        int32_t evalCnt = s_evalCnt, tick = s_tick;
        double shPh = s_shPh;
        double drvStim = wv.allDrives[drvBase + (int64_t)tick * CHANNELS + origC];

        for (int32_t idx = threadIdx.x; idx < evalCnt; idx += blockDim.x) {
            int32_t dst = myEvalList[idx];
            double sum = 0.0;
            if (myTouchStamp[dst] == stamp) {
                if (packedMode) {
                    int32_t wIdx = origToWarp[dst];
                    for (int32_t k = sortedRow[wIdx]; k < sortedRow[wIdx + 1]; k++) {
                        int32_t src = sortedPre[k];
                        if ((s_actBits[src >> 5] >> (src & 31)) & 1u) {
                            double w = __ldg(&globalDict[dev_read_wid18(sortedWidLo, sortedWidHi2, (size_t)k)]);
                            double o = outArr[(size_t)src * 32ULL + (size_t)slot];
                            sum = __dadd_rn(sum, __dmul_rn(w, o));
                        }
                    }
                } else {
                    for (int32_t k = row[dst]; k < row[dst + 1]; k++) {
                        int32_t src = pre[k];
                        if ((s_actBits[src >> 5] >> (src & 31)) & 1u) {
                            double o = outArr[(size_t)src * 32ULL + (size_t)slot];
                            sum = __dadd_rn(sum, __dmul_rn(weights[k], o));
                        }
                    }
                }
            }
            double u = __dadd_rn((dst == stim) ? drvStim : 0.0, __dmul_rn(0.4, sum));
            int32_t candIdx = sc.origToCand[(size_t)patIdx * (size_t)N + (size_t)dst];
            double v = 0.0;
            bool awakeNonStim = false;
            dev_eval_neuron(wv, sc, slab, slot, dst, tick, shPh, u, patIdx, origC, candIdx, v, awakeNonStim);
            myEvalOut[idx] = v;
            if (awakeNonStim) {
                int32_t pos = atomicAdd(&s_nextAwCnt, 1);
                if (pos < SPARSE_MAX_AWAKE) nxtAw[pos] = dst;
            }
        }
        __syncthreads();

        for (int32_t i = threadIdx.x; i < actCnt; i += blockDim.x) {
            int32_t src = curAct[i];
            outArr[(size_t)src * 32ULL + (size_t)slot] = 0.0;
            atomicAnd(&maskArr[src], invBit);
        }
        __syncthreads();

        for (int32_t idx = threadIdx.x; idx < evalCnt; idx += blockDim.x) {
            double v = myEvalOut[idx];
            if (v != 0.0) {
                int32_t dst = myEvalList[idx];
                outArr[(size_t)dst * 32ULL + (size_t)slot] = v;
                atomicOr(&maskArr[dst], bit);
                int32_t pos = atomicAdd(&s_nextActCnt, 1);
                if (pos < SPARSE_MAX_ACT) nxtAct[pos] = dst;
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            s_shPh = dev_advance(s_shPh, 0.0, wv.invalidFlag);
            s_tick++;
            s_stepsRun++;
            s_actCnt = s_nextActCnt;
            s_awCnt = s_nextAwCnt;
            s_curBuf = nxtBuf;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        wv.laneTick[gLane] = s_tick;
        wv.laneSharedPhase[gLane] = s_shPh;
        wv.laneActCnt[gLane] = s_actCnt;
        wv.laneAwakeCnt[gLane] = s_awCnt;
        sp.curStamp[si] = s_stamp;
        if (s_tick >= target) {
            wv.laneDone[gLane] = 1;
            atomicAnd(&wv.slabLiveMask[slab], invBit);
        }
        if (s_stepsRun > 0) atomicAdd((unsigned long long*)&wv.telemetry[1], (unsigned long long)s_stepsRun);
    }
}

__global__ void rebuild_act_bits_kernel(WaveDeviceView wv) {
    int32_t slab = blockIdx.y;
    if (slab >= wv.numSlabs) return;
    int32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= wv.nWords) return;

    int32_t par = wv.slabParity[slab];
    uint32_t live = wv.slabLiveMask[slab];
    const uint32_t* maskArr = wv.actMask[par] + (size_t)slab * (size_t)wv.nodes;
    int32_t base = w << 5;
    int32_t lim = min(base + 32, wv.nodes);
    uint32_t bits = 0u;
    for (int32_t n = base; n < lim; n++) {
        if (maskArr[n] & live) bits |= (1u << (n - base));
    }
    wv.actBits[par][(size_t)slab * (size_t)wv.nWords + (size_t)w] = bits;
}

// ============================================================================
// 4. GPU DYNAMIC SLAB COMPACTION KERNEL (moves active slots into freed slots!)
// ============================================================================
struct SlotMove {
    int32_t srcSlab, srcSlot;
    int32_t dstSlab, dstSlot;
};

__global__ void compact_slab_slots_kernel(WaveDeviceView wv, const SlotMove* moves, int32_t numMoves) {
    int32_t mi = blockIdx.y;
    if (mi >= numMoves) return;
    int32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= wv.nodes) return;

    SlotMove mv = moves[mi];
    int32_t sp = wv.slabParity[mv.srcSlab];
    int32_t dp = wv.slabParity[mv.dstSlab];
    int32_t N = wv.nodes;

    size_t sNode = (size_t)mv.srcSlab * (size_t)N + (size_t)n;
    size_t dNode = (size_t)mv.dstSlab * (size_t)N + (size_t)n;
    size_t sPi = sNode * 32ULL + (size_t)mv.srcSlot;
    size_t dPi = dNode * 32ULL + (size_t)mv.dstSlot;

    wv.phase[dPi] = wv.phase[sPi];
    wv.sleepState[dPi] = wv.sleepState[sPi];
    double v = wv.out[sp][sPi];
    wv.out[dp][dPi] = v;
    wv.out[1 - dp][dPi] = 0.0;
    wv.out[sp][sPi] = 0.0;
    wv.out[1 - sp][sPi] = 0.0;

    uint32_t dBit = 1u << mv.dstSlot;
    uint32_t sBit = 1u << mv.srcSlot;
    if (v != 0.0) atomicOr(&wv.actMask[dp][dNode], dBit);
    else atomicAnd(&wv.actMask[dp][dNode], ~dBit);
    atomicAnd(&wv.actMask[1 - dp][dNode], ~dBit);
    atomicAnd(&wv.actMask[sp][sNode], ~sBit);
    atomicAnd(&wv.actMask[1 - sp][sNode], ~sBit);
}

// ============================================================================
// 5. ADAPTIVE hotCsr PROJECTION KERNELS ON GPU
// ============================================================================
__global__ void prepare_active_slabs_kernel(
        WaveDeviceView wv, const int32_t* __restrict__ activeSlabs, int32_t numActive,
        int32_t enableHot, int32_t countSparse,
        const uint32_t* __restrict__ hotBits, uint32_t* __restrict__ winActBits,
        const int32_t* __restrict__ hotValid, int32_t* __restrict__ hotMissFlag) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t stride = gridDim.x * blockDim.x;
    int32_t nWords = wv.nWords;

    if (countSparse) {
        for (int32_t idx = tid; idx < numActive * 32; idx += stride) {
            int32_t s = activeSlabs[idx >> 5];
            int32_t gl = (s << 5) + (idx & 31);
            if (!wv.laneDone[gl]) {
                wv.laneActCnt[gl] = 0;
                wv.laneAwakeCnt[gl] = 0;
            }
        }
    }
    int32_t totW = numActive * nWords;
    for (int32_t idx = tid; idx < totW; idx += stride) {
        int32_t ai = idx / nWords;
        int32_t w = idx - ai * nWords;
        int32_t s = activeSlabs[ai];
        int32_t nxtP = 1 - wv.slabParity[s];
        wv.actBits[nxtP][(size_t)s * (size_t)nWords + (size_t)w] = 0u;
    }

    if (!enableHot) return;
    int32_t hValid = *hotValid;
    int32_t localMiss = 0;
    for (int32_t w = tid; w < nWords; w += stride) {
        uint32_t u = 0u;
        for (int32_t ai = 0; ai < numActive; ai++) {
            int32_t s = activeSlabs[ai];
            int32_t curP = wv.slabParity[s];
            u |= wv.actBits[curP][(size_t)s * (size_t)nWords + (size_t)w];
        }
        if (u != 0u) {
            winActBits[w] |= u;
            if (hValid && (u & ~hotBits[w]) != 0u) localMiss = 1;
        }
    }
    if (localMiss) atomicExch(hotMissFlag, 1);
}

__global__ void finalize_hot_decision_kernel(
        int32_t enableHot, const int32_t* __restrict__ hotValid,
        int32_t* __restrict__ hotMissFlag, int32_t* __restrict__ useHot,
        uint64_t* __restrict__ hotStats) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (!enableHot || *hotValid == 0) { *useHot = 0; *hotMissFlag = 0; return; }
    if (*hotMissFlag == 0) { *useHot = 1; hotStats[0]++; }
    else { *useHot = 0; hotStats[1]++; *hotMissFlag = 0; }
}

__global__ void hot_count_csr_kernel(
        int32_t nodes, const int32_t* __restrict__ sortedRow, const int32_t* __restrict__ sortedPre,
        const uint32_t* __restrict__ hotBits, int32_t* __restrict__ hotNodeCounts) {
    int32_t lane = threadIdx.x & 31;
    int32_t wIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wIdx >= nodes) return;

    int32_t k0 = sortedRow[wIdx], k1 = sortedRow[wIdx + 1];
    int32_t cnt = 0;
    for (int32_t k = k0 + lane; k < k1; k += 32) {
        int32_t src = sortedPre[k];
        if ((hotBits[src >> 5] >> (src & 31)) & 1u) cnt++;
    }
    for (int offset = 16; offset > 0; offset >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, offset);
    if (lane == 0) hotNodeCounts[wIdx] = cnt;
}

__global__ void hot_compact_csr_kernel(
        int32_t nodes, const int32_t* __restrict__ sortedRow, const int32_t* __restrict__ sortedPre,
        const uint16_t* __restrict__ sortedWidLo, const uint32_t* __restrict__ sortedWidHi2,
        const uint32_t* __restrict__ hotBits, const int32_t* __restrict__ hotRow,
        int32_t* __restrict__ hotPre, uint16_t* __restrict__ hotWidLo, uint32_t* __restrict__ hotWidHi2) {
    int32_t lane = threadIdx.x & 31;
    int32_t wIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (wIdx >= nodes) return;

    int32_t k0 = sortedRow[wIdx], k1 = sortedRow[wIdx + 1];
    int32_t outPos = hotRow[wIdx];
    for (int32_t k = k0; k < k1; k += 32) {
        int32_t idx = k + lane;
        int32_t src = (idx < k1) ? sortedPre[idx] : 0;
        bool keep = (idx < k1) && ((hotBits[src >> 5] >> (src & 31)) & 1u);
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (mask) {
            int32_t rank = __popc(mask & ((1u << lane) - 1u));
            if (keep) {
                size_t dstIdx = (size_t)(outPos + rank);
                hotPre[dstIdx] = src;
                hotWidLo[dstIdx] = sortedWidLo[idx];
                uint32_t hi = (sortedWidHi2[(size_t)idx >> 4] >> ((idx & 15) * 2)) & 3u;
                if (hi) atomicOr(&hotWidHi2[dstIdx >> 4], hi << ((dstIdx & 15) * 2));
            }
            outPos += __popc(mask);
        }
    }
}

// ============================================================================
// 6. HIGH-SPEED CONTIGUOUS COMPACT-WEIGHT CSR-SLAB DENSE KERNEL (fuseK = 1, 2!)
//    - ZERO chunk fragmentation (1 contiguous row per dst, 109 avg edges!)
//    - Parallel warp preload of BOTH exact float64 weight AND 32-lane actMask!
//    - 100% coalesced 256-byte curOut loads, 17 KB SMEM active bitset!
//    - L2-friendly gridDim=(blocksPerGroup, numGroups) -> 1 slab group at a time!
// ============================================================================
template <int FUSE_K>
__global__ void dense_step_csr_slab_kernel(
        WaveDeviceView wv, DeviceScorerView sc,
        const int32_t* __restrict__ activeSlabs, int32_t numActive, int32_t countSparse,
        const int32_t* __restrict__ dstByDegDesc,
        const int32_t* __restrict__ fullRow, const int32_t* __restrict__ fullPre,
        const uint16_t* __restrict__ fullWidLo, const uint32_t* __restrict__ fullWidHi2,
        const int32_t* __restrict__ hotRow, const int32_t* __restrict__ hotPre,
        const uint16_t* __restrict__ hotWidLo, const uint32_t* __restrict__ hotWidHi2,
        const int32_t* __restrict__ useHotPtr,
        const double* __restrict__ globalDict) {
    extern __shared__ uint32_t s_actBits[]; // [nWords]

    const int32_t tid = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warpInBlock = tid >> 5;
    const int32_t warpsPerBlock = blockDim.x >> 5;

    const int32_t gBase = blockIdx.y * FUSE_K;
    const int32_t kCount = min(FUSE_K, numActive - gBase);
    if (kCount <= 0) return;

    const int32_t N = wv.nodes;
    const int32_t nWords = wv.nWords;
    const int32_t stim = wv.stimulus;
    const uint32_t laneBit = 1u << lane;

    int32_t slabIds[FUSE_K];
    int32_t curPs[FUSE_K], nxtPs[FUSE_K];
    uint32_t liveMasks[FUSE_K];
    int32_t slotCounts[FUSE_K];
    int32_t gLanes[FUSE_K], patIdxs[FUSE_K], origCs[FUSE_K], ticks[FUSE_K];
    double shPhs[FUSE_K], stimDrvs[FUSE_K];
    const uint32_t* curActMasks[FUSE_K];
    const double* curOuts[FUSE_K];
    int32_t localAct[FUSE_K], localAw[FUSE_K];

    #pragma unroll
    for (int j = 0; j < FUSE_K; j++) {
        localAct[j] = 0;
        localAw[j] = 0;
        if (j < kCount) {
            int32_t s = activeSlabs[gBase + j];
            slabIds[j] = s;
            int32_t cp = wv.slabParity[s];
            curPs[j] = cp;
            nxtPs[j] = 1 - cp;
            liveMasks[j] = wv.slabLiveMask[s];
            slotCounts[j] = wv.slabSlotCount[s];
            curActMasks[j] = wv.actMask[cp] + (size_t)s * (size_t)N;
            curOuts[j] = wv.out[cp] + (size_t)s * (size_t)N * 32ULL;
            int32_t gl = (s << 5) + lane;
            gLanes[j] = gl;
            if (lane < slotCounts[j]) {
                int32_t p = wv.lanePat[gl];
                int32_t oc = wv.laneOrigCh[gl];
                int32_t tk = wv.laneTick[gl];
                patIdxs[j] = p; origCs[j] = oc; ticks[j] = tk;
                shPhs[j] = wv.laneSharedPhase[gl];
                stimDrvs[j] = (liveMasks[j] & laneBit)
                                  ? wv.allDrives[wv.patDriveOffset[p] + (int64_t)tk * CHANNELS + oc]
                                  : 0.0;
            } else {
                patIdxs[j] = 0; origCs[j] = 0; ticks[j] = 0; shPhs[j] = 0.0; stimDrvs[j] = 0.0;
            }
        } else {
            slabIds[j] = 0; curPs[j] = 0; nxtPs[j] = 1; liveMasks[j] = 0u; slotCounts[j] = 0;
            gLanes[j] = 0; patIdxs[j] = 0; origCs[j] = 0; ticks[j] = 0; shPhs[j] = 0.0; stimDrvs[j] = 0.0;
            curActMasks[j] = nullptr; curOuts[j] = nullptr;
        }
    }

    // Cooperative load of union active bits (17.3 KB) into Shared Memory!
    for (int32_t w = tid; w < nWords; w += blockDim.x) {
        uint32_t bits = 0u;
        #pragma unroll
        for (int j = 0; j < FUSE_K; j++) {
            if (j < kCount) {
                bits |= wv.actBits[curPs[j]][(size_t)slabIds[j] * (size_t)nWords + (size_t)w];
            }
        }
        s_actBits[w] = bits;
    }
    __syncthreads();

    const bool useHot = (useHotPtr && (*useHotPtr != 0) && hotPre != nullptr);
    const int32_t* __restrict__ rowArr = useHot ? hotRow : fullRow;
    const int32_t* __restrict__ preArr = useHot ? hotPre : fullPre;
    const uint16_t* __restrict__ widLoArr = useHot ? hotWidLo : fullWidLo;
    const uint32_t* __restrict__ widHi2Arr = useHot ? hotWidHi2 : fullWidHi2;

    const int32_t warpStart = blockIdx.x * warpsPerBlock + warpInBlock;
    const int32_t warpStride = gridDim.x * warpsPerBlock;

    for (int32_t wIdx = warpStart; wIdx < N; wIdx += warpStride) {
        const int32_t dst = dstByDegDesc[wIdx];
        const int32_t k0 = rowArr[wIdx];
        const int32_t k1 = rowArr[wIdx + 1];

        double sums[FUSE_K];
        #pragma unroll
        for (int j = 0; j < FUSE_K; j++) sums[j] = 0.0;

        for (int32_t k = k0; k < k1; k += 32) {
            int32_t idx = k + lane;
            int32_t src_me = (idx < k1) ? preArr[idx] : 0;
            bool act = (idx < k1) && ((s_actBits[src_me >> 5] >> (src_me & 31)) & 1u);
            uint32_t hit = __ballot_sync(0xffffffffu, act);
            if (!hit) continue;

            // Preload exact float64 weight AND slab active masks in parallel across all 32 threads!
            double w_me = 0.0;
            uint32_t m_me[FUSE_K];
            uint32_t anyM = 0u;
            #pragma unroll
            for (int j = 0; j < FUSE_K; j++) m_me[j] = 0u;
            if (act) {
                uint32_t wid = dev_read_wid18(widLoArr, widHi2Arr, (size_t)idx);
                w_me = __ldg(&globalDict[wid]);
                #pragma unroll
                for (int j = 0; j < FUSE_K; j++) {
                    if (j < kCount) {
                        uint32_t mj = __ldg(&curActMasks[j][src_me]) & liveMasks[j];
                        m_me[j] = mj;
                        anyM |= mj;
                    }
                }
            }
            hit = __ballot_sync(0xffffffffu, anyM != 0u);
            while (hit) {
                int32_t pos = __ffs(hit) - 1;
                hit &= hit - 1;
                int32_t src = __shfl_sync(0xffffffffu, src_me, pos);
                double w = __shfl_sync(0xffffffffu, w_me, pos);
                #pragma unroll
                for (int j = 0; j < FUSE_K; j++) {
                    if (j < kCount) {
                        uint32_t m = __shfl_sync(0xffffffffu, m_me[j], pos);
                        if (m & laneBit) {
                            double o = __ldg(&curOuts[j][(size_t)src * 32ULL + (size_t)lane]);
                            sums[j] = __dadd_rn(sums[j], __dmul_rn(w, o));
                        }
                    }
                }
            }
        }

        // Fused neuron update + sleep/wake + scoring + next active masks
        #pragma unroll
        for (int j = 0; j < FUSE_K; j++) {
            if (j < kCount) {
                int32_t s = slabIds[j];
                int32_t cp = curPs[j], np = nxtPs[j];
                size_t nodeOff = (size_t)s * (size_t)N + (size_t)dst;
                size_t pi = nodeOff * 32ULL + (size_t)lane;
                uint32_t staleMask = wv.actMask[np][nodeOff];
                bool nextNz = false;

                if (lane < slotCounts[j]) {
                    if (liveMasks[j] & laneBit) {
                        double u = (sums[j] == 0.0 && dst != stim)
                                       ? 0.0
                                       : __dadd_rn((dst == stim) ? stimDrvs[j] : 0.0, __dmul_rn(0.4, sums[j]));
                        int32_t ss = wv.sleepState[pi];
                        double v = 0.0;
                        bool awakeNonStim = false;
                        if (u != 0.0 || ss == -2) {
                            int32_t candIdx = sc.origToCand[(size_t)patIdxs[j] * (size_t)N + (size_t)dst];
                            dev_eval_neuron(wv, sc, s, lane, dst, ticks[j], shPhs[j], u,
                                            patIdxs[j], origCs[j], candIdx, v, awakeNonStim);
                        }
                        if (v != 0.0) {
                            wv.out[np][pi] = v;
                            nextNz = true;
                            if (countSparse) localAct[j]++;
                        } else if (staleMask & laneBit) {
                            wv.out[np][pi] = 0.0;
                        }
                        if (countSparse && awakeNonStim) localAw[j]++;
                    } else {
                        uint32_t curM = wv.actMask[cp][nodeOff];
                        if (curM & laneBit) {
                            double oldv = wv.out[cp][pi];
                            wv.out[np][pi] = oldv;
                            nextNz = (oldv != 0.0);
                        } else if (staleMask & laneBit) {
                            wv.out[np][pi] = 0.0;
                        }
                    }
                }

                uint32_t activeAll = __ballot_sync(0xffffffffu, nextNz);
                uint32_t activeLive = activeAll & liveMasks[j];
                if (lane == 0) {
                    wv.actMask[np][nodeOff] = activeAll;
                    if (activeLive != 0u) {
                        atomicOr(&wv.actBits[np][(size_t)s * (size_t)nWords + (size_t)(dst >> 5)], 1u << (dst & 31));
                    }
                }
            }
        }
    }

    if (countSparse) {
        #pragma unroll
        for (int j = 0; j < FUSE_K; j++) {
            if (j < kCount && lane < slotCounts[j] && (liveMasks[j] & laneBit)) {
                if (localAct[j] > 0) atomicAdd(&wv.laneActCnt[gLanes[j]], localAct[j]);
                if (localAw[j] > 0) atomicAdd(&wv.laneAwakeCnt[gLanes[j]], localAw[j]);
            }
        }
    }
}

// ============================================================================
// 7. OPTIONAL A/B KERNEL: 4-BYTE PACKED-TILE PUSH (64 nodes/tile)
// ============================================================================
__global__ void dense_step_packed_tile_kernel(
        WaveDeviceView wv, DeviceScorerView sc,
        const int32_t* __restrict__ activeSlabs, int32_t numActive, int32_t countSparse,
        int32_t numTiles,
        const int32_t* __restrict__ tileFirst, const int32_t* __restrict__ tileCount,
        const int32_t* __restrict__ tileSrcStart, const int32_t* __restrict__ tileSrcs,
        const int32_t* __restrict__ tileEdgePtr, const uint32_t* __restrict__ tileEdgePack,
        const double* __restrict__ globalDict) {
    __shared__ double s_sum[2][GPU_TILE_SIZE * 32];
    const int32_t lane = threadIdx.x & 31;
    const int32_t warpInBlock = threadIdx.x >> 5;
    const int32_t tileId = blockIdx.x * 2 + warpInBlock;
    if (tileId >= numTiles || blockIdx.y >= numActive) return;

    const int32_t slab = activeSlabs[blockIdx.y];
    const int32_t cp = wv.slabParity[slab];
    const int32_t np = 1 - cp;
    const int32_t N = wv.nodes;
    const int32_t nWords = wv.nWords;
    const int32_t stim = wv.stimulus;
    const uint32_t liveMask = wv.slabLiveMask[slab];
    const int32_t slotCount = wv.slabSlotCount[slab];
    const uint32_t laneBit = 1u << lane;
    const int32_t gLane = (slab << 5) + lane;

    int32_t patIdx = 0, origC = 0, tick = 0;
    double shPh = 0.0, stimDrv = 0.0;
    if (lane < slotCount) {
        patIdx = wv.lanePat[gLane];
        origC = wv.laneOrigCh[gLane];
        tick = wv.laneTick[gLane];
        shPh = wv.laneSharedPhase[gLane];
        if (liveMask & laneBit) {
            stimDrv = wv.allDrives[wv.patDriveOffset[patIdx] + (int64_t)tick * CHANNELS + origC];
        }
    }

    const int32_t first = tileFirst[tileId];
    const int32_t count = tileCount[tileId];
    double* mySum = s_sum[warpInBlock];
    bool anyPushed = false;
    const uint32_t* curActMask = wv.actMask[cp] + (size_t)slab * (size_t)N;
    const double* curOut = wv.out[cp] + (size_t)slab * (size_t)N * 32ULL;

    for (int32_t si = tileSrcStart[tileId]; si < tileSrcStart[tileId + 1]; si++) {
        int32_t src = tileSrcs[si];
        uint32_t m = __ldg(&curActMask[src]) & liveMask;
        if (!m) continue;
        if (!anyPushed) {
            for (int32_t r = 0; r < count; r++) mySum[r * 32 + lane] = 0.0;
            anyPushed = true;
        }
        double o = (m & laneBit) ? __ldg(&curOut[(size_t)src * 32ULL + (size_t)lane]) : 0.0;
        for (int32_t j = tileEdgePtr[si]; j < tileEdgePtr[si + 1]; j++) {
            uint32_t p = tileEdgePack[j];
            int32_t r = (int32_t)(p & GPU_TILE_MASK);
            double w = __ldg(&globalDict[p >> GPU_TILE_BITS]);
            if (m & laneBit) mySum[r * 32 + lane] = __dadd_rn(mySum[r * 32 + lane], __dmul_rn(w, o));
        }
    }

    int32_t localAct = 0, localAw = 0;
    for (int32_t r = 0; r < count; r++) {
        int32_t dst = first + r;
        size_t nodeOff = (size_t)slab * (size_t)N + (size_t)dst;
        size_t pi = nodeOff * 32ULL + (size_t)lane;
        uint32_t staleMask = wv.actMask[np][nodeOff];
        bool nextNz = false;
        if (lane < slotCount) {
            if (liveMask & laneBit) {
                double s = anyPushed ? mySum[r * 32 + lane] : 0.0;
                double u = __dadd_rn((dst == stim) ? stimDrv : 0.0, __dmul_rn(0.4, s));
                int32_t ss = wv.sleepState[pi];
                double v = 0.0;
                bool awakeNonStim = false;
                if (u != 0.0 || ss == -2) {
                    int32_t candIdx = sc.origToCand[(size_t)patIdx * (size_t)N + (size_t)dst];
                    dev_eval_neuron(wv, sc, slab, lane, dst, tick, shPh, u, patIdx, origC, candIdx, v, awakeNonStim);
                }
                if (v != 0.0) { wv.out[np][pi] = v; nextNz = true; if (countSparse) localAct++; }
                else if (staleMask & laneBit) { wv.out[np][pi] = 0.0; }
                if (countSparse && awakeNonStim) localAw++;
            } else {
                uint32_t curM = wv.actMask[cp][nodeOff];
                if (curM & laneBit) {
                    double oldv = wv.out[cp][pi];
                    wv.out[np][pi] = oldv;
                    nextNz = (oldv != 0.0);
                } else if (staleMask & laneBit) { wv.out[np][pi] = 0.0; }
            }
        }
        uint32_t activeAll = __ballot_sync(0xffffffffu, nextNz);
        uint32_t activeLive = activeAll & liveMask;
        if (lane == 0) {
            wv.actMask[np][nodeOff] = activeAll;
            if (activeLive != 0u) atomicOr(&wv.actBits[np][(size_t)slab * (size_t)nWords + (size_t)(dst >> 5)], 1u << (dst & 31));
        }
    }
    if (countSparse && lane < slotCount && (liveMask & laneBit)) {
        if (localAct > 0) atomicAdd(&wv.laneActCnt[gLane], localAct);
        if (localAw > 0) atomicAdd(&wv.laneAwakeCnt[gLane], localAw);
    }
}

// ============================================================================
// 8. UNPACKED FALLBACK DENSE KERNEL (general graphs > 262,144 unique weights)
// ============================================================================
__global__ void dense_step_unpacked_fallback_kernel(
        WaveDeviceView wv, DeviceScorerView sc,
        const int32_t* __restrict__ activeSlabs, int32_t numActive, int32_t countSparse,
        const int32_t* __restrict__ row, const int32_t* __restrict__ pre,
        const double* __restrict__ weights) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warpInBlock = threadIdx.x >> 5;
    const int32_t warpsPerBlock = blockDim.x >> 5;
    if (blockIdx.y >= numActive) return;

    const int32_t slab = activeSlabs[blockIdx.y];
    const int32_t cp = wv.slabParity[slab];
    const int32_t np = 1 - cp;
    const int32_t N = wv.nodes;
    const int32_t nWords = wv.nWords;
    const int32_t stim = wv.stimulus;
    const uint32_t liveMask = wv.slabLiveMask[slab];
    const int32_t slotCount = wv.slabSlotCount[slab];
    const uint32_t laneBit = 1u << lane;
    const int32_t gLane = (slab << 5) + lane;

    int32_t patIdx = 0, origC = 0, tick = 0;
    double shPh = 0.0, stimDrv = 0.0;
    if (lane < slotCount) {
        patIdx = wv.lanePat[gLane]; origC = wv.laneOrigCh[gLane]; tick = wv.laneTick[gLane];
        shPh = wv.laneSharedPhase[gLane];
        if (liveMask & laneBit) stimDrv = wv.allDrives[wv.patDriveOffset[patIdx] + (int64_t)tick * CHANNELS + origC];
    }

    int32_t localAct = 0, localAw = 0;
    for (int32_t dst = blockIdx.x * warpsPerBlock + warpInBlock; dst < N; dst += gridDim.x * warpsPerBlock) {
        double sum = 0.0;
        for (int32_t k = row[dst]; k < row[dst + 1]; k++) {
            int32_t src = pre[k];
            uint32_t m = wv.actMask[cp][(size_t)slab * (size_t)N + (size_t)src] & liveMask;
            if (m & laneBit) {
                double o = wv.out[cp][((size_t)slab * (size_t)N + (size_t)src) * 32ULL + (size_t)lane];
                sum = __dadd_rn(sum, __dmul_rn(weights[k], o));
            }
        }
        size_t nodeOff = (size_t)slab * (size_t)N + (size_t)dst;
        size_t pi = nodeOff * 32ULL + (size_t)lane;
        uint32_t staleMask = wv.actMask[np][nodeOff];
        bool nextNz = false;
        if (lane < slotCount) {
            if (liveMask & laneBit) {
                double u = __dadd_rn((dst == stim) ? stimDrv : 0.0, __dmul_rn(0.4, sum));
                int32_t ss = wv.sleepState[pi];
                double v = 0.0;
                bool awakeNonStim = false;
                if (u != 0.0 || ss == -2) {
                    int32_t candIdx = sc.origToCand[(size_t)patIdx * (size_t)N + (size_t)dst];
                    dev_eval_neuron(wv, sc, slab, lane, dst, tick, shPh, u, patIdx, origC, candIdx, v, awakeNonStim);
                }
                if (v != 0.0) { wv.out[np][pi] = v; nextNz = true; if (countSparse) localAct++; }
                else if (staleMask & laneBit) { wv.out[np][pi] = 0.0; }
                if (countSparse && awakeNonStim) localAw++;
            } else {
                uint32_t curM = wv.actMask[cp][nodeOff];
                if (curM & laneBit) { double oldv = wv.out[cp][pi]; wv.out[np][pi] = oldv; nextNz = (oldv != 0.0); }
                else if (staleMask & laneBit) { wv.out[np][pi] = 0.0; }
            }
        }
        uint32_t activeAll = __ballot_sync(0xffffffffu, nextNz);
        uint32_t activeLive = activeAll & liveMask;
        if (lane == 0) {
            wv.actMask[np][nodeOff] = activeAll;
            if (activeLive != 0u) atomicOr(&wv.actBits[np][(size_t)slab * (size_t)nWords + (size_t)(dst >> 5)], 1u << (dst & 31));
        }
    }
    if (countSparse && lane < slotCount && (liveMask & laneBit)) {
        if (localAct > 0) atomicAdd(&wv.laneActCnt[gLane], localAct);
        if (localAw > 0) atomicAdd(&wv.laneAwakeCnt[gLane], localAw);
    }
}

// ============================================================================
// 9. ADVANCE ACTIVE SLABS EPILOGUE (flips slabParity, advances live lanes)
// ============================================================================
__global__ void advance_active_slabs_kernel(WaveDeviceView wv, const int32_t* __restrict__ activeSlabs, int32_t numActive) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numActive * 32) return;
    int32_t slab = activeSlabs[idx >> 5];
    int32_t slot = idx & 31;
    if (slot == 0) {
        wv.slabParity[slab] = 1 - wv.slabParity[slab];
        atomicAdd((unsigned long long*)&wv.telemetry[2], 1ULL);
    }
    if (slot >= wv.slabSlotCount[slab]) return;
    int32_t gLane = (slab << 5) + slot;
    if (wv.laneDone[gLane]) return;

    int32_t tick = wv.laneTick[gLane] + 1;
    wv.laneTick[gLane] = tick;
    wv.laneSharedPhase[gLane] = dev_advance(wv.laneSharedPhase[gLane], 0.0, wv.invalidFlag);
    if (tick >= wv.laneTarget[gLane]) {
        wv.laneDone[gLane] = 1;
        atomicAnd(&wv.slabLiveMask[slab], ~(1u << slot));
    }
}

// ============================================================================
// 10. ULTRA-FAST 2-STAGE HASH KERNELS (Stage 1: all 40 SMs materialize phase;
//     Stage 2: 512-thread SMEM-tiled FNV-1a reduction -> ~2-4 ms total!)
// ============================================================================
__global__ void materialize_changed_slab_phases_kernel(
        WaveDeviceView wv, const int32_t* __restrict__ changedSlabs,
        const uint32_t* __restrict__ changedSlotMasks, int32_t numChangedSlabs,
        double* __restrict__ tmpPhBuf) {
    int32_t ci = blockIdx.y;
    if (ci >= numChangedSlabs) return;
    int32_t lane = threadIdx.x & 31;
    int32_t warp = threadIdx.x >> 5;
    int32_t warpsPerBlock = blockDim.x >> 5;
    int32_t n = blockIdx.x * warpsPerBlock + warp;
    if (n >= wv.nodes) return;

    uint32_t chMask = changedSlotMasks[ci];
    if (!(chMask & (1u << lane))) return;

    int32_t slab = changedSlabs[ci];
    int32_t gLane = (slab << 5) + lane;
    int32_t tickDone = wv.laneTick[gLane];
    double shPh = wv.laneSharedPhase[gLane];

    size_t srcIdx = ((size_t)slab * (size_t)wv.nodes + (size_t)n) * 32ULL + (size_t)lane;
    size_t dstIdx = ((size_t)ci * (size_t)wv.nodes + (size_t)n) * 32ULL + (size_t)lane;
    int32_t ss = wv.sleepState[srcIdx];
    double ph;
    if (ss == -1) ph = shPh;
    else if (ss >= 0) ph = dev_advance_zero(wv.phase[srcIdx], tickDone - ss);
    else ph = wv.phase[srcIdx];
    tmpPhBuf[dstIdx] = ph;
}

__global__ void compute_changed_slab_hashes_kernel(
        WaveDeviceView wv, const int32_t* __restrict__ changedSlabs,
        const uint32_t* __restrict__ changedSlotMasks, int32_t numChangedSlabs,
        const double* __restrict__ tmpPhBuf,
        uint64_t* __restrict__ outHashes, uint64_t* __restrict__ phHashes,
        double* __restrict__ outSums, double* __restrict__ outMaxs, int32_t* __restrict__ outNnzs) {
    __shared__ double s_v[32][32];
    __shared__ double s_ph[32][32];

    int32_t ci = blockIdx.x;
    if (ci >= numChangedSlabs) return;
    int32_t lane = threadIdx.x & 31;
    int32_t warp = threadIdx.x >> 5; // 0..15 (512 threads/block)
    int32_t slab = changedSlabs[ci];
    uint32_t chMask = changedSlotMasks[ci];
    bool active = ((chMask & (1u << lane)) != 0u);

    int32_t gLane = (slab << 5) + lane;
    int32_t N = wv.nodes;
    int32_t par = wv.slabParity[slab];
    const double* outArr = wv.out[par] + (size_t)slab * (size_t)N * 32ULL;
    const double* phArr = tmpPhBuf + (size_t)ci * (size_t)N * 32ULL;

    uint64_t oH = 0xcbf29ce484222325ULL;
    uint64_t pH = 0xcbf29ce484222325ULL;
    double sum = 0.0, mx = 0.0;
    int32_t nnz = 0;

    for (int32_t base = 0; base < N; base += 32) {
        if (active) {
            #pragma unroll
            for (int32_t step = 0; step < 2; step++) {
                int32_t j = warp + step * 16;
                int32_t n = base + j;
                if (n < N) {
                    size_t idx = (size_t)n * 32ULL + (size_t)lane;
                    s_v[j][lane] = __ldg(&outArr[idx]);
                    s_ph[j][lane] = __ldg(&phArr[idx]);
                }
            }
        }
        __syncthreads();
        if (warp == 0 && active) {
            int32_t lim = min(32, N - base);
            for (int32_t j = 0; j < lim; j++) {
                double v = s_v[j][lane];
                double ph = s_ph[j][lane];
                oH = (oH ^ (uint64_t)__double_as_longlong(v)) * 0x100000001b3ULL;
                pH = (pH ^ (uint64_t)__double_as_longlong(ph)) * 0x100000001b3ULL;
                sum = __dadd_rn(sum, v);
                if (v > mx) mx = v;
                if (v != 0.0) nnz++;
            }
        }
        __syncthreads();
    }

    if (warp == 0 && active) {
        outHashes[gLane] = oH;
        phHashes[gLane] = pH;
        outSums[gLane] = sum;
        outMaxs[gLane] = mx;
        outNnzs[gLane] = nnz;
    }
}

} // namespace rings
