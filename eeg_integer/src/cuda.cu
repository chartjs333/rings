#include "host_common.hpp"
#include <cuda_runtime.h>

/* CUDA backend for arithmetic profiles v1 (int32) and v2 (int64 + int128).
 * Zero floating-point instructions are used by simulation kernels.
 *
 * High-throughput GPU architecture & invariants:
 * - Slab-major [num_slabs][nodes][32] layout for 100% coalesced 128B/256B warp
 *   loads and stores at every batch size (including B=1, channels=28).
 * - Single-buffer phase + double-buffered output[2]/act_bits[2]/streak_bits[2]:
 *   compute_tick validates all inputs and stages signed input u in output[nxt]
 *   without modifying phase or metrics. Only if zero errors occurred across the
 *   entire batch does commit_tick advance phase in-place, apply the phase gate,
 *   and score metrics. Saves 994 MiB VRAM at B=32 (v2) and halves phase traffic
 *   while preserving strict atomic rollback on overflow.
 * - Per-slab active-source bitset (17.3 KB/slab) + warp-ballot 32-edge parallel
 *   CSR filtering + coalesced weight shuffle + 2-slab edge reuse (64 lanes per
 *   CSR edge load).
 * - Per-slab streak_bits (17.3 KB/slab) skips streak[slot] memory traffic for
 *   the ~99.8% of neurons with zero streak and subthreshold output.
 */
namespace ri {

inline void cuda_check(cudaError_t result) {
    if (result != cudaSuccess)
        throw Error(result == cudaErrorMemoryAllocation ? RI_ALLOCATION_ERROR : RI_BACKEND_ERROR,
                    std::string("CUDA: ") + cudaGetErrorString(result));
}

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { if (value) cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Event {
    cudaEvent_t value = nullptr;
    Event() { cuda_check(cudaEventCreateWithFlags(&value, cudaEventDisableTiming)); }
    ~Event() { if (value) cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

template<class T> struct DeviceArray {
    T* data = nullptr;
    size_t capacity = 0;
    void resize(size_t n) {
        if (n <= capacity) return;
        require(n <= SIZE_MAX / sizeof(T), "Device allocation size overflow");
        T* next = nullptr;
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&next), n * sizeof(T)));
        if (data) cudaFree(data);
        data = next;
        capacity = n;
    }
    ~DeviceArray() { if (data) cudaFree(data); }
    DeviceArray() = default;
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

template<class T> struct PinnedArray {
    T* data = nullptr;
    size_t capacity = 0;
    void resize(size_t n) {
        if (n <= capacity) return;
        require(n <= SIZE_MAX / sizeof(T), "Pinned allocation size overflow");
        T* next = nullptr;
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&next), n * sizeof(T), cudaHostAllocPortable));
        if (data) cudaFreeHost(data);
        data = next;
        capacity = n;
    }
    ~PinnedArray() { if (data) cudaFreeHost(data); }
    PinnedArray() = default;
    PinnedArray(const PinnedArray&) = delete;
    PinnedArray& operator=(const PinnedArray&) = delete;
};

/* =========================================================================
 * Device Kernels: Profile v1 (int32) — 2-slab fused compute + in-place phase commit
 * ========================================================================= */

__global__ void compute_tick_v1(
    int32_t nodes, int32_t lanes, int32_t num_slabs, int32_t nwords, int32_t stimulus,
    const int64_t* __restrict__ row, const int32_t* __restrict__ pre,
    const int32_t* __restrict__ weights,
    const int32_t* __restrict__ cur_out, int32_t* __restrict__ nxt_out,
    const uint32_t* __restrict__ act_bits, const uint32_t* __restrict__ slab_active,
    const int32_t* __restrict__ drive, const uint8_t* __restrict__ enabled,
    ri_profile profile, int32_t* __restrict__ error) {
    int32_t warp_id = int32_t(threadIdx.x) >> 5;
    int32_t sl = int32_t(threadIdx.x) & 31;
    int32_t err_val = (sl == 0) ? *error : RI_OK;
    if (__shfl_sync(0xffffffffu, err_val, 0) != RI_OK) return;
    int32_t node = int32_t(blockIdx.x) * (int32_t(blockDim.x) >> 5) + warp_id;
    if (node >= nodes) return;

    int32_t slab0 = int32_t(blockIdx.y) * 2;
    int32_t slab1 = slab0 + 1;
    bool has1 = slab1 < num_slabs;

    int32_t lane0 = slab0 * 32 + sl;
    bool valid0 = lane0 < lanes;
    bool en0 = valid0 && (enabled[lane0] != 0);
    bool do_csr0 = en0 && (((slab_active[slab0] >> sl) & 1u) != 0u);
    size_t base0 = size_t(slab0) * size_t(nodes) * 32ULL;
    size_t slot0 = base0 + size_t(node) * 32ULL + size_t(sl);

    int32_t lane1 = slab1 * 32 + sl;
    bool valid1 = has1 && (lane1 < lanes);
    bool en1 = valid1 && (enabled[lane1] != 0);
    bool do_csr1 = en1 && has1 && (((slab_active[slab1] >> sl) & 1u) != 0u);
    size_t base1 = has1 ? (size_t(slab1) * size_t(nodes) * 32ULL) : 0ULL;
    size_t slot1 = base1 + size_t(node) * 32ULL + size_t(sl);

    uint32_t any_en = __ballot_sync(0xffffffffu, en0 || en1);
    if (any_en == 0u) {
        if (valid0) nxt_out[slot0] = cur_out[slot0];
        if (valid1) nxt_out[slot1] = cur_out[slot1];
        return;
    }

    uint32_t csr_mask0 = __ballot_sync(0xffffffffu, do_csr0);
    uint32_t csr_mask1 = __ballot_sync(0xffffffffu, do_csr1);
    int64_t sum0 = 0, sum1 = 0;

    if ((csr_mask0 | csr_mask1) != 0u) {
        int64_t e0 = __ldg(&row[node]);
        int64_t e1 = __ldg(&row[node + 1]);
        const uint32_t* ab0 = act_bits + size_t(slab0) * size_t(nwords);
        const uint32_t* ab1 = has1 ? (act_bits + size_t(slab1) * size_t(nwords)) : ab0;
        for (int64_t eb = e0; eb < e1; eb += 32) {
            int64_t e = eb + sl;
            int32_t src = (e < e1) ? __ldg(&pre[e]) : 0;
            bool a0 = (e < e1) && (csr_mask0 != 0u) && (((__ldg(&ab0[src >> 5]) >> (src & 31)) & 1u) != 0u);
            bool a1 = (e < e1) && (csr_mask1 != 0u) && (((__ldg(&ab1[src >> 5]) >> (src & 31)) & 1u) != 0u);
            uint32_t hit0 = __ballot_sync(0xffffffffu, a0);
            uint32_t hit1 = __ballot_sync(0xffffffffu, a1);
            uint32_t hit = hit0 | hit1;
            int32_t w_lane = (a0 || a1) ? __ldg(&weights[e]) : 0;
            while (hit) {
                int k = __ffs(hit) - 1;
                uint32_t bit = 1u << k;
                hit &= hit - 1;
                int32_t s = __shfl_sync(0xffffffffu, src, k);
                int32_t w = __shfl_sync(0xffffffffu, w_lane, k);
                if (do_csr0 && (hit0 & bit)) {
                    int32_t amp = __ldg(&cur_out[base0 + size_t(s) * 32ULL + size_t(sl)]);
                    if (amp) sum0 += int64_t(w) * int64_t(amp);
                }
                if (do_csr1 && (hit1 & bit)) {
                    int32_t amp = __ldg(&cur_out[base1 + size_t(s) * 32ULL + size_t(sl)]);
                    if (amp) sum1 += int64_t(w) * int64_t(amp);
                }
            }
        }
    }

    if (valid0) {
        if (!en0) {
            nxt_out[slot0] = cur_out[slot0];
        } else {
            int32_t input = 0;
            int32_t ext = (node == stimulus) ? drive[lane0] : 0;
            int32_t status = make_input(sum0, ext, profile, input);
            if (status != RI_OK) atomicCAS(error, RI_OK, status);
            else nxt_out[slot0] = input;
        }
    }
    if (valid1) {
        if (!en1) {
            nxt_out[slot1] = cur_out[slot1];
        } else {
            int32_t input = 0;
            int32_t ext = (node == stimulus) ? drive[lane1] : 0;
            int32_t status = make_input(sum1, ext, profile, input);
            if (status != RI_OK) atomicCAS(error, RI_OK, status);
            else nxt_out[slot1] = input;
        }
    }
}

__global__ void commit_tick_v1(
    int32_t nodes, int32_t lanes, int32_t nwords,
    int32_t* __restrict__ phase_arr, int32_t* __restrict__ nxt_out,
    int32_t* __restrict__ streak, int32_t* __restrict__ first_ms,
    int32_t* __restrict__ episodes, int32_t* __restrict__ duration_ms,
    int32_t* __restrict__ max_amp,
    const int64_t* __restrict__ ticks, const uint8_t* __restrict__ enabled,
    const uint32_t* __restrict__ cur_streak_bits,
    uint32_t* __restrict__ nxt_act_bits, uint32_t* __restrict__ nxt_streak_bits,
    uint32_t* __restrict__ nxt_slab_active,
    ri_profile profile, const int32_t* __restrict__ error) {
    __shared__ int32_t s_err;
    __shared__ uint32_t s_word_mask;
    __shared__ uint32_t s_streak_mask;
    __shared__ uint32_t s_slab_mask;
    if (threadIdx.x == 0) { s_err = *error; s_word_mask = 0u; s_streak_mask = 0u; s_slab_mask = 0u; }
    __syncthreads();
    if (s_err != RI_OK) return;

    int32_t word = int32_t(blockIdx.x);
    int32_t slab = int32_t(blockIdx.y);
    int32_t warp_id = int32_t(threadIdx.x) >> 5;
    int32_t sl = int32_t(threadIdx.x) & 31;
    int32_t lane = slab * 32 + sl;
    bool lane_valid = lane < lanes;
    bool lane_en = lane_valid && (enabled[lane] != 0);
    int64_t tick = lane_en ? ticks[lane] : 0;
    bool scoring = lane_en && (tick >= profile.warmup_ms);

    uint32_t prev_st_word = cur_streak_bits[size_t(slab) * size_t(nwords) + size_t(word)];
    int32_t base_node = word * 32;
    size_t slab_base = size_t(slab) * size_t(nodes) * 32ULL;
    uint32_t warp_node_bits = 0u;
    uint32_t warp_streak_bits = 0u;
    uint32_t warp_lane_nz = 0u;

    for (int32_t iter = 0; iter < 4; ++iter) {
        int32_t local_n = iter * 8 + warp_id;
        int32_t node = base_node + local_n;
        if (node < nodes) {
            size_t slot = slab_base + size_t(node) * 32ULL + size_t(sl);
            int32_t val = 0;
            if (lane_en) {
                int32_t u = nxt_out[slot];
                int32_t ph = advance_phase(phase_arr[slot], u, profile.amp_frac_bits);
                phase_arr[slot] = ph;
                val = gated_output(ph, u);
                if (val != u) nxt_out[slot] = val;
            } else if (lane_valid) {
                val = nxt_out[slot];
            }
            uint32_t nz_ballot = __ballot_sync(0xffffffffu, val > 0);
            if (nz_ballot) {
                if (sl == 0) warp_node_bits |= (1u << local_n);
                warp_lane_nz |= nz_ballot;
            }
            bool had_streak = ((prev_st_word >> local_n) & 1u) != 0u;
            bool now_streak = false;
            if (scoring) {
                if (val > 0 && val > max_amp[slot]) max_amp[slot] = val;
                if (above_threshold(val, profile)) {
                    int32_t st = (had_streak ? streak[slot] : 0) + 1;
                    streak[slot] = st;
                    now_streak = true;
                    if (st == profile.minimum) {
                        if (first_ms[slot] < 0) first_ms[slot] = int32_t(tick - profile.warmup_ms + 1);
                        episodes[slot] += 1;
                        duration_ms[slot] += profile.minimum;
                    } else if (st > profile.minimum) {
                        duration_ms[slot] += 1;
                    }
                } else if (had_streak) {
                    if (streak[slot] != 0) streak[slot] = 0;
                }
            } else if (lane_valid && had_streak) {
                now_streak = (streak[slot] > 0);
            }
            if (__any_sync(0xffffffffu, now_streak) && sl == 0) {
                warp_streak_bits |= (1u << local_n);
            }
        }
    }
    if (sl == 0) {
        if (warp_node_bits) atomicOr(&s_word_mask, warp_node_bits);
        if (warp_streak_bits) atomicOr(&s_streak_mask, warp_streak_bits);
        if (warp_lane_nz) atomicOr(&s_slab_mask, warp_lane_nz);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        size_t widx = size_t(slab) * size_t(nwords) + size_t(word);
        nxt_act_bits[widx] = s_word_mask;
        nxt_streak_bits[widx] = s_streak_mask;
        if (s_slab_mask) atomicOr(&nxt_slab_active[slab], s_slab_mask);
    }
}

/* =========================================================================
 * Device Kernels: Profile v2 (int64 + int128) — 2-slab fused + in-place phase
 * ========================================================================= */

__global__ void compute_tick_v2(
    int32_t nodes, int32_t lanes, int32_t num_slabs, int32_t nwords, int32_t stimulus,
    const int64_t* __restrict__ row, const int32_t* __restrict__ pre,
    const int64_t* __restrict__ weights,
    const int64_t* __restrict__ cur_out, int64_t* __restrict__ nxt_out,
    const uint32_t* __restrict__ act_bits, const uint32_t* __restrict__ slab_active,
    const int64_t* __restrict__ drive, const uint8_t* __restrict__ enabled,
    ri_profile profile, int32_t* __restrict__ error) {
    int32_t warp_id = int32_t(threadIdx.x) >> 5;
    int32_t sl = int32_t(threadIdx.x) & 31;
    int32_t err_val = (sl == 0) ? *error : RI_OK;
    if (__shfl_sync(0xffffffffu, err_val, 0) != RI_OK) return;
    int32_t node = int32_t(blockIdx.x) * (int32_t(blockDim.x) >> 5) + warp_id;
    if (node >= nodes) return;

    int32_t slab0 = int32_t(blockIdx.y) * 2;
    int32_t slab1 = slab0 + 1;
    bool has1 = slab1 < num_slabs;

    int32_t lane0 = slab0 * 32 + sl;
    bool valid0 = lane0 < lanes;
    bool en0 = valid0 && (enabled[lane0] != 0);
    bool do_csr0 = en0 && (((slab_active[slab0] >> sl) & 1u) != 0u);
    size_t base0 = size_t(slab0) * size_t(nodes) * 32ULL;
    size_t slot0 = base0 + size_t(node) * 32ULL + size_t(sl);

    int32_t lane1 = slab1 * 32 + sl;
    bool valid1 = has1 && (lane1 < lanes);
    bool en1 = valid1 && (enabled[lane1] != 0);
    bool do_csr1 = en1 && has1 && (((slab_active[slab1] >> sl) & 1u) != 0u);
    size_t base1 = has1 ? (size_t(slab1) * size_t(nodes) * 32ULL) : 0ULL;
    size_t slot1 = base1 + size_t(node) * 32ULL + size_t(sl);

    uint32_t any_en = __ballot_sync(0xffffffffu, en0 || en1);
    if (any_en == 0u) {
        if (valid0) nxt_out[slot0] = cur_out[slot0];
        if (valid1) nxt_out[slot1] = cur_out[slot1];
        return;
    }

    uint32_t csr_mask0 = __ballot_sync(0xffffffffu, do_csr0);
    uint32_t csr_mask1 = __ballot_sync(0xffffffffu, do_csr1);
    i128 sum0{0ULL, 0LL};
    i128 sum1{0ULL, 0LL};

    if ((csr_mask0 | csr_mask1) != 0u) {
        int64_t e0 = __ldg(&row[node]);
        int64_t e1 = __ldg(&row[node + 1]);
        const uint32_t* ab0 = act_bits + size_t(slab0) * size_t(nwords);
        const uint32_t* ab1 = has1 ? (act_bits + size_t(slab1) * size_t(nwords)) : ab0;
        for (int64_t eb = e0; eb < e1; eb += 32) {
            int64_t e = eb + sl;
            int32_t src = (e < e1) ? __ldg(&pre[e]) : 0;
            bool a0 = (e < e1) && (csr_mask0 != 0u) && (((__ldg(&ab0[src >> 5]) >> (src & 31)) & 1u) != 0u);
            bool a1 = (e < e1) && (csr_mask1 != 0u) && (((__ldg(&ab1[src >> 5]) >> (src & 31)) & 1u) != 0u);
            uint32_t hit0 = __ballot_sync(0xffffffffu, a0);
            uint32_t hit1 = __ballot_sync(0xffffffffu, a1);
            uint32_t hit = hit0 | hit1;
            int64_t w_lane = (a0 || a1) ? __ldg(&weights[e]) : 0LL;
            while (hit) {
                int k = __ffs(hit) - 1;
                uint32_t bit = 1u << k;
                hit &= hit - 1;
                int32_t s = __shfl_sync(0xffffffffu, src, k);
                int64_t w = __shfl_sync(0xffffffffu, w_lane, k);
                if (do_csr0 && (hit0 & bit)) {
                    int64_t amp = __ldg(&cur_out[base0 + size_t(s) * 32ULL + size_t(sl)]);
                    if (amp) add_s128(sum0, mul_s64(w, amp));
                }
                if (do_csr1 && (hit1 & bit)) {
                    int64_t amp = __ldg(&cur_out[base1 + size_t(s) * 32ULL + size_t(sl)]);
                    if (amp) add_s128(sum1, mul_s64(w, amp));
                }
            }
        }
    }

    if (valid0) {
        if (!en0) {
            nxt_out[slot0] = cur_out[slot0];
        } else {
            int64_t input = 0;
            int64_t ext = (node == stimulus) ? drive[lane0] : 0LL;
            int32_t status = make_input_v2(sum0, ext, profile, input);
            if (status != RI_OK) atomicCAS(error, RI_OK, status);
            else nxt_out[slot0] = input;
        }
    }
    if (valid1) {
        if (!en1) {
            nxt_out[slot1] = cur_out[slot1];
        } else {
            int64_t input = 0;
            int64_t ext = (node == stimulus) ? drive[lane1] : 0LL;
            int32_t status = make_input_v2(sum1, ext, profile, input);
            if (status != RI_OK) atomicCAS(error, RI_OK, status);
            else nxt_out[slot1] = input;
        }
    }
}

__global__ void commit_tick_v2(
    int32_t nodes, int32_t lanes, int32_t nwords,
    int64_t* __restrict__ phase_arr, int64_t* __restrict__ nxt_out,
    int32_t* __restrict__ streak, int32_t* __restrict__ first_ms,
    int32_t* __restrict__ episodes, int32_t* __restrict__ duration_ms,
    int64_t* __restrict__ max_amp,
    const int64_t* __restrict__ ticks, const uint8_t* __restrict__ enabled,
    const uint32_t* __restrict__ cur_streak_bits,
    uint32_t* __restrict__ nxt_act_bits, uint32_t* __restrict__ nxt_streak_bits,
    uint32_t* __restrict__ nxt_slab_active,
    ri_profile profile, const int32_t* __restrict__ error) {
    __shared__ int32_t s_err;
    __shared__ uint32_t s_word_mask;
    __shared__ uint32_t s_streak_mask;
    __shared__ uint32_t s_slab_mask;
    if (threadIdx.x == 0) { s_err = *error; s_word_mask = 0u; s_streak_mask = 0u; s_slab_mask = 0u; }
    __syncthreads();
    if (s_err != RI_OK) return;

    int32_t word = int32_t(blockIdx.x);
    int32_t slab = int32_t(blockIdx.y);
    int32_t warp_id = int32_t(threadIdx.x) >> 5;
    int32_t sl = int32_t(threadIdx.x) & 31;
    int32_t lane = slab * 32 + sl;
    bool lane_valid = lane < lanes;
    bool lane_en = lane_valid && (enabled[lane] != 0);
    int64_t tick = lane_en ? ticks[lane] : 0;
    bool scoring = lane_en && (tick >= profile.warmup_ms);

    uint32_t prev_st_word = cur_streak_bits[size_t(slab) * size_t(nwords) + size_t(word)];
    int32_t base_node = word * 32;
    size_t slab_base = size_t(slab) * size_t(nodes) * 32ULL;
    uint32_t warp_node_bits = 0u;
    uint32_t warp_streak_bits = 0u;
    uint32_t warp_lane_nz = 0u;

    for (int32_t iter = 0; iter < 4; ++iter) {
        int32_t local_n = iter * 8 + warp_id;
        int32_t node = base_node + local_n;
        if (node < nodes) {
            size_t slot = slab_base + size_t(node) * 32ULL + size_t(sl);
            int64_t val = 0LL;
            if (lane_en) {
                int64_t u = nxt_out[slot];
                int64_t ph = advance_phase_v2(phase_arr[slot], u, profile.amp_frac_bits);
                phase_arr[slot] = ph;
                val = gated_output_v2(ph, u);
                if (val != u) nxt_out[slot] = val;
            } else if (lane_valid) {
                val = nxt_out[slot];
            }
            uint32_t nz_ballot = __ballot_sync(0xffffffffu, val > 0);
            if (nz_ballot) {
                if (sl == 0) warp_node_bits |= (1u << local_n);
                warp_lane_nz |= nz_ballot;
            }
            bool had_streak = ((prev_st_word >> local_n) & 1u) != 0u;
            bool now_streak = false;
            if (scoring) {
                if (val > 0 && val > max_amp[slot]) max_amp[slot] = val;
                if (above_threshold_v2(val, profile)) {
                    int32_t st = (had_streak ? streak[slot] : 0) + 1;
                    streak[slot] = st;
                    now_streak = true;
                    if (st == profile.minimum) {
                        if (first_ms[slot] < 0) first_ms[slot] = int32_t(tick - profile.warmup_ms + 1);
                        episodes[slot] += 1;
                        duration_ms[slot] += profile.minimum;
                    } else if (st > profile.minimum) {
                        duration_ms[slot] += 1;
                    }
                } else if (had_streak) {
                    if (streak[slot] != 0) streak[slot] = 0;
                }
            } else if (lane_valid && had_streak) {
                now_streak = (streak[slot] > 0);
            }
            if (__any_sync(0xffffffffu, now_streak) && sl == 0) {
                warp_streak_bits |= (1u << local_n);
            }
        }
    }
    if (sl == 0) {
        if (warp_node_bits) atomicOr(&s_word_mask, warp_node_bits);
        if (warp_streak_bits) atomicOr(&s_streak_mask, warp_streak_bits);
        if (warp_lane_nz) atomicOr(&s_slab_mask, warp_lane_nz);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        size_t widx = size_t(slab) * size_t(nwords) + size_t(word);
        nxt_act_bits[widx] = s_word_mask;
        nxt_streak_bits[widx] = s_streak_mask;
        if (s_slab_mask) atomicOr(&nxt_slab_active[slab], s_slab_mask);
    }
}

/* =========================================================================
 * Shared Utility Kernels: prepare_tick, finish_tick, rebuild_activity, pack/unpack
 * ========================================================================= */

__global__ void prepare_tick(int32_t num_slabs, uint32_t* nxt_slab_active, const int32_t* error) {
    if (*error != RI_OK) return;
    int32_t s = int32_t(blockIdx.x * blockDim.x + threadIdx.x);
    if (s < num_slabs) nxt_slab_active[s] = 0u;
}

__global__ void finish_tick(int32_t lanes, int64_t* ticks, const uint8_t* enabled,
                            const int32_t* error, int32_t* completed) {
    if (*error != RI_OK) return;
    int32_t lane = int32_t(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane < lanes && enabled[lane]) ++ticks[lane];
    if (lane == 0) ++*completed;
}

template<class T>
__global__ void rebuild_activity_kernel(
    int32_t nodes, int32_t lanes, int32_t nwords,
    const T* __restrict__ cur_out, const int32_t* __restrict__ streak,
    uint32_t* __restrict__ act_bits, uint32_t* __restrict__ streak_bits,
    uint32_t* __restrict__ slab_active) {
    __shared__ uint32_t s_word_mask;
    __shared__ uint32_t s_streak_mask;
    __shared__ uint32_t s_slab_mask;
    if (threadIdx.x == 0) { s_word_mask = 0u; s_streak_mask = 0u; s_slab_mask = 0u; }
    __syncthreads();
    int32_t word = int32_t(blockIdx.x);
    int32_t slab = int32_t(blockIdx.y);
    int32_t warp_id = int32_t(threadIdx.x) >> 5;
    int32_t sl = int32_t(threadIdx.x) & 31;
    int32_t lane = slab * 32 + sl;
    bool lane_valid = lane < lanes;
    int32_t base_node = word * 32;
    size_t slab_base = size_t(slab) * size_t(nodes) * 32ULL;
    uint32_t warp_node_bits = 0u;
    uint32_t warp_streak_bits = 0u;
    uint32_t warp_lane_nz = 0u;
    for (int32_t iter = 0; iter < 4; ++iter) {
        int32_t local_n = iter * 8 + warp_id;
        int32_t node = base_node + local_n;
        if (node < nodes) {
            size_t slot = slab_base + size_t(node) * 32ULL + size_t(sl);
            T val = lane_valid ? cur_out[slot] : T(0);
            uint32_t nz = __ballot_sync(0xffffffffu, val > 0);
            if (nz) {
                if (sl == 0) warp_node_bits |= (1u << local_n);
                warp_lane_nz |= nz;
            }
            bool st_nz = lane_valid && (streak[slot] > 0);
            if (__any_sync(0xffffffffu, st_nz) && sl == 0) {
                warp_streak_bits |= (1u << local_n);
            }
        }
    }
    if (sl == 0) {
        if (warp_node_bits) atomicOr(&s_word_mask, warp_node_bits);
        if (warp_streak_bits) atomicOr(&s_streak_mask, warp_streak_bits);
        if (warp_lane_nz) atomicOr(&s_slab_mask, warp_lane_nz);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        size_t widx = size_t(slab) * size_t(nwords) + size_t(word);
        act_bits[widx] = s_word_mask;
        streak_bits[widx] = s_streak_mask;
        if (s_slab_mask) atomicOr(&slab_active[slab], s_slab_mask);
    }
}

template<class T>
__global__ void pack_field_kernel(
    int32_t nodes, int32_t channels, int32_t lane_base, int32_t channel_first,
    const T* __restrict__ src, T* __restrict__ dst) {
    size_t total = size_t(nodes) * size_t(channels);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += size_t(gridDim.x) * blockDim.x) {
        int32_t n, c;
        if (channel_first) {
            c = int32_t(idx / size_t(nodes));
            n = int32_t(idx % size_t(nodes));
        } else {
            n = int32_t(idx / size_t(channels));
            c = int32_t(idx % size_t(channels));
        }
        int32_t lane = lane_base + c;
        int32_t slab = lane >> 5;
        int32_t sl = lane & 31;
        dst[idx] = src[(size_t(slab) * size_t(nodes) + size_t(n)) * 32ULL + size_t(sl)];
    }
}

template<class T>
__global__ void unpack_field_kernel(
    int32_t nodes, int32_t channels, int32_t lane_base,
    const T* __restrict__ src, T* __restrict__ dst) {
    size_t total = size_t(nodes) * size_t(channels);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += size_t(gridDim.x) * blockDim.x) {
        int32_t n = int32_t(idx / size_t(channels));
        int32_t c = int32_t(idx % size_t(channels));
        int32_t lane = lane_base + c;
        int32_t slab = lane >> 5;
        int32_t sl = lane & 31;
        dst[(size_t(slab) * size_t(nodes) + size_t(n)) * 32ULL + size_t(sl)] = src[idx];
    }
}

/* =========================================================================
 * Device Handle
 * ========================================================================= */

struct Cuda : Base {
    Stream compute, copy;
    Event snapshot_ready, snapshot_done;
    int32_t num_slabs = 0;
    int32_t nwords = 0;
    size_t slab_cells = 0;
    int32_t parity = 0;

    DeviceArray<int64_t> d_row, d_ticks;
    DeviceArray<int32_t> d_pre;
    DeviceArray<uint8_t> enabled;
    DeviceArray<int32_t> error, completed;
    DeviceArray<uint32_t> act_bits[2], streak_bits[2], slab_active[2];

    DeviceArray<int32_t> d_streak, d_first_ms, d_episodes, d_duration_ms;

    DeviceArray<int32_t> d_weights;
    DeviceArray<int32_t> d_phase32, d_out32[2], d_max32;
    DeviceArray<int32_t> d_drive32;
    PinnedArray<int32_t> h_drive32;

    DeviceArray<int64_t> d_weights64;
    DeviceArray<int64_t> d_phase64, d_out64[2], d_max64;
    DeviceArray<int64_t> d_drive64;
    PinnedArray<int64_t> h_drive64;

    DeviceArray<uint8_t> d_stage;
    PinnedArray<int32_t> snap32;
    PinnedArray<int64_t> snap64;
    PinnedArray<int64_t> snap_ticks;

    Cuda(int32_t n, int64_t e, const int64_t* r, const int32_t* p, const int32_t* w,
         int32_t stim, int32_t batch, int32_t ch, const ri_profile* cfg)
        : Base(n, e, r, p, w, stim, batch, ch, cfg) {
        init_device_common();
        d_weights.resize(weights.size());
        d_phase32.resize(slab_cells);
        cuda_check(cudaMemsetAsync(d_phase32.data, 0, slab_cells * sizeof(int32_t), compute.value));
        for (int b = 0; b < 2; ++b) {
            d_out32[b].resize(slab_cells);
            cuda_check(cudaMemsetAsync(d_out32[b].data, 0, slab_cells * sizeof(int32_t), compute.value));
        }
        d_max32.resize(slab_cells);
        cuda_check(cudaMemsetAsync(d_max32.data, 0, slab_cells * sizeof(int32_t), compute.value));
        if (edges) {
            cuda_check(cudaMemcpyAsync(d_weights.data, weights.data(), weights.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, compute.value));
        }
        cuda_check(cudaStreamSynchronize(compute.value));
    }

    Cuda(int32_t n, int64_t e, const int64_t* r, const int32_t* p, const int64_t* w,
         int32_t stim, int32_t batch, int32_t ch, const ri_profile* cfg)
        : Base(n, e, r, p, w, stim, batch, ch, cfg) {
        init_device_common();
        d_weights64.resize(weights64.size());
        d_phase64.resize(slab_cells);
        cuda_check(cudaMemsetAsync(d_phase64.data, 0, slab_cells * sizeof(int64_t), compute.value));
        for (int b = 0; b < 2; ++b) {
            d_out64[b].resize(slab_cells);
            cuda_check(cudaMemsetAsync(d_out64[b].data, 0, slab_cells * sizeof(int64_t), compute.value));
        }
        d_max64.resize(slab_cells);
        cuda_check(cudaMemsetAsync(d_max64.data, 0, slab_cells * sizeof(int64_t), compute.value));
        if (edges) {
            cuda_check(cudaMemcpyAsync(d_weights64.data, weights64.data(), weights64.size() * sizeof(int64_t),
                                       cudaMemcpyHostToDevice, compute.value));
        }
        cuda_check(cudaStreamSynchronize(compute.value));
    }

    ~Cuda() override {
        cudaStreamSynchronize(compute.value);
        cudaStreamSynchronize(copy.value);
    }

private:
    void init_device_common() {
        num_slabs = (lanes + 31) / 32;
        nwords = (nodes + 31) / 32;
        slab_cells = size_t(num_slabs) * size_t(nodes) * 32ULL;
        d_row.resize(row.size());
        d_pre.resize(pre.size());
        d_ticks.resize(size_t(lanes));
        enabled.resize(size_t(lanes));
        error.resize(1);
        completed.resize(1);
        for (int b = 0; b < 2; ++b) {
            act_bits[b].resize(size_t(num_slabs) * size_t(nwords));
            streak_bits[b].resize(size_t(num_slabs) * size_t(nwords));
            slab_active[b].resize(size_t(num_slabs));
            cuda_check(cudaMemsetAsync(act_bits[b].data, 0, size_t(num_slabs) * size_t(nwords) * sizeof(uint32_t), compute.value));
            cuda_check(cudaMemsetAsync(streak_bits[b].data, 0, size_t(num_slabs) * size_t(nwords) * sizeof(uint32_t), compute.value));
            cuda_check(cudaMemsetAsync(slab_active[b].data, 0, size_t(num_slabs) * sizeof(uint32_t), compute.value));
        }
        d_streak.resize(slab_cells);
        d_first_ms.resize(slab_cells);
        d_episodes.resize(slab_cells);
        d_duration_ms.resize(slab_cells);
        cuda_check(cudaMemcpyAsync(d_row.data, row.data(), row.size() * sizeof(int64_t), cudaMemcpyHostToDevice, compute.value));
        if (edges) {
            cuda_check(cudaMemcpyAsync(d_pre.data, pre.data(), pre.size() * sizeof(int32_t), cudaMemcpyHostToDevice, compute.value));
        }
        cuda_check(cudaMemsetAsync(d_ticks.data, 0, size_t(lanes) * sizeof(int64_t), compute.value));
        cuda_check(cudaMemsetAsync(d_streak.data, 0, slab_cells * sizeof(int32_t), compute.value));
        cuda_check(cudaMemsetAsync(d_first_ms.data, 0xff, slab_cells * sizeof(int32_t), compute.value));
        cuda_check(cudaMemsetAsync(d_episodes.data, 0, slab_cells * sizeof(int32_t), compute.value));
        cuda_check(cudaMemsetAsync(d_duration_ms.data, 0, slab_cells * sizeof(int32_t), compute.value));
    }
};

template<class F> void device_operation(Cuda& h, F&& op) {
    try { op(); }
    catch (const Error& e) {
        if (e.code == RI_BACKEND_ERROR) h.poisoned = true;
        throw;
    }
}

template<class T>
void export_one_field(Cuda& h, const T* d_src, T* h_dst, int32_t patient, int32_t channel_first) {
    size_t pc = size_t(h.nodes) * size_t(h.channels);
    h.d_stage.resize(pc * sizeof(T));
    uint32_t blocks = uint32_t(std::min<size_t>((pc + 255) / 256, 65535));
    pack_field_kernel<T><<<blocks, 256, 0, h.copy.value>>>(
        h.nodes, h.channels, patient * h.channels, channel_first,
        d_src, reinterpret_cast<T*>(h.d_stage.data));
    cuda_check(cudaGetLastError());
    cuda_check(cudaMemcpyAsync(h_dst, h.d_stage.data, pc * sizeof(T), cudaMemcpyDeviceToHost, h.copy.value));
}

template<class T>
void import_one_field(Cuda& h, const T* h_src, T* d_dst, int32_t patient) {
    size_t pc = size_t(h.nodes) * size_t(h.channels);
    h.d_stage.resize(pc * sizeof(T));
    cuda_check(cudaMemcpyAsync(h.d_stage.data, h_src, pc * sizeof(T), cudaMemcpyHostToDevice, h.compute.value));
    uint32_t blocks = uint32_t(std::min<size_t>((pc + 255) / 256, 65535));
    unpack_field_kernel<T><<<blocks, 256, 0, h.compute.value>>>(
        h.nodes, h.channels, patient * h.channels,
        reinterpret_cast<const T*>(h.d_stage.data), d_dst);
    cuda_check(cudaGetLastError());
}

void do_export_v1(Cuda& h, int32_t patient, int64_t* ticks, int32_t* state, int64_t count, int32_t cf) {
    validate_snapshot_args(h, patient, ticks, state, count);
    device_operation(h, [&] {
        size_t pc = size_t(h.nodes) * size_t(h.channels);
        h.snap32.resize(RI_FIELD_COUNT * pc);
        h.snap_ticks.resize(size_t(h.channels));
        cuda_check(cudaEventRecord(h.snapshot_ready.value, h.compute.value));
        cuda_check(cudaStreamWaitEvent(h.copy.value, h.snapshot_ready.value, 0));
        const int32_t* fields[RI_FIELD_COUNT] = {
            h.d_phase32.data,
            h.d_out32[h.parity].data,
            h.d_streak.data,
            h.d_first_ms.data,
            h.d_episodes.data,
            h.d_duration_ms.data,
            h.d_max32.data
        };
        for (int32_t f = 0; f < RI_FIELD_COUNT; ++f) {
            export_one_field<int32_t>(h, fields[f], h.snap32.data + size_t(f) * pc, patient, cf);
        }
        cuda_check(cudaMemcpyAsync(h.snap_ticks.data, h.d_ticks.data + patient * h.channels,
                                   size_t(h.channels) * sizeof(int64_t), cudaMemcpyDeviceToHost, h.copy.value));
        cuda_check(cudaEventRecord(h.snapshot_done.value, h.copy.value));
        cuda_check(cudaEventSynchronize(h.snapshot_done.value));
        std::memcpy(state, h.snap32.data, size_t(count) * sizeof(int32_t));
        std::memcpy(ticks, h.snap_ticks.data, size_t(h.channels) * sizeof(int64_t));
    });
}

void do_export_v2(Cuda& h, int32_t patient, int64_t* ticks,
                  int64_t* state64, int64_t count64,
                  int32_t* state32, int64_t count32, int32_t cf) {
    validate_snapshot_args_v2(h, patient, ticks, state64, count64, state32, count32);
    device_operation(h, [&] {
        size_t pc = size_t(h.nodes) * size_t(h.channels);
        h.snap64.resize(RI_V2_FIELD64_COUNT * pc);
        h.snap32.resize(RI_V2_FIELD32_COUNT * pc);
        h.snap_ticks.resize(size_t(h.channels));
        cuda_check(cudaEventRecord(h.snapshot_ready.value, h.compute.value));
        cuda_check(cudaStreamWaitEvent(h.copy.value, h.snapshot_ready.value, 0));
        const int64_t* f64[RI_V2_FIELD64_COUNT] = {
            h.d_phase64.data,
            h.d_out64[h.parity].data,
            h.d_max64.data
        };
        for (int32_t f = 0; f < RI_V2_FIELD64_COUNT; ++f) {
            export_one_field<int64_t>(h, f64[f], h.snap64.data + size_t(f) * pc, patient, cf);
        }
        const int32_t* f32[RI_V2_FIELD32_COUNT] = {
            h.d_streak.data,
            h.d_first_ms.data,
            h.d_episodes.data,
            h.d_duration_ms.data
        };
        for (int32_t f = 0; f < RI_V2_FIELD32_COUNT; ++f) {
            export_one_field<int32_t>(h, f32[f], h.snap32.data + size_t(f) * pc, patient, cf);
        }
        cuda_check(cudaMemcpyAsync(h.snap_ticks.data, h.d_ticks.data + patient * h.channels,
                                   size_t(h.channels) * sizeof(int64_t), cudaMemcpyDeviceToHost, h.copy.value));
        cuda_check(cudaEventRecord(h.snapshot_done.value, h.copy.value));
        cuda_check(cudaEventSynchronize(h.snapshot_done.value));
        std::memcpy(state64, h.snap64.data, size_t(count64) * sizeof(int64_t));
        std::memcpy(state32, h.snap32.data, size_t(count32) * sizeof(int32_t));
        std::memcpy(ticks, h.snap_ticks.data, size_t(h.channels) * sizeof(int64_t));
    });
}

} // namespace ri

extern "C" {

RI_API const char* ri_backend(void) { return "cuda"; }

/* ========================== Profile v1 (int32) ========================== */

RI_API int32_t ri_create(int32_t nodes, int64_t edges, const int64_t* row,
    const int32_t* pre, const int32_t* weights, int32_t stimulus,
    int32_t patients, int32_t channels, const ri_profile* profile, void** handle) {
    return ri::protect([&] {
        ri::require(handle != nullptr, "handle output is NULL");
        *handle = nullptr;
        *handle = new ri::Cuda(nodes, edges, row, pre, weights, stimulus, patients, channels, profile);
    });
}

RI_API int32_t ri_run(void* handle, int32_t steps, const int32_t* drive,
                      const uint8_t* enabled, int32_t* completed) {
    if (completed) *completed = 0;
    return ri::protect([&] {
        auto& h = static_cast<ri::Cuda&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        auto mask = ri::validate_run(h, steps, drive, enabled, completed);
        if (steps == 0) return;
        if (std::none_of(mask.begin(), mask.end(), [](uint8_t v) { return v != 0; })) {
            *completed = steps;
            return;
        }
        int32_t status = RI_OK;
        ri::device_operation(h, [&] {
            size_t drive_elems = size_t(steps) * size_t(h.lanes);
            h.d_drive32.resize(drive_elems);
            h.h_drive32.resize(drive_elems);
            std::memcpy(h.h_drive32.data, drive, drive_elems * sizeof(int32_t));
            ri::cuda_check(cudaMemcpyAsync(h.d_drive32.data, h.h_drive32.data, drive_elems * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemcpyAsync(h.enabled.data, mask.data(), size_t(h.lanes),
                                           cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemsetAsync(h.error.data, 0, sizeof(int32_t), h.compute.value));
            ri::cuda_check(cudaMemsetAsync(h.completed.data, 0, sizeof(int32_t), h.compute.value));
            dim3 compute_grid((uint32_t(h.nodes) + 7u) / 8u, uint32_t((h.num_slabs + 1) / 2));
            dim3 commit_grid(uint32_t(h.nwords), uint32_t(h.num_slabs));
            int32_t base_p = h.parity;
            for (int32_t t = 0; t < steps; ++t) {
                int32_t cur = base_p ^ (t & 1);
                int32_t nxt = cur ^ 1;
                ri::prepare_tick<<<(h.num_slabs + 31) / 32, 32, 0, h.compute.value>>>(
                    h.num_slabs, h.slab_active[nxt].data, h.error.data);
                ri::cuda_check(cudaGetLastError());
                ri::compute_tick_v1<<<compute_grid, 256, 0, h.compute.value>>>(
                    h.nodes, h.lanes, h.num_slabs, h.nwords, h.stimulus,
                    h.d_row.data, h.d_pre.data, h.d_weights.data,
                    h.d_out32[cur].data, h.d_out32[nxt].data,
                    h.act_bits[cur].data, h.slab_active[cur].data,
                    h.d_drive32.data + size_t(t) * size_t(h.lanes),
                    h.enabled.data, h.profile, h.error.data);
                ri::cuda_check(cudaGetLastError());
                ri::commit_tick_v1<<<commit_grid, 256, 0, h.compute.value>>>(
                    h.nodes, h.lanes, h.nwords, h.d_phase32.data, h.d_out32[nxt].data,
                    h.d_streak.data, h.d_first_ms.data, h.d_episodes.data,
                    h.d_duration_ms.data, h.d_max32.data,
                    h.d_ticks.data, h.enabled.data,
                    h.streak_bits[cur].data,
                    h.act_bits[nxt].data, h.streak_bits[nxt].data, h.slab_active[nxt].data,
                    h.profile, h.error.data);
                ri::cuda_check(cudaGetLastError());
                ri::finish_tick<<<(h.lanes + 127) / 128, 128, 0, h.compute.value>>>(
                    h.lanes, h.d_ticks.data, h.enabled.data, h.error.data, h.completed.data);
                ri::cuda_check(cudaGetLastError());
            }
            ri::cuda_check(cudaMemcpyAsync(&status, h.error.data, sizeof(status), cudaMemcpyDeviceToHost, h.compute.value));
            ri::cuda_check(cudaMemcpyAsync(completed, h.completed.data, sizeof(*completed), cudaMemcpyDeviceToHost, h.compute.value));
            ri::cuda_check(cudaStreamSynchronize(h.compute.value));
        });
        h.parity ^= (*completed & 1);
        for (int32_t lane = 0; lane < h.lanes; ++lane) if (mask[lane]) h.ticks[lane] += *completed;
        if (status != RI_OK)
            throw ri::Error(status, "Integer input/accumulator overflow: failing tick was not committed; inspect completed_steps");
    });
}

RI_API int32_t ri_export_patient(void* handle, int32_t patient, int64_t* ticks,
                                 int32_t* state, int64_t count) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cuda&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::do_export_v1(h, patient, ticks, state, count, 0);
    });
}

RI_API int32_t ri_export_patient_cf(void* handle, int32_t patient, int64_t* ticks,
                                    int32_t* state, int64_t count) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cuda&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::do_export_v1(h, patient, ticks, state, count, 1);
    });
}

RI_API int32_t ri_import_patient(void* handle, int32_t patient, const int64_t* ticks,
                                 const int32_t* state, int64_t count) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cuda&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::validate_snapshot(h, patient, ticks, state, count);
        size_t pc = size_t(h.nodes) * size_t(h.channels);
        ri::device_operation(h, [&] {
            int32_t* fields[RI_FIELD_COUNT] = {
                h.d_phase32.data,
                h.d_out32[h.parity].data,
                h.d_streak.data,
                h.d_first_ms.data,
                h.d_episodes.data,
                h.d_duration_ms.data,
                h.d_max32.data
            };
            for (int32_t f = 0; f < RI_FIELD_COUNT; ++f) {
                ri::import_one_field<int32_t>(h, state + size_t(f) * pc, fields[f], patient);
            }
            ri::cuda_check(cudaMemcpyAsync(h.d_ticks.data + patient * h.channels, ticks,
                                           size_t(h.channels) * sizeof(int64_t), cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemsetAsync(h.slab_active[h.parity].data, 0,
                                           size_t(h.num_slabs) * sizeof(uint32_t), h.compute.value));
            dim3 rb_grid(uint32_t(h.nwords), uint32_t(h.num_slabs));
            ri::rebuild_activity_kernel<int32_t><<<rb_grid, 256, 0, h.compute.value>>>(
                h.nodes, h.lanes, h.nwords, h.d_out32[h.parity].data, h.d_streak.data,
                h.act_bits[h.parity].data, h.streak_bits[h.parity].data, h.slab_active[h.parity].data);
            ri::cuda_check(cudaGetLastError());
            ri::cuda_check(cudaStreamSynchronize(h.compute.value));
        });
        for (int32_t c = 0; c < h.channels; ++c) h.ticks[patient * h.channels + c] = ticks[c];
    });
}

/* ========================== Profile v2 (int64) ========================== */

RI_API int32_t ri_create_v2(int32_t nodes, int64_t edges, const int64_t* row,
    const int32_t* pre, const int64_t* weights, int32_t stimulus,
    int32_t patients, int32_t channels, const ri_profile* profile, void** handle) {
    return ri::protect([&] {
        ri::require(handle != nullptr, "handle output is NULL");
        *handle = nullptr;
        *handle = new ri::Cuda(nodes, edges, row, pre, weights, stimulus, patients, channels, profile);
    });
}

RI_API int32_t ri_run_v2(void* handle, int32_t steps, const int64_t* drive,
                         const uint8_t* enabled, int32_t* completed) {
    if (completed) *completed = 0;
    return ri::protect([&] {
        auto& h = static_cast<ri::Cuda&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        auto mask = ri::validate_run_v2(h, steps, drive, enabled, completed);
        if (steps == 0) return;
        if (std::none_of(mask.begin(), mask.end(), [](uint8_t v) { return v != 0; })) {
            *completed = steps;
            return;
        }
        int32_t status = RI_OK;
        ri::device_operation(h, [&] {
            size_t drive_elems = size_t(steps) * size_t(h.lanes);
            h.d_drive64.resize(drive_elems);
            h.h_drive64.resize(drive_elems);
            std::memcpy(h.h_drive64.data, drive, drive_elems * sizeof(int64_t));
            ri::cuda_check(cudaMemcpyAsync(h.d_drive64.data, h.h_drive64.data, drive_elems * sizeof(int64_t),
                                           cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemcpyAsync(h.enabled.data, mask.data(), size_t(h.lanes),
                                           cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemsetAsync(h.error.data, 0, sizeof(int32_t), h.compute.value));
            ri::cuda_check(cudaMemsetAsync(h.completed.data, 0, sizeof(int32_t), h.compute.value));
            dim3 compute_grid((uint32_t(h.nodes) + 7u) / 8u, uint32_t((h.num_slabs + 1) / 2));
            dim3 commit_grid(uint32_t(h.nwords), uint32_t(h.num_slabs));
            int32_t base_p = h.parity;
            for (int32_t t = 0; t < steps; ++t) {
                int32_t cur = base_p ^ (t & 1);
                int32_t nxt = cur ^ 1;
                ri::prepare_tick<<<(h.num_slabs + 31) / 32, 32, 0, h.compute.value>>>(
                    h.num_slabs, h.slab_active[nxt].data, h.error.data);
                ri::cuda_check(cudaGetLastError());
                ri::compute_tick_v2<<<compute_grid, 256, 0, h.compute.value>>>(
                    h.nodes, h.lanes, h.num_slabs, h.nwords, h.stimulus,
                    h.d_row.data, h.d_pre.data, h.d_weights64.data,
                    h.d_out64[cur].data, h.d_out64[nxt].data,
                    h.act_bits[cur].data, h.slab_active[cur].data,
                    h.d_drive64.data + size_t(t) * size_t(h.lanes),
                    h.enabled.data, h.profile, h.error.data);
                ri::cuda_check(cudaGetLastError());
                ri::commit_tick_v2<<<commit_grid, 256, 0, h.compute.value>>>(
                    h.nodes, h.lanes, h.nwords, h.d_phase64.data, h.d_out64[nxt].data,
                    h.d_streak.data, h.d_first_ms.data, h.d_episodes.data,
                    h.d_duration_ms.data, h.d_max64.data,
                    h.d_ticks.data, h.enabled.data,
                    h.streak_bits[cur].data,
                    h.act_bits[nxt].data, h.streak_bits[nxt].data, h.slab_active[nxt].data,
                    h.profile, h.error.data);
                ri::cuda_check(cudaGetLastError());
                ri::finish_tick<<<(h.lanes + 127) / 128, 128, 0, h.compute.value>>>(
                    h.lanes, h.d_ticks.data, h.enabled.data, h.error.data, h.completed.data);
                ri::cuda_check(cudaGetLastError());
            }
            ri::cuda_check(cudaMemcpyAsync(&status, h.error.data, sizeof(status), cudaMemcpyDeviceToHost, h.compute.value));
            ri::cuda_check(cudaMemcpyAsync(completed, h.completed.data, sizeof(*completed), cudaMemcpyDeviceToHost, h.compute.value));
            ri::cuda_check(cudaStreamSynchronize(h.compute.value));
        });
        h.parity ^= (*completed & 1);
        for (int32_t lane = 0; lane < h.lanes; ++lane) if (mask[lane]) h.ticks[lane] += *completed;
        if (status != RI_OK)
            throw ri::Error(status, "Integer input/accumulator overflow: failing tick was not committed; inspect completed_steps");
    });
}

RI_API int32_t ri_export_patient_v2(void* handle, int32_t patient, int64_t* ticks,
                                    int64_t* state64, int64_t count64,
                                    int32_t* state32, int64_t count32) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cuda&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::do_export_v2(h, patient, ticks, state64, count64, state32, count32, 0);
    });
}

RI_API int32_t ri_export_patient_cf_v2(void* handle, int32_t patient, int64_t* ticks,
                                       int64_t* state64, int64_t count64,
                                       int32_t* state32, int64_t count32) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cuda&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::do_export_v2(h, patient, ticks, state64, count64, state32, count32, 1);
    });
}

RI_API int32_t ri_import_patient_v2(void* handle, int32_t patient, const int64_t* ticks,
                                    const int64_t* state64, int64_t count64,
                                    const int32_t* state32, int64_t count32) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cuda&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::validate_snapshot_v2(h, patient, ticks, state64, count64, state32, count32);
        size_t pc = size_t(h.nodes) * size_t(h.channels);
        ri::device_operation(h, [&] {
            int64_t* f64[RI_V2_FIELD64_COUNT] = {
                h.d_phase64.data,
                h.d_out64[h.parity].data,
                h.d_max64.data
            };
            for (int32_t f = 0; f < RI_V2_FIELD64_COUNT; ++f) {
                ri::import_one_field<int64_t>(h, state64 + size_t(f) * pc, f64[f], patient);
            }
            int32_t* f32[RI_V2_FIELD32_COUNT] = {
                h.d_streak.data,
                h.d_first_ms.data,
                h.d_episodes.data,
                h.d_duration_ms.data
            };
            for (int32_t f = 0; f < RI_V2_FIELD32_COUNT; ++f) {
                ri::import_one_field<int32_t>(h, state32 + size_t(f) * pc, f32[f], patient);
            }
            ri::cuda_check(cudaMemcpyAsync(h.d_ticks.data + patient * h.channels, ticks,
                                           size_t(h.channels) * sizeof(int64_t), cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemsetAsync(h.slab_active[h.parity].data, 0,
                                           size_t(h.num_slabs) * sizeof(uint32_t), h.compute.value));
            dim3 rb_grid(uint32_t(h.nwords), uint32_t(h.num_slabs));
            ri::rebuild_activity_kernel<int64_t><<<rb_grid, 256, 0, h.compute.value>>>(
                h.nodes, h.lanes, h.nwords, h.d_out64[h.parity].data, h.d_streak.data,
                h.act_bits[h.parity].data, h.streak_bits[h.parity].data, h.slab_active[h.parity].data);
            ri::cuda_check(cudaGetLastError());
            ri::cuda_check(cudaStreamSynchronize(h.compute.value));
        });
        for (int32_t c = 0; c < h.channels; ++c) h.ticks[patient * h.channels + c] = ticks[c];
    });
}

} // extern C
