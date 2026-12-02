#pragma once

#include "integer_core.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ri {

inline thread_local std::string last_error;

struct Error : std::runtime_error {
    int32_t code;
    Error(int32_t status, const std::string& message) : std::runtime_error(message), code(status) {}
};

inline void require(bool condition, const char* message, int32_t code = RI_BAD_ARGUMENT) {
    if (!condition) throw Error(code, message);
}

template<class F> int32_t protect(F&& operation) noexcept {
    last_error.clear();
    try { operation(); return RI_OK; }
    catch (const Error& e) { last_error = e.what(); return e.code; }
    catch (const std::bad_alloc&) { last_error = "Allocation failed"; return RI_ALLOCATION_ERROR; }
    catch (const std::exception& e) { last_error = e.what(); return RI_BACKEND_ERROR; }
    catch (...) { last_error = "Unknown native error"; return RI_BACKEND_ERROR; }
}

inline void validate_profile(const ri_profile& p) {
    require(p.version == 1, "Unsupported integer arithmetic profile version");
    require(p.amp_frac_bits >= 0 && p.amp_frac_bits <= 30, "amp_frac_bits must be 0..30");
    require(p.weight_frac_bits >= 1 && p.weight_frac_bits <= 30, "weight_frac_bits must be 1..30");
    require(p.threshold_num >= 0 && p.threshold_den > 0, "Threshold requires nonnegative numerator and positive denominator");
    require(p.minimum > 0, "minimum must be positive");
    require(p.warmup_ms >= 0, "warmup_ms must be nonnegative");
}

struct Base {
    ri_profile profile{};
    int32_t nodes, patients, channels, lanes, stimulus;
    int64_t edges;
    size_t cells;
    std::vector<int64_t> row, ticks;
    std::vector<int32_t> pre, weights;
    std::mutex mutex;
    bool poisoned = false;
    int32_t threads = 1;

    Base(int32_t n, int64_t e, const int64_t* r, const int32_t* p, const int32_t* w,
         int32_t stim, int32_t batch, int32_t ch, const ri_profile* cfg)
        : nodes(n), patients(batch), channels(ch), lanes(0), stimulus(stim), edges(e), cells(0) {
        require(cfg != nullptr, "profile is NULL");
        validate_profile(*cfg);
        profile = *cfg;
        require(n > 0 && e >= 0 && e <= INT32_MAX, "nodes must be positive and edges in 0..INT32_MAX");
        require(batch >= 1 && batch <= 32 && ch >= 1 && ch <= 32, "patients and channels must be 1..32");
        require(stim >= 0 && stim < n, "stimulus is outside graph");
        require(r != nullptr && (e == 0 || (p != nullptr && w != nullptr)), "CSR pointer is NULL");
        require(uint64_t(e) <= SIZE_MAX / sizeof(int32_t), "CSR allocation size overflows size_t");
        lanes = batch * ch;
        uint64_t count = uint64_t(n) * uint64_t(lanes);
        require(count <= SIZE_MAX / (RI_FIELD_COUNT * sizeof(int32_t)), "State allocation size overflows size_t");
        cells = size_t(count);
        require(r[0] == 0 && r[n] == e, "CSR row endpoints must be 0 and edges");
        const uint64_t limit = uint64_t(INT64_MAX) / uint64_t(INT32_MAX);
        for (int32_t i = 0; i < n; ++i) {
            require(r[i] >= 0 && r[i] <= r[i + 1] && r[i + 1] <= e, "CSR row offsets are not monotone/in range");
            uint64_t absolute_sum = 0;
            for (int64_t k = r[i]; k < r[i + 1]; ++k) {
                require(p[k] >= 0 && p[k] < n, "CSR source index is outside graph");
                require(w[k] != INT32_MIN, "Weight INT32_MIN is outside the symmetric arithmetic profile");
                uint64_t aw = w[k] < 0 ? uint64_t(-int64_t(w[k])) : uint64_t(w[k]);
                require(aw <= limit - absolute_sum,
                    "CSR row absolute-weight bound cannot prove safe INT64 accumulation for INT32 amplitudes; use fewer weight fraction bits",
                    RI_ACCUMULATOR_OVERFLOW);
                absolute_sum += aw;
            }
        }
        row.assign(r, r + size_t(n) + 1);
        if (e) { pre.assign(p, p + e); weights.assign(w, w + e); }
        ticks.assign(size_t(lanes), 0);
#ifdef _OPENMP
        threads = std::max(1, omp_get_max_threads());
#endif
    }
    virtual ~Base() = default;
};

inline Base& base(void* handle) {
    require(handle != nullptr, "handle is NULL");
    return *static_cast<Base*>(handle);
}

inline void require_healthy(const Base& h) {
    require(!h.poisoned, "Native handle is unusable after a backend/device failure; recreate it from a saved checkpoint", RI_INVALID_STATE);
}

inline std::vector<uint8_t> validate_run(Base& h, int32_t steps, const int32_t* drive,
                                       const uint8_t* enabled, int32_t* completed) {
    require(completed != nullptr, "completed_steps is NULL");
    *completed = 0;
    require(steps >= 0, "steps must be nonnegative");
    require(steps == 0 || drive != nullptr, "drive is NULL");
    require(uint64_t(steps) * uint64_t(h.lanes) <= SIZE_MAX / sizeof(int32_t), "Drive size overflows size_t");
    for (size_t i = 0; i < size_t(steps) * h.lanes; ++i)
        require(drive[i] != INT32_MIN, "Drive INT32_MIN is outside the symmetric arithmetic profile");
    std::vector<uint8_t> mask(size_t(h.lanes), 1);
    for (int32_t l = 0; l < h.lanes; ++l) {
        if (enabled) {
            require(enabled[l] <= 1, "enabled_lanes must contain only 0 or 1");
            mask[l] = enabled[l];
        }
        if (mask[l]) require(h.ticks[l] + int64_t(steps) <= INT32_MAX, "Run would exceed INT32 metric clock limit");
    }
    return mask;
}

inline void validate_snapshot_args(const Base& h, int32_t patient, const int64_t* ticks,
                                   const int32_t* state, int64_t state_count) {
    require(patient >= 0 && patient < h.patients, "patient is outside batch");
    require(ticks != nullptr && state != nullptr, "Snapshot pointer is NULL");
    require(state_count == int64_t(RI_FIELD_COUNT) * h.nodes * h.channels, "Snapshot state_count is incorrect");
}

inline void validate_snapshot(const Base& h, int32_t patient, const int64_t* ticks,
                              const int32_t* state, int64_t state_count) {
    validate_snapshot_args(h, patient, ticks, state, state_count);
    size_t nc = size_t(h.nodes) * h.channels;
    for (int32_t c = 0; c < h.channels; ++c)
        require(ticks[c] >= 0 && ticks[c] <= INT32_MAX, "Snapshot tick is outside 0..INT32_MAX", RI_INVALID_STATE);
    for (size_t i = 0; i < nc; ++i) {
        int32_t c = int32_t(i % size_t(h.channels));
        int64_t scored_ticks = std::max(int64_t(0), ticks[c] - h.profile.warmup_ms);
        int32_t ph = state[RI_PHASE * nc + i];
        int32_t out = state[RI_OUTPUT * nc + i];
        int32_t streak = state[RI_STREAK * nc + i];
        int32_t first = state[RI_FIRST_MS * nc + i];
        int32_t episodes = state[RI_EPISODES * nc + i];
        int32_t duration = state[RI_DURATION_MS * nc + i];
        int32_t maximum = state[RI_MAX_AMP * nc + i];
        require(ph >= -PHASE_HALF && ph < PHASE_HALF, "Snapshot phase is not centered/canonical", RI_INVALID_STATE);
        require(out >= 0 && maximum >= 0, "Snapshot amplitudes must be nonnegative", RI_INVALID_STATE);
        require(out == 0 || (ph >= -PHASE_QUARTER && ph <= PHASE_QUARTER),
                "Snapshot positive output has a closed phase gate", RI_INVALID_STATE);
        require(streak >= 0 && streak <= scored_ticks && episodes >= 0 && duration >= 0 && duration <= scored_ticks,
                "Snapshot metric counters are outside the scored clock", RI_INVALID_STATE);
        require(first >= -1 && first <= scored_ticks, "Snapshot first_ms is outside the scored clock", RI_INVALID_STATE);
        require(int64_t(episodes) * h.profile.minimum <= duration, "Snapshot episode durations are inconsistent", RI_INVALID_STATE);
        if (episodes == 0)
            require(first == -1 && duration == 0, "Snapshot unqualified metrics are inconsistent", RI_INVALID_STATE);
        else
            require(first >= h.profile.minimum, "Snapshot first_ms precedes qualification", RI_INVALID_STATE);
        if (streak >= h.profile.minimum)
            require(episodes > 0 && duration >= streak, "Snapshot qualified streak exceeds its recorded duration", RI_INVALID_STATE);
        else
            require(int64_t(duration) + streak <= scored_ticks,
                    "Snapshot duration plus unfinished streak exceeds scored time", RI_INVALID_STATE);
        if (streak > 0)
            require(above_threshold(out, h.profile), "Snapshot positive streak has no above-threshold output", RI_INVALID_STATE);
        if (scored_ticks > 0)
            require(maximum >= out, "Snapshot max_amp is below current output", RI_INVALID_STATE);
        else
            require(streak == 0 && episodes == 0 && duration == 0 && maximum == 0 && first == -1,
                    "Snapshot contains metrics before warmup", RI_INVALID_STATE);
    }
}

} // namespace ri

extern "C" {
RI_API int32_t ri_abi_version(void) { return 1; }
RI_API const char* ri_last_error(void) { return ri::last_error.c_str(); }
RI_API int32_t ri_round_even(int64_t n, int64_t d, int64_t* result) {
    return ri::protect([&] {
        ri::require(d > 0 && result != nullptr, "round_even requires positive denominator and non-NULL result");
        *result = ri::round_even_ratio(n, d);
    });
}
RI_API int32_t ri_set_threads(void* handle, int32_t threads) {
    return ri::protect([&] {
        auto& h = ri::base(handle);
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::require(threads >= 1 && threads <= 1024, "threads must be 1..1024");
        h.threads = threads;
    });
}
RI_API int32_t ri_destroy(void* handle) {
    return ri::protect([&] { delete static_cast<ri::Base*>(handle); });
}
}
