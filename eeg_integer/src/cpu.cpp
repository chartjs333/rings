#include "host_common.hpp"
#include <atomic>
#include <memory>

namespace ri {

struct Cpu : Base {
    /* Profile v1 storage (int32) */
    std::vector<int32_t> state, next_phase, next_output;
    /* Profile v2 storage (int64 + int32) */
    std::vector<int64_t> state64, next_phase64, next_output64;
    std::vector<int32_t> state32;
    /* Shared lane activity tracking */
    std::vector<int32_t> active;
    std::unique_ptr<std::atomic<int32_t>[]> next_active;

    Cpu(int32_t n, int64_t e, const int64_t* r, const int32_t* p, const int32_t* w,
        int32_t stim, int32_t batch, int32_t ch, const ri_profile* cfg)
        : Base(n, e, r, p, w, stim, batch, ch, cfg),
          state(RI_FIELD_COUNT * cells, 0),
          next_phase(cells), next_output(cells),
          active(size_t(lanes), 0),
          next_active(new std::atomic<int32_t>[size_t(lanes)]) {
        for (int32_t l = 0; l < lanes; ++l) next_active[size_t(l)].store(0, std::memory_order_relaxed);
        std::fill(state.begin() + RI_FIRST_MS * cells, state.begin() + (RI_FIRST_MS + 1) * cells, -1);
    }

    Cpu(int32_t n, int64_t e, const int64_t* r, const int32_t* p, const int64_t* w,
        int32_t stim, int32_t batch, int32_t ch, const ri_profile* cfg)
        : Base(n, e, r, p, w, stim, batch, ch, cfg),
          state64(RI_V2_FIELD64_COUNT * cells, 0),
          next_phase64(cells), next_output64(cells),
          state32(RI_V2_FIELD32_COUNT * cells, 0),
          active(size_t(lanes), 0),
          next_active(new std::atomic<int32_t>[size_t(lanes)]) {
        for (int32_t l = 0; l < lanes; ++l) next_active[size_t(l)].store(0, std::memory_order_relaxed);
        std::fill(state32.begin() + RI_V2_FIRST_MS * cells, state32.begin() + (RI_V2_FIRST_MS + 1) * cells, -1);
    }
};

} // namespace ri

extern "C" {

RI_API const char* ri_backend(void) { return "cpu"; }

/* ========================== Profile v1 (int32) ========================== */

RI_API int32_t ri_create(int32_t nodes, int64_t edges, const int64_t* row,
    const int32_t* pre, const int32_t* weights, int32_t stimulus,
    int32_t patients, int32_t channels, const ri_profile* profile, void** handle) {
    return ri::protect([&] {
        ri::require(handle != nullptr, "handle output is NULL");
        *handle = nullptr;
        *handle = new ri::Cpu(nodes, edges, row, pre, weights, stimulus, patients, channels, profile);
    });
}

RI_API int32_t ri_run(void* handle, int32_t steps, const int32_t* drive,
                      const uint8_t* enabled, int32_t* completed) {
    if (completed) *completed = 0;
    return ri::protect([&] {
        auto& h = static_cast<ri::Cpu&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        auto mask = ri::validate_run(h, steps, drive, enabled, completed);
        if (std::none_of(mask.begin(), mask.end(), [](uint8_t v) { return v != 0; })) {
            *completed = steps;
            return;
        }
        const size_t cells = h.cells;
        const int32_t lanes = h.lanes;
        for (int32_t t = 0; t < steps; ++t) {
            std::atomic<int32_t> failure{RI_OK};
            for (int32_t lane = 0; lane < lanes; ++lane)
                h.next_active[size_t(lane)].store(mask[lane] ? 0 : h.active[lane], std::memory_order_relaxed);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(h.threads)
#endif
            for (int64_t signed_i = 0; signed_i < int64_t(cells); ++signed_i) {
                size_t i = size_t(signed_i);
                int32_t lane = int32_t(i % lanes);
                if (!mask[lane]) continue;
                int32_t node = int32_t(i / lanes);
                int64_t sum = 0;
                if (h.active[lane]) {
                    const int32_t* out_base = h.state.data() + RI_OUTPUT * cells + lane;
                    for (int64_t e = h.row[node]; e < h.row[node + 1]; ++e) {
                        int32_t amplitude = out_base[size_t(h.pre[e]) * lanes];
                        if (amplitude) sum += int64_t(h.weights[e]) * amplitude;
                    }
                }
                int32_t input = 0;
                int32_t external = node == h.stimulus ? drive[size_t(t) * lanes + lane] : 0;
                int32_t status = ri::make_input(sum, external, h.profile, input);
                if (status != RI_OK) {
                    int32_t expected = RI_OK;
                    failure.compare_exchange_strong(expected, status, std::memory_order_relaxed);
                    continue;
                }
                int32_t phase = ri::advance_phase(h.state[RI_PHASE * cells + i], input, h.profile.amp_frac_bits);
                h.next_phase[i] = phase;
                h.next_output[i] = ri::gated_output(phase, input);
            }
            if (failure.load() != RI_OK)
                throw ri::Error(failure.load(), "Integer input/accumulator overflow: failing tick was not committed; inspect completed_steps");

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(h.threads)
#endif
            for (int64_t signed_i = 0; signed_i < int64_t(cells); ++signed_i) {
                size_t i = size_t(signed_i);
                int32_t lane = int32_t(i % lanes);
                if (!mask[lane]) continue;
                h.state[RI_PHASE * cells + i] = h.next_phase[i];
                h.state[RI_OUTPUT * cells + i] = h.next_output[i];
                if (h.next_output[i] > 0) {
                    h.next_active[size_t(lane)].store(1, std::memory_order_relaxed);
                }
                ri::score(h.profile, h.ticks[lane], h.next_output[i],
                    h.state[RI_STREAK * cells + i], h.state[RI_FIRST_MS * cells + i],
                    h.state[RI_EPISODES * cells + i], h.state[RI_DURATION_MS * cells + i],
                    h.state[RI_MAX_AMP * cells + i]);
            }
            for (int32_t lane = 0; lane < lanes; ++lane)
                h.active[lane] = h.next_active[size_t(lane)].load(std::memory_order_relaxed);
            for (int32_t lane = 0; lane < lanes; ++lane) if (mask[lane]) ++h.ticks[lane];
            ++*completed;
        }
    });
}

RI_API int32_t ri_export_patient(void* handle, int32_t patient, int64_t* ticks,
                                 int32_t* state, int64_t count) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cpu&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::validate_snapshot_args(h, patient, ticks, state, count);
        size_t patient_cells = size_t(h.nodes) * h.channels;
        for (int32_t c = 0; c < h.channels; ++c) ticks[c] = h.ticks[patient * h.channels + c];
        for (int32_t f = 0; f < RI_FIELD_COUNT; ++f)
            for (int32_t n = 0; n < h.nodes; ++n)
                std::copy_n(h.state.data() + size_t(f) * h.cells + size_t(n) * h.lanes + patient * h.channels,
                            h.channels, state + size_t(f) * patient_cells + size_t(n) * h.channels);
    });
}

RI_API int32_t ri_export_patient_cf(void* handle, int32_t patient, int64_t* ticks,
                                    int32_t* state, int64_t count) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cpu&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::validate_snapshot_args(h, patient, ticks, state, count);
        size_t patient_cells = size_t(h.nodes) * h.channels;
        for (int32_t c = 0; c < h.channels; ++c) ticks[c] = h.ticks[patient * h.channels + c];
        for (int32_t f = 0; f < RI_FIELD_COUNT; ++f) {
            const int32_t* src_f = h.state.data() + size_t(f) * h.cells + patient * h.channels;
            int32_t* dst_f = state + size_t(f) * patient_cells;
            for (int32_t n = 0; n < h.nodes; ++n) {
                const int32_t* row = src_f + size_t(n) * h.lanes;
                for (int32_t c = 0; c < h.channels; ++c)
                    dst_f[size_t(c) * h.nodes + n] = row[c];
            }
        }
    });
}

RI_API int32_t ri_import_patient(void* handle, int32_t patient, const int64_t* ticks,
                                 const int32_t* state, int64_t count) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cpu&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::validate_snapshot(h, patient, ticks, state, count);
        size_t patient_cells = size_t(h.nodes) * h.channels;
        for (int32_t f = 0; f < RI_FIELD_COUNT; ++f)
            for (int32_t n = 0; n < h.nodes; ++n)
                std::copy_n(state + size_t(f) * patient_cells + size_t(n) * h.channels, h.channels,
                            h.state.data() + size_t(f) * h.cells + size_t(n) * h.lanes + patient * h.channels);
        for (int32_t c = 0; c < h.channels; ++c) {
            int32_t lane = patient * h.channels + c;
            h.ticks[lane] = ticks[c];
            h.active[lane] = 0;
            for (int32_t n = 0; n < h.nodes; ++n)
                if (state[RI_OUTPUT * patient_cells + size_t(n) * h.channels + c] > 0) {
                    h.active[lane] = 1;
                    break;
                }
        }
    });
}

/* ========================== Profile v2 (int64) ========================== */

RI_API int32_t ri_create_v2(int32_t nodes, int64_t edges, const int64_t* row,
    const int32_t* pre, const int64_t* weights, int32_t stimulus,
    int32_t patients, int32_t channels, const ri_profile* profile, void** handle) {
    return ri::protect([&] {
        ri::require(handle != nullptr, "handle output is NULL");
        *handle = nullptr;
        *handle = new ri::Cpu(nodes, edges, row, pre, weights, stimulus, patients, channels, profile);
    });
}

RI_API int32_t ri_run_v2(void* handle, int32_t steps, const int64_t* drive,
                         const uint8_t* enabled, int32_t* completed) {
    if (completed) *completed = 0;
    return ri::protect([&] {
        auto& h = static_cast<ri::Cpu&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        auto mask = ri::validate_run_v2(h, steps, drive, enabled, completed);
        if (std::none_of(mask.begin(), mask.end(), [](uint8_t v) { return v != 0; })) {
            *completed = steps;
            return;
        }
        const size_t cells = h.cells;
        const int32_t lanes = h.lanes;
        for (int32_t t = 0; t < steps; ++t) {
            std::atomic<int32_t> failure{RI_OK};
            for (int32_t lane = 0; lane < lanes; ++lane)
                h.next_active[size_t(lane)].store(mask[lane] ? 0 : h.active[lane], std::memory_order_relaxed);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(h.threads)
#endif
            for (int64_t signed_i = 0; signed_i < int64_t(cells); ++signed_i) {
                size_t i = size_t(signed_i);
                int32_t lane = int32_t(i % lanes);
                if (!mask[lane]) continue;
                int32_t node = int32_t(i / lanes);
                ri::i128 sum{0ULL, 0LL};
                if (h.active[lane]) {
                    const int64_t* out_base = h.state64.data() + RI_V2_OUTPUT * cells + lane;
                    for (int64_t e = h.row[node]; e < h.row[node + 1]; ++e) {
                        int64_t amplitude = out_base[size_t(h.pre[e]) * lanes];
                        if (amplitude) ri::add_s128(sum, ri::mul_s64(h.weights64[e], amplitude));
                    }
                }
                int64_t input = 0;
                int64_t external = node == h.stimulus ? drive[size_t(t) * lanes + lane] : 0LL;
                int32_t status = ri::make_input_v2(sum, external, h.profile, input);
                if (status != RI_OK) {
                    int32_t expected = RI_OK;
                    failure.compare_exchange_strong(expected, status, std::memory_order_relaxed);
                    continue;
                }
                int64_t phase = ri::advance_phase_v2(h.state64[RI_V2_PHASE * cells + i], input, h.profile.amp_frac_bits);
                h.next_phase64[i] = phase;
                h.next_output64[i] = ri::gated_output_v2(phase, input);
            }
            if (failure.load() != RI_OK)
                throw ri::Error(failure.load(), "Integer input/accumulator overflow: failing tick was not committed; inspect completed_steps");

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(h.threads)
#endif
            for (int64_t signed_i = 0; signed_i < int64_t(cells); ++signed_i) {
                size_t i = size_t(signed_i);
                int32_t lane = int32_t(i % lanes);
                if (!mask[lane]) continue;
                h.state64[RI_V2_PHASE * cells + i] = h.next_phase64[i];
                h.state64[RI_V2_OUTPUT * cells + i] = h.next_output64[i];
                if (h.next_output64[i] > 0) {
                    h.next_active[size_t(lane)].store(1, std::memory_order_relaxed);
                }
                ri::score_v2(h.profile, h.ticks[lane], h.next_output64[i],
                    h.state32[RI_V2_STREAK * cells + i], h.state32[RI_V2_FIRST_MS * cells + i],
                    h.state32[RI_V2_EPISODES * cells + i], h.state32[RI_V2_DURATION_MS * cells + i],
                    h.state64[RI_V2_MAX_AMP * cells + i]);
            }
            for (int32_t lane = 0; lane < lanes; ++lane)
                h.active[lane] = h.next_active[size_t(lane)].load(std::memory_order_relaxed);
            for (int32_t lane = 0; lane < lanes; ++lane) if (mask[lane]) ++h.ticks[lane];
            ++*completed;
        }
    });
}

RI_API int32_t ri_export_patient_v2(void* handle, int32_t patient, int64_t* ticks,
                                    int64_t* state64, int64_t count64,
                                    int32_t* state32, int64_t count32) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cpu&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::validate_snapshot_args_v2(h, patient, ticks, state64, count64, state32, count32);
        size_t pc = size_t(h.nodes) * h.channels;
        for (int32_t c = 0; c < h.channels; ++c) ticks[c] = h.ticks[patient * h.channels + c];
        for (int32_t f = 0; f < RI_V2_FIELD64_COUNT; ++f)
            for (int32_t n = 0; n < h.nodes; ++n)
                std::copy_n(h.state64.data() + size_t(f) * h.cells + size_t(n) * h.lanes + patient * h.channels,
                            h.channels, state64 + size_t(f) * pc + size_t(n) * h.channels);
        for (int32_t f = 0; f < RI_V2_FIELD32_COUNT; ++f)
            for (int32_t n = 0; n < h.nodes; ++n)
                std::copy_n(h.state32.data() + size_t(f) * h.cells + size_t(n) * h.lanes + patient * h.channels,
                            h.channels, state32 + size_t(f) * pc + size_t(n) * h.channels);
    });
}

RI_API int32_t ri_export_patient_cf_v2(void* handle, int32_t patient, int64_t* ticks,
                                       int64_t* state64, int64_t count64,
                                       int32_t* state32, int64_t count32) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cpu&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::validate_snapshot_args_v2(h, patient, ticks, state64, count64, state32, count32);
        size_t pc = size_t(h.nodes) * h.channels;
        for (int32_t c = 0; c < h.channels; ++c) ticks[c] = h.ticks[patient * h.channels + c];
        for (int32_t f = 0; f < RI_V2_FIELD64_COUNT; ++f) {
            const int64_t* src_f = h.state64.data() + size_t(f) * h.cells + patient * h.channels;
            int64_t* dst_f = state64 + size_t(f) * pc;
            for (int32_t n = 0; n < h.nodes; ++n) {
                const int64_t* row = src_f + size_t(n) * h.lanes;
                for (int32_t c = 0; c < h.channels; ++c)
                    dst_f[size_t(c) * h.nodes + n] = row[c];
            }
        }
        for (int32_t f = 0; f < RI_V2_FIELD32_COUNT; ++f) {
            const int32_t* src_f = h.state32.data() + size_t(f) * h.cells + patient * h.channels;
            int32_t* dst_f = state32 + size_t(f) * pc;
            for (int32_t n = 0; n < h.nodes; ++n) {
                const int32_t* row = src_f + size_t(n) * h.lanes;
                for (int32_t c = 0; c < h.channels; ++c)
                    dst_f[size_t(c) * h.nodes + n] = row[c];
            }
        }
    });
}

RI_API int32_t ri_import_patient_v2(void* handle, int32_t patient, const int64_t* ticks,
                                    const int64_t* state64, int64_t count64,
                                    const int32_t* state32, int64_t count32) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cpu&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::validate_snapshot_v2(h, patient, ticks, state64, count64, state32, count32);
        size_t pc = size_t(h.nodes) * h.channels;
        for (int32_t f = 0; f < RI_V2_FIELD64_COUNT; ++f)
            for (int32_t n = 0; n < h.nodes; ++n)
                std::copy_n(state64 + size_t(f) * pc + size_t(n) * h.channels, h.channels,
                            h.state64.data() + size_t(f) * h.cells + size_t(n) * h.lanes + patient * h.channels);
        for (int32_t f = 0; f < RI_V2_FIELD32_COUNT; ++f)
            for (int32_t n = 0; n < h.nodes; ++n)
                std::copy_n(state32 + size_t(f) * pc + size_t(n) * h.channels, h.channels,
                            h.state32.data() + size_t(f) * h.cells + size_t(n) * h.lanes + patient * h.channels);
        for (int32_t c = 0; c < h.channels; ++c) {
            int32_t lane = patient * h.channels + c;
            h.ticks[lane] = ticks[c];
            h.active[lane] = 0;
            for (int32_t n = 0; n < h.nodes; ++n)
                if (state64[RI_V2_OUTPUT * pc + size_t(n) * h.channels + c] > 0) {
                    h.active[lane] = 1;
                    break;
                }
        }
    });
}

} // extern C
