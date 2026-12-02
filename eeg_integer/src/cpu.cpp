#include "host_common.hpp"
#include <atomic>

namespace ri {

struct Cpu : Base {
    std::vector<int32_t> state, next_phase, next_output;
    std::vector<int32_t> active, next_active;
    Cpu(int32_t n, int64_t e, const int64_t* r, const int32_t* p, const int32_t* w,
        int32_t stim, int32_t batch, int32_t ch, const ri_profile* cfg)
        : Base(n, e, r, p, w, stim, batch, ch, cfg), state(RI_FIELD_COUNT * cells, 0),
          next_phase(cells), next_output(cells), active(size_t(lanes), 0), next_active(size_t(lanes), 0) {
        std::fill(state.begin() + RI_FIRST_MS * cells, state.begin() + (RI_FIRST_MS + 1) * cells, -1);
    }
};

} // namespace ri

extern "C" {

RI_API const char* ri_backend(void) { return "cpu"; }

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
        for (int32_t t = 0; t < steps; ++t) {
            std::atomic<int32_t> failure{RI_OK};
            h.next_active = h.active;
            for (int32_t lane = 0; lane < h.lanes; ++lane) if (mask[lane]) h.next_active[lane] = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(h.threads)
#endif
            for (int64_t signed_i = 0; signed_i < int64_t(cells); ++signed_i) {
                size_t i = size_t(signed_i);
                int32_t lane = int32_t(i % h.lanes);
                if (!mask[lane]) continue;
                int32_t node = int32_t(i / h.lanes);
                int64_t sum = 0;
                if (h.active[lane]) {
                    // The immutable row's absolute-weight preflight proves every
                    // possible partial sum fits int64 for valid int32 outputs.
                    for (int64_t e = h.row[node]; e < h.row[node + 1]; ++e) {
                        int32_t amplitude = h.state[RI_OUTPUT * cells + size_t(h.pre[e]) * h.lanes + lane];
                        sum += int64_t(h.weights[e]) * amplitude;
                    }
                }
                int32_t input = 0;
                int32_t external = node == h.stimulus ? drive[size_t(t) * h.lanes + lane] : 0;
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

            /* Separate commit phase makes failure atomic across every patient/channel. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(h.threads)
#endif
            for (int64_t signed_i = 0; signed_i < int64_t(cells); ++signed_i) {
                size_t i = size_t(signed_i);
                int32_t lane = int32_t(i % h.lanes);
                if (!mask[lane]) continue;
                h.state[RI_PHASE * cells + i] = h.next_phase[i];
                h.state[RI_OUTPUT * cells + i] = h.next_output[i];
                if (h.next_output[i] > 0) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                    h.next_active[lane] = 1;
                }
                ri::score(h.profile, h.ticks[lane], h.next_output[i],
                    h.state[RI_STREAK * cells + i], h.state[RI_FIRST_MS * cells + i],
                    h.state[RI_EPISODES * cells + i], h.state[RI_DURATION_MS * cells + i],
                    h.state[RI_MAX_AMP * cells + i]);
            }
            h.active.swap(h.next_active);
            for (int32_t lane = 0; lane < h.lanes; ++lane) if (mask[lane]) ++h.ticks[lane];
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

} // extern C
