#include "host_common.hpp"
#include <cuda_runtime.h>

/* CUDA backend for arithmetic profile 1. No floating-point instructions are
 * used by the simulation kernels. Compile this translation unit with nvcc.
 * One warp covers 32 independent lanes of one destination neuron; immutable
 * CSR/weights are shared by all patients. The CPU uses the same core header.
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

struct Cuda : Base {
    Stream compute, copy;
    Event snapshot_ready, snapshot_done;
    DeviceArray<int64_t> d_row, d_ticks;
    DeviceArray<int32_t> d_pre, d_weights, state, next_phase, next_output, drive;
    DeviceArray<int32_t> active, next_active;
    DeviceArray<uint8_t> enabled;
    DeviceArray<int32_t> error, completed;
    PinnedArray<int32_t> snapshot;
    PinnedArray<int64_t> snapshot_ticks;

    Cuda(int32_t n, int64_t e, const int64_t* r, const int32_t* p, const int32_t* w,
         int32_t stim, int32_t batch, int32_t ch, const ri_profile* cfg)
        : Base(n, e, r, p, w, stim, batch, ch, cfg) {
        d_row.resize(row.size()); d_pre.resize(pre.size()); d_weights.resize(weights.size());
        d_ticks.resize(size_t(lanes)); enabled.resize(size_t(lanes));
        active.resize(size_t(lanes)); next_active.resize(size_t(lanes));
        state.resize(RI_FIELD_COUNT * cells);
        next_phase.resize(cells); next_output.resize(cells);
        error.resize(1); completed.resize(1);
        cuda_check(cudaMemcpyAsync(d_row.data, row.data(), row.size() * sizeof(int64_t), cudaMemcpyHostToDevice, compute.value));
        if (edges) {
            cuda_check(cudaMemcpyAsync(d_pre.data, pre.data(), pre.size() * sizeof(int32_t), cudaMemcpyHostToDevice, compute.value));
            cuda_check(cudaMemcpyAsync(d_weights.data, weights.data(), weights.size() * sizeof(int32_t), cudaMemcpyHostToDevice, compute.value));
        }
        cuda_check(cudaMemsetAsync(state.data, 0, RI_FIELD_COUNT * cells * sizeof(int32_t), compute.value));
        cuda_check(cudaMemsetAsync(state.data + RI_FIRST_MS * cells, 0xff, cells * sizeof(int32_t), compute.value));
        cuda_check(cudaMemsetAsync(d_ticks.data, 0, size_t(lanes) * sizeof(int64_t), compute.value));
        cuda_check(cudaMemsetAsync(active.data, 0, size_t(lanes) * sizeof(int32_t), compute.value));
        // Never rely on default-stream ordering with cudaStreamNonBlocking.
        cuda_check(cudaStreamSynchronize(compute.value));
    }
    ~Cuda() override {
        cudaStreamSynchronize(compute.value);
        cudaStreamSynchronize(copy.value);
    }
};

__global__ void compute_tick(int32_t nodes, int32_t lanes, int32_t stimulus,
    const int64_t* row, const int32_t* pre, const int32_t* weights,
    const int32_t* state, int32_t* next_phase, int32_t* next_output,
    const int32_t* drive, const uint8_t* enabled, const int32_t* active,
    ri_profile profile, int32_t* error) {
    if (*error != RI_OK) return;
    int32_t node = int32_t(blockIdx.x) * (int32_t(blockDim.x) / 32) + int32_t(threadIdx.x) / 32;
    int32_t lane = int32_t(blockIdx.y) * 32 + (int32_t(threadIdx.x) & 31);
    if (node >= nodes || lane >= lanes || !enabled[lane]) return;
    size_t cells = size_t(nodes) * lanes;
    size_t index = size_t(node) * lanes + lane;
    int64_t sum = 0;
    if (active[lane]) {
        // Absolute row bounds were proved on the host for every partial sum.
        // A lane with no previous positive output skips the entire CSR walk,
        // while all of its phase clocks still advance normally below.
        for (int64_t e = row[node]; e < row[node + 1]; ++e) {
            int32_t amplitude = state[RI_OUTPUT * cells + size_t(pre[e]) * lanes + lane];
            sum += int64_t(weights[e]) * amplitude;
        }
    }
    int32_t input = 0;
    int32_t status = make_input(sum, node == stimulus ? drive[lane] : 0, profile, input);
    if (status != RI_OK) { atomicCAS(error, RI_OK, status); return; }
    int32_t phase = advance_phase(state[RI_PHASE * cells + index], input, profile.amp_frac_bits);
    next_phase[index] = phase;
    next_output[index] = gated_output(phase, input);
}

__global__ void commit_tick(size_t cells, int32_t lanes, int32_t* state,
    const int32_t* next_phase, const int32_t* next_output, const int64_t* ticks,
    const uint8_t* enabled, int32_t* next_active, ri_profile profile, const int32_t* error) {
    if (*error != RI_OK) return;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < cells; i += size_t(gridDim.x) * blockDim.x) {
        int32_t lane = int32_t(i % lanes);
        if (!enabled[lane]) continue;
        state[RI_PHASE * cells + i] = next_phase[i];
        state[RI_OUTPUT * cells + i] = next_output[i];
        if (next_output[i] > 0) atomicExch(next_active + lane, 1);
        score(profile, ticks[lane], next_output[i],
              state[RI_STREAK * cells + i], state[RI_FIRST_MS * cells + i],
              state[RI_EPISODES * cells + i], state[RI_DURATION_MS * cells + i],
              state[RI_MAX_AMP * cells + i]);
    }
}

__global__ void finish_tick(int32_t lanes, int64_t* ticks, const uint8_t* enabled,
                           int32_t* active, const int32_t* next_active,
                           const int32_t* error, int32_t* completed) {
    if (*error != RI_OK) return;
    int32_t lane = int32_t(blockIdx.x * blockDim.x + threadIdx.x);
    if (lane < lanes && enabled[lane]) {
        ++ticks[lane];
        active[lane] = next_active[lane];
    }
    if (lane == 0) ++*completed;
}

template<class F> void device_operation(Cuda& h, F&& op) {
    try { op(); }
    catch (const Error& e) {
        if (e.code == RI_BACKEND_ERROR) h.poisoned = true;
        throw;
    }
}

} // namespace ri

extern "C" {

RI_API const char* ri_backend(void) { return "cuda"; }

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
            h.drive.resize(size_t(steps) * h.lanes);
            ri::cuda_check(cudaMemcpyAsync(h.drive.data, drive, size_t(steps) * h.lanes * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemcpyAsync(h.enabled.data, mask.data(), size_t(h.lanes),
                                          cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemsetAsync(h.error.data, 0, sizeof(int32_t), h.compute.value));
            ri::cuda_check(cudaMemsetAsync(h.completed.data, 0, sizeof(int32_t), h.compute.value));
            dim3 grid((uint32_t(h.nodes) + 7) / 8, (uint32_t(h.lanes) + 31) / 32);
            uint32_t commit_blocks = uint32_t(std::min<size_t>((h.cells + 255) / 256, 65535));
            for (int32_t t = 0; t < steps; ++t) {
                ri::cuda_check(cudaMemsetAsync(h.next_active.data, 0, size_t(h.lanes) * sizeof(int32_t), h.compute.value));
                ri::compute_tick<<<grid, 256, 0, h.compute.value>>>(h.nodes, h.lanes, h.stimulus,
                    h.d_row.data, h.d_pre.data, h.d_weights.data, h.state.data,
                    h.next_phase.data, h.next_output.data, h.drive.data + size_t(t) * h.lanes,
                    h.enabled.data, h.active.data, h.profile, h.error.data);
                ri::cuda_check(cudaGetLastError());
                ri::commit_tick<<<commit_blocks, 256, 0, h.compute.value>>>(h.cells, h.lanes, h.state.data,
                    h.next_phase.data, h.next_output.data, h.d_ticks.data, h.enabled.data,
                    h.next_active.data, h.profile, h.error.data);
                ri::cuda_check(cudaGetLastError());
                ri::finish_tick<<<(h.lanes + 127) / 128, 128, 0, h.compute.value>>>(h.lanes,
                    h.d_ticks.data, h.enabled.data, h.active.data, h.next_active.data,
                    h.error.data, h.completed.data);
                ri::cuda_check(cudaGetLastError());
            }
            ri::cuda_check(cudaMemcpyAsync(&status, h.error.data, sizeof(status), cudaMemcpyDeviceToHost, h.compute.value));
            ri::cuda_check(cudaMemcpyAsync(completed, h.completed.data, sizeof(*completed), cudaMemcpyDeviceToHost, h.compute.value));
            ri::cuda_check(cudaStreamSynchronize(h.compute.value));
        });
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
        ri::validate_snapshot_args(h, patient, ticks, state, count);
        ri::device_operation(h, [&] {
            size_t patient_cells = size_t(h.nodes) * h.channels;
            h.snapshot.resize(RI_FIELD_COUNT * patient_cells);
            h.snapshot_ticks.resize(size_t(h.channels));
            /* The handle mutex freezes compute for this boundary snapshot.
             * Events order the dedicated copy stream; only D2H completion is
             * awaited here. Python may write the returned RAM image to disk
             * asynchronously while the following compute chunk runs.
             */
            ri::cuda_check(cudaEventRecord(h.snapshot_ready.value, h.compute.value));
            ri::cuda_check(cudaStreamWaitEvent(h.copy.value, h.snapshot_ready.value, 0));
            for (int32_t f = 0; f < RI_FIELD_COUNT; ++f)
                ri::cuda_check(cudaMemcpy2DAsync(h.snapshot.data + size_t(f) * patient_cells,
                    size_t(h.channels) * sizeof(int32_t),
                    h.state.data + size_t(f) * h.cells + patient * h.channels,
                    size_t(h.lanes) * sizeof(int32_t), size_t(h.channels) * sizeof(int32_t),
                    size_t(h.nodes), cudaMemcpyDeviceToHost, h.copy.value));
            ri::cuda_check(cudaMemcpyAsync(h.snapshot_ticks.data, h.d_ticks.data + patient * h.channels,
                size_t(h.channels) * sizeof(int64_t), cudaMemcpyDeviceToHost, h.copy.value));
            ri::cuda_check(cudaEventRecord(h.snapshot_done.value, h.copy.value));
            ri::cuda_check(cudaEventSynchronize(h.snapshot_done.value));
            std::memcpy(state, h.snapshot.data, size_t(count) * sizeof(int32_t));
            std::memcpy(ticks, h.snapshot_ticks.data, size_t(h.channels) * sizeof(int64_t));
        });
    });
}

RI_API int32_t ri_import_patient(void* handle, int32_t patient, const int64_t* ticks,
                                 const int32_t* state, int64_t count) {
    return ri::protect([&] {
        auto& h = static_cast<ri::Cuda&>(ri::base(handle));
        std::lock_guard<std::mutex> lock(h.mutex);
        ri::require_healthy(h);
        ri::validate_snapshot(h, patient, ticks, state, count);
        size_t patient_cells = size_t(h.nodes) * h.channels;
        std::vector<int32_t> active(size_t(h.channels), 0);
        for (int32_t n = 0; n < h.nodes; ++n)
            for (int32_t c = 0; c < h.channels; ++c)
                if (state[RI_OUTPUT * patient_cells + size_t(n) * h.channels + c] > 0) active[c] = 1;
        ri::device_operation(h, [&] {
            for (int32_t f = 0; f < RI_FIELD_COUNT; ++f)
                ri::cuda_check(cudaMemcpy2DAsync(h.state.data + size_t(f) * h.cells + patient * h.channels,
                    size_t(h.lanes) * sizeof(int32_t), state + size_t(f) * patient_cells,
                    size_t(h.channels) * sizeof(int32_t), size_t(h.channels) * sizeof(int32_t),
                    size_t(h.nodes), cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemcpyAsync(h.d_ticks.data + patient * h.channels, ticks,
                size_t(h.channels) * sizeof(int64_t), cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaMemcpyAsync(h.active.data + patient * h.channels, active.data(),
                size_t(h.channels) * sizeof(int32_t), cudaMemcpyHostToDevice, h.compute.value));
            ri::cuda_check(cudaStreamSynchronize(h.compute.value));
        });
        for (int32_t c = 0; c < h.channels; ++c) h.ticks[patient * h.channels + c] = ticks[c];
    });
}

} // extern C
