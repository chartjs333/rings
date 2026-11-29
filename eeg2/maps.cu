// Compiled after matrix.cu so both paths advance the same RINGS phase.
// occupied[word] marks edges whose source had a nonzero output on ANY channel.
// Words use absolute CSR edge indices and may span multiple destination rows.
extern "C" __global__ void maps_step(int nodes, const long long* row, const int* pre,
        const double* weight, const double* old, double* next, double* phase,
        const double* input, int stimulus, double threshold, int minimum, int* streak,
        unsigned int* dirty, const unsigned int* occupied, double* cached,
        int* count, int4* events, int* invalid) {
    int lane = threadIdx.x % 32;
    int node = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (node >= nodes) return;
    unsigned int refresh = __shfl_sync(0xffffffffu, lane == 0 ? dirty[node] : 0u, 0);
    if (lane == 0) dirty[node] = 0;
    long long i = (long long)node * 28 + lane;
    bool was_active = false, is_active = false, changed = false;
    if (lane < 28) {
        double sum = cached[i];
        if (refresh & (1u << lane)) {
            sum = 0.;
            long long begin = row[node], end = row[node + 1];
            for (long long base = begin & ~31LL; base < end; base += 32) {
                unsigned int mask = occupied[base >> 5];
                if (base < begin) mask &= 0xffffffffu << (begin - base);
                if (end - base < 32) mask &= (1u << (end - base)) - 1;
                while (mask) {
                    long long k = base + __ffs(mask) - 1;
                    sum += weight[k] * old[(long long)pre[k] * 28 + lane];
                    mask &= mask - 1;
                }
            }
            cached[i] = sum;
        }
        double u = (node == stimulus ? input[lane] : 0.) + 0.4 * sum;
        double a = rings_phase(phase[i], u);
        if (!isfinite(a)) atomicExch(invalid, 1);
        phase[i] = a;
        double value = fabs(a) <= 3.141592653589793238462643383279502884/2. && u > 0. ? u : 0.;
        next[i] = value;
        int length = streak[i];
        if (length < minimum) {
            if (value > threshold) streak[i] = length + 1;
            else if (length) streak[i] = 0;
        }
        double previous = old[i];
        was_active = previous != 0.;
        is_active = value != 0.;
        changed = value != previous;
    }
    unsigned int channels = __ballot_sync(0xffffffffu, changed);
    if (channels) {
        bool active_now = __any_sync(0xffffffffu, is_active);
        bool active_before = __any_sync(0xffffffffu, was_active);
        int transition = (int)active_now - (int)active_before;
        if (lane == 0) events[atomicAdd(count, 1)] = make_int4(node, channels, transition, 0);
    }
}

extern "C" __global__ void maps_deliver(const int* count, const int4* events,
        const long long* out_row, const int* targets, const long long* csr_edges,
        unsigned int* dirty, unsigned int* occupied) {
    int lane = threadIdx.x % 32;
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int stride = gridDim.x * (blockDim.x / 32);
    for (long long q = warp; q < *count; q += stride) {
        int4 event = events[q];
        for (long long j = out_row[event.x] + lane; j < out_row[event.x + 1]; j += 32) {
            atomicOr(&dirty[targets[j]], (unsigned int)event.y);
            if (event.z) {
                long long edge = csr_edges[j];
                unsigned int bit = 1u << (edge & 31);
                if (event.z > 0) atomicOr(&occupied[edge >> 5], bit);
                else atomicAnd(&occupied[edge >> 5], ~bit);
            }
        }
    }
}
