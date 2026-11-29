#ifndef RINGS_PHASE_HELPER
#define RINGS_PHASE_HELPER
__device__ inline double rings_phase(double previous, double u) {
    const double pi = 3.141592653589793238462643383279502884;
    const double tau = 2. * pi;
    double raw = previous + (tau * 10. * .001) + u * .001;
    if (!isfinite(raw) || !isfinite(u)) return __longlong_as_double(0x7ff8000000000000LL);
    double a = fabs(raw) <= 1048576. ? raw - tau * floor((raw + pi) * (1. / tau))
                                      : remainder(raw, tau);
    if (a < -pi) a += tau;
    if (a >= pi) a -= tau;
    return a;
}
#endif

// Each warp covers one CSR row. Its first 28 lanes own independent EEG columns.
extern "C" __global__ void matrix_step(int nodes, const long long* row, const int* pre,
        const double* weight, const double* old, double* next, double* phase,
        unsigned char* gate, const double* input, int stimulus, double threshold,
        int minimum, long long step, double* peak, long long* peak_step,
        long long* first, long long* above, int* run, int* longest
#ifdef USE_EVENT_QUEUE
        , const unsigned int* dirty, double* cached
#endif
        ) {
    int lane = threadIdx.x % 32;
    int node = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (node >= nodes || lane >= 28) return;
    long long i = (long long)node * 28 + lane;
#ifdef USE_PROJECTED_INPUT
    double sum = old[i];
#else
    double sum = 0;
#ifdef USE_EVENT_QUEUE
    if (!(dirty[node] & (1u << lane))) {
        sum = cached[i];
    } else
#endif
    {
        for (long long k = row[node]; k < row[node+1]; ++k)
            sum += weight[k] * old[(long long)pre[k] * 28 + lane];
#ifdef USE_EVENT_QUEUE
        cached[i] = sum;
#endif
    }
#endif
    double u = (node == stimulus ? input[lane] : 0.) + 0.4 * sum;
    double a = rings_phase(phase[i], u);
    if (!isfinite(a)) { next[i] = a; return; }
    phase[i] = a;
    gate[i] = fabs(a) <= 3.141592653589793238462643383279502884/2.;
    double value = gate[i] && u > 0. ? u : 0.;
    next[i] = value;
    if (value > peak[i]) { peak[i] = value; peak_step[i] = step; }
    if (value > threshold) {
        ++above[i];
        if (run[i] < 2147483647) ++run[i];
        if (run[i] > longest[i]) longest[i] = run[i];
        if (run[i] >= minimum && first[i] == 0) first[i] = step;
    } else run[i] = 0;
}

#if defined(USE_EVENT_QUEUE) || defined(USE_DELTA_QUEUE)
// The source queue has exactly nodes slots. At most one item is published per warp/node.
extern "C" __global__ void publish_changes(int nodes, const double* current, const double* previous,
        int* count, int2* items) {
    int lane = threadIdx.x % 32;
    int node = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (node >= nodes) return;
    long long i = (long long)node * 28 + lane;
    bool changed = lane < 28 && current[i] != previous[i];
    unsigned int mask = __ballot_sync(0xffffffffu, changed);
    if (lane == 0 && mask) {
        int pos = atomicAdd(count, 1);
        items[pos] = make_int2(node, (int)mask);
    }
}

extern "C" __global__ void deliver_changes(const int* count, const int2* items,
        const long long* offsets, const int* targets, unsigned int* dirty) {
    int lane = threadIdx.x % 32;
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int stride = gridDim.x * (blockDim.x / 32);
    for (long long q = warp; q < *count; q += stride) {
        int2 item = items[q];
        for (long long k = offsets[item.x] + lane; k < offsets[item.x + 1]; k += 32)
            atomicOr(&dirty[targets[k]], (unsigned int)item.y);
    }
}
#endif

#if defined(USE_EVENT_QUEUE) || defined(USE_DELTA_QUEUE)
// For profiling, separate the ordered refresh from phase/response updates.
// Delta mode also uses this kernel for a periodic fresh sum of the current state.
extern "C" __global__ void refresh_projection(int nodes, const long long* row, const int* pre,
        const double* weight, const double* current, double* cached, const unsigned int* dirty,
        int refresh_all) {
    int lane = threadIdx.x % 32;
    int node = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (node >= nodes || lane >= 28) return;
    if (!refresh_all && !(dirty[node] & (1u << lane))) return;
    double sum = 0;
    for (long long k = row[node]; k < row[node+1]; ++k)
        sum += weight[k] * current[(long long)pre[k] * 28 + lane];
    cached[(long long)node * 28 + lane] = sum;
}
#endif

#ifdef USE_DELTA_QUEUE
// A block handles one published source at a time. Each warp handles distinct outgoing
// edges and its lanes cover EEG channels. Every atomic add targets a single double.
extern "C" __global__ void scatter_deltas(const int* count, const int2* items,
        const long long* offsets, const int* targets, const double* weights,
        const double* current, const double* previous, double* cached) {
    int lane = threadIdx.x % 32;
    if (lane >= 28) return;
    int warp = threadIdx.x / 32;
    for (long long q = blockIdx.x; q < *count; q += gridDim.x) {
        int2 item = items[q];
        if (!((unsigned int)item.y & (1u << lane))) continue;
        long long index = (long long)item.x * 28 + lane;
        double change = current[index] - previous[index];
        for (long long k = offsets[item.x] + warp; k < offsets[item.x + 1]; k += blockDim.x / 32) {
            atomicAdd(&cached[(long long)targets[k] * 28 + lane], weights[k] * change);
        }
    }
}
#endif
