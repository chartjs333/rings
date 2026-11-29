#include <jni.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<typename T> struct Buffer {
    T* data = nullptr;
    void allocate(size_t n) {
        if (n) check(cudaMalloc(&data, n * sizeof(T)));
    }
    ~Buffer() { if (data) cudaFree(data); }
};

struct State {
    int nodes;
    Buffer<jlong> row;
    Buffer<jint> pre;
    Buffer<double> weight, current, next, phase;
    Buffer<jbyte> gate;
    std::vector<double> host;
    std::vector<jbyte> hostGate;
    explicit State(int n) : nodes(n), host(n), hostGate(n) {}
};

template<typename T, typename A>
void upload(JNIEnv* env, A array, Buffer<T>& target) {
    size_t n = env->GetArrayLength(array);
    target.allocate(n);
    if (!n) return;
    void* source = env->GetPrimitiveArrayCritical(array, nullptr);
    if (!source) throw std::runtime_error("Could not access graph array");
    auto status = cudaMemcpy(target.data, source, n * sizeof(T), cudaMemcpyHostToDevice);
    env->ReleasePrimitiveArrayCritical(array, source, JNI_ABORT);
    check(status);
}

__global__ void update(int nodes, const jlong* row, const jint* pre, const double* weight,
        const double* current, double* next, double* phase, jbyte* gate, int stimulus,
        double input, double increment, double gain, double dt, double coupling, double width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nodes) return;
    double sum = 0;
    for (jlong k = row[i]; k < row[i+1]; ++k) sum += weight[k] * current[pre[k]];
    double u = (i == stimulus ? input : 0.0) + coupling * sum;
    double raw = phase[i] + increment + gain * u * dt;
    if (!isfinite(raw) || !isfinite(u)) {
        next[i] = CUDART_NAN;  // Host checks the aggregate before publishing a step.
        return;
    }
    constexpr double pi = 3.141592653589793238462643383279502884;
    constexpr double tau = 2 * pi;
    double a = fabs(raw) <= 1048576.0 ? raw - tau * floor((raw + pi) * (1.0 / tau))
                                       : remainder(raw, tau);
    if (a < -pi) a += tau;
    if (a >= pi) a -= tau;
    phase[i] = a;
    gate[i] = fabs(a) <= width;
    next[i] = gate[i] && u > 0 ? u : 0.0;
}

void fail(JNIEnv* env, const std::exception& error) {
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), error.what());
}
}

extern "C" JNIEXPORT jlong JNICALL Java_EegSimulation_cudaCreate(
        JNIEnv* env, jclass, jlongArray row, jintArray pre, jdoubleArray weight) {
    try {
        int n = env->GetArrayLength(row) - 1;
        auto s = std::make_unique<State>(n);
        upload(env, row, s->row);
        upload(env, pre, s->pre);
        upload(env, weight, s->weight);
        s->current.allocate(n);
        s->next.allocate(n);
        s->phase.allocate(n);
        s->gate.allocate(n);
        check(cudaMemset(s->current.data, 0, n * sizeof(double)));
        check(cudaMemset(s->phase.data, 0, n * sizeof(double)));
        return reinterpret_cast<jlong>(s.release());
    } catch (const std::exception& error) { fail(env, error); return 0; }
}

extern "C" JNIEXPORT void JNICALL Java_EegSimulation_cudaStep(JNIEnv* env, jclass,
        jlong handle, jint stimulus, jdouble input, jdouble increment, jdouble gain, jdouble dt,
        jdouble coupling, jdouble width, jdoubleArray activity, jdoubleArray phase, jbyteArray gate) {
    auto& s = *reinterpret_cast<State*>(handle);
    try {
        int n = s.nodes;
        update<<<(n - 1) / 256 + 1, 256>>>(n, s.row.data, s.pre.data, s.weight.data, s.current.data,
                s.next.data, s.phase.data, s.gate.data, stimulus, input, increment, gain, dt, coupling, width);
        check(cudaGetLastError());
        check(cudaMemcpy(s.host.data(), s.next.data, n * sizeof(double), cudaMemcpyDeviceToHost));
        env->SetDoubleArrayRegion(activity, 0, n, s.host.data());
        if (env->ExceptionCheck()) return;
        if (phase) {
            check(cudaMemcpy(s.host.data(), s.phase.data, n * sizeof(double), cudaMemcpyDeviceToHost));
            env->SetDoubleArrayRegion(phase, 0, n, s.host.data());
            if (env->ExceptionCheck()) return;
            check(cudaMemcpy(s.hostGate.data(), s.gate.data, n, cudaMemcpyDeviceToHost));
            env->SetByteArrayRegion(gate, 0, n, s.hostGate.data());
        }
        std::swap(s.current.data, s.next.data);
    } catch (const std::exception& error) { fail(env, error); }
}

extern "C" JNIEXPORT void JNICALL Java_EegSimulation_cudaFree(JNIEnv*, jclass, jlong handle) {
    delete reinterpret_cast<State*>(handle);
}
