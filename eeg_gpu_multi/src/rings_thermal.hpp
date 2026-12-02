#pragma once

#include "rings_gpu_common.hpp"
#include <chrono>
#include <mutex>
#include <thread>

namespace rings {

struct ThermalConfig {
    bool enabled = true;
    int pollMs = 500;
    double gpuPauseTempC = 80.0;
    double gpuResumeTempC = 70.0;
    double cpuPauseTempC = 88.0;
    double cpuResumeTempC = 76.0;
    double gpuPowerLimitW = 0.0;    // 0 = leave default
    int gpuMaxClockMhz = 0;         // 0 = leave default
    int gpuDutyPct = 100;           // 10..100 user-space duty-cycle pacing (works without admin!)
    double gpuTargetTempC = 0.0;    // 0 = disabled; >0 = smooth adaptive pacing before hard pause
    std::string cpuTempFile;        // optional external file containing CPU temp in Celsius
};

struct ThermalReading {
    bool gpuValid = false;
    double gpuTempC = 0.0;
    double gpuPowerW = 0.0;
    double gpuPowerLimitW = 0.0;
    int gpuClockMhz = 0;
    int gpuMemClockMhz = 0;
    uint64_t gpuThrottleReasons = 0;
    double vramUsedMb = 0.0;
    double vramTotalMb = 0.0;

    bool cpuTempValid = false;
    double cpuTempC = 0.0;
    std::string cpuTempSource;
    double cpuUtilPct = 0.0;
};

struct ThermalSummary {
    double maxGpuTempC = 0.0;
    double avgGpuTempC = 0.0;
    double maxGpuPowerW = 0.0;
    double avgGpuPowerW = 0.0;
    double maxCpuTempC = 0.0;
    double maxCpuUtilPct = 0.0;
    double avgCpuUtilPct = 0.0;
    int thermalPauses = 0;
    double totalThermalPauseSec = 0.0;
    int samples = 0;
    bool gpuPowerLimitApplied = false;
    bool gpuClockLimitApplied = false;
    std::string gpuPowerLimitNote;
    std::string gpuClockLimitNote;
    std::string cpuTempSource;
};

// Minimal NVML ABI definitions for dynamic loading of nvml.dll (zero external SDK dependency)
using nvmlReturn_t = int;
using nvmlDevice_t = void*;
struct nvmlMemory_t {
    uint64_t total;
    uint64_t free;
    uint64_t used;
};

class ThermalWatchdog {
public:
    explicit ThermalWatchdog(const ThermalConfig& cfg, int cudaDeviceIndex = 0)
        : cfg_(cfg), deviceIndex_(cudaDeviceIndex) {}

    ~ThermalWatchdog() { stop(); }

    void start() {
        init_nvml();
        apply_gpu_limits();
        probe_cpu_temp_source();
        sample_once();
        running_.store(true);
        worker_ = std::thread([this]() { run_loop(); });
    }

    void stop() {
        bool wasRunning = running_.exchange(false);
        if (wasRunning && worker_.joinable()) worker_.join();
        restore_gpu_limits();
        shutdown_nvml();
    }

    bool is_overheated() const { return overheated_.load(std::memory_order_relaxed); }

    std::string overheat_reason() const {
        std::lock_guard<std::mutex> lk(mu_);
        return overheatReason_;
    }

    ThermalReading latest() const {
        std::lock_guard<std::mutex> lk(mu_);
        return latest_;
    }

    ThermalSummary summary() const {
        std::lock_guard<std::mutex> lk(mu_);
        ThermalSummary s = summary_;
        if (s.samples > 0) {
            s.avgGpuTempC = sumGpuTemp_ / s.samples;
            s.avgGpuPowerW = sumGpuPower_ / s.samples;
            s.avgCpuUtilPct = sumCpuUtil_ / s.samples;
        }
        return s;
    }

    void record_pause_event(double pausedSec) {
        std::lock_guard<std::mutex> lk(mu_);
        summary_.thermalPauses++;
        summary_.totalThermalPauseSec += pausedSec;
    }

    // Computes adaptive/configured sleep duration after a GPU burst of burstSec seconds.
    // Returns 0.0 when running at 100% duty and below adaptive target temp.
    double compute_pacing_sleep_sec(double burstSec) const {
        if (burstSec <= 0.0) return 0.0;
        int effDuty = std::clamp(cfg_.gpuDutyPct, 10, 100);
        if (cfg_.gpuTargetTempC > 0.0) {
            ThermalReading r = latest();
            if (r.gpuValid && r.gpuTempC > cfg_.gpuTargetTempC - 2.0) {
                // Smooth proportional duty reduction as GPU approaches target temperature
                double over = r.gpuTempC - (cfg_.gpuTargetTempC - 2.0);
                int dynDuty = (int)std::lround(100.0 - over * 12.0);
                dynDuty = std::clamp(dynDuty, 20, 100);
                effDuty = std::min(effDuty, dynDuty);
            }
        }
        if (effDuty >= 100) return 0.0;
        return burstSec * (100.0 - effDuty) / (double)effDuty;
    }

    const ThermalConfig& config() const { return cfg_; }

private:
    static constexpr nvmlReturn_t NVML_SUCCESS = 0;
    static constexpr nvmlReturn_t NVML_ERROR_NO_PERMISSION = 4;
    static constexpr nvmlReturn_t NVML_ERROR_NOT_SUPPORTED = 3;

    using fn_nvmlInit = nvmlReturn_t (*)();
    using fn_nvmlShutdown = nvmlReturn_t (*)();
    using fn_nvmlDeviceGetHandleByIndex = nvmlReturn_t (*)(unsigned int, nvmlDevice_t*);
    using fn_nvmlDeviceGetTemperature = nvmlReturn_t (*)(nvmlDevice_t, int, unsigned int*);
    using fn_nvmlDeviceGetPowerUsage = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*);
    using fn_nvmlDeviceGetEnforcedPowerLimit = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*);
    using fn_nvmlDeviceGetPowerManagementLimit = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*);
    using fn_nvmlDeviceGetPowerManagementDefaultLimit = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*);
    using fn_nvmlDeviceGetPowerManagementLimitConstraints = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*, unsigned int*);
    using fn_nvmlDeviceSetPowerManagementLimit = nvmlReturn_t (*)(nvmlDevice_t, unsigned int);
    using fn_nvmlDeviceGetClockInfo = nvmlReturn_t (*)(nvmlDevice_t, int, unsigned int*);
    using fn_nvmlDeviceGetMemoryInfo = nvmlReturn_t (*)(nvmlDevice_t, nvmlMemory_t*);
    using fn_nvmlDeviceGetCurrentClocksThrottleReasons = nvmlReturn_t (*)(nvmlDevice_t, unsigned long long*);
    using fn_nvmlDeviceSetGpuLockedClocks = nvmlReturn_t (*)(nvmlDevice_t, unsigned int, unsigned int);
    using fn_nvmlDeviceResetGpuLockedClocks = nvmlReturn_t (*)(nvmlDevice_t);
    using fn_nvmlErrorString = const char* (*)(nvmlReturn_t);

    ThermalConfig cfg_;
    int deviceIndex_ = 0;
    std::atomic<bool> running_{false};
    std::atomic<bool> overheated_{false};
    std::thread worker_;
    mutable std::mutex mu_;

    ThermalReading latest_;
    ThermalSummary summary_;
    std::string overheatReason_;
    double sumGpuTemp_ = 0.0;
    double sumGpuPower_ = 0.0;
    double sumCpuUtil_ = 0.0;

    // CPU utilization state (Windows GetSystemTimes)
    uint64_t prevIdle_ = 0, prevKernel_ = 0, prevUser_ = 0;
    bool hasPrevCpu_ = false;
    std::string cpuSourceName_ = "unavailable (non-admin Windows without LHM/ACPI)";

#ifdef _WIN32
    HMODULE nvmlLib_ = nullptr;
#endif
    bool nvmlReady_ = false;
    nvmlDevice_t nvmlDev_ = nullptr;
    unsigned int origPowerLimitMw_ = 0;
    bool powerLimitChanged_ = false;
    bool clockLimitChanged_ = false;

    fn_nvmlInit pInit_ = nullptr;
    fn_nvmlShutdown pShutdown_ = nullptr;
    fn_nvmlDeviceGetHandleByIndex pGetHandle_ = nullptr;
    fn_nvmlDeviceGetTemperature pGetTemp_ = nullptr;
    fn_nvmlDeviceGetPowerUsage pGetPower_ = nullptr;
    fn_nvmlDeviceGetEnforcedPowerLimit pGetEnforcedPL_ = nullptr;
    fn_nvmlDeviceGetPowerManagementLimit pGetPL_ = nullptr;
    fn_nvmlDeviceGetPowerManagementDefaultLimit pGetDefPL_ = nullptr;
    fn_nvmlDeviceGetPowerManagementLimitConstraints pGetPLConstraints_ = nullptr;
    fn_nvmlDeviceSetPowerManagementLimit pSetPL_ = nullptr;
    fn_nvmlDeviceGetClockInfo pGetClock_ = nullptr;
    fn_nvmlDeviceGetMemoryInfo pGetMem_ = nullptr;
    fn_nvmlDeviceGetCurrentClocksThrottleReasons pGetThrottle_ = nullptr;
    fn_nvmlDeviceSetGpuLockedClocks pSetClocks_ = nullptr;
    fn_nvmlDeviceResetGpuLockedClocks pResetClocks_ = nullptr;
    fn_nvmlErrorString pErrStr_ = nullptr;

    void init_nvml() {
#ifdef _WIN32
        nvmlLib_ = LoadLibraryA("nvml.dll");
        if (!nvmlLib_) {
            nvmlLib_ = LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
        }
        if (!nvmlLib_) return;
        auto sym = [&](const char* name) -> FARPROC { return GetProcAddress(nvmlLib_, name); };
        pInit_ = reinterpret_cast<fn_nvmlInit>(sym("nvmlInit_v2"));
        if (!pInit_) pInit_ = reinterpret_cast<fn_nvmlInit>(sym("nvmlInit"));
        pShutdown_ = reinterpret_cast<fn_nvmlShutdown>(sym("nvmlShutdown"));
        pGetHandle_ = reinterpret_cast<fn_nvmlDeviceGetHandleByIndex>(sym("nvmlDeviceGetHandleByIndex_v2"));
        pGetTemp_ = reinterpret_cast<fn_nvmlDeviceGetTemperature>(sym("nvmlDeviceGetTemperature"));
        pGetPower_ = reinterpret_cast<fn_nvmlDeviceGetPowerUsage>(sym("nvmlDeviceGetPowerUsage"));
        pGetEnforcedPL_ = reinterpret_cast<fn_nvmlDeviceGetEnforcedPowerLimit>(sym("nvmlDeviceGetEnforcedPowerLimit"));
        pGetPL_ = reinterpret_cast<fn_nvmlDeviceGetPowerManagementLimit>(sym("nvmlDeviceGetPowerManagementLimit"));
        pGetDefPL_ = reinterpret_cast<fn_nvmlDeviceGetPowerManagementDefaultLimit>(sym("nvmlDeviceGetPowerManagementDefaultLimit"));
        pGetPLConstraints_ = reinterpret_cast<fn_nvmlDeviceGetPowerManagementLimitConstraints>(sym("nvmlDeviceGetPowerManagementLimitConstraints"));
        pSetPL_ = reinterpret_cast<fn_nvmlDeviceSetPowerManagementLimit>(sym("nvmlDeviceSetPowerManagementLimit"));
        pGetClock_ = reinterpret_cast<fn_nvmlDeviceGetClockInfo>(sym("nvmlDeviceGetClockInfo"));
        pGetMem_ = reinterpret_cast<fn_nvmlDeviceGetMemoryInfo>(sym("nvmlDeviceGetMemoryInfo"));
        pGetThrottle_ = reinterpret_cast<fn_nvmlDeviceGetCurrentClocksThrottleReasons>(sym("nvmlDeviceGetCurrentClocksThrottleReasons"));
        pSetClocks_ = reinterpret_cast<fn_nvmlDeviceSetGpuLockedClocks>(sym("nvmlDeviceSetGpuLockedClocks"));
        pResetClocks_ = reinterpret_cast<fn_nvmlDeviceResetGpuLockedClocks>(sym("nvmlDeviceResetGpuLockedClocks"));
        pErrStr_ = reinterpret_cast<fn_nvmlErrorString>(sym("nvmlErrorString"));

        if (pInit_ && pGetHandle_ && pInit_() == NVML_SUCCESS) {
            if (pGetHandle_((unsigned int)deviceIndex_, &nvmlDev_) == NVML_SUCCESS) {
                nvmlReady_ = true;
            }
        }
#endif
    }

    void shutdown_nvml() {
        if (nvmlReady_ && pShutdown_) {
            pShutdown_();
            nvmlReady_ = false;
            nvmlDev_ = nullptr;
        }
#ifdef _WIN32
        if (nvmlLib_) {
            FreeLibrary(nvmlLib_);
            nvmlLib_ = nullptr;
        }
#endif
    }

    void apply_gpu_limits() {
        if (!nvmlReady_) return;
        if (cfg_.gpuPowerLimitW > 0.0 && pSetPL_) {
            unsigned int curMw = 0, minMw = 0, maxMw = 0;
            if (pGetPL_ && pGetPL_(nvmlDev_, &curMw) == NVML_SUCCESS) origPowerLimitMw_ = curMw;
            else if (pGetDefPL_ && pGetDefPL_(nvmlDev_, &curMw) == NVML_SUCCESS) origPowerLimitMw_ = curMw;
            unsigned int reqMw = (unsigned int)std::llround(cfg_.gpuPowerLimitW * 1000.0);
            if (pGetPLConstraints_ && pGetPLConstraints_(nvmlDev_, &minMw, &maxMw) == NVML_SUCCESS) {
                reqMw = std::clamp(reqMw, minMw, maxMw);
            }
            nvmlReturn_t rc = pSetPL_(nvmlDev_, reqMw);
            if (rc == NVML_SUCCESS) {
                powerLimitChanged_ = true;
                summary_.gpuPowerLimitApplied = true;
                summary_.gpuPowerLimitNote = "Applied NVML power limit " + std::to_string(reqMw / 1000.0) + " W";
                std::fprintf(stderr, "[THERMAL] Applied GPU power limit: %.1f W (will restore on exit)\n", reqMw / 1000.0);
            } else {
                const char* err = pErrStr_ ? pErrStr_(rc) : "NVML error";
                summary_.gpuPowerLimitApplied = false;
                if (rc == NVML_ERROR_NO_PERMISSION) {
                    summary_.gpuPowerLimitNote = "Requires Administrator PowerShell (NVML: No Permission); use --gpu-duty-pct / Thermal Watchdog in user mode";
                } else {
                    summary_.gpuPowerLimitNote = std::string("Not applied (NVML: ") + err + ")";
                }
                std::fprintf(stderr, "[THERMAL] GPU power limit %.1f W not applied: %s\n",
                             cfg_.gpuPowerLimitW, summary_.gpuPowerLimitNote.c_str());
            }
            std::fflush(stderr);
        }

        if (cfg_.gpuMaxClockMhz > 0 && pSetClocks_) {
            nvmlReturn_t rc = pSetClocks_(nvmlDev_, 210u, (unsigned int)cfg_.gpuMaxClockMhz);
            if (rc == NVML_SUCCESS) {
                clockLimitChanged_ = true;
                summary_.gpuClockLimitApplied = true;
                summary_.gpuClockLimitNote = "Locked GPU graphics clock <= " + std::to_string(cfg_.gpuMaxClockMhz) + " MHz";
                std::fprintf(stderr, "[THERMAL] Applied GPU max graphics clock: %d MHz (will reset on exit)\n", cfg_.gpuMaxClockMhz);
            } else {
                const char* err = pErrStr_ ? pErrStr_(rc) : "NVML error";
                summary_.gpuClockLimitApplied = false;
                if (rc == NVML_ERROR_NO_PERMISSION) {
                    summary_.gpuClockLimitNote = "Requires Administrator PowerShell (NVML: No Permission)";
                } else {
                    summary_.gpuClockLimitNote = std::string("Not applied (NVML: ") + err + ")";
                }
                std::fprintf(stderr, "[THERMAL] GPU max clock %d MHz not applied: %s\n",
                             cfg_.gpuMaxClockMhz, summary_.gpuClockLimitNote.c_str());
            }
            std::fflush(stderr);
        }
    }

    void restore_gpu_limits() {
        if (!nvmlReady_) return;
        if (powerLimitChanged_ && pSetPL_ && origPowerLimitMw_ > 0) {
            pSetPL_(nvmlDev_, origPowerLimitMw_);
            powerLimitChanged_ = false;
        }
        if (clockLimitChanged_ && pResetClocks_) {
            pResetClocks_(nvmlDev_);
            clockLimitChanged_ = false;
        }
    }

    void probe_cpu_temp_source() {
        if (!cfg_.cpuTempFile.empty()) {
            cpuSourceName_ = "file:" + cfg_.cpuTempFile;
        }
        summary_.cpuTempSource = cpuSourceName_;
    }

    double read_cpu_util_pct() {
#ifdef _WIN32
        FILETIME idleFt, kernFt, userFt;
        if (!GetSystemTimes(&idleFt, &kernFt, &userFt)) return 0.0;
        auto to_u64 = [](const FILETIME& ft) -> uint64_t {
            return ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
        };
        uint64_t idle = to_u64(idleFt), kern = to_u64(kernFt), user = to_u64(userFt);
        if (!hasPrevCpu_) {
            prevIdle_ = idle; prevKernel_ = kern; prevUser_ = user;
            hasPrevCpu_ = true;
            return 0.0;
        }
        uint64_t dIdle = idle - prevIdle_;
        uint64_t dTotal = (kern - prevKernel_) + (user - prevUser_);
        prevIdle_ = idle; prevKernel_ = kern; prevUser_ = user;
        if (dTotal == 0) return 0.0;
        double busy = (dTotal > dIdle) ? (double)(dTotal - dIdle) : 0.0;
        return std::clamp(100.0 * busy / (double)dTotal, 0.0, 100.0);
#else
        return 0.0;
#endif
    }

    bool read_cpu_temp_file(double& outC) {
        if (cfg_.cpuTempFile.empty()) return false;
        std::ifstream is(cfg_.cpuTempFile);
        if (!is) return false;
        double v = 0.0;
        if (is >> v && std::isfinite(v) && v > -20.0 && v < 150.0) {
            outC = v;
            return true;
        }
        return false;
    }

    void sample_once() {
        ThermalReading r;
        r.cpuUtilPct = read_cpu_util_pct();
        r.cpuTempSource = cpuSourceName_;
        if (read_cpu_temp_file(r.cpuTempC)) {
            r.cpuTempValid = true;
        }

        if (nvmlReady_) {
            unsigned int temp = 0, pwrMw = 0, plMw = 0, gClk = 0, mClk = 0;
            unsigned long long thr = 0;
            nvmlMemory_t mem{};
            if (pGetTemp_ && pGetTemp_(nvmlDev_, 0 /*NVML_TEMPERATURE_GPU*/, &temp) == NVML_SUCCESS) {
                r.gpuValid = true;
                r.gpuTempC = (double)temp;
            }
            if (pGetPower_ && pGetPower_(nvmlDev_, &pwrMw) == NVML_SUCCESS) {
                r.gpuPowerW = pwrMw / 1000.0;
            }
            if (pGetEnforcedPL_ && pGetEnforcedPL_(nvmlDev_, &plMw) == NVML_SUCCESS) {
                r.gpuPowerLimitW = plMw / 1000.0;
            } else if (pGetDefPL_ && pGetDefPL_(nvmlDev_, &plMw) == NVML_SUCCESS) {
                r.gpuPowerLimitW = plMw / 1000.0;
            }
            if (pGetClock_ && pGetClock_(nvmlDev_, 0 /*GRAPHICS*/, &gClk) == NVML_SUCCESS) {
                r.gpuClockMhz = (int)gClk;
            }
            if (pGetClock_ && pGetClock_(nvmlDev_, 2 /*MEM*/, &mClk) == NVML_SUCCESS) {
                r.gpuMemClockMhz = (int)mClk;
            }
            if (pGetThrottle_ && pGetThrottle_(nvmlDev_, &thr) == NVML_SUCCESS) {
                r.gpuThrottleReasons = (uint64_t)thr;
            }
            if (pGetMem_ && pGetMem_(nvmlDev_, &mem) == NVML_SUCCESS) {
                r.vramUsedMb = mem.used / 1048576.0;
                r.vramTotalMb = mem.total / 1048576.0;
            }
        }

        std::lock_guard<std::mutex> lk(mu_);
        latest_ = r;
        summary_.samples++;
        if (r.gpuValid) {
            if (r.gpuTempC > summary_.maxGpuTempC) summary_.maxGpuTempC = r.gpuTempC;
            sumGpuTemp_ += r.gpuTempC;
        }
        if (r.gpuPowerW > summary_.maxGpuPowerW) summary_.maxGpuPowerW = r.gpuPowerW;
        sumGpuPower_ += r.gpuPowerW;
        if (r.cpuTempValid && r.cpuTempC > summary_.maxCpuTempC) summary_.maxCpuTempC = r.cpuTempC;
        if (r.cpuUtilPct > summary_.maxCpuUtilPct) summary_.maxCpuUtilPct = r.cpuUtilPct;
        sumCpuUtil_ += r.cpuUtilPct;

        if (cfg_.enabled) {
            bool currentlyOver = overheated_.load(std::memory_order_relaxed);
            if (!currentlyOver) {
                bool gpuTrip = r.gpuValid && (r.gpuTempC >= cfg_.gpuPauseTempC);
                bool cpuTrip = r.cpuTempValid && (r.cpuTempC >= cfg_.cpuPauseTempC);
                if (gpuTrip || cpuTrip) {
                    std::ostringstream oss;
                    if (gpuTrip) oss << "GPU " << std::fixed << std::setprecision(1) << r.gpuTempC
                                     << "C >= " << cfg_.gpuPauseTempC << "C";
                    if (cpuTrip) {
                        if (gpuTrip) oss << ", ";
                        oss << "CPU " << std::fixed << std::setprecision(1) << r.cpuTempC
                            << "C >= " << cfg_.cpuPauseTempC << "C";
                    }
                    overheatReason_ = oss.str();
                    overheated_.store(true, std::memory_order_release);
                }
            } else {
                bool gpuCool = !r.gpuValid || (r.gpuTempC <= cfg_.gpuResumeTempC);
                bool cpuCool = !r.cpuTempValid || (r.cpuTempC <= cfg_.cpuResumeTempC);
                if (gpuCool && cpuCool) {
                    overheatReason_.clear();
                    overheated_.store(false, std::memory_order_release);
                }
            }
        }
    }

    void run_loop() {
        while (running_.load(std::memory_order_relaxed)) {
            sample_once();
            int sleepLeft = std::max(100, cfg_.pollMs);
            while (sleepLeft > 0 && running_.load(std::memory_order_relaxed)) {
                int step = std::min(100, sleepLeft);
                std::this_thread::sleep_for(std::chrono::milliseconds(step));
                sleepLeft -= step;
            }
        }
    }
};

} // namespace rings
