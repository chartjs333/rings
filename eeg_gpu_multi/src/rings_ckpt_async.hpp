#pragma once

#include "rings_gpu_common.hpp"
#include "rings_gpu_graph.hpp"
#include <array>
#include <condition_variable>
#include <cuda_runtime.h>
#include <mutex>
#include <thread>

namespace rings {

struct CkptLaneDesc {
    int32_t localPat = 0;
    int32_t origCh = 0;
    int32_t slabIdx = 0;
    int32_t slotIdx = 0;
};

struct CkptPatientMeta {
    std::string patientId;
    std::string group;
    std::string driveSha256;
    int32_t totalSteps = 0;
    int32_t warmup = 0;
    double threshold = 0.001;
    int32_t minimum = 5;
    bool collectMetrics = true;
    int32_t numCandidates = 0;
    std::vector<int32_t> candToOrig;
};

struct CkptPatientScorerSnap {
    bool active = false;
    std::vector<int32_t> streak;
    std::vector<uint8_t> qualified;
    std::vector<int32_t> firstResponseMs;
    std::vector<int32_t> episodeCount;
    std::vector<int32_t> totalDurationMs;
    std::vector<double> maxOutputAmp;
};

// Low-overhead asynchronous GPU checkpoint manager (slab-major [numSlabs][N][32] VRAM layout):
// Supports per-slab independent parities (so idle/completed slabs are never copied back and forth!).
class AsyncCheckpointManager {
public:
    AsyncCheckpointManager() = default;
    ~AsyncCheckpointManager() { shutdown(); }

    void init(const std::filesystem::path& ckptDir, int32_t nodes, int32_t numSlabs,
              bool quietProgress, int maxGenerations = 2) {
        ckptDir_ = ckptDir;
        nodes_ = nodes;
        numSlabs_ = numSlabs;
        quiet_ = quietProgress;
        maxGenerations_ = std::max(1, maxGenerations);
        if (!ckptDir_.empty()) {
            std::filesystem::create_directories(ckptDir_);
            nextGenSeq_ = find_highest_gen_seq(ckptDir_) + 1;
        }

        CUDA_CHECK(cudaStreamCreateWithFlags(&copyStream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&readyEvent_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&copyDoneEvent_, cudaEventDisableTiming));

        size_t slabElems = (size_t)nodes_ * 32;
        size_t totalElems = (size_t)numSlabs_ * slabElems;
        size_t fullPinnedBytes = totalElems * (sizeof(double) * 2 + sizeof(int32_t));
        bool directOk = false;
        if (fullPinnedBytes <= (1536ULL << 20)) {
            if (cudaHostAlloc(&pinnedPhase_, totalElems * sizeof(double), cudaHostAllocDefault) == cudaSuccess &&
                cudaHostAlloc(&pinnedOut_, totalElems * sizeof(double), cudaHostAllocDefault) == cudaSuccess &&
                cudaHostAlloc(&pinnedSleep_, totalElems * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) {
                directOk = true;
                directPinned_ = true;
            } else {
                free_pinned();
            }
        }
        if (!directOk) {
            directPinned_ = false;
            stageSlabs_ = std::min(numSlabs_, 2);
            size_t stageElems = (size_t)stageSlabs_ * slabElems;
            CUDA_CHECK(cudaHostAlloc(&pinnedPhase_, stageElems * sizeof(double), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&pinnedOut_, stageElems * sizeof(double), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&pinnedSleep_, stageElems * sizeof(int32_t), cudaHostAllocDefault));
            hostPhase_.resize(totalElems);
            hostOut_.resize(totalElems);
            hostSleep_.resize(totalElems);
        }

        running_ = true;
        writerThread_ = std::thread([this]() { writer_loop(); });
    }

    void shutdown() {
        wait_io_idle();
        if (running_) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                running_ = false;
            }
            cv_.notify_all();
            if (writerThread_.joinable()) writerThread_.join();
        }
        free_pinned();
        if (readyEvent_) { cudaEventDestroy(readyEvent_); readyEvent_ = nullptr; }
        if (copyDoneEvent_) { cudaEventDestroy(copyDoneEvent_); copyDoneEvent_ = nullptr; }
        if (copyStream_) { cudaStreamDestroy(copyStream_); copyStream_ = nullptr; }
    }

    bool is_io_busy() const { std::lock_guard<std::mutex> lk(mu_); return ioBusy_; }

    void wait_io_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cvDone_.wait(lk, [this]() { return !ioBusy_; });
    }

    bool capture_async(cudaStream_t computeStream,
                       const double* d_phase, const double* d_out0, const double* d_out1,
                       const int32_t* d_sleepState,
                       const std::vector<int32_t>& slabParities,
                       const std::vector<int32_t>& laneTicks,
                       const std::vector<double>& laneSharedPhases,
                       const std::vector<CkptLaneDesc>& laneDescs,
                       const std::vector<CkptPatientMeta>& patMetas,
                       const std::vector<CkptPatientScorerSnap>& scorerSnaps,
                       const std::vector<std::array<int32_t, CHANNELS>>& patDoneTicks,
                       const std::vector<std::array<double, CHANNELS>>& patDoneShPh,
                       const std::string& reason,
                       bool waitIfBusy) {
        if (ckptDir_.empty()) return false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (ioBusy_) {
                if (!waitIfBusy) return false;
                cvDone_.wait(lk, [this]() { return !ioBusy_; });
            }
            ioBusy_ = true;
        }

        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();

        CUDA_CHECK(cudaEventRecord(readyEvent_, computeStream));
        CUDA_CHECK(cudaStreamWaitEvent(copyStream_, readyEvent_, 0));

        const size_t slabElems = (size_t)nodes_ * 32;
        const size_t totalElems = (size_t)numSlabs_ * slabElems;

        if (directPinned_) {
            CUDA_CHECK(cudaMemcpyAsync(pinnedPhase_, d_phase, totalElems * sizeof(double),
                                       cudaMemcpyDeviceToHost, copyStream_));
            CUDA_CHECK(cudaMemcpyAsync(pinnedSleep_, d_sleepState, totalElems * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, copyStream_));
            for (int32_t s = 0; s < numSlabs_; s++) {
                const double* srcOut = (slabParities[s] == 0) ? d_out0 : d_out1;
                CUDA_CHECK(cudaMemcpyAsync(pinnedOut_ + (size_t)s * slabElems,
                                           srcOut + (size_t)s * slabElems,
                                           slabElems * sizeof(double),
                                           cudaMemcpyDeviceToHost, copyStream_));
            }
            CUDA_CHECK(cudaEventRecord(copyDoneEvent_, copyStream_));
            CUDA_CHECK(cudaStreamWaitEvent(computeStream, copyDoneEvent_, 0));
        } else {
            for (int32_t s = 0; s < numSlabs_; s += stageSlabs_) {
                int32_t cnt = std::min(stageSlabs_, numSlabs_ - s);
                size_t off = (size_t)s * slabElems;
                size_t elems = (size_t)cnt * slabElems;
                CUDA_CHECK(cudaMemcpyAsync(pinnedPhase_, d_phase + off, elems * sizeof(double),
                                           cudaMemcpyDeviceToHost, copyStream_));
                CUDA_CHECK(cudaMemcpyAsync(pinnedSleep_, d_sleepState + off, elems * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, copyStream_));
                for (int32_t k = 0; k < cnt; k++) {
                    const double* srcOut = (slabParities[s + k] == 0) ? d_out0 : d_out1;
                    CUDA_CHECK(cudaMemcpyAsync(pinnedOut_ + (size_t)k * slabElems,
                                               srcOut + (size_t)(s + k) * slabElems,
                                               slabElems * sizeof(double),
                                               cudaMemcpyDeviceToHost, copyStream_));
                }
                CUDA_CHECK(cudaStreamSynchronize(copyStream_));
                std::memcpy(hostPhase_.data() + off, pinnedPhase_, elems * sizeof(double));
                std::memcpy(hostOut_.data() + off, pinnedOut_, elems * sizeof(double));
                std::memcpy(hostSleep_.data() + off, pinnedSleep_, elems * sizeof(int32_t));
            }
            CUDA_CHECK(cudaEventRecord(copyDoneEvent_, copyStream_));
        }

        double d2hScheduleSec = std::chrono::duration<double>(clk::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.laneTicks = laneTicks;
            pending_.laneSharedPhases = laneSharedPhases;
            pending_.laneDescs = laneDescs;
            pending_.patMetas = patMetas;
            pending_.scorerSnaps = scorerSnaps;
            pending_.patDoneTicks = patDoneTicks;
            pending_.patDoneShPh = patDoneShPh;
            pending_.reason = reason;
            pending_.d2hScheduleSec = d2hScheduleSec;
            hasPending_ = true;
        }
        cv_.notify_one();
        return true;
    }

    int completed_count() const { std::lock_guard<std::mutex> lk(mu_); return completedWrites_; }
    double total_d2h_seconds() const { std::lock_guard<std::mutex> lk(mu_); return totalD2hSec_; }
    double total_disk_seconds() const { std::lock_guard<std::mutex> lk(mu_); return totalDiskSec_; }
    std::string last_error() const { std::lock_guard<std::mutex> lk(mu_); return lastError_; }

    static std::filesystem::path find_latest_patient_checkpoint(const std::filesystem::path& ckptDir,
                                                                const std::string& patientId) {
        namespace fs = std::filesystem;
        if (ckptDir.empty() || !fs::is_directory(ckptDir)) return {};
        auto gens = list_valid_generations_desc(ckptDir);
        for (const auto& genDir : gens) {
            fs::path cand = genDir / (patientId + ".ckpt.bin");
            if (fs::is_regular_file(cand)) return cand;
        }
        fs::path standalone = ckptDir / (patientId + ".ckpt.bin");
        if (fs::is_regular_file(standalone)) return standalone;
        return {};
    }

    static void cleanup_patient_standalone_ckpt(const std::filesystem::path& ckptDir,
                                                const std::string& patientId) {
        namespace fs = std::filesystem;
        if (ckptDir.empty()) return;
        std::error_code ec;
        fs::remove(ckptDir / (patientId + ".ckpt.bin"), ec);
        fs::remove(ckptDir / (patientId + ".ckpt.bin.tmp"), ec);
    }

    static void cleanup_all_generations(const std::filesystem::path& ckptDir) {
        namespace fs = std::filesystem;
        if (ckptDir.empty() || !fs::is_directory(ckptDir)) return;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(ckptDir, ec)) {
            std::string name = entry.path().filename().string();
            if (name.rfind("gen_", 0) == 0) fs::remove_all(entry.path(), ec);
        }
    }

private:
    struct PendingJob {
        std::vector<int32_t> laneTicks;
        std::vector<double> laneSharedPhases;
        std::vector<CkptLaneDesc> laneDescs;
        std::vector<CkptPatientMeta> patMetas;
        std::vector<CkptPatientScorerSnap> scorerSnaps;
        std::vector<std::array<int32_t, CHANNELS>> patDoneTicks;
        std::vector<std::array<double, CHANNELS>> patDoneShPh;
        std::string reason;
        double d2hScheduleSec = 0.0;
    };

    std::filesystem::path ckptDir_;
    int32_t nodes_ = 0;
    int32_t numSlabs_ = 0;
    bool quiet_ = false;
    int maxGenerations_ = 2;
    uint64_t nextGenSeq_ = 1;

    cudaStream_t copyStream_ = nullptr;
    cudaEvent_t readyEvent_ = nullptr;
    cudaEvent_t copyDoneEvent_ = nullptr;

    bool directPinned_ = true;
    int32_t stageSlabs_ = 0;
    double* pinnedPhase_ = nullptr;
    double* pinnedOut_ = nullptr;
    int32_t* pinnedSleep_ = nullptr;
    std::vector<double> hostPhase_;
    std::vector<double> hostOut_;
    std::vector<int32_t> hostSleep_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cvDone_;
    bool running_ = false;
    bool ioBusy_ = false;
    bool hasPending_ = false;
    PendingJob pending_;
    std::thread writerThread_;

    int completedWrites_ = 0;
    double totalD2hSec_ = 0.0;
    double totalDiskSec_ = 0.0;
    std::string lastError_;

    void free_pinned() {
        if (pinnedPhase_) { cudaFreeHost(pinnedPhase_); pinnedPhase_ = nullptr; }
        if (pinnedOut_) { cudaFreeHost(pinnedOut_); pinnedOut_ = nullptr; }
        if (pinnedSleep_) { cudaFreeHost(pinnedSleep_); pinnedSleep_ = nullptr; }
    }

    static std::vector<std::filesystem::path> list_valid_generations_desc(const std::filesystem::path& ckptDir) {
        namespace fs = std::filesystem;
        std::vector<std::pair<uint64_t, fs::path>> found;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(ckptDir, ec)) {
            if (!entry.is_directory()) continue;
            std::string name = entry.path().filename().string();
            if (name.rfind("gen_", 0) != 0 || name.find(".tmp") != std::string::npos) continue;
            if (!fs::is_regular_file(entry.path() / "COMPLETE")) continue;
            try { found.emplace_back(std::stoull(name.substr(4)), entry.path()); } catch (...) {}
        }
        std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<fs::path> out;
        for (auto& kv : found) out.push_back(std::move(kv.second));
        return out;
    }

    static uint64_t find_highest_gen_seq(const std::filesystem::path& ckptDir) {
        namespace fs = std::filesystem;
        uint64_t hi = 0;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(ckptDir, ec)) {
            std::string name = entry.path().filename().string();
            if (name.rfind("gen_", 0) != 0) continue;
            size_t end = name.find('.');
            std::string numStr = name.substr(4, end == std::string::npos ? std::string::npos : end - 4);
            try { uint64_t seq = std::stoull(numStr); if (seq > hi) hi = seq; } catch (...) {}
        }
        return hi;
    }

    void rotate_old_generations() {
        namespace fs = std::filesystem;
        auto gens = list_valid_generations_desc(ckptDir_);
        std::error_code ec;
        for (size_t i = (size_t)maxGenerations_; i < gens.size(); i++) fs::remove_all(gens[i], ec);
        for (const auto& entry : fs::directory_iterator(ckptDir_, ec)) {
            std::string name = entry.path().filename().string();
            if (name.rfind("gen_", 0) == 0 && name.find(".tmp") != std::string::npos) {
                fs::remove_all(entry.path(), ec);
            }
        }
    }

    void writer_loop() {
        while (true) {
            PendingJob job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return !running_ || hasPending_; });
                if (!running_ && !hasPending_) break;
                job = std::move(pending_);
                hasPending_ = false;
            }

            using clk = std::chrono::steady_clock;
            auto tD2h0 = clk::now();
            try {
                CUDA_CHECK(cudaEventSynchronize(copyDoneEvent_));
                double d2hSec = job.d2hScheduleSec + std::chrono::duration<double>(clk::now() - tD2h0).count();

                auto tDisk0 = clk::now();
                const double* srcPhase = directPinned_ ? pinnedPhase_ : hostPhase_.data();
                const double* srcOut   = directPinned_ ? pinnedOut_   : hostOut_.data();
                const int32_t* srcSlp  = directPinned_ ? pinnedSleep_ : hostSleep_.data();

                const size_t nPats = job.patMetas.size();
                std::vector<std::vector<int32_t>> patLaneIdx(nPats);
                for (size_t li = 0; li < job.laneDescs.size(); li++) {
                    int32_t lp = job.laneDescs[li].localPat;
                    if (lp >= 0 && (size_t)lp < nPats) patLaneIdx[lp].push_back((int32_t)li);
                }

                int activePatCount = 0;
                uint64_t totalEstBytes = 0;
                for (size_t p = 0; p < nPats; p++) {
                    if (!job.scorerSnaps[p].active) continue;
                    activePatCount++;
                    totalEstBytes += (uint64_t)nodes_ * CHANNELS * 21ULL + (1ULL << 20);
                }

                if (activePatCount > 0) {
                    uint64_t seq = nextGenSeq_++;
                    char gbuf[64];
                    std::snprintf(gbuf, sizeof(gbuf), "gen_%06llu", (unsigned long long)seq);
                    std::filesystem::path genDir = ckptDir_ / gbuf;
                    std::filesystem::path tmpDir = ckptDir_ / (std::string(gbuf) + ".tmp");
                    ensure_disk_space(ckptDir_, totalEstBytes);
                    std::error_code ec;
                    std::filesystem::remove_all(tmpDir, ec);
                    std::filesystem::create_directories(tmpDir);

                    const size_t slabElems = (size_t)nodes_ * 32;
                    uint64_t bytesWritten = 0;
                    int writtenPats = 0;
                    double avgPctSum = 0.0;

                    for (size_t p = 0; p < nPats; p++) {
                        if (!job.scorerSnaps[p].active) continue;
                        const auto& meta = job.patMetas[p];
                        const auto& sc = job.scorerSnaps[p];

                        PatientCheckpoint ck;
                        ck.patientId = meta.patientId;
                        ck.group = meta.group;
                        ck.driveSha256 = meta.driveSha256;
                        ck.nodes = nodes_;
                        ck.totalSteps = meta.totalSteps;
                        ck.warmup = meta.warmup;
                        ck.threshold = meta.threshold;
                        ck.minimum = meta.minimum;
                        ck.collectMetrics = meta.collectMetrics;
                        ck.numCandidates = meta.numCandidates;
                        ck.candToOrig = meta.candToOrig;
                        ck.streak = sc.streak;
                        ck.qualified = sc.qualified;
                        ck.firstResponseMs = sc.firstResponseMs;
                        ck.episodeCount = sc.episodeCount;
                        ck.totalDurationMs = sc.totalDurationMs;
                        ck.maxOutputAmp = sc.maxOutputAmp;

                        const size_t len = (size_t)nodes_ * CHANNELS;
                        ck.phase.assign(len, 0.0);
                        ck.prevOutput.assign(len, 0.0);
                        ck.sleepTick.assign(len, 0);
                        ck.nodeState.assign(len, 0);
                        if (p < job.patDoneTicks.size()) {
                            for (int c = 0; c < CHANNELS; c++) {
                                if (job.patDoneTicks[p][c] > 0) {
                                    ck.channelTick[c] = job.patDoneTicks[p][c];
                                    ck.sharedPhase[c] = job.patDoneShPh[p][c];
                                }
                            }
                        }

                        for (int32_t li : patLaneIdx[p]) {
                            const auto& ld = job.laneDescs[li];
                            int32_t c = ld.origCh;
                            ck.channelTick[c] = job.laneTicks[li];
                            ck.sharedPhase[c] = job.laneSharedPhases[li];

                            size_t slabBase = (size_t)ld.slabIdx * slabElems + (size_t)ld.slotIdx;
                            for (int32_t n = 0; n < nodes_; n++) {
                                size_t srcIdx = slabBase + (size_t)n * 32;
                                size_t dstIdx = (size_t)n * CHANNELS + (size_t)c;
                                ck.phase[dstIdx] = srcPhase[srcIdx];
                                ck.prevOutput[dstIdx] = srcOut[srcIdx];
                                int32_t ss = srcSlp[srcIdx];
                                if (ss == -1) {
                                    ck.nodeState[dstIdx] = 0;
                                    ck.sleepTick[dstIdx] = 0;
                                } else if (ss == -2) {
                                    ck.nodeState[dstIdx] = 1;
                                    ck.sleepTick[dstIdx] = 0;
                                } else {
                                    ck.nodeState[dstIdx] = 2;
                                    ck.sleepTick[dstIdx] = ss;
                                }
                            }
                        }
                        int32_t minT = ck.channelTick[0];
                        for (int c = 1; c < CHANNELS; c++) if (ck.channelTick[c] < minT) minT = ck.channelTick[c];
                        ck.completedSteps = minT;

                        std::filesystem::path outFile = tmpDir / (meta.patientId + ".ckpt.bin");
                        write_ringschk_v2(outFile, ck);
                        bytesWritten += (uint64_t)std::filesystem::file_size(outFile, ec);
                        writtenPats++;
                        avgPctSum += ck.totalSteps > 0 ? (100.0 * ck.average_completed_steps() / ck.totalSteps) : 0.0;
                    }

                    {
                        std::ofstream mf(tmpDir / "COMPLETE", std::ios::binary | std::ios::trunc);
                        mf << "gen=" << seq << "\nreason=" << job.reason << "\npatients=" << writtenPats << "\n";
                    }
                    std::filesystem::rename(tmpDir, genDir);
                    rotate_old_generations();

                    double diskSec = std::chrono::duration<double>(clk::now() - tDisk0).count();
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        completedWrites_++;
                        totalD2hSec_ += d2hSec;
                        totalDiskSec_ += diskSec;
                    }
                    if (!quiet_) {
                        std::fprintf(stderr,
                                     "[CKPT-ASYNC %s] %s (%d pat, avg=%.1f%%, %.1f MB | D2H=%.3fs, bg_disk=%.2fs, kept<=%d gens)\n",
                                     job.reason.c_str(), gbuf, writtenPats,
                                     writtenPats > 0 ? (avgPctSum / writtenPats) : 0.0,
                                     bytesWritten / 1048576.0, d2hSec, diskSec, maxGenerations_);
                        std::fflush(stderr);
                    }
                }
            } catch (const std::exception& ex) {
                std::lock_guard<std::mutex> lk(mu_);
                lastError_ = ex.what();
                std::fprintf(stderr, "[CKPT-ASYNC ERROR] %s\n", ex.what());
                std::fflush(stderr);
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                ioBusy_ = false;
            }
            cvDone_.notify_all();
        }
    }
};

} // namespace rings
