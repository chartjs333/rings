#include "rings_gpu_common.hpp"
#include "rings_gpu_graph.hpp"
#include "rings_gpu_kernels.cuh"
#include "rings_thermal.hpp"
#include "rings_ckpt_async.hpp"

#include <chrono>
#include <csignal>
#include <map>
#include <set>
#include <unordered_map>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace rings;

namespace {

std::atomic<bool> g_ctrlCRequested{false};

#ifdef _WIN32
BOOL WINAPI console_ctrl_handler(DWORD ctrlType) {
    if (ctrlType == CTRL_C_EVENT || ctrlType == CTRL_BREAK_EVENT || ctrlType == CTRL_CLOSE_EVENT) {
        g_ctrlCRequested.store(true, std::memory_order_release);
        std::fprintf(stderr, "\n[STOP] Interrupt received - finishing current GPU burst and saving exact checkpoint...\n");
        std::fflush(stderr);
        return TRUE;
    }
    return FALSE;
}
#else
void sig_handler(int) {
    g_ctrlCRequested.store(true, std::memory_order_release);
}
#endif

struct PatientJob {
    int32_t index = 0;
    std::string patientId;
    std::string group;
    std::string driveSha256;
    int32_t startMs = 0;
    int32_t endMs = 0;
    int32_t steps = 0;
    int32_t warmup = 0;
    double threshold = 0.001;
    int32_t minimum = 5;
    std::vector<double> driveOrig;
    std::filesystem::path ckptInPath;
    bool hasInitialCkpt = false;
    PatientCheckpoint initialCkpt;
};

struct LaneSpec {
    int32_t localPat = 0;
    int32_t globalPat = 0;
    int32_t origCh = 0;
    int32_t targetSteps = 0;
    double posDensity = 0.0;
};

std::vector<LaneSpec> cluster_lanes(const std::vector<LaneSpec>& lanes,
                                    const std::vector<const PatientJob*>& waveJobs) {
    std::vector<LaneSpec> sorted = lanes;
    std::sort(sorted.begin(), sorted.end(), [](const LaneSpec& a, const LaneSpec& b) {
        if (a.posDensity != b.posDensity) return a.posDensity > b.posDensity;
        if (a.localPat != b.localPat) return a.localPat < b.localPat;
        return a.origCh < b.origCh;
    });
    size_t m = sorted.size();
    if (m <= 4 || m > 32) return sorted;

    int32_t maxT = 0;
    for (const auto& ls : sorted) maxT = std::max(maxT, ls.targetSteps);
    int32_t sampleStep = std::max<int32_t>(1, maxT / 500);
    int32_t nSamples = (maxT + sampleStep - 1) / sampleStep;
    std::vector<std::vector<int32_t>> co(m, std::vector<int32_t>(m, 0));
    std::vector<int32_t> posCnt(m, 0);

    for (int32_t s = 0; s < nSamples; s++) {
        int32_t t = s * sampleStep;
        uint32_t mask = 0u;
        for (size_t i = 0; i < m; i++) {
            const auto& ls = sorted[i];
            if (t < ls.targetSteps && waveJobs[ls.localPat]->driveOrig[(size_t)t * CHANNELS + ls.origCh] > 0.0) {
                mask |= (1u << i);
            }
        }
        for (size_t a = 0; a < m; a++) {
            if (!(mask & (1u << a))) continue;
            posCnt[a]++;
            for (size_t b = a + 1; b < m; b++) {
                if (mask & (1u << b)) { co[a][b]++; co[b][a]++; }
            }
        }
    }

    std::vector<bool> used(m, false);
    std::vector<LaneSpec> out;
    out.reserve(m);
    size_t cur = 0;
    out.push_back(sorted[0]);
    used[0] = true;
    for (size_t k = 1; k < m; k++) {
        size_t best = 0;
        double bestSim = -1.0;
        for (size_t i = 0; i < m; i++) {
            if (used[i]) continue;
            int32_t uni = posCnt[cur] + posCnt[i] - co[cur][i];
            double sim = (uni > 0) ? ((double)co[cur][i] / (double)uni) : 0.0;
            if (sim > bestSim) { bestSim = sim; best = i; }
        }
        out.push_back(sorted[best]);
        used[best] = true;
        cur = best;
    }
    return out;
}

std::vector<PatientJob> read_jobs_from_stdin(int32_t warmup, double threshold, int32_t minimum) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    char magic[8] = {};
    if (!std::cin.read(magic, 8) || std::memcmp(magic, "RINGSMDV", 8) != 0)
        throw std::runtime_error("Expected RINGSMDV magic on stdin");
    int32_t numPatients = read_le_i32(std::cin);
    if (numPatients < 1) throw std::runtime_error("Invalid RINGSMDV patient count");

    std::vector<PatientJob> jobs((size_t)numPatients);
    for (int32_t i = 0; i < numPatients; i++) {
        auto& j = jobs[i];
        j.index = i;
        j.patientId = read_le_utf8(std::cin);
        j.group = read_le_utf8(std::cin);
        j.driveSha256 = read_le_utf8(std::cin);
        j.startMs = read_le_i32(std::cin);
        j.endMs = read_le_i32(std::cin);
        j.steps = read_le_i32(std::cin);
        int32_t ch = read_le_i32(std::cin);
        std::string ckStr = read_le_utf8(std::cin);
        if (ch != CHANNELS || j.steps < 1)
            throw std::runtime_error("Invalid RINGSMDV dimensions for " + j.patientId);
        j.warmup = warmup;
        j.threshold = threshold;
        j.minimum = minimum;
        j.driveOrig.resize((size_t)j.steps * CHANNELS);
        if (!std::cin.read(reinterpret_cast<char*>(j.driveOrig.data()),
                           (std::streamsize)(j.driveOrig.size() * sizeof(double))))
            throw std::runtime_error("Truncated RINGSMDV drive payload for " + j.patientId);
        for (double v : j.driveOrig) {
            if (!std::isfinite(v)) throw std::runtime_error("Nonfinite drive in stdin for " + j.patientId);
        }
        if (!ckStr.empty()) {
            j.ckptInPath = std::filesystem::path(ckStr);
            if (std::filesystem::is_regular_file(j.ckptInPath)) {
                j.initialCkpt = read_ringschk_v2(j.ckptInPath);
                j.hasInitialCkpt = true;
            }
        }
    }
    return jobs;
}

std::vector<PatientJob> read_jobs_from_tsv(const std::filesystem::path& tsvPath,
                                           int32_t warmup, double threshold, int32_t minimum) {
    std::ifstream is(tsvPath);
    if (!is) throw std::runtime_error("Cannot open batch TSV: " + tsvPath.string());
    std::vector<PatientJob> jobs;
    std::string line;
    int32_t idx = 0;
    while (std::getline(is, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
        if (line.empty() || line[0] == '#' || line.rfind("patient_id\t", 0) == 0) continue;
        std::vector<std::string> parts;
        size_t pos = 0;
        while (true) {
            size_t tab = line.find('\t', pos);
            if (tab == std::string::npos) { parts.push_back(line.substr(pos)); break; }
            parts.push_back(line.substr(pos, tab - pos));
            pos = tab + 1;
        }
        if (parts.size() < 3) throw std::runtime_error("Bad batch TSV line: " + line);
        PatientJob j;
        j.index = idx++;
        j.patientId = parts[0];
        j.group = parts[1];
        j.driveOrig = read_ringseeg_drive(std::filesystem::path(parts[2]), j.steps);
        j.startMs = (parts.size() > 3 && !parts[3].empty()) ? std::stoi(parts[3]) : 0;
        j.endMs = (parts.size() > 4 && !parts[4].empty()) ? std::stoi(parts[4]) : (j.startMs + j.steps);
        j.driveSha256 = (parts.size() > 5) ? parts[5] : "";
        j.warmup = warmup;
        j.threshold = threshold;
        j.minimum = minimum;
        if (parts.size() > 6 && !parts[6].empty()) {
            j.ckptInPath = std::filesystem::path(parts[6]);
            if (std::filesystem::is_regular_file(j.ckptInPath)) {
                j.initialCkpt = read_ringschk_v2(j.ckptInPath);
                j.hasInitialCkpt = true;
            }
        }
        jobs.push_back(std::move(j));
    }
    if (jobs.empty()) throw std::runtime_error("No patient rows in " + tsvPath.string());
    return jobs;
}

void write_patient_summary_json(const std::filesystem::path& file,
                                const PatientJob& job,
                                const SharedFlyWireGraphHost& graph,
                                const PatientBounds& pb,
                                bool collectMetrics,
                                bool saveCandidateIds,
                                double computeSec,
                                double boundSec,
                                const std::vector<uint8_t>& qualified,
                                const std::vector<int32_t>& firstMs,
                                const std::vector<int32_t>& episodes,
                                const std::vector<int32_t>& totalDur,
                                const std::vector<double>& maxAmp) {
    const int32_t numCand = pb.unionCandidateCount;
    std::vector<ResponderDetail> details;
    int32_t respByCh[CHANNELS] = {};
    double maxQualAmp[CHANNELS] = {};
    double maxCandAmp[CHANNELS] = {};

    for (int32_t c = 0; c < CHANNELS; c++) {
        for (int32_t ci = 0; ci < numCand; ci++) {
            size_t idx = (size_t)ci * CHANNELS + (size_t)c;
            if (collectMetrics) {
                double a = maxAmp[idx];
                if (a > maxCandAmp[c]) maxCandAmp[c] = a;
                if (qualified[idx] != 0 && a > maxQualAmp[c]) maxQualAmp[c] = a;
            }
            if (qualified[idx] != 0) {
                int32_t orig = pb.candToOrig[ci];
                ResponderDetail d;
                d.origNode = orig;
                d.flywireId = graph.flywireIds[orig];
                d.channel = c;
                d.firstResponseMs = collectMetrics ? firstMs[idx] : -1;
                d.episodeCount = collectMetrics ? episodes[idx] : -1;
                d.totalDurationMs = collectMetrics ? totalDur[idx] : -1;
                d.maxOutputAmp = collectMetrics ? maxAmp[idx] : -1.0;
                details.push_back(d);
                respByCh[c]++;
            }
        }
    }

    std::ostringstream sb;
    sb.imbue(std::locale::classic());
    sb << "{\n";
    sb << "  \"patient_id\": \"" << json_escape(job.patientId) << "\",\n";
    sb << "  \"group\": \"" << json_escape(job.group) << "\",\n";
    sb << "  \"window_start_ms\": " << job.startMs << ",\n";
    sb << "  \"window_end_ms\": " << job.endMs << ",\n";
    sb << "  \"steps\": " << job.steps << ",\n";
    sb << "  \"warmup_ms\": " << job.warmup << ",\n";
    sb << "  \"threshold\": " << std::setprecision(15) << job.threshold << ",\n";
    sb << "  \"min_duration_ms\": " << job.minimum << ",\n";
    sb << "  \"drive_sha256\": \"" << json_escape(job.driveSha256) << "\",\n";
    sb << "  \"collect_metrics\": " << (collectMetrics ? "true" : "false") << ",\n";
    sb << "  \"compute_seconds\": " << std::fixed << std::setprecision(6) << computeSec << ",\n";
    sb << "  \"bound_verify_seconds\": " << std::fixed << std::setprecision(6) << boundSec << ",\n";
    sb << "  \"all_channels_bound_verified\": " << (pb.allChannelsVerified ? "true" : "false") << ",\n";
    sb << "  \"patient_max_pos_drive\": " << std::defaultfloat << std::setprecision(12) << pb.patientMaxPosDrive << ",\n";
    sb << "  \"union_potential_candidates\": " << pb.unionCandidateCount << ",\n";
    sb << "  \"total_responders_across_28ch\": " << details.size() << ",\n";

    sb << "  \"channels\": [\n";
    for (int c = 0; c < CHANNELS; c++) {
        const auto& cb = pb.channels[c];
        sb << "    {\"channel_index\": " << c
           << ", \"channel_name\": \"" << DEFAULT_CHANNELS[c] << "\""
           << ", \"bound_verified\": " << (cb.verified ? "true" : "false")
           << ", \"max_pos_drive\": " << std::defaultfloat << std::setprecision(12) << cb.maxPosDrive
           << ", \"potential_candidates\": " << cb.candidateCount
           << ", \"actual_responders\": " << respByCh[c]
           << ", \"max_qualified_output_amp\": " << std::defaultfloat << std::setprecision(12) << maxQualAmp[c]
           << ", \"max_candidate_output_amp\": " << std::defaultfloat << std::setprecision(12) << maxCandAmp[c];
        if (saveCandidateIds && !cb.candidateFlywireIds.empty()) {
            sb << ", \"potential_candidate_flywire_ids\": [";
            for (size_t k = 0; k < cb.candidateFlywireIds.size(); k++) {
                if (k > 0) sb << ',';
                sb << cb.candidateFlywireIds[k];
            }
            sb << "]";
        } else if (saveCandidateIds && cb.verified) {
            sb << ", \"potential_candidate_flywire_ids\": []";
        }
        sb << "}" << (c + 1 < CHANNELS ? ",\n" : "\n");
    }
    sb << "  ],\n";

    sb << "  \"responders\": [\n";
    for (size_t k = 0; k < details.size(); k++) {
        const auto& d = details[k];
        sb << "    {\"ch\": " << d.channel
           << ", \"node\": " << d.origNode
           << ", \"flywire_id\": " << d.flywireId
           << ", \"first_ms\": " << d.firstResponseMs
           << ", \"episodes\": " << d.episodeCount
           << ", \"duration_ms\": " << d.totalDurationMs
           << ", \"max_amp\": " << std::defaultfloat << std::setprecision(10) << d.maxOutputAmp
           << "}" << (k + 1 < details.size() ? ",\n" : "\n");
    }
    sb << "  ]\n}\n";

    std::string content = sb.str();
    ensure_disk_space(file, content.size() + 65536);
    std::filesystem::path tmp = file;
    tmp += ".tmp";
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("Cannot open summary json tmp: " + tmp.string());
        os.write(content.data(), (std::streamsize)content.size());
        os.flush();
    }
    atomic_rename_replace(tmp, file);
}

struct RunOptions {
    std::filesystem::path graphPath;
    uint64_t stimulusId = 0;
    bool streamStdin = false;
    std::filesystem::path batchTsv;
    int32_t batchSize = 8;
    std::string kernelMode = "csr_slab";     // csr_slab (default!) | packed_tile
    int32_t fuseK = 0;                       // 0 = auto (1 for csr_slab), or 1, 2
    bool useCudaGraphs = true;
    int32_t graphBurst = 8;
    bool useHotTiles = true;
    bool useSparse = true;
    bool useZeroSkip = true;

    double threshold = 0.001;
    int32_t minimum = 5;
    int32_t warmup = 0;
    int32_t stopAfterSteps = 0;
    int32_t repeat = 1;
    bool collectMetrics = false;
    bool saveCandidateIds = false;
    bool noSaveMaps = false;
    bool deleteCkptOnComplete = false;
    bool exportFinalCkpt = false;
    bool quietProgress = false;

    std::filesystem::path outDir;
    std::filesystem::path ckptDir;
    int64_t ckptEverySec = 300;
    int32_t ckptKeep = 2;
    int64_t progressEverySec = 5;
    std::filesystem::path pauseFile;
    std::filesystem::path stopFile;
    std::string pauseMode = "wait";
    int32_t cohortDoneBase = 0;
    int32_t cohortTotalOpt = 0;

    std::filesystem::path hashDir;
    std::filesystem::path telemetryPath;

    ThermalConfig thermal;
};

struct RunTelemetry {
    double totalPatientEegSec = 0.0;
    double simulationSec = 0.0;
    double totalWallSec = 0.0;
    double throughput = 0.0;
    double boundVerifySec = 0.0;
    double uploadSec = 0.0;
    uint64_t denseSteps = 0;
    uint64_t denseSlabSteps = 0;
    uint64_t sparseSteps = 0;
    uint64_t skippedSteps = 0;
    uint64_t hotHits = 0;
    uint64_t hotMisses = 0;
    uint64_t hotRebuilds = 0;
    uint64_t lastHotEdges = 0;
    uint64_t cudaGraphLaunches = 0;
    uint64_t slabCompactions = 0;
    int ckptCount = 0;
    double ckptD2hSec = 0.0;
    double ckptDiskSec = 0.0;
    double peakVramMb = 0.0;
    double graphVramMb = 0.0;
    int32_t effectiveBatchSize = 0;
    int32_t completedPatients = 0;
};

struct StepHashRecord {
    uint64_t outHash = 0;
    uint64_t phHash = 0;
    double sum = 0.0;
    double maxVal = 0.0;
    int32_t nnz = 0;
    bool valid = false;
};

bool rebuild_hot_csr_gpu(SharedFlyWireGraphDevice& gDev, cudaStream_t stream,
                         int32_t* d_hotNodeCounts,
                         std::vector<uint32_t>& h_winBits, std::vector<int32_t>& h_counts,
                         std::vector<int32_t>& h_offsets, uint64_t& outHotEdges) {
    if (!gDev.packedMode || !gDev.d_hotPre) return false;
    CUDA_CHECK(cudaMemcpyAsync(h_winBits.data(), gDev.d_winActBits, (size_t)gDev.nWords * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemsetAsync(gDev.d_winActBits, 0, (size_t)gDev.nWords * sizeof(uint32_t), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t hotSrcCnt = 0;
    for (uint32_t w : h_winBits) {
        uint32_t x = w;
        x = x - ((x >> 1) & 0x55555555u);
        x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
        hotSrcCnt += (int32_t)((((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
    }

    if (hotSrcCnt <= 0 || hotSrcCnt >= (int32_t)(gDev.nodes * 0.72)) {
        int32_t zero = 0;
        CUDA_CHECK(cudaMemcpyAsync(gDev.d_hotValid, &zero, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        outHotEdges = (uint64_t)gDev.totalEdges;
        return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(gDev.d_hotBits, h_winBits.data(), (size_t)gDev.nWords * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));
    int32_t blocks = (gDev.nodes + 7) / 8;
    hot_count_csr_kernel<<<blocks, 256, 0, stream>>>(
        gDev.nodes, gDev.d_sortedRow, gDev.d_sortedPre, gDev.d_hotBits, d_hotNodeCounts);
    CUDA_CHECK(cudaMemcpyAsync(h_counts.data(), d_hotNodeCounts, (size_t)gDev.nodes * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t totalHot = 0;
    for (int32_t i = 0; i < gDev.nodes; i++) {
        h_offsets[i] = totalHot;
        totalHot += h_counts[i];
    }
    h_offsets[gDev.nodes] = totalHot;
    outHotEdges = (uint64_t)totalHot;

    if (totalHot <= 0 || totalHot >= (int32_t)(gDev.totalEdges * 0.80)) {
        int32_t zero = 0;
        CUDA_CHECK(cudaMemcpyAsync(gDev.d_hotValid, &zero, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(gDev.d_hotRow, h_offsets.data(), (size_t)(gDev.nodes + 1) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    size_t hiWords = ((size_t)totalHot + 15) / 16;
    CUDA_CHECK(cudaMemsetAsync(gDev.d_hotWidHi2, 0, hiWords * sizeof(uint32_t), stream));
    hot_compact_csr_kernel<<<blocks, 256, 0, stream>>>(
        gDev.nodes, gDev.d_sortedRow, gDev.d_sortedPre, gDev.d_sortedWidLo, gDev.d_sortedWidHi2,
        gDev.d_hotBits, gDev.d_hotRow, gDev.d_hotPre, gDev.d_hotWidLo, gDev.d_hotWidHi2);
    int32_t one = 1;
    CUDA_CHECK(cudaMemcpyAsync(gDev.d_hotValid, &one, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    return true;
}

void launch_dense_one_step(cudaStream_t stream, const WaveDeviceView& wv, const DeviceScorerView& sc,
                           const SharedFlyWireGraphDevice& gDev, const RunOptions& opt,
                           const int32_t* d_activeSlabs, int32_t numActive,
                           int32_t countSparse, int32_t fuseK, int32_t* d_hotMissFlag) {
    bool enableHot = opt.useHotTiles && gDev.packedMode && opt.kernelMode != "packed_tile";
    prepare_active_slabs_kernel<<<32, 256, 0, stream>>>(
        wv, d_activeSlabs, numActive, enableHot ? 1 : 0, countSparse,
        gDev.d_hotBits, gDev.d_winActBits, gDev.d_hotValid, d_hotMissFlag);
    finalize_hot_decision_kernel<<<1, 1, 0, stream>>>(
        enableHot ? 1 : 0, gDev.d_hotValid, d_hotMissFlag, gDev.d_useHot, gDev.d_hotStats);

    if (!gDev.packedMode) {
        dim3 grid(std::min(256, (gDev.nodes + 7) / 8), numActive);
        dense_step_unpacked_fallback_kernel<<<grid, 256, 0, stream>>>(
            wv, sc, d_activeSlabs, numActive, countSparse, gDev.d_row, gDev.d_pre, gDev.d_weights);
    } else if (opt.kernelMode == "packed_tile" && gDev.hasTiles) {
        dim3 grid((gDev.numTiles + 1) / 2, numActive);
        dense_step_packed_tile_kernel<<<grid, 64, 0, stream>>>(
            wv, sc, d_activeSlabs, numActive, countSparse, gDev.numTiles,
            gDev.d_tileFirst, gDev.d_tileCount, gDev.d_tileSrcStart,
            gDev.d_tileSrcs, gDev.d_tileEdgePtr, gDev.d_tileEdgePack, gDev.d_globalDict);
    } else {
        size_t smemBytes = (size_t)gDev.nWords * sizeof(uint32_t);
        // Chunk active slabs in <= 8-slab kernel launches so each launch stays well below Windows WDDM 2s TDR even at 210 MHz!
        constexpr int32_t MAX_SLABS_PER_LAUNCH = 8;
        for (int32_t slabOff = 0; slabOff < numActive; slabOff += MAX_SLABS_PER_LAUNCH) {
            int32_t slabCnt = std::min<int32_t>(MAX_SLABS_PER_LAUNCH, numActive - slabOff);
            int32_t effK = (fuseK == 2 && slabCnt >= 2) ? 2 : 1;
            int32_t numGroups = (slabCnt + effK - 1) / effK;
            if (effK == 2) {
                int32_t blocksX = std::min(160, std::max(40, (gDev.nodes + 7) / 8));
                dim3 grid(blocksX, numGroups);
                dense_step_csr_slab_kernel<2><<<grid, 256, smemBytes, stream>>>(
                    wv, sc, d_activeSlabs + slabOff, slabCnt, countSparse, gDev.d_dstByDegDesc,
                    gDev.d_sortedRow, gDev.d_sortedPre, gDev.d_sortedWidLo, gDev.d_sortedWidHi2,
                    gDev.d_hotRow, gDev.d_hotPre, gDev.d_hotWidLo, gDev.d_hotWidHi2,
                    gDev.d_useHot, gDev.d_globalDict);
            } else {
                // 60 regs/thread -> 512 threads/block x 2 blocks/SM = 32 warps/SM (67% occupancy, 34.6 KB SMEM <= 48 KB)
                int32_t blocksX = std::min(120, std::max(40, (gDev.nodes + 15) / 16));
                dim3 grid(blocksX, numGroups);
                dense_step_csr_slab_kernel<1><<<grid, 512, smemBytes, stream>>>(
                    wv, sc, d_activeSlabs + slabOff, slabCnt, countSparse, gDev.d_dstByDegDesc,
                    gDev.d_sortedRow, gDev.d_sortedPre, gDev.d_sortedWidLo, gDev.d_sortedWidHi2,
                    gDev.d_hotRow, gDev.d_hotPre, gDev.d_hotWidLo, gDev.d_hotWidHi2,
                    gDev.d_useHot, gDev.d_globalDict);
            }
        }
    }

    int32_t laneBlocks = (numActive * 32 + 63) / 64;
    advance_active_slabs_kernel<<<laneBlocks, 64, 0, stream>>>(wv, d_activeSlabs, numActive);
}

bool run_gpu_wave(const SharedFlyWireGraphHost& gHost,
                  SharedFlyWireGraphDevice& gDev,
                  const std::vector<const PatientJob*>& waveJobs,
                  const std::vector<PatientBounds>& waveBounds,
                  const std::vector<double>& waveBoundSecs,
                  const RunOptions& opt,
                  ThermalWatchdog& watchdog,
                  bool isFinalRepeat,
                  int32_t& cohortDoneRef,
                  int32_t cohortTotal,
                  std::chrono::steady_clock::time_point sessionT0,
                  RunTelemetry& tel,
                  std::vector<std::vector<std::vector<StepHashRecord>>>* hashOut) {
    using clk = std::chrono::steady_clock;
    auto waveT0 = clk::now();
    const int32_t numPats = (int32_t)waveJobs.size();
    const int32_t N = gHost.nodes;
    const int32_t nWords = gDev.nWords;
    const bool hashMode = (hashOut != nullptr);

    // 1. Build & cluster lanes across patients by activity density + Jaccard co-activity!
    std::vector<LaneSpec> allLanes;
    allLanes.reserve((size_t)numPats * CHANNELS);
    std::vector<int32_t> targetStepsByPat((size_t)numPats);
    int64_t initTotalChTicks = 0, targetTotalChTicks = 0;

    for (int32_t p = 0; p < numPats; p++) {
        const PatientJob& job = *waveJobs[p];
        int32_t target = (opt.stopAfterSteps > 0) ? std::min(job.steps, opt.stopAfterSteps) : job.steps;
        targetStepsByPat[p] = target;
        targetTotalChTicks += (int64_t)target * CHANNELS;
        for (int32_t c = 0; c < CHANNELS; c++) {
            int32_t pos = 0;
            for (int32_t t = 0; t < target; t++) {
                if (job.driveOrig[(size_t)t * CHANNELS + c] > 0.0) pos++;
            }
            LaneSpec ls;
            ls.localPat = p;
            ls.globalPat = job.index;
            ls.origCh = c;
            ls.targetSteps = target;
            ls.posDensity = (target > 0) ? ((double)pos / (double)target) : 0.0;
            allLanes.push_back(ls);
        }
    }
    std::vector<LaneSpec> orderedLanes = cluster_lanes(allLanes, waveJobs);
    const int32_t totalLanes = (int32_t)orderedLanes.size();
    const int32_t numSlabs = (totalLanes + 31) / 32;
    const int32_t paddedLanes = numSlabs * 32;

    int32_t fuseK = opt.fuseK;
    if (fuseK <= 0) fuseK = 1; // K=1 is optimal for csr_slab on RTX 3070 (minimizes union actBits & L2 pressure!)
    if (fuseK > 2) fuseK = 2;

    // 2. Allocate slab-major wave state in VRAM
    auto tUp0 = clk::now();
    cudaStream_t computeStream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&computeStream));

    const size_t slabNodeElems = (size_t)numSlabs * (size_t)N;
    const size_t slabStateElems = slabNodeElems * 32ULL;

    WaveDeviceView wv{};
    wv.nodes = N;
    wv.nWords = nWords;
    wv.stimulus = gHost.stimulus;
    wv.numSlabs = numSlabs;
    wv.totalLanes = totalLanes;

    CUDA_CHECK(cudaMalloc(&wv.phase, slabStateElems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&wv.out[0], slabStateElems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&wv.out[1], slabStateElems * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&wv.sleepState, slabStateElems * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.actMask[0], slabNodeElems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&wv.actMask[1], slabNodeElems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&wv.actBits[0], (size_t)numSlabs * (size_t)nWords * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&wv.actBits[1], (size_t)numSlabs * (size_t)nWords * sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&wv.slabSlotCount, (size_t)numSlabs * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.slabLiveMask, (size_t)numSlabs * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&wv.slabParity, (size_t)numSlabs * sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&wv.lanePat, (size_t)paddedLanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.laneOrigCh, (size_t)paddedLanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.laneTick, (size_t)paddedLanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.laneTarget, (size_t)paddedLanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.laneDone, (size_t)paddedLanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.laneActCnt, (size_t)paddedLanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.laneAwakeCnt, (size_t)paddedLanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.laneSharedPhase, (size_t)paddedLanes * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&wv.invalidFlag, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&wv.telemetry, 4 * sizeof(uint64_t)));

    CUDA_CHECK(cudaMemsetAsync(gDev.d_hotBits, 0, (size_t)nWords * sizeof(uint32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(gDev.d_winActBits, 0, (size_t)nWords * sizeof(uint32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(gDev.d_hotValid, 0, sizeof(int32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(gDev.d_useHot, 0, sizeof(int32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(gDev.d_hotStats, 0, 4 * sizeof(uint64_t), computeStream));

    CUDA_CHECK(cudaMemsetAsync(wv.phase, 0, slabStateElems * sizeof(double), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.out[0], 0, slabStateElems * sizeof(double), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.out[1], 0, slabStateElems * sizeof(double), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.sleepState, 0xFF, slabStateElems * sizeof(int32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.actMask[0], 0, slabNodeElems * sizeof(uint32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.actMask[1], 0, slabNodeElems * sizeof(uint32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.actBits[0], 0, (size_t)numSlabs * (size_t)nWords * sizeof(uint32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.actBits[1], 0, (size_t)numSlabs * (size_t)nWords * sizeof(uint32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.slabParity, 0, (size_t)numSlabs * sizeof(int32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.invalidFlag, 0, sizeof(int32_t), computeStream));
    CUDA_CHECK(cudaMemsetAsync(wv.telemetry, 0, 4 * sizeof(uint64_t), computeStream));

    std::vector<int64_t> h_patDriveOffset((size_t)numPats, 0);
    size_t totalDriveDoubles = 0;
    for (int32_t p = 0; p < numPats; p++) {
        h_patDriveOffset[p] = (int64_t)totalDriveDoubles;
        totalDriveDoubles += waveJobs[p]->driveOrig.size();
    }
    double* d_allDrives = nullptr;
    int64_t* d_patDriveOffset = nullptr;
    CUDA_CHECK(cudaMalloc(&d_allDrives, std::max<size_t>(1, totalDriveDoubles) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_patDriveOffset, (size_t)numPats * sizeof(int64_t)));
    for (int32_t p = 0; p < numPats; p++) {
        CUDA_CHECK(cudaMemcpyAsync(d_allDrives + h_patDriveOffset[p], waveJobs[p]->driveOrig.data(),
                                   waveJobs[p]->driveOrig.size() * sizeof(double),
                                   cudaMemcpyHostToDevice, computeStream));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_patDriveOffset, h_patDriveOffset.data(),
                               (size_t)numPats * sizeof(int64_t), cudaMemcpyHostToDevice, computeStream));
    wv.allDrives = d_allDrives;
    wv.patDriveOffset = d_patDriveOffset;

    std::vector<int32_t> h_origToCand((size_t)numPats * (size_t)N, -1);
    std::vector<int32_t> h_patCandBase((size_t)numPats, 0);
    int32_t totalCandSlots = 0;
    for (int32_t p = 0; p < numPats; p++) {
        std::memcpy(h_origToCand.data() + (size_t)p * (size_t)N,
                    waveBounds[p].origToCand.data(), (size_t)N * sizeof(int32_t));
        h_patCandBase[p] = totalCandSlots;
        totalCandSlots += waveBounds[p].unionCandidateCount * CHANNELS;
    }
    size_t scAlloc = std::max<size_t>(1, (size_t)totalCandSlots);

    int32_t* d_origToCand = nullptr;
    int32_t* d_patCandBase = nullptr;
    CUDA_CHECK(cudaMalloc(&d_origToCand, h_origToCand.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_patCandBase, h_patCandBase.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_origToCand, h_origToCand.data(), h_origToCand.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(d_patCandBase, h_patCandBase.data(), h_patCandBase.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, computeStream));

    DeviceScorerView sc{};
    sc.origToCand = d_origToCand;
    sc.patCandBase = d_patCandBase;
    sc.threshold = opt.threshold;
    sc.minimum = opt.minimum;
    sc.warmup = opt.warmup;
    sc.collectMetrics = opt.collectMetrics ? 1 : 0;

    std::vector<int32_t> h_streak(scAlloc, 0);
    std::vector<uint8_t> h_qualified(scAlloc, 0);
    std::vector<int32_t> h_firstMs(opt.collectMetrics ? scAlloc : 1, -1);
    std::vector<int32_t> h_episodes(opt.collectMetrics ? scAlloc : 1, 0);
    std::vector<int32_t> h_totalDur(opt.collectMetrics ? scAlloc : 1, 0);
    std::vector<double> h_maxAmp(opt.collectMetrics ? scAlloc : 1, 0.0);

    // Track current slot->lane ownership (mutable during dynamic slab compaction!)
    std::vector<int32_t> h_slabSlotCount((size_t)numSlabs, 0);
    std::vector<uint32_t> h_slabLiveMask((size_t)numSlabs, 0u);
    std::vector<int32_t> h_lanePat((size_t)paddedLanes, -1);
    std::vector<int32_t> h_laneOrigCh((size_t)paddedLanes, 0);
    std::vector<int32_t> h_laneGlobalPat((size_t)paddedLanes, -1);
    std::vector<int32_t> h_laneTick((size_t)paddedLanes, 0);
    std::vector<int32_t> h_laneTarget((size_t)paddedLanes, 0);
    std::vector<int32_t> h_laneDone((size_t)paddedLanes, 1);
    std::vector<int32_t> h_laneActCnt((size_t)paddedLanes, 0);
    std::vector<int32_t> h_laneAwakeCnt((size_t)paddedLanes, 0);
    std::vector<double> h_laneSharedPhase((size_t)paddedLanes, 0.0);
    std::vector<bool> slotOccupied((size_t)paddedLanes, false);

    std::vector<CkptPatientMeta> ckptPatMetas((size_t)numPats);
    for (int32_t p = 0; p < numPats; p++) {
        const auto& j = *waveJobs[p];
        auto& m = ckptPatMetas[p];
        m.patientId = j.patientId;
        m.group = j.group;
        m.driveSha256 = j.driveSha256;
        m.totalSteps = j.steps;
        m.warmup = j.warmup;
        m.threshold = j.threshold;
        m.minimum = j.minimum;
        m.collectMetrics = opt.collectMetrics;
        m.numCandidates = waveBounds[p].unionCandidateCount;
        m.candToOrig = waveBounds[p].candToOrig;
    }

    bool anyResumed = false;
    for (int32_t p = 0; p < numPats; p++) {
        const auto& j = *waveJobs[p];
        if (!j.hasInitialCkpt) continue;
        const auto& ck = j.initialCkpt;
        if (!is_checkpoint_compatible(ck, N, j.patientId, j.driveSha256,
                                      j.steps, j.warmup, j.threshold, j.minimum, opt.collectMetrics)) {
            throw std::runtime_error("Incompatible checkpoint for patient " + j.patientId);
        }
        anyResumed = true;
        int32_t base = h_patCandBase[p];
        for (int32_t oldCi = 0; oldCi < ck.numCandidates; oldCi++) {
            int32_t orig = ck.candToOrig[oldCi];
            int32_t newCi = waveBounds[p].origToCand[orig];
            if (newCi < 0) continue;
            for (int32_t c = 0; c < CHANNELS; c++) {
                size_t oldIdx = (size_t)oldCi * CHANNELS + c;
                size_t newIdx = (size_t)base + (size_t)newCi * CHANNELS + c;
                h_streak[newIdx] = ck.streak[oldIdx];
                h_qualified[newIdx] = ck.qualified[oldIdx];
                if (opt.collectMetrics) {
                    h_firstMs[newIdx] = ck.firstResponseMs[oldIdx];
                    h_episodes[newIdx] = ck.episodeCount[oldIdx];
                    h_totalDur[newIdx] = ck.totalDurationMs[oldIdx];
                    h_maxAmp[newIdx] = ck.maxOutputAmp[oldIdx];
                }
            }
        }
    }

    for (int32_t li = 0; li < totalLanes; li++) {
        const auto& ls = orderedLanes[li];
        int32_t slab = li >> 5, slot = li & 31;
        h_slabSlotCount[slab] = std::max(h_slabSlotCount[slab], slot + 1);
        slotOccupied[li] = true;
        h_lanePat[li] = ls.localPat;
        h_laneGlobalPat[li] = ls.globalPat;
        h_laneOrigCh[li] = ls.origCh;
        h_laneTarget[li] = ls.targetSteps;

        const auto& j = *waveJobs[ls.localPat];
        if (j.hasInitialCkpt) {
            int32_t tk = j.initialCkpt.channelTick[ls.origCh];
            h_laneTick[li] = tk;
            h_laneSharedPhase[li] = j.initialCkpt.sharedPhase[ls.origCh];
            initTotalChTicks += tk;
            if (tk < ls.targetSteps) {
                h_laneDone[li] = 0;
                h_slabLiveMask[slab] |= (1u << slot);
            } else {
                h_laneDone[li] = 1;
            }
        } else {
            h_laneTick[li] = 0;
            h_laneSharedPhase[li] = 0.0;
            h_laneDone[li] = (ls.targetSteps <= 0) ? 1 : 0;
            if (!h_laneDone[li]) h_slabLiveMask[slab] |= (1u << slot);
        }
    }

    if (anyResumed) {
        std::vector<double> initPhase(slabStateElems, 0.0);
        std::vector<double> initOut(slabStateElems, 0.0);
        std::vector<int32_t> initSlp(slabStateElems, -1);
        std::vector<uint32_t> initActMask(slabNodeElems, 0u);
        std::vector<uint32_t> initActBits((size_t)numSlabs * (size_t)nWords, 0u);

        for (int32_t li = 0; li < totalLanes; li++) {
            const auto& ls = orderedLanes[li];
            const auto& j = *waveJobs[ls.localPat];
            if (!j.hasInitialCkpt) continue;
            const auto& ck = j.initialCkpt;
            int32_t slab = li >> 5, slot = li & 31;
            uint32_t bit = 1u << slot;
            bool isLive = (h_laneDone[li] == 0);
            int32_t actCnt = 0, awCnt = 0;

            for (int32_t n = 0; n < N; n++) {
                size_t srcIdx = (size_t)n * CHANNELS + (size_t)ls.origCh;
                size_t nodeOff = (size_t)slab * (size_t)N + (size_t)n;
                size_t pi = nodeOff * 32ULL + (size_t)slot;
                double ph = ck.phase[srcIdx];
                double po = ck.prevOutput[srcIdx];
                uint8_t st = ck.nodeState[srcIdx];
                initPhase[pi] = ph;
                initOut[pi] = po;
                if (st == 0) initSlp[pi] = -1;
                else if (st == 1) { initSlp[pi] = -2; if (n != gHost.stimulus) awCnt++; }
                else initSlp[pi] = ck.sleepTick[srcIdx];
                if (po != 0.0) {
                    initActMask[nodeOff] |= bit;
                    if (isLive) {
                        actCnt++;
                        initActBits[(size_t)slab * (size_t)nWords + (size_t)(n >> 5)] |= (1u << (n & 31));
                    }
                }
            }
            h_laneActCnt[li] = actCnt;
            h_laneAwakeCnt[li] = awCnt;
        }
        CUDA_CHECK(cudaMemcpyAsync(wv.phase, initPhase.data(), slabStateElems * sizeof(double), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.out[0], initOut.data(), slabStateElems * sizeof(double), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.sleepState, initSlp.data(), slabStateElems * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.actMask[0], initActMask.data(), slabNodeElems * sizeof(uint32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.actBits[0], initActBits.data(), initActBits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, computeStream));
    }

    CUDA_CHECK(cudaMalloc(&sc.streak, scAlloc * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&sc.qualified, scAlloc * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemcpyAsync(sc.streak, h_streak.data(), scAlloc * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(sc.qualified, h_qualified.data(), scAlloc * sizeof(uint8_t), cudaMemcpyHostToDevice, computeStream));
    if (opt.collectMetrics) {
        CUDA_CHECK(cudaMalloc(&sc.firstResponseMs, scAlloc * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sc.episodeCount, scAlloc * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sc.totalDurationMs, scAlloc * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sc.maxOutputAmp, scAlloc * sizeof(double)));
        CUDA_CHECK(cudaMemcpyAsync(sc.firstResponseMs, h_firstMs.data(), scAlloc * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(sc.episodeCount, h_episodes.data(), scAlloc * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(sc.totalDurationMs, h_totalDur.data(), scAlloc * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(sc.maxOutputAmp, h_maxAmp.data(), scAlloc * sizeof(double), cudaMemcpyHostToDevice, computeStream));
    }

    CUDA_CHECK(cudaMemcpyAsync(wv.slabSlotCount, h_slabSlotCount.data(), (size_t)numSlabs * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(wv.slabLiveMask, h_slabLiveMask.data(), (size_t)numSlabs * sizeof(uint32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(wv.lanePat, h_lanePat.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(wv.laneOrigCh, h_laneOrigCh.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(wv.laneTick, h_laneTick.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(wv.laneTarget, h_laneTarget.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(wv.laneDone, h_laneDone.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(wv.laneActCnt, h_laneActCnt.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(wv.laneAwakeCnt, h_laneAwakeCnt.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
    CUDA_CHECK(cudaMemcpyAsync(wv.laneSharedPhase, h_laneSharedPhase.data(), (size_t)paddedLanes * sizeof(double), cudaMemcpyHostToDevice, computeStream));

    // Sparse workspace
    const int32_t maxSparseSlots = std::min<int32_t>(32, std::max<int32_t>(1, totalLanes));
    SparseWorkspaceDevice sp{};
    sp.maxSlots = maxSparseSlots;
    if (opt.useSparse) {
        CUDA_CHECK(cudaMalloc(&sp.laneList, (size_t)maxSparseSlots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.actList[0], (size_t)maxSparseSlots * SPARSE_MAX_ACT * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.actList[1], (size_t)maxSparseSlots * SPARSE_MAX_ACT * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.awakeList[0], (size_t)maxSparseSlots * SPARSE_MAX_AWAKE * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.awakeList[1], (size_t)maxSparseSlots * SPARSE_MAX_AWAKE * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.actCnt, (size_t)maxSparseSlots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.awakeCnt, (size_t)maxSparseSlots * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.evalList, (size_t)maxSparseSlots * (size_t)N * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.evalOut, (size_t)maxSparseSlots * (size_t)N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&sp.touchStamp, (size_t)maxSparseSlots * (size_t)N * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.evalStamp, (size_t)maxSparseSlots * (size_t)N * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&sp.curStamp, (size_t)maxSparseSlots * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(sp.touchStamp, 0, (size_t)maxSparseSlots * (size_t)N * sizeof(int32_t), computeStream));
        CUDA_CHECK(cudaMemsetAsync(sp.evalStamp, 0, (size_t)maxSparseSlots * (size_t)N * sizeof(int32_t), computeStream));
        CUDA_CHECK(cudaMemsetAsync(sp.curStamp, 0, (size_t)maxSparseSlots * sizeof(int32_t), computeStream));
    }

    int32_t* d_bulkLanes = nullptr;
    int32_t* d_activeSlabs = nullptr;
    int32_t* d_hotMissFlag = nullptr;
    int32_t* d_hotNodeCounts = nullptr;
    SlotMove* d_slotMoves = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bulkLanes, (size_t)paddedLanes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_activeSlabs, (size_t)numSlabs * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_hotMissFlag, sizeof(int32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_hotMissFlag, 0, sizeof(int32_t), computeStream));
    CUDA_CHECK(cudaMalloc(&d_slotMoves, (size_t)paddedLanes * sizeof(SlotMove)));
    if (opt.useHotTiles && gDev.packedMode) {
        CUDA_CHECK(cudaMalloc(&d_hotNodeCounts, (size_t)N * sizeof(int32_t)));
    }

    // Optional 2-stage all-SM hash buffers (allocated ONLY when --step-hashes-dir is active)
    int32_t* d_changedSlabs = nullptr;
    uint32_t* d_changedSlotMasks = nullptr;
    double* d_hashTmpPh = nullptr;
    uint64_t* d_outHashes = nullptr;
    uint64_t* d_phHashes = nullptr;
    double* d_outSums = nullptr;
    double* d_outMaxs = nullptr;
    int32_t* d_outNnzs = nullptr;
    std::vector<uint64_t> h_outHashes, h_phHashes;
    std::vector<double> h_outSums, h_outMaxs;
    std::vector<int32_t> h_outNnzs;
    if (hashMode) {
        CUDA_CHECK(cudaMalloc(&d_changedSlabs, (size_t)numSlabs * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_changedSlotMasks, (size_t)numSlabs * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_hashTmpPh, slabStateElems * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_outHashes, (size_t)paddedLanes * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_phHashes, (size_t)paddedLanes * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_outSums, (size_t)paddedLanes * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_outMaxs, (size_t)paddedLanes * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_outNnzs, (size_t)paddedLanes * sizeof(int32_t)));
        h_outHashes.resize((size_t)paddedLanes);
        h_phHashes.resize((size_t)paddedLanes);
        h_outSums.resize((size_t)paddedLanes);
        h_outMaxs.resize((size_t)paddedLanes);
        h_outNnzs.resize((size_t)paddedLanes);
    }

    // Pinned host mirror for tiny per-burst status sync (~16 KB)
    int32_t* pinLaneTick = nullptr;
    int32_t* pinLaneDone = nullptr;
    int32_t* pinLaneActCnt = nullptr;
    int32_t* pinLaneAwakeCnt = nullptr;
    double* pinSharedPhase = nullptr;
    int32_t* pinSlabParity = nullptr;
    uint32_t* pinSlabLiveMask = nullptr;
    int32_t* pinInvalid = nullptr;
    CUDA_CHECK(cudaHostAlloc(&pinLaneTick, (size_t)paddedLanes * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinLaneDone, (size_t)paddedLanes * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinLaneActCnt, (size_t)paddedLanes * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinLaneAwakeCnt, (size_t)paddedLanes * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinSharedPhase, (size_t)paddedLanes * sizeof(double), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinSlabParity, (size_t)numSlabs * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinSlabLiveMask, (size_t)numSlabs * sizeof(uint32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&pinInvalid, sizeof(int32_t), cudaHostAllocDefault));

    AsyncCheckpointManager ckptMgr;
    bool ckptEnabled = isFinalRepeat && !opt.ckptDir.empty();
    if (ckptEnabled) ckptMgr.init(opt.ckptDir, N, numSlabs, opt.quietProgress, opt.ckptKeep);

    CUDA_CHECK(cudaStreamSynchronize(computeStream));
    size_t freeVram = 0, totalVram = 0;
    cudaMemGetInfo(&freeVram, &totalVram);
    tel.peakVramMb = std::max(tel.peakVramMb, (double)(totalVram - freeVram) / 1048576.0);
    tel.uploadSec += std::chrono::duration<double>(clk::now() - tUp0).count();

    int32_t burstK = (opt.graphBurst >= 2) ? (opt.graphBurst & ~1) : 2;
    cudaGraph_t denseGraph = nullptr;
    cudaGraphExec_t denseGraphExec = nullptr;
    std::vector<int32_t> cachedActiveSlabs;
    int32_t cachedBurstK = 0;

    auto release_graph = [&]() {
        if (denseGraphExec) { cudaGraphExecDestroy(denseGraphExec); denseGraphExec = nullptr; }
        if (denseGraph) { cudaGraphDestroy(denseGraph); denseGraph = nullptr; }
        cachedActiveSlabs.clear();
        cachedBurstK = 0;
    };

    auto sync_status = [&]() {
        CUDA_CHECK(cudaMemcpyAsync(pinLaneTick, wv.laneTick, (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(pinLaneDone, wv.laneDone, (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(pinLaneActCnt, wv.laneActCnt, (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(pinLaneAwakeCnt, wv.laneAwakeCnt, (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(pinSharedPhase, wv.laneSharedPhase, (size_t)paddedLanes * sizeof(double), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(pinSlabParity, wv.slabParity, (size_t)numSlabs * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(pinSlabLiveMask, wv.slabLiveMask, (size_t)numSlabs * sizeof(uint32_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(pinInvalid, wv.invalidFlag, sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaStreamSynchronize(computeStream));
        if (*pinInvalid != 0) throw std::runtime_error("Nonfinite RINGS state detected on GPU");
    };

    std::vector<int32_t> prevHashTick(h_laneTick);
    std::vector<int32_t> chSlabs;
    std::vector<uint32_t> chMasks;
    chSlabs.reserve((size_t)numSlabs);
    chMasks.reserve((size_t)numSlabs);

    auto capture_hashes_if_needed = [&]() {
        if (!hashMode) return;
        chSlabs.clear();
        chMasks.clear();
        for (int32_t s = 0; s < numSlabs; s++) {
            uint32_t m = 0u;
            for (int32_t slot = 0; slot < h_slabSlotCount[s]; slot++) {
                int32_t gl = (s << 5) + slot;
                if (slotOccupied[gl] && pinLaneTick[gl] == prevHashTick[gl] + 1) m |= (1u << slot);
            }
            if (m != 0u) { chSlabs.push_back(s); chMasks.push_back(m); }
        }
        if (chSlabs.empty()) return;
        int32_t nc = (int32_t)chSlabs.size();
        CUDA_CHECK(cudaMemcpyAsync(d_changedSlabs, chSlabs.data(), (size_t)nc * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(d_changedSlotMasks, chMasks.data(), (size_t)nc * sizeof(uint32_t), cudaMemcpyHostToDevice, computeStream));
        dim3 mGrid((N + 7) / 8, nc);
        materialize_changed_slab_phases_kernel<<<mGrid, 256, 0, computeStream>>>(
            wv, d_changedSlabs, d_changedSlotMasks, nc, d_hashTmpPh);
        compute_changed_slab_hashes_kernel<<<nc, 512, 0, computeStream>>>(
            wv, d_changedSlabs, d_changedSlotMasks, nc, d_hashTmpPh,
            d_outHashes, d_phHashes, d_outSums, d_outMaxs, d_outNnzs);
        CUDA_CHECK(cudaMemcpyAsync(h_outHashes.data(), d_outHashes, (size_t)paddedLanes * sizeof(uint64_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(h_phHashes.data(), d_phHashes, (size_t)paddedLanes * sizeof(uint64_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(h_outSums.data(), d_outSums, (size_t)paddedLanes * sizeof(double), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(h_outMaxs.data(), d_outMaxs, (size_t)paddedLanes * sizeof(double), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(h_outNnzs.data(), d_outNnzs, (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
        CUDA_CHECK(cudaStreamSynchronize(computeStream));

        for (int32_t ci = 0; ci < nc; ci++) {
            int32_t s = chSlabs[ci];
            uint32_t m = chMasks[ci];
            for (int32_t slot = 0; slot < 32; slot++) {
                if (!(m & (1u << slot))) continue;
                int32_t gl = (s << 5) + slot;
                int32_t gp = h_laneGlobalPat[gl];
                int32_t oc = h_laneOrigCh[gl];
                int32_t step = prevHashTick[gl];
                if (gp >= 0 && step >= 0 && (size_t)step < (*hashOut)[gp].size()) {
                    (*hashOut)[gp][step][oc] = {h_outHashes[gl], h_phHashes[gl], h_outSums[gl], h_outMaxs[gl], h_outNnzs[gl], true};
                }
                prevHashTick[gl] = pinLaneTick[gl];
            }
        }
    };

    std::vector<bool> patSaved((size_t)numPats, false);
    std::vector<std::array<int32_t, CHANNELS>> patDoneChTick((size_t)numPats);
    std::vector<std::array<double, CHANNELS>> patDoneChShPh((size_t)numPats);
    for (auto& arr : patDoneChTick) arr.fill(-1);
    for (auto& arr : patDoneChShPh) arr.fill(0.0);
    int64_t completedPatTicks = 0;
    double pausedAccumSec = 0.0;

    auto download_scorer_for_patient = [&](int32_t p, CkptPatientScorerSnap& outSnap) {
        int32_t nCand = waveBounds[p].unionCandidateCount;
        size_t len = (size_t)nCand * CHANNELS;
        int32_t base = h_patCandBase[p];
        outSnap.active = true;
        outSnap.streak.resize(len);
        outSnap.qualified.resize(len);
        if (len > 0) {
            CUDA_CHECK(cudaMemcpyAsync(outSnap.streak.data(), sc.streak + base, len * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
            CUDA_CHECK(cudaMemcpyAsync(outSnap.qualified.data(), sc.qualified + base, len * sizeof(uint8_t), cudaMemcpyDeviceToHost, computeStream));
        }
        if (opt.collectMetrics) {
            outSnap.firstResponseMs.resize(len);
            outSnap.episodeCount.resize(len);
            outSnap.totalDurationMs.resize(len);
            outSnap.maxOutputAmp.resize(len);
            if (len > 0) {
                CUDA_CHECK(cudaMemcpyAsync(outSnap.firstResponseMs.data(), sc.firstResponseMs + base, len * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
                CUDA_CHECK(cudaMemcpyAsync(outSnap.episodeCount.data(), sc.episodeCount + base, len * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
                CUDA_CHECK(cudaMemcpyAsync(outSnap.totalDurationMs.data(), sc.totalDurationMs + base, len * sizeof(int32_t), cudaMemcpyDeviceToHost, computeStream));
                CUDA_CHECK(cudaMemcpyAsync(outSnap.maxOutputAmp.data(), sc.maxOutputAmp + base, len * sizeof(double), cudaMemcpyDeviceToHost, computeStream));
            }
        }
    };

    auto trigger_async_checkpoint = [&](const std::string& reason, bool waitIfBusy) {
        if (!ckptEnabled) return;
        std::vector<CkptPatientScorerSnap> snaps((size_t)numPats);
        int activeCount = 0;
        for (int32_t p = 0; p < numPats; p++) {
            if (!patSaved[p] || opt.exportFinalCkpt) {
                download_scorer_for_patient(p, snaps[p]);
                activeCount++;
            }
        }
        if (activeCount == 0) return;
        CUDA_CHECK(cudaStreamSynchronize(computeStream));

        std::vector<CkptLaneDesc> curDescs;
        std::vector<int32_t> curTicks;
        std::vector<double> curShPh;
        curDescs.reserve((size_t)totalLanes);
        for (int32_t gl = 0; gl < paddedLanes; gl++) {
            if (!slotOccupied[gl]) continue;
            curDescs.push_back({h_lanePat[gl], h_laneOrigCh[gl], gl >> 5, gl & 31});
            curTicks.push_back(pinLaneTick[gl]);
            curShPh.push_back(pinSharedPhase[gl]);
        }
        std::vector<int32_t> slabPars(pinSlabParity, pinSlabParity + numSlabs);
        ckptMgr.capture_async(computeStream, wv.phase, wv.out[0], wv.out[1], wv.sleepState,
                              slabPars, curTicks, curShPh, curDescs, ckptPatMetas, snaps,
                              patDoneChTick, patDoneChShPh, reason, waitIfBusy);
    };

    auto check_and_save_completed_patients = [&]() {
        for (int32_t gl = 0; gl < paddedLanes; gl++) {
            if (!slotOccupied[gl] || !pinLaneDone[gl]) continue;
            int32_t p = h_lanePat[gl];
            int32_t oc = h_laneOrigCh[gl];
            if (p >= 0 && p < numPats && oc >= 0 && oc < CHANNELS) {
                patDoneChTick[p][oc] = pinLaneTick[gl];
                patDoneChShPh[p][oc] = pinSharedPhase[gl];
                if (!hashMode && !opt.exportFinalCkpt) {
                    // Immediately free this finished channel slot for dynamic GPU slab compaction!
                    completedPatTicks += pinLaneTick[gl];
                    slotOccupied[gl] = false;
                    h_lanePat[gl] = -1;
                    h_laneGlobalPat[gl] = -1;
                }
            }
        }
        for (int32_t p = 0; p < numPats; p++) {
            if (patSaved[p]) continue;
            int32_t doneCnt = 0;
            for (int c = 0; c < CHANNELS; c++) if (patDoneChTick[p][c] >= 0) doneCnt++;
            if (doneCnt < CHANNELS) continue;
            patSaved[p] = true;
            tel.completedPatients++;
            if (!isFinalRepeat) continue;

            CkptPatientScorerSnap snap;
            download_scorer_for_patient(p, snap);
            CUDA_CHECK(cudaStreamSynchronize(computeStream));

            const auto& job = *waveJobs[p];
            const auto& pb = waveBounds[p];
            int32_t scored = std::max<int32_t>(0, targetStepsByPat[p] - job.warmup);
            double computeSec = std::max(0.0, std::chrono::duration<double>(clk::now() - waveT0).count() - pausedAccumSec);

            if (!opt.outDir.empty() && !opt.noSaveMaps) {
                std::filesystem::create_directories(opt.outDir);
                std::vector<uint32_t> flags((size_t)N, 0u);
                int32_t totalResp = 0;
                for (int32_t ci = 0; ci < pb.unionCandidateCount; ci++) {
                    uint32_t mask = 0u;
                    for (int32_t c = 0; c < CHANNELS; c++) {
                        if (snap.qualified[(size_t)ci * CHANNELS + c] != 0) {
                            mask |= (1u << c);
                            totalResp++;
                        }
                    }
                    if (mask != 0u) flags[pb.candToOrig[ci]] = mask;
                }
                write_ringsegr_atomic(opt.outDir / (job.patientId + ".responses.bin"),
                                      flags, scored, job.minimum, job.threshold);
                write_patient_summary_json(opt.outDir / (job.patientId + ".summary.json"),
                                           job, gHost, pb, opt.collectMetrics, opt.saveCandidateIds,
                                           computeSec, waveBoundSecs[p],
                                           snap.qualified, snap.firstResponseMs, snap.episodeCount,
                                           snap.totalDurationMs, snap.maxOutputAmp);
                cohortDoneRef++;
                if (opt.deleteCkptOnComplete && opt.stopAfterSteps <= 0 && !opt.ckptDir.empty()) {
                    AsyncCheckpointManager::cleanup_patient_standalone_ckpt(opt.ckptDir, job.patientId);
                }
                if (!opt.quietProgress) {
                    int remAll = std::max(0, cohortTotal - cohortDoneRef);
                    ThermalReading tr = watchdog.latest();
                    std::fprintf(stderr,
                                 "[SAVED %d/%d] %s (%s) responders=%d candidates=%d compute=%s | GPU=%.0fC %.0fW | rem=%d\n",
                                 cohortDoneRef, cohortTotal, job.patientId.c_str(), job.group.c_str(),
                                 totalResp, pb.unionCandidateCount, fmt_dur(computeSec).c_str(),
                                 tr.gpuTempC, tr.gpuPowerW, remAll);
                    std::fflush(stderr);
                }
            }
        }
    };

    // Dynamic GPU slab compaction: packs remaining live lanes into fewer full 32-lane slabs whenever
    // freed slots of completed patients allow eliminating >= 1 full slab! (0.15 ms on GPU!)
    auto maybe_compact_slabs = [&]() {
        if (hashMode || opt.exportFinalCkpt || numSlabs <= 1) return;
        std::vector<int32_t> activeSlabsNow;
        int32_t liveLanesTotal = 0;
        for (int32_t s = 0; s < numSlabs; s++) {
            uint32_t lm = pinSlabLiveMask[s];
            if (lm != 0u) {
                activeSlabsNow.push_back(s);
                uint32_t x = lm;
                while (x) { liveLanesTotal++; x &= x - 1; }
            }
        }
        int32_t neededSlabs = (liveLanesTotal + 31) / 32;
        if (neededSlabs <= 0 || neededSlabs >= (int32_t)activeSlabsNow.size()) return;

        // Collect truly free slots (not occupied by any unfinished patient!) in earlier active slabs
        std::vector<int32_t> freeTargets;
        for (int32_t idx = 0; idx < neededSlabs; idx++) {
            int32_t s = activeSlabsNow[idx];
            for (int32_t slot = 0; slot < 32; slot++) {
                int32_t gl = (s << 5) + slot;
                if (!slotOccupied[gl]) freeTargets.push_back(gl);
            }
        }
        // Collect live lanes in tail slabs (activeSlabsNow[neededSlabs..end])
        std::vector<int32_t> tailLive;
        for (size_t idx = (size_t)neededSlabs; idx < activeSlabsNow.size(); idx++) {
            int32_t s = activeSlabsNow[idx];
            for (int32_t slot = 0; slot < 32; slot++) {
                int32_t gl = (s << 5) + slot;
                if (slotOccupied[gl] && !pinLaneDone[gl]) tailLive.push_back(gl);
            }
        }
        if (tailLive.empty() || tailLive.size() > freeTargets.size()) return;

        // Ensure background checkpoint D2H copy isn't reading slabs while we compact
        if (ckptEnabled) ckptMgr.wait_io_idle();

        std::vector<SlotMove> moves;
        moves.reserve(tailLive.size());
        for (size_t k = 0; k < tailLive.size(); k++) {
            int32_t srcGl = tailLive[k];
            int32_t dstGl = freeTargets[k];
            int32_t ss = srcGl >> 5, sslot = srcGl & 31;
            int32_t ds = dstGl >> 5, dslot = dstGl & 31;
            moves.push_back({ss, sslot, ds, dslot});

            // Move host & pinned lane metadata
            slotOccupied[dstGl] = true;
            slotOccupied[srcGl] = false;
            h_lanePat[dstGl] = h_lanePat[srcGl]; h_lanePat[srcGl] = -1;
            h_laneGlobalPat[dstGl] = h_laneGlobalPat[srcGl]; h_laneGlobalPat[srcGl] = -1;
            h_laneOrigCh[dstGl] = h_laneOrigCh[srcGl];
            h_laneTarget[dstGl] = h_laneTarget[srcGl];
            pinLaneTick[dstGl] = pinLaneTick[srcGl];
            pinLaneDone[dstGl] = pinLaneDone[srcGl]; pinLaneDone[srcGl] = 1;
            pinLaneActCnt[dstGl] = pinLaneActCnt[srcGl]; pinLaneActCnt[srcGl] = 0;
            pinLaneAwakeCnt[dstGl] = pinLaneAwakeCnt[srcGl]; pinLaneAwakeCnt[srcGl] = 0;
            pinSharedPhase[dstGl] = pinSharedPhase[srcGl];
            h_slabSlotCount[ds] = std::max(h_slabSlotCount[ds], dslot + 1);
            pinSlabLiveMask[ds] |= (1u << dslot);
            pinSlabLiveMask[ss] &= ~(1u << sslot);
        }

        int32_t nm = (int32_t)moves.size();
        CUDA_CHECK(cudaMemcpyAsync(d_slotMoves, moves.data(), (size_t)nm * sizeof(SlotMove), cudaMemcpyHostToDevice, computeStream));
        dim3 cGrid((N + 255) / 256, nm);
        compact_slab_slots_kernel<<<cGrid, 256, 0, computeStream>>>(wv, d_slotMoves, nm);

        // Push updated metadata & rebuild actBits (sanitize unused lanePat entries to 0 for safety)
        std::vector<int32_t> devLanePat(h_lanePat);
        for (int32_t& v : devLanePat) if (v < 0) v = 0;
        CUDA_CHECK(cudaMemcpyAsync(wv.slabSlotCount, h_slabSlotCount.data(), (size_t)numSlabs * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.slabLiveMask, pinSlabLiveMask, (size_t)numSlabs * sizeof(uint32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.lanePat, devLanePat.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.laneOrigCh, h_laneOrigCh.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.laneTick, pinLaneTick, (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.laneTarget, h_laneTarget.data(), (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.laneDone, pinLaneDone, (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.laneActCnt, pinLaneActCnt, (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.laneAwakeCnt, pinLaneAwakeCnt, (size_t)paddedLanes * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
        CUDA_CHECK(cudaMemcpyAsync(wv.laneSharedPhase, pinSharedPhase, (size_t)paddedLanes * sizeof(double), cudaMemcpyHostToDevice, computeStream));

        dim3 rGrid((nWords + 255) / 256, numSlabs);
        rebuild_act_bits_kernel<<<rGrid, 256, 0, computeStream>>>(wv);
        CUDA_CHECK(cudaStreamSynchronize(computeStream));
        release_graph();
        tel.slabCompactions++;
    };

    // 4. Main GPU simulation loop!
    auto simT0 = clk::now();
    auto lastProgressT = simT0;
    auto lastCkptT = simT0;
    int32_t hotWinSteps = 0;
    uint64_t hotRebuildsLocal = 0;
    uint64_t lastHotEdgesLocal = (uint64_t)gHost.totalEdges;
    bool wavePaused = false;

    std::vector<uint32_t> h_winBits((size_t)nWords, 0u);
    std::vector<int32_t> h_hotCounts((size_t)N, 0);
    std::vector<int32_t> h_hotOffsets((size_t)N + 1, 0);
    std::vector<int32_t> bulkList, sparseList, activeSlabs;
    bulkList.reserve((size_t)paddedLanes);
    sparseList.reserve((size_t)paddedLanes);
    activeSlabs.reserve((size_t)numSlabs);

    sync_status();
    check_and_save_completed_patients();

    while (true) {
        auto burstWallT0 = clk::now();

        int32_t activeLanes = 0;
        int32_t minRemaining = INT32_MAX;
        int32_t silentCnt = 0;
        bulkList.clear();
        sparseList.clear();
        activeSlabs.clear();

        for (int32_t s = 0; s < numSlabs; s++) {
            bool slabHasLive = false;
            for (int32_t slot = 0; slot < h_slabSlotCount[s]; slot++) {
                int32_t gl = (s << 5) + slot;
                if (!slotOccupied[gl] || pinLaneDone[gl]) continue;
                activeLanes++;
                slabHasLive = true;
                int32_t rem = h_laneTarget[gl] - pinLaneTick[gl];
                if (rem < minRemaining) minRemaining = rem;
                int32_t ac = pinLaneActCnt[gl];
                int32_t aw = pinLaneAwakeCnt[gl];
                if (opt.useZeroSkip && ac == 0 && aw == 0) silentCnt++;
                else if (opt.useZeroSkip && ac == 0 && aw > 0) bulkList.push_back(gl);
                else if (opt.useSparse && ac > 0 && ac <= SPARSE_ACT_LIMIT && aw <= SPARSE_AWAKE_LIMIT) sparseList.push_back(gl);
            }
            if (slabHasLive) activeSlabs.push_back(s);
        }

        if (activeLanes == 0) break;

        // --- PRIORITY 0: IMMEDIATE THERMAL WATCHDOG / INTERRUPT / PAUSE CHECK ---
        if (isFinalRepeat) {
            bool stopFileHit = (!opt.stopFile.empty() && std::filesystem::exists(opt.stopFile));
            bool pauseFileHit = (!opt.pauseFile.empty() && std::filesystem::exists(opt.pauseFile));

            if (g_ctrlCRequested.load(std::memory_order_acquire) || stopFileHit ||
                (pauseFileHit && opt.pauseMode == "exit")) {
                std::string reason = (g_ctrlCRequested.load() || stopFileHit) ? "interrupt" : "pause-exit";
                trigger_async_checkpoint(reason, /*waitIfBusy=*/true);
                if (ckptEnabled) ckptMgr.wait_io_idle();
                wavePaused = true;
                break;
            }

            if (watchdog.is_overheated()) {
                CUDA_CHECK(cudaStreamSynchronize(computeStream));
                auto pT0 = clk::now();
                std::string reason = watchdog.overheat_reason();
                ThermalReading tr = watchdog.latest();
                std::fprintf(stderr,
                             "\n[THERMAL PAUSE] %s (GPU=%.1fC/%.1fW, CPU=%.0f%%) - GPU parked at 0%% immediately until <= %.0fC!\n",
                             reason.c_str(), tr.gpuTempC, tr.gpuPowerW, tr.cpuUtilPct, opt.thermal.gpuResumeTempC);
                std::fflush(stderr);
                trigger_async_checkpoint("thermal-pause", /*waitIfBusy=*/false);
                lastCkptT = clk::now();

                while (watchdog.is_overheated()) {
                    if (g_ctrlCRequested.load(std::memory_order_acquire) ||
                        (!opt.stopFile.empty() && std::filesystem::exists(opt.stopFile))) {
                        wavePaused = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                }
                double pSec = std::chrono::duration<double>(clk::now() - pT0).count();
                pausedAccumSec += pSec;
                watchdog.record_pause_event(pSec);
                if (wavePaused) { if (ckptEnabled) ckptMgr.wait_io_idle(); break; }
                ThermalReading tr2 = watchdog.latest();
                std::fprintf(stderr, "[THERMAL RESUME] Cooled to GPU=%.1fC after %.1fs - resuming GPU computation.\n", tr2.gpuTempC, pSec);
                std::fflush(stderr);
                lastProgressT = clk::now();
            }

            if (pauseFileHit && opt.pauseMode == "wait") {
                CUDA_CHECK(cudaStreamSynchronize(computeStream));
                auto pT0 = clk::now();
                trigger_async_checkpoint("pause-wait", /*waitIfBusy=*/true);
                lastCkptT = clk::now();
                std::fprintf(stderr, "[PAUSED] Pause file detected (%s) - checkpoint saved, GPU parked at 0%%.\n",
                             opt.pauseFile.string().c_str());
                std::fflush(stderr);
                while (std::filesystem::exists(opt.pauseFile)) {
                    if (g_ctrlCRequested.load(std::memory_order_acquire) ||
                        (!opt.stopFile.empty() && std::filesystem::exists(opt.stopFile))) {
                        wavePaused = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                }
                double pSec = std::chrono::duration<double>(clk::now() - pT0).count();
                pausedAccumSec += pSec;
                if (wavePaused) { if (ckptEnabled) ckptMgr.wait_io_idle(); break; }
                std::fprintf(stderr, "[RESUMED] Pause file removed after %.1fs - resuming GPU computation.\n", pSec);
                std::fflush(stderr);
                lastProgressT = clk::now();
            }

            auto now = clk::now();
            if (ckptEnabled && opt.ckptEverySec > 0 &&
                std::chrono::duration<double>(now - lastCkptT).count() >= (double)opt.ckptEverySec) {
                trigger_async_checkpoint("periodic", /*waitIfBusy=*/false);
                lastCkptT = clk::now();
            }

            if (!opt.quietProgress && opt.progressEverySec > 0 &&
                std::chrono::duration<double>(now - lastProgressT).count() >= (double)opt.progressEverySec) {
                int64_t curChTicks = completedPatTicks;
                int32_t minT = INT32_MAX, maxT = 0;
                for (int32_t gl = 0; gl < paddedLanes; gl++) {
                    if (!slotOccupied[gl]) continue;
                    int32_t tk = pinLaneTick[gl];
                    curChTicks += tk;
                    if (tk < minT) minT = tk;
                    if (tk > maxT) maxT = tk;
                }
                if (minT == INT32_MAX) minT = maxT;
                double avgMs = (double)curChTicks / (double)totalLanes;
                double totMsRef = (double)targetTotalChTicks / (double)totalLanes;
                double pct = totMsRef > 0.0 ? (100.0 * avgMs / totMsRef) : 0.0;
                double elSec = std::max(1e-6, std::chrono::duration<double>(now - simT0).count() - pausedAccumSec);
                double donePatSec = std::max(0.0, (double)(curChTicks - initTotalChTicks) / (CHANNELS * 1000.0));
                double speed = donePatSec / elSec;
                double remPatSec = std::max(0.0, (double)(targetTotalChTicks - curChTicks) / (CHANNELS * 1000.0));
                double etaSec = (speed > 1e-9) ? (remPatSec / speed) : -1.0;
                ThermalReading tr = watchdog.latest();
                char cpuBuf[48];
                if (tr.cpuTempValid) std::snprintf(cpuBuf, sizeof(cpuBuf), "%.0fC/%.0f%%", tr.cpuTempC, tr.cpuUtilPct);
                else std::snprintf(cpuBuf, sizeof(cpuBuf), "N/A/%.0f%%", tr.cpuUtilPct);
                std::fprintf(stderr,
                             "[PROGRESS %d/%d] B=%d | %.0f/%.0f ms (%.1f%%, min=%d max=%d, slabs=%zu/%d, actL=%d/%d) | "
                             "el=%s | %.4f pat-s/s | ETA=%s | GPU=%.0fC %.0fW %dMHz | CPU=%s | VRAM=%.0fMB\n",
                             cohortDoneRef, cohortTotal, numPats,
                             avgMs, totMsRef, pct, minT, maxT, activeSlabs.size(), numSlabs, activeLanes, totalLanes,
                             fmt_dur(elSec).c_str(), speed, fmt_dur(etaSec).c_str(),
                             tr.gpuTempC, tr.gpuPowerW, tr.gpuClockMhz, cpuBuf, tr.vramUsedMb);
                std::fflush(stderr);
                lastProgressT = now;
            }
        }

        // --- STEP A: O(1) SILENT-TICK FAST-FORWARD ---
        if (silentCnt > 0) {
            int32_t laneBlocks = (paddedLanes + 63) / 64;
            silent_skip_kernel<<<laneBlocks, 64, 0, computeStream>>>(wv, sc, hashMode ? 1 : 0);
            sync_status();
            capture_hashes_if_needed();
            check_and_save_completed_patients();
            continue;
        }

        // --- STEP B1: BULK SLEEP ---
        if (!bulkList.empty()) {
            int32_t nb = (int32_t)bulkList.size();
            CUDA_CHECK(cudaMemcpyAsync(d_bulkLanes, bulkList.data(), (size_t)nb * sizeof(int32_t), cudaMemcpyHostToDevice, computeStream));
            dim3 bGrid((N + 255) / 256, nb);
            bulk_sleep_nodes_kernel<<<bGrid, 256, 0, computeStream>>>(wv, sc, d_bulkLanes, nb);
            bulk_sleep_finish_kernel<<<(nb + 63) / 64, 64, 0, computeStream>>>(wv, d_bulkLanes, nb);
            int32_t laneBlocks = (paddedLanes + 63) / 64;
            silent_skip_kernel<<<laneBlocks, 64, 0, computeStream>>>(wv, sc, 1);
            sync_status();
            capture_hashes_if_needed();
            check_and_save_completed_patients();
            continue;
        }

        // --- STEP B2: GPU EXACT-ORDER SPARSE BURSTS ---
        if (!sparseList.empty()) {
            size_t smemBytes = (size_t)nWords * sizeof(uint32_t);
            int32_t maxSpSteps = hashMode ? 1 : 32;
            for (size_t off = 0; off < sparseList.size(); off += (size_t)maxSparseSlots) {
                int32_t chunk = (int32_t)std::min<size_t>((size_t)maxSparseSlots, sparseList.size() - off);
                CUDA_CHECK(cudaMemcpyAsync(sp.laneList, sparseList.data() + off, (size_t)chunk * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, computeStream));
                sparse_extract_kernel<<<chunk, 256, 0, computeStream>>>(wv, sp, chunk);
                sparse_burst_kernel<<<chunk, 256, smemBytes, computeStream>>>(
                    wv, sc, sp, chunk, maxSpSteps, gDev.packedMode ? 1 : 0,
                    gDev.d_outRow, gDev.d_outDst, gDev.d_origToWarp,
                    gDev.d_sortedRow, gDev.d_sortedPre, gDev.d_sortedWidLo, gDev.d_sortedWidHi2,
                    gDev.d_globalDict, gDev.d_row, gDev.d_pre, gDev.d_weights);
            }
            dim3 rGrid((nWords + 255) / 256, numSlabs);
            rebuild_act_bits_kernel<<<rGrid, 256, 0, computeStream>>>(wv);
            sync_status();
            capture_hashes_if_needed();
            check_and_save_completed_patients();
            continue;
        }

        // --- STEP C: COMPACT FREED SLOTS OF COMPLETED PATIENTS TO DROP EMPTY TAIL SLABS! ---
        maybe_compact_slabs();
        activeSlabs.clear();
        for (int32_t s = 0; s < numSlabs; s++) {
            if (pinSlabLiveMask[s] != 0u) activeSlabs.push_back(s);
        }
        int32_t numActive = (int32_t)activeSlabs.size();
        if (numActive == 0) break;

        // --- STEP D: DENSE BURST (WITH WDDM-TDR-SAFE CUDA GRAPHS & ADAPTIVE hotCsr!) ---
        // Cap slab-steps per single GPU submission (<= 16 slab-steps) to stay safely below Windows WDDM's
        // 2.0s TDR timeout even under 210 MHz thermal throttling AND keep Thermal Watchdog responsive!
        int32_t maxSafeBurst = (numActive > 8) ? 1 : std::max<int32_t>(2, (16 / std::max<int32_t>(1, numActive)) & ~1);
        int32_t effBurstK = std::min<int32_t>(burstK, maxSafeBurst);
        if (effBurstK < 1) effBurstK = 1;

        int32_t stepsRan = 0;
        if (opt.useCudaGraphs && !hashMode && minRemaining >= effBurstK) {
            if (!denseGraphExec || activeSlabs != cachedActiveSlabs || cachedBurstK != effBurstK) {
                release_graph();
                CUDA_CHECK(cudaMemcpyAsync(d_activeSlabs, activeSlabs.data(), (size_t)numActive * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, computeStream));
                CUDA_CHECK(cudaStreamSynchronize(computeStream));
                CUDA_CHECK(cudaStreamBeginCapture(computeStream, cudaStreamCaptureModeGlobal));
                for (int32_t s = 0; s < effBurstK; s++) {
                    int32_t countSp = (s == effBurstK - 1) ? 1 : 0;
                    launch_dense_one_step(computeStream, wv, sc, gDev, opt, d_activeSlabs, numActive,
                                          countSp, fuseK, d_hotMissFlag);
                }
                CUDA_CHECK(cudaStreamEndCapture(computeStream, &denseGraph));
                CUDA_CHECK(cudaGraphInstantiate(&denseGraphExec, denseGraph, nullptr, nullptr, 0));
                cachedActiveSlabs = activeSlabs;
                cachedBurstK = effBurstK;
            }
            CUDA_CHECK(cudaGraphLaunch(denseGraphExec, computeStream));
            tel.cudaGraphLaunches++;
            tel.denseSteps += (uint64_t)effBurstK;
            stepsRan = effBurstK;
        } else {
            if (activeSlabs != cachedActiveSlabs) {
                CUDA_CHECK(cudaMemcpyAsync(d_activeSlabs, activeSlabs.data(), (size_t)numActive * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, computeStream));
                if (!denseGraphExec) cachedActiveSlabs = activeSlabs;
            }
            int32_t nEager = hashMode ? 1 : std::min<int32_t>(minRemaining, effBurstK);
            for (int32_t s = 0; s < nEager; s++) {
                int32_t countSp = (s == nEager - 1) ? 1 : 0;
                launch_dense_one_step(computeStream, wv, sc, gDev, opt, d_activeSlabs, numActive,
                                      countSp, fuseK, d_hotMissFlag);
                tel.denseSteps++;
                stepsRan++;
            }
        }

        sync_status();
        capture_hashes_if_needed();
        check_and_save_completed_patients();

        if (opt.useHotTiles && gDev.packedMode && opt.kernelMode != "packed_tile") {
            hotWinSteps += stepsRan;
            if (hotWinSteps >= HOT_WINDOW_STEPS) {
                hotWinSteps = 0;
                uint64_t he = 0;
                if (rebuild_hot_csr_gpu(gDev, computeStream, d_hotNodeCounts, h_winBits, h_hotCounts, h_hotOffsets, he)) {
                    hotRebuildsLocal++;
                    lastHotEdgesLocal = he;
                }
            }
        }

        double burstSec = std::chrono::duration<double>(clk::now() - burstWallT0).count();
        double paceSleep = watchdog.compute_pacing_sleep_sec(burstSec);
        if (paceSleep > 0.0005) std::this_thread::sleep_for(std::chrono::duration<double>(paceSleep));
    }

    if (!wavePaused && isFinalRepeat && opt.exportFinalCkpt && ckptEnabled) {
        trigger_async_checkpoint("final", /*waitIfBusy=*/true);
    }
    if (ckptEnabled) {
        ckptMgr.wait_io_idle();
        tel.ckptCount += ckptMgr.completed_count();
        tel.ckptD2hSec += ckptMgr.total_d2h_seconds();
        tel.ckptDiskSec += ckptMgr.total_disk_seconds();
        if (!wavePaused && opt.deleteCkptOnComplete && opt.stopAfterSteps <= 0) {
            AsyncCheckpointManager::cleanup_all_generations(opt.ckptDir);
        }
        ckptMgr.shutdown();
    }

    uint64_t h_tel[4] = {}, h_hotSt[4] = {};
    CUDA_CHECK(cudaMemcpy(h_tel, wv.telemetry, sizeof(h_tel), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_hotSt, gDev.d_hotStats, sizeof(h_hotSt), cudaMemcpyDeviceToHost));
    tel.skippedSteps += h_tel[0];
    tel.sparseSteps += h_tel[1];
    tel.denseSlabSteps += h_tel[2];
    tel.hotHits += h_hotSt[0];
    tel.hotMisses += h_hotSt[1];
    tel.hotRebuilds += hotRebuildsLocal;
    tel.lastHotEdges = lastHotEdgesLocal;
    tel.simulationSec += std::max(0.0, std::chrono::duration<double>(clk::now() - simT0).count() - pausedAccumSec);

    int64_t endChTicks = completedPatTicks;
    for (int32_t gl = 0; gl < paddedLanes; gl++) {
        if (slotOccupied[gl]) endChTicks += pinLaneTick[gl];
    }
    tel.totalPatientEegSec += std::max(0.0, (double)(endChTicks - initTotalChTicks) / (CHANNELS * 1000.0));

    release_graph();
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto cfh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    cf(wv.phase); cf(wv.out[0]); cf(wv.out[1]); cf(wv.sleepState);
    cf(wv.actMask[0]); cf(wv.actMask[1]); cf(wv.actBits[0]); cf(wv.actBits[1]);
    cf(wv.slabSlotCount); cf(wv.slabLiveMask); cf(wv.slabParity);
    cf(wv.lanePat); cf(wv.laneOrigCh); cf(wv.laneTick); cf(wv.laneTarget);
    cf(wv.laneDone); cf(wv.laneActCnt); cf(wv.laneAwakeCnt); cf(wv.laneSharedPhase);
    cf(wv.invalidFlag); cf(wv.telemetry);
    cf(d_allDrives); cf(d_patDriveOffset);
    cf(d_origToCand); cf(d_patCandBase);
    cf(sc.streak); cf(sc.qualified);
    cf(sc.firstResponseMs); cf(sc.episodeCount); cf(sc.totalDurationMs); cf(sc.maxOutputAmp);
    cf(sp.laneList); cf(sp.actList[0]); cf(sp.actList[1]); cf(sp.awakeList[0]); cf(sp.awakeList[1]);
    cf(sp.actCnt); cf(sp.awakeCnt); cf(sp.evalList); cf(sp.evalOut);
    cf(sp.touchStamp); cf(sp.evalStamp); cf(sp.curStamp);
    cf(d_bulkLanes); cf(d_activeSlabs); cf(d_hotMissFlag); cf(d_hotNodeCounts); cf(d_slotMoves);
    cf(d_changedSlabs); cf(d_changedSlotMasks); cf(d_hashTmpPh);
    cf(d_outHashes); cf(d_phHashes); cf(d_outSums); cf(d_outMaxs); cf(d_outNnzs);
    cfh(pinLaneTick); cfh(pinLaneDone); cfh(pinLaneActCnt); cfh(pinLaneAwakeCnt);
    cfh(pinSharedPhase); cfh(pinSlabParity); cfh(pinSlabLiveMask); cfh(pinInvalid);
    cudaStreamDestroy(computeStream);

    return wavePaused;
}

RunOptions parse_args(int argc, char** argv) {
    RunOptions o;
    auto need_val = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
        return std::string(argv[++i]);
    };
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        if (k == "--help" || k == "-h") {
            std::cout <<
                "rings_gpu_multi --graph GRAPH --stimulus ROOT_ID (--batch-tsv FILE | --stream-stdin)\n"
                "  [--batch-size 8] [--kernel csr_slab|packed_tile] [--fuse-k 0|1|2]\n"
                "  [--cuda-graphs | --no-cuda-graphs] [--graph-burst 8]\n"
                "  [--no-hot-tiles] [--no-sparse] [--no-zero-skip]\n"
                "  [--threshold 0.001] [--min-duration-ms 5] [--warmup-ms 0] [--stop-after-steps 0] [--repeat 1]\n"
                "  [--collect-metrics] [--save-candidate-ids] [--no-save-maps] [--out-dir DIR]\n"
                "  [--checkpoint-dir DIR] [--checkpoint-every-sec 300] [--checkpoint-keep 2]\n"
                "  [--delete-ckpt-on-complete] [--export-final-ckpt]\n"
                "  [--progress-every-sec 5] [--quiet-progress] [--pause-file PATH] [--stop-file PATH] [--pause-mode wait|exit]\n"
                "  [--gpu-pause-temp 80] [--gpu-resume-temp 70] [--cpu-pause-temp 88] [--cpu-resume-temp 76]\n"
                "  [--gpu-power-limit-w 0] [--gpu-max-clock-mhz 0] [--gpu-duty-pct 100] [--gpu-target-temp 0]\n"
                "  [--cpu-temp-file PATH] [--thermal-poll-ms 500] [--no-thermal-watchdog]\n"
                "  [--cohort-done 0] [--cohort-total 0] [--step-hashes-dir DIR] [--telemetry-json PATH]\n";
            std::exit(0);
        }
        else if (k == "--graph") o.graphPath = need_val(i, "--graph");
        else if (k == "--stimulus") o.stimulusId = std::stoull(need_val(i, "--stimulus"));
        else if (k == "--stream-stdin") o.streamStdin = true;
        else if (k == "--batch-tsv") o.batchTsv = need_val(i, "--batch-tsv");
        else if (k == "--batch-size") o.batchSize = std::stoi(need_val(i, "--batch-size"));
        else if (k == "--kernel") {
            o.kernelMode = need_val(i, "--kernel");
            if (o.kernelMode == "chunked_pull" || o.kernelMode == "auto") o.kernelMode = "csr_slab";
        }
        else if (k == "--fuse-k") o.fuseK = std::stoi(need_val(i, "--fuse-k"));
        else if (k == "--cuda-graphs") o.useCudaGraphs = true;
        else if (k == "--no-cuda-graphs") o.useCudaGraphs = false;
        else if (k == "--graph-burst") o.graphBurst = std::stoi(need_val(i, "--graph-burst"));
        else if (k == "--no-hot-tiles") o.useHotTiles = false;
        else if (k == "--no-sparse") o.useSparse = false;
        else if (k == "--no-zero-skip") o.useZeroSkip = false;
        else if (k == "--threshold") o.threshold = std::stod(need_val(i, "--threshold"));
        else if (k == "--min-duration-ms") o.minimum = std::stoi(need_val(i, "--min-duration-ms"));
        else if (k == "--warmup-ms") o.warmup = std::stoi(need_val(i, "--warmup-ms"));
        else if (k == "--stop-after-steps") o.stopAfterSteps = std::stoi(need_val(i, "--stop-after-steps"));
        else if (k == "--repeat") o.repeat = std::max(1, std::stoi(need_val(i, "--repeat")));
        else if (k == "--collect-metrics") o.collectMetrics = true;
        else if (k == "--save-candidate-ids") o.saveCandidateIds = true;
        else if (k == "--no-save-maps") o.noSaveMaps = true;
        else if (k == "--delete-ckpt-on-complete") o.deleteCkptOnComplete = true;
        else if (k == "--export-final-ckpt") o.exportFinalCkpt = true;
        else if (k == "--quiet-progress") o.quietProgress = true;
        else if (k == "--out-dir") o.outDir = need_val(i, "--out-dir");
        else if (k == "--checkpoint-dir") o.ckptDir = need_val(i, "--checkpoint-dir");
        else if (k == "--checkpoint-every-sec") o.ckptEverySec = std::stoll(need_val(i, "--checkpoint-every-sec"));
        else if (k == "--checkpoint-keep") o.ckptKeep = std::max(1, std::stoi(need_val(i, "--checkpoint-keep")));
        else if (k == "--progress-every-sec") o.progressEverySec = std::stoll(need_val(i, "--progress-every-sec"));
        else if (k == "--pause-file") o.pauseFile = need_val(i, "--pause-file");
        else if (k == "--stop-file") o.stopFile = need_val(i, "--stop-file");
        else if (k == "--pause-mode") o.pauseMode = need_val(i, "--pause-mode");
        else if (k == "--cohort-done") o.cohortDoneBase = std::stoi(need_val(i, "--cohort-done"));
        else if (k == "--cohort-total") o.cohortTotalOpt = std::stoi(need_val(i, "--cohort-total"));
        else if (k == "--step-hashes-dir") o.hashDir = need_val(i, "--step-hashes-dir");
        else if (k == "--telemetry-json") o.telemetryPath = need_val(i, "--telemetry-json");
        else if (k == "--gpu-pause-temp") o.thermal.gpuPauseTempC = std::stod(need_val(i, "--gpu-pause-temp"));
        else if (k == "--gpu-resume-temp") o.thermal.gpuResumeTempC = std::stod(need_val(i, "--gpu-resume-temp"));
        else if (k == "--cpu-pause-temp") o.thermal.cpuPauseTempC = std::stod(need_val(i, "--cpu-pause-temp"));
        else if (k == "--cpu-resume-temp") o.thermal.cpuResumeTempC = std::stod(need_val(i, "--cpu-resume-temp"));
        else if (k == "--gpu-power-limit-w") o.thermal.gpuPowerLimitW = std::stod(need_val(i, "--gpu-power-limit-w"));
        else if (k == "--gpu-max-clock-mhz") o.thermal.gpuMaxClockMhz = std::stoi(need_val(i, "--gpu-max-clock-mhz"));
        else if (k == "--gpu-duty-pct") o.thermal.gpuDutyPct = std::stoi(need_val(i, "--gpu-duty-pct"));
        else if (k == "--gpu-target-temp") o.thermal.gpuTargetTempC = std::stod(need_val(i, "--gpu-target-temp"));
        else if (k == "--cpu-temp-file") o.thermal.cpuTempFile = need_val(i, "--cpu-temp-file");
        else if (k == "--thermal-poll-ms") o.thermal.pollMs = std::stoi(need_val(i, "--thermal-poll-ms"));
        else if (k == "--no-thermal-watchdog") o.thermal.enabled = false;
        else throw std::runtime_error("Unknown option: " + k);
    }
    if (o.graphPath.empty() || o.stimulusId == 0)
        throw std::runtime_error("--graph and --stimulus are required");
    if (!o.streamStdin && o.batchTsv.empty())
        throw std::runtime_error("Specify either --stream-stdin or --batch-tsv");
    return o;
}

} // namespace

int main(int argc, char** argv) {
    try {
#ifdef _WIN32
        SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
        std::signal(SIGINT, sig_handler);
#endif
        RunOptions opt = parse_args(argc, argv);

        int devCount = 0;
        CUDA_CHECK(cudaGetDeviceCount(&devCount));
        if (devCount < 1) throw std::runtime_error("No CUDA GPU detected");
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

        ThermalWatchdog watchdog(opt.thermal, 0);
        watchdog.start();

        bool needTiles = (opt.kernelMode == "packed_tile");
        SharedFlyWireGraphHost gHost = SharedFlyWireGraphHost::load(opt.graphPath, opt.stimulusId, needTiles);
        SharedFlyWireGraphDevice gDev;
        gDev.upload(gHost, opt.useHotTiles && opt.kernelMode != "packed_tile");

        std::vector<PatientJob> jobs = opt.streamStdin
            ? read_jobs_from_stdin(opt.warmup, opt.threshold, opt.minimum)
            : read_jobs_from_tsv(opt.batchTsv, opt.warmup, opt.threshold, opt.minimum);

        if (!opt.ckptDir.empty()) {
            for (auto& j : jobs) {
                if (!j.hasInitialCkpt) {
                    auto found = AsyncCheckpointManager::find_latest_patient_checkpoint(opt.ckptDir, j.patientId);
                    if (!found.empty()) {
                        try {
                            auto ck = read_ringschk_v2(found);
                            if (is_checkpoint_compatible(ck, gHost.nodes, j.patientId, j.driveSha256,
                                                         j.steps, j.warmup, j.threshold, j.minimum, opt.collectMetrics)) {
                                j.initialCkpt = std::move(ck);
                                j.hasInitialCkpt = true;
                                j.ckptInPath = found;
                            }
                        } catch (...) {}
                    }
                }
            }
        }

        size_t freeB = 0, totalB = 0;
        CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
        double estPerPatMb = ((double)gHost.nodes * 32.0 * (8 + 8 + 8 + 4) / 1048576.0) * (28.0 / 32.0) + 18.0;
        int32_t maxSafeBatch = std::max<int32_t>(1, (int32_t)(((double)freeB / 1048576.0 - 400.0) / estPerPatMb));
        int32_t effBatchSize = std::max<int32_t>(1, std::min<int32_t>({opt.batchSize, (int32_t)jobs.size(), maxSafeBatch}));
        if (effBatchSize < std::min<int32_t>(opt.batchSize, (int32_t)jobs.size()) && !opt.quietProgress) {
            std::fprintf(stderr, "[VRAM] Capped wave batch size from %d to %d (free VRAM %.0f MB, est %.1f MB/patient)\n",
                         opt.batchSize, effBatchSize, freeB / 1048576.0, estPerPatMb);
            std::fflush(stderr);
        }

        std::vector<std::vector<std::vector<StepHashRecord>>> hashStorage;
        if (!opt.hashDir.empty()) {
            std::filesystem::create_directories(opt.hashDir);
            hashStorage.resize(jobs.size());
            for (size_t i = 0; i < jobs.size(); i++) {
                int32_t s = (opt.stopAfterSteps > 0) ? std::min(jobs[i].steps, opt.stopAfterSteps) : jobs[i].steps;
                hashStorage[i].assign((size_t)s, std::vector<StepHashRecord>(CHANNELS));
            }
        }

        int32_t cohortTotal = (opt.cohortTotalOpt > 0) ? opt.cohortTotalOpt : (opt.cohortDoneBase + (int32_t)jobs.size());
        auto sessionT0 = std::chrono::steady_clock::now();
        std::vector<RunTelemetry> allRuns;
        bool anyPaused = false;

        for (int32_t r = 0; r < opt.repeat; r++) {
            bool isFinal = (r == opt.repeat - 1);
            auto wallT0 = std::chrono::steady_clock::now();
            RunTelemetry tel;
            tel.graphVramMb = (double)gDev.vramBytes / 1048576.0;
            tel.effectiveBatchSize = effBatchSize;

            auto bt0 = std::chrono::steady_clock::now();
            std::vector<PatientBounds> allBounds(jobs.size());
            std::vector<double> patBoundSecs(jobs.size(), 0.0);
            for (size_t i = 0; i < jobs.size(); i++) {
                auto pbt0 = std::chrono::steady_clock::now();
                allBounds[i] = gHost.verify_patient_bounds(jobs[i].driveOrig.data(), jobs[i].steps, jobs[i].threshold);
                patBoundSecs[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - pbt0).count();
            }
            tel.boundVerifySec = std::chrono::duration<double>(std::chrono::steady_clock::now() - bt0).count();

            int32_t cohortDone = opt.cohortDoneBase;
            for (size_t start = 0; start < jobs.size(); start += (size_t)effBatchSize) {
                size_t end = std::min(jobs.size(), start + (size_t)effBatchSize);
                std::vector<const PatientJob*> wJobs;
                std::vector<PatientBounds> wBounds;
                std::vector<double> wBSecs;
                for (size_t i = start; i < end; i++) {
                    wJobs.push_back(&jobs[i]);
                    wBounds.push_back(allBounds[i]);
                    wBSecs.push_back(patBoundSecs[i]);
                }
                bool paused = run_gpu_wave(
                    gHost, gDev, wJobs, wBounds, wBSecs, opt, watchdog, isFinal,
                    cohortDone, cohortTotal, sessionT0, tel,
                    (isFinal && !opt.hashDir.empty()) ? &hashStorage : nullptr);
                if (paused) { anyPaused = true; break; }
            }

            tel.totalWallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - wallT0).count();
            tel.throughput = (tel.totalWallSec > 0.0) ? (tel.totalPatientEegSec / tel.totalWallSec) : 0.0;
            allRuns.push_back(tel);
            if (anyPaused) break;
        }

        if (!opt.hashDir.empty()) {
            for (size_t i = 0; i < jobs.size(); i++) {
                std::filesystem::path hf = opt.hashDir / (jobs[i].patientId + ".hashes.tsv");
                std::ofstream os(hf, std::ios::binary | std::ios::trunc);
                os << "step\tchannel\tout_hash\tphase_hash\tsum\tmax\tnnz\n";
                char lineBuf[256];
                for (size_t t = 0; t < hashStorage[i].size(); t++) {
                    for (int c = 0; c < CHANNELS; c++) {
                        const auto& rec = hashStorage[i][t][c];
                        if (!rec.valid) continue;
                        std::snprintf(lineBuf, sizeof(lineBuf), "%zu\t%d\t%016llx\t%016llx\t%.17g\t%.17g\t%d\n",
                                      t, c, (unsigned long long)rec.outHash, (unsigned long long)rec.phHash,
                                      rec.sum, rec.maxVal, rec.nnz);
                        os << lineBuf;
                    }
                }
            }
        }

        ThermalSummary tsum = watchdog.summary();
        watchdog.stop();

        std::vector<double> tps, walls;
        for (const auto& r : allRuns) { tps.push_back(r.throughput); walls.push_back(r.totalWallSec); }
        std::sort(tps.begin(), tps.end());
        std::sort(walls.begin(), walls.end());
        double medTp = tps[tps.size() / 2];
        double medWall = walls[walls.size() / 2];

        std::ostringstream js;
        js.imbue(std::locale::classic());
        js << "{\n";
        js << "  \"engine\": \"cuda_multi_gpu\",\n";
        js << "  \"gpu_name\": \"" << json_escape(prop.name) << "\",\n";
        js << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
        js << "  \"kernel\": \"" << json_escape(opt.kernelMode) << "\",\n";
        js << "  \"packed_edges\": " << (gHost.packedMode ? "true" : "false") << ",\n";
        js << "  \"unique_weights\": " << gHost.globalDict.size() << ",\n";
        js << "  \"cuda_graphs\": " << (opt.useCudaGraphs ? "true" : "false") << ",\n";
        js << "  \"graph_burst\": " << opt.graphBurst << ",\n";
        js << "  \"hot_tiles_enabled\": " << (opt.useHotTiles ? "true" : "false") << ",\n";
        js << "  \"sparse_enabled\": " << (opt.useSparse ? "true" : "false") << ",\n";
        js << "  \"zero_skip_enabled\": " << (opt.useZeroSkip ? "true" : "false") << ",\n";
        js << "  \"fuse_k\": " << opt.fuseK << ",\n";
        js << "  \"batch_size_requested\": " << opt.batchSize << ",\n";
        js << "  \"batch_size_effective\": " << effBatchSize << ",\n";
        js << "  \"num_patients\": " << jobs.size() << ",\n";
        js << "  \"repeats\": " << allRuns.size() << ",\n";
        js << "  \"paused\": " << (anyPaused ? "true" : "false") << ",\n";
        js << "  \"nodes\": " << gHost.nodes << ",\n";
        js << "  \"edges\": " << gHost.totalEdges << ",\n";
        js << "  \"graph_load_seconds\": " << std::fixed << std::setprecision(6) << gHost.graphLoadSeconds << ",\n";
        js << "  \"graph_prepare_seconds\": " << std::fixed << std::setprecision(6) << gHost.graphPrepareSeconds << ",\n";
        js << "  \"graph_vram_mb\": " << std::fixed << std::setprecision(2) << (gDev.vramBytes / 1048576.0) << ",\n";
        js << "  \"median_wall_seconds\": " << std::fixed << std::setprecision(6) << medWall << ",\n";
        js << "  \"median_throughput_patient_sec_per_sec\": " << std::fixed << std::setprecision(6) << medTp << ",\n";
        js << "  \"thermal\": {\n";
        js << "    \"max_gpu_temp_c\": " << std::fixed << std::setprecision(1) << tsum.maxGpuTempC << ",\n";
        js << "    \"avg_gpu_temp_c\": " << std::fixed << std::setprecision(1) << tsum.avgGpuTempC << ",\n";
        js << "    \"max_gpu_power_w\": " << std::fixed << std::setprecision(2) << tsum.maxGpuPowerW << ",\n";
        js << "    \"avg_gpu_power_w\": " << std::fixed << std::setprecision(2) << tsum.avgGpuPowerW << ",\n";
        js << "    \"max_cpu_temp_c\": " << std::fixed << std::setprecision(1) << tsum.maxCpuTempC << ",\n";
        js << "    \"max_cpu_util_pct\": " << std::fixed << std::setprecision(1) << tsum.maxCpuUtilPct << ",\n";
        js << "    \"avg_cpu_util_pct\": " << std::fixed << std::setprecision(1) << tsum.avgCpuUtilPct << ",\n";
        js << "    \"cpu_temp_source\": \"" << json_escape(tsum.cpuTempSource) << "\",\n";
        js << "    \"thermal_pauses\": " << tsum.thermalPauses << ",\n";
        js << "    \"total_thermal_pause_seconds\": " << std::fixed << std::setprecision(2) << tsum.totalThermalPauseSec << ",\n";
        js << "    \"gpu_power_limit_applied\": " << (tsum.gpuPowerLimitApplied ? "true" : "false") << ",\n";
        js << "    \"gpu_power_limit_note\": \"" << json_escape(tsum.gpuPowerLimitNote) << "\",\n";
        js << "    \"gpu_clock_limit_applied\": " << (tsum.gpuClockLimitApplied ? "true" : "false") << ",\n";
        js << "    \"gpu_clock_limit_note\": \"" << json_escape(tsum.gpuClockLimitNote) << "\",\n";
        js << "    \"gpu_duty_pct\": " << opt.thermal.gpuDutyPct << ",\n";
        js << "    \"gpu_target_temp_c\": " << std::fixed << std::setprecision(1) << opt.thermal.gpuTargetTempC << "\n";
        js << "  },\n";
        js << "  \"runs\": [\n";
        for (size_t i = 0; i < allRuns.size(); i++) {
            const auto& r = allRuns[i];
            js << "    {\"total_patient_eeg_seconds\": " << std::fixed << std::setprecision(6) << r.totalPatientEegSec
               << ", \"simulation_seconds\": " << r.simulationSec
               << ", \"total_wall_seconds\": " << r.totalWallSec
               << ", \"throughput\": " << r.throughput
               << ", \"bound_verify_seconds\": " << r.boundVerifySec
               << ", \"upload_seconds\": " << r.uploadSec
               << ", \"dense_steps\": " << r.denseSteps
               << ", \"dense_slab_steps\": " << r.denseSlabSteps
               << ", \"sparse_steps\": " << r.sparseSteps
               << ", \"skipped_steps\": " << r.skippedSteps
               << ", \"slab_compactions\": " << r.slabCompactions
               << ", \"hot_hits\": " << r.hotHits
               << ", \"hot_misses\": " << r.hotMisses
               << ", \"hot_rebuilds\": " << r.hotRebuilds
               << ", \"last_hot_edges\": " << r.lastHotEdges
               << ", \"cuda_graph_launches\": " << r.cudaGraphLaunches
               << ", \"ckpt_count\": " << r.ckptCount
               << ", \"ckpt_d2h_seconds\": " << r.ckptD2hSec
               << ", \"ckpt_disk_seconds\": " << r.ckptDiskSec
               << ", \"peak_vram_mb\": " << std::fixed << std::setprecision(1) << r.peakVramMb
               << "}" << (i + 1 < allRuns.size() ? ",\n" : "\n");
        }
        js << "  ]\n}\n";

        std::string telJson = js.str();
        if (!opt.telemetryPath.empty()) {
            if (opt.telemetryPath.has_parent_path()) std::filesystem::create_directories(opt.telemetryPath.parent_path());
            std::filesystem::path tmp = opt.telemetryPath;
            tmp += ".tmp";
            {
                std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
                os.write(telJson.data(), (std::streamsize)telJson.size());
            }
            atomic_rename_replace(tmp, opt.telemetryPath);
        }
        std::cout << telJson << std::flush;
        return anyPaused ? EXIT_PAUSED : 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rings_gpu_multi ERROR: %s\n", ex.what());
        std::fflush(stderr);
        return 1;
    }
}
