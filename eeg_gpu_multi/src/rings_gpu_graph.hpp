#pragma once

#include "rings_gpu_common.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <numeric>
#include <thread>
#include <unordered_map>

namespace rings {

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +  \
                                     std::to_string(__LINE__) + " (" #call "): " +     \
                                     cudaGetErrorString(err__));                       \
        }                                                                              \
    } while (0)

struct ChannelBound {
    bool verified = false;
    double maxPosDrive = 0.0;
    int32_t candidateCount = 0;
    std::vector<int32_t> candidateOrigIndices;
    std::vector<uint64_t> candidateFlywireIds;
};

struct PatientBounds {
    bool allChannelsVerified = false;
    double patientMaxPosDrive = 0.0;
    int32_t unionCandidateCount = 0;
    std::vector<int32_t> origToCand;
    std::vector<int32_t> candToOrig;
    std::vector<uint32_t> candChannelMask;
    ChannelBound channels[CHANNELS];
};

// Exact lossless 18-bit weight dictionary (16-bit widLo + 2-bit widHi2 = 2.25 bytes/edge, up to 262,144 unique weights)
// FlyWire v783 has 224,361 unique float64 weights -> 100% lossless!
static constexpr uint32_t MAX_WID18_DICT = (1u << 18); // 262,144

// Optional 64-node PackedTile push (4 bytes/edge) for A/B comparison
static constexpr int GPU_TILE_BITS = 6;
static constexpr int GPU_TILE_SIZE = 1 << GPU_TILE_BITS; // 64
static constexpr uint32_t GPU_TILE_MASK = (uint32_t)(GPU_TILE_SIZE - 1);

struct SharedFlyWireGraphHost {
    int32_t nodes = 0;
    int32_t totalEdges = 0;
    int32_t stimulus = -1;
    uint64_t stimulusFlywireId = 0;
    std::vector<uint64_t> flywireIds;
    bool strictlySorted = true;
    bool packedMode = false;

    // Canonical incoming CSR
    std::vector<int32_t> row;
    std::vector<int32_t> pre;
    std::vector<double> weights;

    // Frequency-sorted exact float64 global weight dictionary (1.79 MB -> L2 resident!)
    std::vector<double> globalDict;

    // Degree-descending destination ordering for balanced GPU warps (ZERO change to incoming summation order!)
    std::vector<int32_t> dstByDegDesc; // [nodes]: warpIdx -> origDst
    std::vector<int32_t> origToWarp;   // [nodes]: origDst -> warpIdx

    // Representation A: Contiguous Compact-Weight CSR sorted by dstByDegDesc
    //   - sortedRow[nodes + 1]: row offsets in dstByDegDesc order (0.55 MB)
    //   - sortedPre[totalEdges]: strictly ascending orig presynaptic node IDs (60.4 MB)
    //   - sortedWidLo[totalEdges]: uint16_t low 16 bits of weight ID (30.2 MB, read ONLY for active edges!)
    //   - sortedWidHi2[(totalEdges+15)/16]: 2 high bits of weight ID (3.78 MB, read ONLY for active edges!)
    //   Total: 96.7 MB (1.88x smaller than 181.7 MB raw CSR, ZERO chunk fragmentation!)
    std::vector<int32_t> sortedRow;
    std::vector<int32_t> sortedPre;
    std::vector<uint16_t> sortedWidLo;
    std::vector<uint32_t> sortedWidHi2;

    // Representation B: Optional 4-byte PackedTile push (64 nodes/tile, 60.4 MB edges)
    int32_t numTiles = 0;
    std::vector<int32_t> tileFirst;
    std::vector<int32_t> tileCount;
    std::vector<int32_t> tileSrcStart;
    std::vector<int32_t> tileSrcs;
    std::vector<int32_t> tileEdgePtr;
    std::vector<uint32_t> tileEdgePack;

    // Representation C: Outgoing CSR for GPU sparse bursts (outRow + outDst only — 61 MB!)
    std::vector<int32_t> outRow;
    std::vector<int32_t> outDst;

    // Shared unit upper bound U1 + rigorous directed-rounding per-node sums (in orig order)
    bool hasUnitBound = false;
    std::vector<double> unitBound;
    std::vector<double> u1PosUp;
    std::vector<double> u1AbsUp;
    std::vector<double> onePosUp;
    std::vector<double> oneAbsUp;
    std::vector<int32_t> inDeg;

    double graphLoadSeconds = 0.0;
    double graphPrepareSeconds = 0.0;

    static SharedFlyWireGraphHost load(const std::filesystem::path& path, uint64_t stimFwId, bool buildTiles = false) {
        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();
        SharedFlyWireGraphHost g;
        g.stimulusFlywireId = stimFwId;

        std::ifstream is(path, std::ios::binary);
        if (!is) throw std::runtime_error("Cannot open graph file: " + path.string());
        std::vector<char> ioBuf(4 << 20);
        is.rdbuf()->pubsetbuf(ioBuf.data(), (std::streamsize)ioBuf.size());

        char magic[8] = {};
        if (!is.read(magic, 8) || std::memcmp(magic, "RINGSCSR", 8) != 0)
            throw std::runtime_error("Expected RINGSCSR header in " + path.string());
        uint64_t nLong = read_le_u64(is);
        uint64_t mLong = read_le_u64(is);
        if (nLong < 1 || nLong > (uint64_t)(INT32_MAX / CHANNELS) || mLong > (uint64_t)(INT32_MAX - 8))
            throw std::runtime_error("Unsupported graph dimensions");
        g.nodes = (int32_t)nLong;
        g.totalEdges = (int32_t)mLong;

        g.flywireIds.resize((size_t)g.nodes);
        if (!is.read(reinterpret_cast<char*>(g.flywireIds.data()), (std::streamsize)(nLong * 8)))
            throw std::runtime_error("EOF reading flywireIds");
        for (int32_t i = 0; i < g.nodes; i++) {
            if (g.flywireIds[i] == stimFwId) {
                if (g.stimulus >= 0) throw std::runtime_error("Duplicate stimulus root in graph");
                g.stimulus = i;
            }
        }
        if (g.stimulus < 0) throw std::runtime_error("Stimulus root absent from graph");

        std::vector<int64_t> row64((size_t)g.nodes + 1);
        if (!is.read(reinterpret_cast<char*>(row64.data()), (std::streamsize)((nLong + 1) * 8)))
            throw std::runtime_error("EOF reading CSR row offsets");
        g.row.resize((size_t)g.nodes + 1);
        for (int32_t i = 0; i <= g.nodes; i++) {
            if (row64[i] < 0 || row64[i] > (int64_t)mLong || (i == 0 ? row64[i] != 0 : row64[i] < row64[i - 1]))
                throw std::runtime_error("Invalid CSR row offset");
            g.row[i] = (int32_t)row64[i];
        }
        if (g.row[g.nodes] != g.totalEdges) throw std::runtime_error("Last CSR row != edge count");

        g.pre.resize((size_t)g.totalEdges);
        if (g.totalEdges > 0 && !is.read(reinterpret_cast<char*>(g.pre.data()), (std::streamsize)(mLong * 4)))
            throw std::runtime_error("EOF reading CSR pre");

        g.weights.resize((size_t)g.totalEdges);
        if (g.totalEdges > 0 && !is.read(reinterpret_cast<char*>(g.weights.data()), (std::streamsize)(mLong * 8)))
            throw std::runtime_error("EOF reading CSR weights");

        g.graphLoadSeconds = std::chrono::duration<double>(clk::now() - t0).count();

        auto tPrep = clk::now();
        g.prepare(buildTiles);
        g.graphPrepareSeconds = std::chrono::duration<double>(clk::now() - tPrep).count();
        return g;
    }

    void prepare(bool buildTiles) {
        strictlySorted = true;
        inDeg.resize((size_t)nodes);
        for (int32_t n = 0; n < nodes; n++) {
            int32_t s = row[n], e = row[n + 1];
            inDeg[n] = e - s;
            for (int32_t k = s; k < e; k++) {
                int32_t p = pre[k];
                if (p < 0 || p >= nodes || !std::isfinite(weights[k]))
                    throw std::runtime_error("Invalid CSR edge");
                if (k > s && p <= pre[k - 1]) strictlySorted = false;
            }
        }

        // Compute unit upper bound U1 + directed-rounding sums concurrently with graph prep!
        std::thread boundThread([this]() { compute_unit_bound_and_sums(); });

        // 1. Outgoing CSR (outRow + outDst only!)
        outRow.assign((size_t)nodes + 1, 0);
        for (int32_t e = 0; e < totalEdges; e++) outRow[pre[e] + 1]++;
        for (int32_t i = 0; i < nodes; i++) outRow[i + 1] += outRow[i];
        outDst.resize((size_t)totalEdges);
        std::vector<int32_t> cur = outRow;
        for (int32_t n = 0; n < nodes; n++) {
            for (int32_t e = row[n]; e < row[n + 1]; e++) {
                outDst[cur[pre[e]]++] = n;
            }
        }

        // 2. Degree-descending destination ordering for GPU warp load balance
        dstByDegDesc.resize((size_t)nodes);
        std::iota(dstByDegDesc.begin(), dstByDegDesc.end(), 0);
        std::stable_sort(dstByDegDesc.begin(), dstByDegDesc.end(), [&](int32_t a, int32_t b) {
            return inDeg[a] > inDeg[b];
        });
        origToWarp.resize((size_t)nodes);
        for (int32_t w = 0; w < nodes; w++) origToWarp[dstByDegDesc[w]] = w;

        // 3. Frequency-sorted exact float64 weight dictionary + contiguous compact CSR
        if (totalEdges > 0) {
            std::unordered_map<uint64_t, uint32_t> wMap;
            wMap.reserve(std::min<size_t>((size_t)totalEdges / 4 + 16, 400000));
            std::vector<double> uniqW;
            std::vector<uint32_t> freq;
            std::vector<uint32_t> edgeOldWid((size_t)totalEdges);
            bool overflow = false;

            for (int32_t e = 0; e < totalEdges; e++) {
                uint64_t bits = double_to_bits(weights[e]);
                auto it = wMap.find(bits);
                if (it == wMap.end()) {
                    uint32_t id = (uint32_t)uniqW.size();
                    if (id >= MAX_WID18_DICT) { overflow = true; break; }
                    wMap.emplace(bits, id);
                    uniqW.push_back(weights[e]);
                    freq.push_back(1);
                    edgeOldWid[e] = id;
                } else {
                    freq[it->second]++;
                    edgeOldWid[e] = it->second;
                }
            }

            if (!overflow) {
                packedMode = true;
                size_t nUniq = uniqW.size();
                std::vector<uint32_t> orderW(nUniq);
                std::iota(orderW.begin(), orderW.end(), 0u);
                std::sort(orderW.begin(), orderW.end(), [&](uint32_t a, uint32_t b) {
                    return freq[a] != freq[b] ? freq[a] > freq[b] : a < b;
                });
                globalDict.resize(nUniq);
                std::vector<uint32_t> remap(nUniq);
                for (size_t newId = 0; newId < nUniq; newId++) {
                    remap[orderW[newId]] = (uint32_t)newId;
                    globalDict[newId] = uniqW[orderW[newId]];
                }

                sortedRow.resize((size_t)nodes + 1);
                sortedPre.resize((size_t)totalEdges);
                sortedWidLo.resize((size_t)totalEdges);
                sortedWidHi2.assign(((size_t)totalEdges + 15) / 16, 0u);
                int32_t outPos = 0;
                for (int32_t wIdx = 0; wIdx < nodes; wIdx++) {
                    sortedRow[wIdx] = outPos;
                    int32_t dst = dstByDegDesc[wIdx];
                    for (int32_t e = row[dst]; e < row[dst + 1]; e++) {
                        sortedPre[outPos] = pre[e];
                        uint32_t wid = remap[edgeOldWid[e]];
                        sortedWidLo[outPos] = (uint16_t)(wid & 0xFFFFu);
                        uint32_t hi = (wid >> 16) & 3u;
                        if (hi) sortedWidHi2[(size_t)outPos >> 4] |= (hi << ((outPos & 15) * 2));
                        outPos++;
                    }
                }
                sortedRow[nodes] = outPos;

                if (buildTiles && strictlySorted && nUniq <= (1u << (32 - GPU_TILE_BITS))) {
                    build_packed_tiles(edgeOldWid, remap);
                }
            }
        }

        boundThread.join();
    }

    void build_packed_tiles(const std::vector<uint32_t>& edgeOldWid, const std::vector<uint32_t>& remap) {
        numTiles = (nodes + GPU_TILE_SIZE - 1) / GPU_TILE_SIZE;
        tileFirst.resize((size_t)numTiles);
        tileCount.resize((size_t)numTiles);
        tileSrcStart.resize((size_t)numTiles + 1);
        tileSrcs.clear();
        tileEdgePtr.clear();
        tileEdgePack.resize((size_t)totalEdges);

        std::vector<int32_t> srcCnt((size_t)nodes, 0);
        std::vector<int32_t> touchedSrc;
        touchedSrc.reserve(8192);
        int32_t edgeCursor = 0;

        for (int32_t t = 0; t < numTiles; t++) {
            int32_t first = t * GPU_TILE_SIZE;
            int32_t cnt = std::min(GPU_TILE_SIZE, nodes - first);
            tileFirst[t] = first;
            tileCount[t] = cnt;
            tileSrcStart[t] = (int32_t)tileSrcs.size();

            touchedSrc.clear();
            for (int32_t r = 0; r < cnt; r++) {
                int32_t dst = first + r;
                for (int32_t e = row[dst]; e < row[dst + 1]; e++) {
                    int32_t s = pre[e];
                    if (srcCnt[s]++ == 0) touchedSrc.push_back(s);
                }
            }
            std::sort(touchedSrc.begin(), touchedSrc.end());
            int32_t off = edgeCursor;
            for (int32_t s : touchedSrc) {
                tileSrcs.push_back(s);
                tileEdgePtr.push_back(off);
                int32_t c = srcCnt[s];
                srcCnt[s] = off;
                off += c;
            }
            for (int32_t r = 0; r < cnt; r++) {
                int32_t dst = first + r;
                for (int32_t e = row[dst]; e < row[dst + 1]; e++) {
                    int32_t s = pre[e];
                    int32_t pos = srcCnt[s]++;
                    uint32_t wid = remap[edgeOldWid[e]];
                    tileEdgePack[pos] = (wid << GPU_TILE_BITS) | (uint32_t)r;
                }
            }
            for (int32_t s : touchedSrc) srcCnt[s] = 0;
            edgeCursor = off;
        }
        tileSrcStart[numTiles] = (int32_t)tileSrcs.size();
        tileEdgePtr.push_back(edgeCursor);
    }

    void compute_unit_bound_and_sums() {
        std::vector<double> u((size_t)nodes, 0.0), nxt((size_t)nodes, 0.0);
        u[stimulus] = 1.0;
        const int nThreads = std::min<int>(8, std::max<int>(1, (int)std::thread::hardware_concurrency()));
        bool converged = false;

        for (int it = 0; it < 24; it++) {
            std::vector<double> tDiff((size_t)nThreads, 0.0);
            std::atomic<bool> bad{false};
            if (nodes < 4096 || nThreads == 1) {
                double md = 0.0;
                for (int32_t i = 0; i < nodes; i++) {
                    double s = 0.0;
                    for (int32_t e = row[i]; e < row[i + 1]; e++) {
                        double w = weights[e];
                        if (w > 0.0) s += w * u[pre[e]];
                    }
                    double val = (i == stimulus ? 1.0 : 0.0) + 0.4 * s;
                    if (!std::isfinite(val) || val > 1e6) { bad.store(true); break; }
                    nxt[i] = val;
                    double d = std::fabs(val - u[i]);
                    if (d > md) md = d;
                }
                tDiff[0] = md;
            } else {
                std::vector<std::thread> pool;
                pool.reserve((size_t)nThreads);
                for (int t = 0; t < nThreads; t++) {
                    pool.emplace_back([&, t]() {
                        int32_t i0 = (int32_t)((int64_t)t * nodes / nThreads);
                        int32_t i1 = (int32_t)((int64_t)(t + 1) * nodes / nThreads);
                        double md = 0.0;
                        for (int32_t i = i0; i < i1; i++) {
                            double s = 0.0;
                            for (int32_t e = row[i]; e < row[i + 1]; e++) {
                                double w = weights[e];
                                if (w > 0.0) s += w * u[pre[e]];
                            }
                            double val = (i == stimulus ? 1.0 : 0.0) + 0.4 * s;
                            if (!std::isfinite(val) || val > 1e6) { bad.store(true); return; }
                            nxt[i] = val;
                            double d = std::fabs(val - u[i]);
                            if (d > md) md = d;
                        }
                        tDiff[t] = md;
                    });
                }
                for (auto& th : pool) th.join();
            }
            if (bad.load()) { converged = false; break; }
            u.swap(nxt);
            double maxDiff = 0.0;
            for (double d : tDiff) if (d > maxDiff) maxDiff = d;
            if (maxDiff <= 1e-11) { converged = true; break; }
        }
        if (!converged) { hasUnitBound = false; return; }

        hasUnitBound = true;
        unitBound = std::move(u);
        u1PosUp.resize((size_t)nodes);
        u1AbsUp.resize((size_t)nodes);
        onePosUp.resize((size_t)nodes);
        oneAbsUp.resize((size_t)nodes);

        auto worker = [&](int32_t i0, int32_t i1) {
            for (int32_t i = i0; i < i1; i++) {
                double sp = 0.0, sa = 0.0, op = 0.0, oa = 0.0;
                for (int32_t e = row[i]; e < row[i + 1]; e++) {
                    double w = weights[e];
                    double us = unitBound[pre[e]];
                    double aw = std::fabs(w);
                    if (w > 0.0) {
                        sp = add_up(sp, mul_up(w, us));
                        op = add_up(op, w);
                    }
                    sa = add_up(sa, mul_up(aw, us));
                    oa = add_up(oa, aw);
                }
                u1PosUp[i] = sp;
                u1AbsUp[i] = sa;
                onePosUp[i] = op;
                oneAbsUp[i] = oa;
            }
        };
        if (nodes < 4096 || nThreads == 1) {
            worker(0, nodes);
        } else {
            std::vector<std::thread> pool;
            for (int t = 0; t < nThreads; t++) {
                int32_t i0 = (int32_t)((int64_t)t * nodes / nThreads);
                int32_t i1 = (int32_t)((int64_t)(t + 1) * nodes / nThreads);
                pool.emplace_back(worker, i0, i1);
            }
            for (auto& th : pool) th.join();
        }
    }

    ChannelBound verify_channel_bound(double maxPosDrive, double threshold) const {
        ChannelBound cb;
        cb.maxPosDrive = maxPosDrive;
        if (!hasUnitBound || !(threshold > 0.0)) {
            cb.verified = false;
            cb.candidateCount = nodes;
            return cb;
        }
        if (maxPosDrive <= 0.0) {
            cb.verified = true;
            cb.maxPosDrive = 0.0;
            cb.candidateCount = 0;
            return cb;
        }
        const double p50 = std::ldexp(1.0, -50);
        const double p52 = std::ldexp(1.0, -52);
        const double minSub = std::numeric_limits<double>::denorm_min();
        double scale = maxPosDrive * (1.0 + 1e-6);
        double margin = std::max(1e-8, 1e-6 * maxPosDrive);
        double scaleHi = std::nextafter(scale * (1.0 + p50), std::numeric_limits<double>::infinity());
        double marginHi = std::nextafter(margin * (1.0 + p50), std::numeric_limits<double>::infinity()) + minSub;
        if (!std::isfinite(scaleHi) || !std::isfinite(marginHi)) {
            cb.verified = false;
            cb.candidateCount = nodes;
            return cb;
        }
        std::vector<int32_t> cands;
        cands.reserve(256);
        for (int32_t i = 0; i < nodes; i++) {
            double base = unitBound[i];
            double ui = (base > 0.0) ? (base * scale + margin) : margin;
            if (!std::isfinite(ui)) {
                cb.verified = false;
                cb.candidateCount = nodes;
                return cb;
            }
            double sPosUp = add_up(mul_up(scaleHi, u1PosUp[i]), mul_up(marginHi, onePosUp[i]));
            double sAbsUp = add_up(mul_up(scaleHi, u1AbsUp[i]), mul_up(marginHi, oneAbsUp[i]));
            double epsFactor = std::nextafter(2.0 * (inDeg[i] + 1) * p52, std::numeric_limits<double>::infinity());
            double slackUp = mul_up(epsFactor, sAbsUp);
            double sFpUp = add_up(sPosUp, slackUp);
            double coupledUp = mul_up(0.4, sFpUp);
            double rhs = (i == stimulus) ? add_up(maxPosDrive, coupledUp) : coupledUp;
            if (!std::isfinite(rhs) || rhs > ui) {
                cb.verified = false;
                cb.candidateCount = nodes;
                return cb;
            }
            if (ui > threshold) cands.push_back(i);
        }
        cb.verified = true;
        cb.candidateCount = (int32_t)cands.size();
        cb.candidateOrigIndices = std::move(cands);
        cb.candidateFlywireIds.resize((size_t)cb.candidateCount);
        for (int32_t k = 0; k < cb.candidateCount; k++) {
            cb.candidateFlywireIds[k] = flywireIds[cb.candidateOrigIndices[k]];
        }
        return cb;
    }

    PatientBounds verify_patient_bounds(const double* driveOrig, int32_t steps, double threshold) const {
        PatientBounds pb;
        double chMax[CHANNELS] = {};
        double patMax = 0.0;
        for (int32_t t = 0; t < steps; t++) {
            const double* rowPtr = driveOrig + (size_t)t * CHANNELS;
            for (int c = 0; c < CHANNELS; c++) {
                double v = rowPtr[c];
                if (v > chMax[c]) chMax[c] = v;
                if (v > patMax) patMax = v;
            }
        }
        pb.patientMaxPosDrive = patMax;
        pb.allChannelsVerified = true;

        if (nodes >= 8192) {
            constexpr int NT = 4;
            std::thread threads[NT];
            for (int t = 0; t < NT; t++) {
                threads[t] = std::thread([&, t]() {
                    for (int c = t; c < CHANNELS; c += NT) {
                        pb.channels[c] = verify_channel_bound(chMax[c], threshold);
                    }
                });
            }
            for (int t = 0; t < NT; t++) threads[t].join();
        } else {
            for (int c = 0; c < CHANNELS; c++) pb.channels[c] = verify_channel_bound(chMax[c], threshold);
        }
        for (int c = 0; c < CHANNELS; c++) {
            if (!pb.channels[c].verified) pb.allChannelsVerified = false;
        }

        pb.origToCand.resize((size_t)nodes);
        if (!pb.allChannelsVerified) {
            pb.unionCandidateCount = nodes;
            pb.candToOrig.resize((size_t)nodes);
            pb.candChannelMask.assign((size_t)nodes, (1u << CHANNELS) - 1u);
            for (int32_t i = 0; i < nodes; i++) { pb.origToCand[i] = i; pb.candToOrig[i] = i; }
            return pb;
        }
        std::vector<uint32_t> mask((size_t)nodes, 0u);
        for (int c = 0; c < CHANNELS; c++) {
            uint32_t bit = 1u << c;
            for (int32_t orig : pb.channels[c].candidateOrigIndices) mask[orig] |= bit;
        }
        int32_t unionCnt = 0;
        for (int32_t i = 0; i < nodes; i++) {
            if (mask[i] != 0u) pb.origToCand[i] = unionCnt++;
            else pb.origToCand[i] = -1;
        }
        pb.unionCandidateCount = unionCnt;
        pb.candToOrig.resize((size_t)unionCnt);
        pb.candChannelMask.resize((size_t)unionCnt);
        for (int32_t i = 0; i < nodes; i++) {
            int32_t ci = pb.origToCand[i];
            if (ci >= 0) {
                pb.candToOrig[ci] = i;
                pb.candChannelMask[ci] = mask[i];
            }
        }
        return pb;
    }
};

// Shared immutable FlyWire graph resident ONCE in VRAM across all patients
struct SharedFlyWireGraphDevice {
    int32_t nodes = 0;
    int32_t totalEdges = 0;
    int32_t stimulus = -1;
    int32_t nWords = 0;
    bool packedMode = false;
    bool hasTiles = false;
    int32_t numTiles = 0;

    // Exact global float64 weight dictionary (1.79 MB -> L2 resident!)
    double* d_globalDict = nullptr;
    int32_t* d_dstByDegDesc = nullptr;
    int32_t* d_origToWarp = nullptr;

    // Representation A: Contiguous Compact-Weight CSR sorted by dstByDegDesc (96.7 MB!)
    int32_t* d_sortedRow = nullptr;
    int32_t* d_sortedPre = nullptr;
    uint16_t* d_sortedWidLo = nullptr;
    uint32_t* d_sortedWidHi2 = nullptr;

    // Adaptive hotCsr projection buffers in VRAM (rebuilt on GPU every 64 dense steps!)
    int32_t* d_hotRow = nullptr;
    int32_t* d_hotPre = nullptr;
    uint16_t* d_hotWidLo = nullptr;
    uint32_t* d_hotWidHi2 = nullptr;
    uint32_t* d_hotBits = nullptr;
    uint32_t* d_winActBits = nullptr;
    int32_t* d_hotValid = nullptr;
    int32_t* d_useHot = nullptr;
    uint64_t* d_hotStats = nullptr;

    // Unpacked fallback CSR (when !packedMode)
    int32_t* d_row = nullptr;
    int32_t* d_pre = nullptr;
    double* d_weights = nullptr;

    // Outgoing CSR (outRow + outDst only — 61 MB!)
    int32_t* d_outRow = nullptr;
    int32_t* d_outDst = nullptr;

    // Optional PackedTile Push buffers (A/B benchmark)
    int32_t* d_tileFirst = nullptr;
    int32_t* d_tileCount = nullptr;
    int32_t* d_tileSrcStart = nullptr;
    int32_t* d_tileSrcs = nullptr;
    int32_t* d_tileEdgePtr = nullptr;
    uint32_t* d_tileEdgePack = nullptr;

    size_t vramBytes = 0;

    void upload(const SharedFlyWireGraphHost& h, bool allocHot) {
        nodes = h.nodes;
        totalEdges = h.totalEdges;
        stimulus = h.stimulus;
        nWords = (nodes + 31) / 32;
        packedMode = h.packedMode;
        vramBytes = 0;

        auto alloc_and_copy = [&](auto** ptr, const auto& vec) {
            if (vec.empty()) return;
            size_t bytes = vec.size() * sizeof(vec[0]);
            CUDA_CHECK(cudaMalloc(ptr, bytes));
            CUDA_CHECK(cudaMemcpy(*ptr, vec.data(), bytes, cudaMemcpyHostToDevice));
            vramBytes += bytes;
        };

        alloc_and_copy(&d_dstByDegDesc, h.dstByDegDesc);
        alloc_and_copy(&d_origToWarp, h.origToWarp);
        alloc_and_copy(&d_outRow, h.outRow);
        alloc_and_copy(&d_outDst, h.outDst);

        if (packedMode) {
            alloc_and_copy(&d_globalDict, h.globalDict);
            alloc_and_copy(&d_sortedRow, h.sortedRow);
            alloc_and_copy(&d_sortedPre, h.sortedPre);
            alloc_and_copy(&d_sortedWidLo, h.sortedWidLo);
            alloc_and_copy(&d_sortedWidHi2, h.sortedWidHi2);

            if (allocHot && totalEdges > 0) {
                CUDA_CHECK(cudaMalloc(&d_hotRow, h.sortedRow.size() * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_hotPre, h.sortedPre.size() * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_hotWidLo, h.sortedWidLo.size() * sizeof(uint16_t)));
                CUDA_CHECK(cudaMalloc(&d_hotWidHi2, h.sortedWidHi2.size() * sizeof(uint32_t)));
                vramBytes += h.sortedRow.size() * 4 + h.sortedPre.size() * 4
                           + h.sortedWidLo.size() * 2 + h.sortedWidHi2.size() * 4;
            }
        } else {
            alloc_and_copy(&d_row, h.row);
            alloc_and_copy(&d_pre, h.pre);
            alloc_and_copy(&d_weights, h.weights);
        }

        CUDA_CHECK(cudaMalloc(&d_hotBits, (size_t)nWords * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_winActBits, (size_t)nWords * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_hotValid, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_useHot, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hotStats, 4 * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemset(d_hotBits, 0, (size_t)nWords * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_winActBits, 0, (size_t)nWords * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_hotValid, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_useHot, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_hotStats, 0, 4 * sizeof(uint64_t)));
        vramBytes += (size_t)nWords * 8 + 40;

        if (!h.tileEdgePack.empty()) {
            hasTiles = true;
            numTiles = h.numTiles;
            alloc_and_copy(&d_tileFirst, h.tileFirst);
            alloc_and_copy(&d_tileCount, h.tileCount);
            alloc_and_copy(&d_tileSrcStart, h.tileSrcStart);
            alloc_and_copy(&d_tileSrcs, h.tileSrcs);
            alloc_and_copy(&d_tileEdgePtr, h.tileEdgePtr);
            alloc_and_copy(&d_tileEdgePack, h.tileEdgePack);
        }
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_globalDict); cf(d_dstByDegDesc); cf(d_origToWarp);
        cf(d_sortedRow); cf(d_sortedPre); cf(d_sortedWidLo); cf(d_sortedWidHi2);
        cf(d_hotRow); cf(d_hotPre); cf(d_hotWidLo); cf(d_hotWidHi2);
        cf(d_hotBits); cf(d_winActBits); cf(d_hotValid); cf(d_useHot); cf(d_hotStats);
        cf(d_row); cf(d_pre); cf(d_weights);
        cf(d_outRow); cf(d_outDst);
        cf(d_tileFirst); cf(d_tileCount); cf(d_tileSrcStart);
        cf(d_tileSrcs); cf(d_tileEdgePtr); cf(d_tileEdgePack);
        vramBytes = 0;
    }

    ~SharedFlyWireGraphDevice() { free_all(); }
};

} // namespace rings
