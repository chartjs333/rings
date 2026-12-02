#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace rings {

static constexpr int CHANNELS = 28;
static constexpr int EXIT_PAUSED = 42;

// Exact IEEE-754 bit patterns matching Java SharedFlyWireGraph (verified on JDK 25 -XX:-UseFMA)
static constexpr uint64_t PI_BITS       = 0x400921fb54442d18ULL;
static constexpr uint64_t TAU_BITS      = 0x401921fb54442d18ULL;
static constexpr uint64_t OMEGA_DT_BITS = 0x3fb015bf9217271aULL;
static constexpr uint64_t INV_TAU_BITS  = 0x3fc45f306dc9c883ULL;
static constexpr uint64_t HALF_PI_BITS  = 0x3ff921fb54442d18ULL;

static constexpr double PI_VAL       = 3.141592653589793;
static constexpr double TAU_VAL      = 6.283185307179586;
static constexpr double OMEGA_DT_VAL = 0.06283185307179587;
static constexpr double INV_TAU_VAL  = 0.15915494309189535;
static constexpr double HALF_PI_VAL  = 1.5707963267948966;

static const char* const DEFAULT_CHANNELS[CHANNELS] = {
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
    "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8",
    "Fz", "Cz", "Pz", "FC1", "FC2", "CP1", "CP2", "FC5",
    "FC6", "CP5", "CP6", "Fcz"
};

inline uint64_t double_to_bits(double v) {
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline double bits_to_double(uint64_t b) {
    double v = 0.0;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

// Strict IEEE-754 float64 host-side phase advance (no FMA; exact match to SharedFlyWireGraph.advance)
inline double host_advance(double previous, double input) {
    volatile double p1 = previous + OMEGA_DT_VAL;
    volatile double p2 = input * 0.001;
    double raw = p1 + p2;
    if (raw >= -3.14 && raw <= 3.14) return raw;
    if (!std::isfinite(raw)) throw std::runtime_error("Nonfinite RINGS phase");
    double a;
    if (std::fabs(raw) <= 1048576.0) {
        volatile double t1 = raw + PI_VAL;
        volatile double t2 = t1 * INV_TAU_VAL;
        volatile double t3 = std::floor(t2);
        volatile double t4 = TAU_VAL * t3;
        a = raw - t4;
    } else {
        a = std::remainder(raw, TAU_VAL);
    }
    if (a < -PI_VAL) a = a + TAU_VAL;
    if (a >= PI_VAL) a = a - TAU_VAL;
    return a;
}

inline double host_advance_zero(double phi, int k) {
    for (int m = 0; m < k; m++) {
        double raw = phi + OMEGA_DT_VAL;
        if (raw >= -3.14 && raw <= 3.14) {
            phi = raw;
        } else {
            volatile double t1 = raw + PI_VAL;
            volatile double t2 = t1 * INV_TAU_VAL;
            volatile double t3 = std::floor(t2);
            volatile double t4 = TAU_VAL * t3;
            double a = raw - t4;
            if (a < -PI_VAL) a = a + TAU_VAL;
            if (a >= PI_VAL) a = a - TAU_VAL;
            phi = a;
        }
    }
    return phi;
}

// Directed upward rounding for nonnegative IEEE-754 doubles (matches SharedFlyWireGraph.addUp/mulUp)
inline double add_up(double a, double b) {
    double s = a + b;
    return (a == 0.0 || b == 0.0) ? s : std::nextafter(s, std::numeric_limits<double>::infinity());
}

inline double mul_up(double a, double b) {
    double p = a * b;
    return (a == 0.0 || b == 0.0) ? 0.0 : std::nextafter(p, std::numeric_limits<double>::infinity());
}

// Endian helpers for RINGSCHK v2 (big-endian Java DataOutputStream format)
inline uint16_t bswap16(uint16_t x) {
    return (uint16_t)((x >> 8) | (x << 8));
}
inline uint32_t bswap32(uint32_t x) {
    return ((x & 0x000000FFu) << 24) |
           ((x & 0x0000FF00u) << 8)  |
           ((x & 0x00FF0000u) >> 8)  |
           ((x & 0xFF000000u) >> 24);
}
inline uint64_t bswap64(uint64_t x) {
    return ((x & 0x00000000000000FFULL) << 56) |
           ((x & 0x000000000000FF00ULL) << 40) |
           ((x & 0x0000000000FF0000ULL) << 24) |
           ((x & 0x00000000FF000000ULL) << 8)  |
           ((x & 0x000000FF00000000ULL) >> 8)  |
           ((x & 0x0000FF0000000000ULL) >> 24) |
           ((x & 0x00FF000000000000ULL) >> 40) |
           ((x & 0xFF00000000000000ULL) >> 56);
}

inline void write_be_i32(std::ostream& os, int32_t v) {
    uint32_t u = bswap32((uint32_t)v);
    os.write(reinterpret_cast<const char*>(&u), 4);
}
inline void write_be_f64(std::ostream& os, double v) {
    uint64_t u = bswap64(double_to_bits(v));
    os.write(reinterpret_cast<const char*>(&u), 8);
}
inline void write_java_utf(std::ostream& os, const std::string& s) {
    if (s.size() > 65535) throw std::runtime_error("String exceeds Java UTF max length");
    uint16_t len = bswap16((uint16_t)s.size());
    os.write(reinterpret_cast<const char*>(&len), 2);
    if (!s.empty()) os.write(s.data(), (std::streamsize)s.size());
}

inline int32_t read_be_i32(std::istream& is) {
    uint32_t u = 0;
    if (!is.read(reinterpret_cast<char*>(&u), 4)) throw std::runtime_error("EOF reading be_i32");
    return (int32_t)bswap32(u);
}
inline double read_be_f64(std::istream& is) {
    uint64_t u = 0;
    if (!is.read(reinterpret_cast<char*>(&u), 8)) throw std::runtime_error("EOF reading be_f64");
    return bits_to_double(bswap64(u));
}
inline std::string read_java_utf(std::istream& is) {
    uint16_t u = 0;
    if (!is.read(reinterpret_cast<char*>(&u), 2)) throw std::runtime_error("EOF reading java_utf len");
    uint16_t len = bswap16(u);
    std::string s(len, '\0');
    if (len > 0 && !is.read(&s[0], len)) throw std::runtime_error("EOF reading java_utf payload");
    return s;
}

inline int32_t read_le_i32(std::istream& is) {
    int32_t v = 0;
    if (!is.read(reinterpret_cast<char*>(&v), 4)) throw std::runtime_error("EOF reading le_i32");
    return v;
}
inline uint64_t read_le_u64(std::istream& is) {
    uint64_t v = 0;
    if (!is.read(reinterpret_cast<char*>(&v), 8)) throw std::runtime_error("EOF reading le_u64");
    return v;
}
inline std::string read_le_utf8(std::istream& is) {
    int32_t len = read_le_i32(is);
    if (len < 0 || len > 1000000) throw std::runtime_error("Invalid RINGSMDV UTF-8 length");
    std::string s((size_t)len, '\0');
    if (len > 0 && !is.read(&s[0], len)) throw std::runtime_error("EOF reading RINGSMDV UTF-8");
    return s;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

inline std::string fmt_dur(double sec) {
    if (!std::isfinite(sec) || sec < 0.0) return "?";
    long long s = (long long)std::llround(sec);
    long long h = s / 3600;
    long long m = (s % 3600) / 60;
    long long r = s % 60;
    char buf[64];
    if (h > 0) std::snprintf(buf, sizeof(buf), "%lldh%02lldm%02llds", h, m, r);
    else if (m > 0) std::snprintf(buf, sizeof(buf), "%lldm%02llds", m, r);
    else std::snprintf(buf, sizeof(buf), "%.1fs", sec);
    return std::string(buf);
}

// Atomic file replacement (Windows-safe)
inline void atomic_rename_replace(const std::filesystem::path& tmp, const std::filesystem::path& dst) {
#ifdef _WIN32
    if (!MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DWORD err = GetLastError();
        throw std::runtime_error("MoveFileExW failed (" + std::to_string(err) + ") for " + dst.string());
    }
#else
    std::filesystem::rename(tmp, dst);
#endif
}

inline uint64_t get_usable_disk_bytes(const std::filesystem::path& targetPath) {
    namespace fs = std::filesystem;
    fs::path p = fs::absolute(targetPath);
    fs::path dir = p.has_parent_path() ? p.parent_path() : fs::current_path();
    if (!fs::exists(dir)) fs::create_directories(dir);
    std::error_code ec;
    auto sp = fs::space(dir, ec);
    if (ec) return 0;
    return (uint64_t)sp.available;
}

inline void ensure_disk_space(const std::filesystem::path& targetPath, uint64_t bytesNeeded) {
    uint64_t avail = get_usable_disk_bytes(targetPath);
    uint64_t margin = (bytesNeeded < (16ULL << 20))
                          ? std::max<uint64_t>(16ULL << 20, bytesNeeded * 2ULL)
                          : (256ULL << 20);
    if (avail < bytesNeeded + margin) {
        std::ostringstream oss;
        oss << "Insufficient free disk space for " << targetPath.string()
            << ": need " << std::fixed << std::setprecision(1) << (bytesNeeded / 1048576.0)
            << " MB (+" << (margin / 1048576.0) << " MB margin), available "
            << (avail / 1048576.0) << " MB";
        throw std::runtime_error(oss.str());
    }
}

// Canonical RINGSCHK v2 patient checkpoint structure (100% compatible with Java CheckpointIO)
struct PatientCheckpoint {
    std::string patientId;
    std::string group;
    std::string driveSha256;
    int32_t nodes = 0;
    int32_t completedSteps = 0;
    int32_t channelTick[CHANNELS] = {};
    int32_t totalSteps = 0;
    int32_t warmup = 0;
    double threshold = 0.001;
    int32_t minimum = 5;
    bool collectMetrics = true;

    double sharedPhase[CHANNELS] = {};
    // Per-(origNode * 28 + origCh)
    std::vector<double> phase;
    std::vector<double> prevOutput;
    std::vector<int32_t> sleepTick;
    std::vector<uint8_t> nodeState; // 0 = unmaterialized, 1 = awake, 2 = sleeping

    // Per-candidate scoring state
    int32_t numCandidates = 0;
    std::vector<int32_t> candToOrig;
    std::vector<int32_t> streak;
    std::vector<uint8_t> qualified;
    std::vector<int32_t> firstResponseMs;
    std::vector<int32_t> episodeCount;
    std::vector<int32_t> totalDurationMs;
    std::vector<double> maxOutputAmp;

    double average_completed_steps() const {
        long long s = 0;
        for (int c = 0; c < CHANNELS; c++) s += channelTick[c];
        return (double)s / CHANNELS;
    }
    int32_t max_completed_steps() const {
        int32_t m = channelTick[0];
        for (int c = 1; c < CHANNELS; c++) if (channelTick[c] > m) m = channelTick[c];
        return m;
    }
    uint64_t estimated_bytes() const {
        uint64_t perNodeCh = (uint64_t)nodes * CHANNELS;
        uint64_t base = 512ULL + perNodeCh * (8 + 8 + 4 + 1);
        uint64_t cand = (uint64_t)numCandidates * (4ULL + CHANNELS * (4 + 1 + (collectMetrics ? 20 : 0)));
        return base + cand;
    }
};

inline bool is_checkpoint_compatible(const PatientCheckpoint& ck, int32_t nodes,
                                     const std::string& patientId, const std::string& driveSha256,
                                     int32_t totalSteps, int32_t warmup, double threshold,
                                     int32_t minimum, bool collectMetrics) {
    if (ck.nodes != nodes) return false;
    if (ck.patientId != patientId) return false;
    if (!driveSha256.empty() && !ck.driveSha256.empty()) {
        std::string a = driveSha256, b = ck.driveSha256;
        std::transform(a.begin(), a.end(), a.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        std::transform(b.begin(), b.end(), b.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        if (a != b) return false;
    }
    return ck.totalSteps == totalSteps
        && ck.warmup == warmup
        && double_to_bits(ck.threshold) == double_to_bits(threshold)
        && ck.minimum == minimum
        && ck.collectMetrics == collectMetrics;
}

inline void write_ringschk_v2(const std::filesystem::path& file, const PatientCheckpoint& ck) {
    ensure_disk_space(file, ck.estimated_bytes());
    std::filesystem::path tmp = file;
    tmp += ".tmp";
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("Cannot open checkpoint tmp for write: " + tmp.string());
        std::vector<char> ioBuf(1 << 20);
        os.rdbuf()->pubsetbuf(ioBuf.data(), (std::streamsize)ioBuf.size());

        os.write("RINGSCHK", 8);
        write_be_i32(os, 2); // VERSION_2
        write_java_utf(os, ck.patientId);
        write_java_utf(os, ck.group);
        write_java_utf(os, ck.driveSha256);
        write_be_i32(os, ck.nodes);
        int32_t minT = ck.channelTick[0];
        for (int c = 1; c < CHANNELS; c++) if (ck.channelTick[c] < minT) minT = ck.channelTick[c];
        write_be_i32(os, minT);
        for (int c = 0; c < CHANNELS; c++) write_be_i32(os, ck.channelTick[c]);
        write_be_i32(os, ck.totalSteps);
        write_be_i32(os, ck.warmup);
        write_be_f64(os, ck.threshold);
        write_be_i32(os, ck.minimum);
        uint8_t cm = ck.collectMetrics ? 1 : 0;
        os.write(reinterpret_cast<const char*>(&cm), 1);

        for (int c = 0; c < CHANNELS; c++) write_be_f64(os, ck.sharedPhase[c]);

        // Bulk byte-swap in chunks for high write throughput
        const size_t len = (size_t)ck.nodes * CHANNELS;
        constexpr size_t CHUNK = 65536;
        std::vector<uint64_t> buf64(CHUNK);
        std::vector<uint32_t> buf32(CHUNK);

        for (size_t off = 0; off < len; off += CHUNK) {
            size_t cnt = std::min(CHUNK, len - off);
            for (size_t i = 0; i < cnt; i++) buf64[i] = bswap64(double_to_bits(ck.phase[off + i]));
            os.write(reinterpret_cast<const char*>(buf64.data()), (std::streamsize)(cnt * 8));
        }
        for (size_t off = 0; off < len; off += CHUNK) {
            size_t cnt = std::min(CHUNK, len - off);
            for (size_t i = 0; i < cnt; i++) buf64[i] = bswap64(double_to_bits(ck.prevOutput[off + i]));
            os.write(reinterpret_cast<const char*>(buf64.data()), (std::streamsize)(cnt * 8));
        }
        for (size_t off = 0; off < len; off += CHUNK) {
            size_t cnt = std::min(CHUNK, len - off);
            for (size_t i = 0; i < cnt; i++) buf32[i] = bswap32((uint32_t)ck.sleepTick[off + i]);
            os.write(reinterpret_cast<const char*>(buf32.data()), (std::streamsize)(cnt * 4));
        }
        os.write(reinterpret_cast<const char*>(ck.nodeState.data()), (std::streamsize)len);

        write_be_i32(os, ck.numCandidates);
        for (int32_t i = 0; i < ck.numCandidates; i++) write_be_i32(os, ck.candToOrig[i]);
        const size_t cLen = (size_t)ck.numCandidates * CHANNELS;
        for (size_t i = 0; i < cLen; i++) write_be_i32(os, ck.streak[i]);
        if (cLen > 0) os.write(reinterpret_cast<const char*>(ck.qualified.data()), (std::streamsize)cLen);
        if (ck.collectMetrics) {
            for (size_t i = 0; i < cLen; i++) write_be_i32(os, ck.firstResponseMs[i]);
            for (size_t i = 0; i < cLen; i++) write_be_i32(os, ck.episodeCount[i]);
            for (size_t i = 0; i < cLen; i++) write_be_i32(os, ck.totalDurationMs[i]);
            for (size_t i = 0; i < cLen; i++) write_be_f64(os, ck.maxOutputAmp[i]);
        }
        os.flush();
        if (!os) throw std::runtime_error("I/O error flushing checkpoint: " + tmp.string());
    }
    atomic_rename_replace(tmp, file);
}

inline PatientCheckpoint read_ringschk_v2(const std::filesystem::path& file) {
    std::ifstream is(file, std::ios::binary);
    if (!is) throw std::runtime_error("Cannot open checkpoint: " + file.string());
    std::vector<char> ioBuf(1 << 20);
    is.rdbuf()->pubsetbuf(ioBuf.data(), (std::streamsize)ioBuf.size());

    char magic[8] = {};
    if (!is.read(magic, 8) || std::memcmp(magic, "RINGSCHK", 8) != 0) {
        throw std::runtime_error("Invalid RINGSCHK magic in " + file.string());
    }
    int32_t ver = read_be_i32(is);
    if (ver != 1 && ver != 2) throw std::runtime_error("Unsupported RINGSCHK version: " + std::to_string(ver));

    PatientCheckpoint ck;
    ck.patientId = read_java_utf(is);
    ck.group = read_java_utf(is);
    ck.driveSha256 = read_java_utf(is);
    ck.nodes = read_be_i32(is);
    ck.completedSteps = read_be_i32(is);
    if (ver >= 2) {
        for (int c = 0; c < CHANNELS; c++) ck.channelTick[c] = read_be_i32(is);
    } else {
        for (int c = 0; c < CHANNELS; c++) ck.channelTick[c] = ck.completedSteps;
    }
    ck.totalSteps = read_be_i32(is);
    ck.warmup = read_be_i32(is);
    ck.threshold = read_be_f64(is);
    ck.minimum = read_be_i32(is);
    uint8_t cm = 0;
    if (!is.read(reinterpret_cast<char*>(&cm), 1)) throw std::runtime_error("EOF reading collectMetrics");
    ck.collectMetrics = (cm != 0);

    for (int c = 0; c < CHANNELS; c++) ck.sharedPhase[c] = read_be_f64(is);

    const size_t len = (size_t)ck.nodes * CHANNELS;
    ck.phase.resize(len);
    ck.prevOutput.resize(len);
    ck.sleepTick.resize(len);
    ck.nodeState.resize(len);

    constexpr size_t CHUNK = 65536;
    std::vector<uint64_t> buf64(CHUNK);
    std::vector<uint32_t> buf32(CHUNK);

    for (size_t off = 0; off < len; off += CHUNK) {
        size_t cnt = std::min(CHUNK, len - off);
        if (!is.read(reinterpret_cast<char*>(buf64.data()), (std::streamsize)(cnt * 8)))
            throw std::runtime_error("EOF reading checkpoint phase");
        for (size_t i = 0; i < cnt; i++) ck.phase[off + i] = bits_to_double(bswap64(buf64[i]));
    }
    for (size_t off = 0; off < len; off += CHUNK) {
        size_t cnt = std::min(CHUNK, len - off);
        if (!is.read(reinterpret_cast<char*>(buf64.data()), (std::streamsize)(cnt * 8)))
            throw std::runtime_error("EOF reading checkpoint prevOutput");
        for (size_t i = 0; i < cnt; i++) ck.prevOutput[off + i] = bits_to_double(bswap64(buf64[i]));
    }
    for (size_t off = 0; off < len; off += CHUNK) {
        size_t cnt = std::min(CHUNK, len - off);
        if (!is.read(reinterpret_cast<char*>(buf32.data()), (std::streamsize)(cnt * 4)))
            throw std::runtime_error("EOF reading checkpoint sleepTick");
        for (size_t i = 0; i < cnt; i++) ck.sleepTick[off + i] = (int32_t)bswap32(buf32[i]);
    }
    if (!is.read(reinterpret_cast<char*>(ck.nodeState.data()), (std::streamsize)len))
        throw std::runtime_error("EOF reading checkpoint nodeState");

    ck.numCandidates = read_be_i32(is);
    ck.candToOrig.resize((size_t)ck.numCandidates);
    for (int32_t i = 0; i < ck.numCandidates; i++) ck.candToOrig[i] = read_be_i32(is);
    const size_t cLen = (size_t)ck.numCandidates * CHANNELS;
    ck.streak.resize(cLen);
    ck.qualified.resize(cLen);
    for (size_t i = 0; i < cLen; i++) ck.streak[i] = read_be_i32(is);
    if (cLen > 0 && !is.read(reinterpret_cast<char*>(ck.qualified.data()), (std::streamsize)cLen))
        throw std::runtime_error("EOF reading checkpoint qualified");

    if (ck.collectMetrics) {
        ck.firstResponseMs.resize(cLen);
        ck.episodeCount.resize(cLen);
        ck.totalDurationMs.resize(cLen);
        ck.maxOutputAmp.resize(cLen);
        for (size_t i = 0; i < cLen; i++) ck.firstResponseMs[i] = read_be_i32(is);
        for (size_t i = 0; i < cLen; i++) ck.episodeCount[i] = read_be_i32(is);
        for (size_t i = 0; i < cLen; i++) ck.totalDurationMs[i] = read_be_i32(is);
        for (size_t i = 0; i < cLen; i++) ck.maxOutputAmp[i] = read_be_f64(is);
    }
    return ck;
}

// Writes standard RINGSEGR binary map matching PatientScorer.writeResponseMap & eeg2/engine.py
inline void write_ringsegr_atomic(const std::filesystem::path& file,
                                  const std::vector<uint32_t>& qualifiedFlags,
                                  int32_t scoredSteps, int32_t minimum, double threshold) {
    const uint32_t nodes = (uint32_t)qualifiedFlags.size();
    ensure_disk_space(file, 32ULL + (uint64_t)nodes * CHANNELS);
    std::filesystem::path tmp = file;
    tmp += ".tmp";
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("Cannot open RINGSEGR tmp: " + tmp.string());
        char hdr[32];
        std::memcpy(hdr, "RINGSEGR", 8);
        uint32_t ch = CHANNELS;
        uint32_t sc = (uint32_t)scoredSteps;
        uint32_t mn = (uint32_t)minimum;
        std::memcpy(hdr + 8, &nodes, 4);
        std::memcpy(hdr + 12, &ch, 4);
        std::memcpy(hdr + 16, &sc, 4);
        std::memcpy(hdr + 20, &mn, 4);
        std::memcpy(hdr + 24, &threshold, 8);
        os.write(hdr, 32);

        std::vector<uint8_t> chBuf(nodes);
        for (int bit = 0; bit < CHANNELS; bit++) {
            for (uint32_t n = 0; n < nodes; n++) {
                chBuf[n] = (uint8_t)((qualifiedFlags[n] >> bit) & 1u);
            }
            os.write(reinterpret_cast<const char*>(chBuf.data()), (std::streamsize)nodes);
        }
        os.flush();
        if (!os) throw std::runtime_error("I/O error writing RINGSEGR: " + tmp.string());
    }
    atomic_rename_replace(tmp, file);
}

inline std::vector<double> read_ringseeg_drive(const std::filesystem::path& path, int32_t& outSteps) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("Cannot open RINGSEEG file: " + path.string());
    char hdr[16];
    if (!is.read(hdr, 16) || std::memcmp(hdr, "RINGSEEG", 8) != 0)
        throw std::runtime_error("Invalid RINGSEEG header in " + path.string());
    int32_t samples = 0, ch = 0;
    std::memcpy(&samples, hdr + 8, 4);
    std::memcpy(&ch, hdr + 12, 4);
    if (ch != CHANNELS || samples < 1)
        throw std::runtime_error("Invalid RINGSEEG dimensions in " + path.string());
    outSteps = samples;
    std::vector<double> drive((size_t)samples * CHANNELS);
    if (!is.read(reinterpret_cast<char*>(drive.data()), (std::streamsize)(drive.size() * sizeof(double))))
        throw std::runtime_error("Truncated RINGSEEG data in " + path.string());
    for (double v : drive) {
        if (!std::isfinite(v)) throw std::runtime_error("Nonfinite value in RINGSEEG drive: " + path.string());
    }
    return drive;
}

struct ResponderDetail {
    int32_t origNode = 0;
    uint64_t flywireId = 0;
    int32_t channel = 0;
    int32_t firstResponseMs = -1;
    int32_t episodeCount = 0;
    int32_t totalDurationMs = 0;
    double maxOutputAmp = 0.0;
};

} // namespace rings
