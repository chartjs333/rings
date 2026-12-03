#pragma once

#include "api.h"
#include <stdint.h>
#include <limits.h>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

#if defined(__CUDACC__)
#define RI_HD __host__ __device__ __forceinline__
#else
#define RI_HD inline
#endif

namespace ri {

/* --- Profile v1 constants (rings-int32-phase-v1) --- */
static constexpr int32_t PHASE_MODULUS = 1677721600;
static constexpr int32_t PHASE_HALF = 838860800;
static constexpr int32_t PHASE_QUARTER = 419430400;
static constexpr int32_t PHASE_BASELINE = 16777216;
static constexpr int64_t PHASE_INPUT_NUMERATOR = 1093704441;

/* --- Profile v2 constants (rings-int64-phase-v2) --- */
static constexpr int64_t PHASE_MODULUS_64 = 100LL * (1LL << 52);        /* 450359962737049600 */
static constexpr int64_t PHASE_HALF_64 = 50LL * (1LL << 52);            /* 225179981368524800 */
static constexpr int64_t PHASE_QUARTER_64 = 25LL * (1LL << 52);         /* 112589990684262400 */
static constexpr int64_t PHASE_BASELINE_64 = 1LL << 52;                 /* 4503599627370496   */
static constexpr int64_t PHASE_INPUT_NUMERATOR_64 = 4697424805251201962LL; /* RNE(2^68/(20*pi)) */

RI_HD uint64_t magnitude(int64_t n) {
    return n >= 0 ? uint64_t(n) : uint64_t(-(n + 1)) + uint64_t(1);
}

RI_HD int64_t with_sign(uint64_t magnitude_value, bool negative) {
    if (!negative) return int64_t(magnitude_value);
    if (magnitude_value == (uint64_t(1) << 63)) return INT64_MIN;
    return -int64_t(magnitude_value);
}

/* d > 0. Handles INT64_MIN without negating it or doubling a remainder. */
RI_HD int64_t round_even_ratio(int64_t n, int64_t d) {
    int64_t q = n / d;
    int64_t r = n % d;
    int64_t ar = r < 0 ? -r : r;
    if (ar > d - ar || (ar == d - ar && q % 2 != 0)) {
        q += n < 0 ? -1 : 1;
    }
    return q;
}

RI_HD int64_t round_even_pow2(int64_t n, int32_t shift) {
    uint64_t m = magnitude(n);
    uint64_t q = m >> shift;
    uint64_t r = m & ((uint64_t(1) << shift) - 1);
    uint64_t half = uint64_t(1) << (shift - 1);
    q += r > half || (r == half && (q & 1));
    return with_sign(q, n < 0);
}

/* RNE(2*sum/(5*2^weight_bits)); avoids an overflowing 2*sum and a
 * variable 64-bit division. Dividing by 5 is exact before the ONE rounding.
 */
RI_HD int64_t coupled_input(int64_t sum, int32_t weight_bits) {
    int32_t shift = weight_bits - 1;
    uint64_t m = magnitude(sum);
    uint64_t scale = uint64_t(1) << shift;
    uint64_t hi = m >> shift;
    uint64_t q = hi / 5;
    uint64_t r = (hi % 5) * scale + (m & (scale - 1));
    uint64_t denominator = 5 * scale;
    q += r > denominator - r || (r == denominator - r && (q & 1));
    return with_sign(q, sum < 0);
}

RI_HD bool checked_add64(int64_t a, int64_t b, int64_t& out) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return false;
    out = a + b;
    return true;
}

RI_HD int32_t make_input(int64_t sum, int32_t drive, const ri_profile& profile,
                         int32_t& input) {
    int64_t combined;
    if (!checked_add64(coupled_input(sum, profile.weight_frac_bits), drive, combined))
        return RI_ACCUMULATOR_OVERFLOW;
    if (combined < -int64_t(INT32_MAX) || combined > INT32_MAX) return RI_AMPLITUDE_OVERFLOW;
    input = int32_t(combined);
    return RI_OK;
}

RI_HD int32_t wrap_phase(int64_t raw) {
    int64_t result = raw % PHASE_MODULUS;
    if (result < -PHASE_HALF) result += PHASE_MODULUS;
    if (result >= PHASE_HALF) result -= PHASE_MODULUS;
    return int32_t(result);
}

RI_HD int32_t advance_phase(int32_t phase, int32_t input, int32_t amp_bits) {
    /* abs(int32 input)*1093704441 < 2^62, including INT32_MIN. */
    int64_t delta = round_even_pow2(int64_t(input) * PHASE_INPUT_NUMERATOR, amp_bits + 12);
    return wrap_phase(int64_t(phase) + PHASE_BASELINE + delta);
}

RI_HD int32_t advance_zero(int32_t phase, int32_t ticks) {
    return wrap_phase(int64_t(phase) + int64_t(PHASE_BASELINE) * ticks);
}

RI_HD int32_t gated_output(int32_t phase, int32_t input) {
    return phase >= -PHASE_QUARTER && phase <= PHASE_QUARTER && input > 0 ? input : 0;
}

RI_HD bool above_threshold(int32_t value, const ri_profile& profile) {
    return int64_t(value) * profile.threshold_den >
           int64_t(profile.threshold_num) * (int64_t(1) << profile.amp_frac_bits);
}

RI_HD void score(const ri_profile& profile, int64_t tick, int32_t value,
                 int32_t& streak, int32_t& first, int32_t& episodes,
                 int32_t& duration, int32_t& maximum) {
    if (tick < profile.warmup_ms) return;
    if (value > maximum) maximum = value;
    if (above_threshold(value, profile)) {
        ++streak;
        if (streak == profile.minimum) {
            if (first < 0) first = int32_t(tick - profile.warmup_ms + 1);
            ++episodes;
            duration += profile.minimum;
        } else if (streak > profile.minimum) {
            ++duration;
        }
    } else {
        streak = 0;
    }
}

/* =========================================================================
 * Profile v2 (rings-int64-phase-v2): Portable exact 128-bit integer ops
 * ========================================================================= */

struct i128 {
    uint64_t lo;
    int64_t hi;
};

RI_HD i128 mul_s64(int64_t a, int64_t b) {
    i128 r;
#if defined(__CUDA_ARCH__)
    r.lo = uint64_t(a) * uint64_t(b);
    r.hi = __mul64hi(a, b);
#elif defined(__SIZEOF_INT128__)
    __int128 p = (__int128)a * (__int128)b;
    r.lo = uint64_t(p);
    r.hi = int64_t(p >> 64);
#elif defined(_MSC_VER) && defined(_M_X64)
    int64_t hi = 0;
    int64_t lo = _mul128(a, b, &hi);
    r.lo = uint64_t(lo);
    r.hi = hi;
#else
    bool neg = (a < 0) != (b < 0);
    uint64_t ua = magnitude(a), ub = magnitude(b);
    uint64_t a0 = ua & 0xffffffffULL, a1 = ua >> 32;
    uint64_t b0 = ub & 0xffffffffULL, b1 = ub >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
    uint64_t lo = (p00 & 0xffffffffULL) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    if (!neg) {
        r.lo = lo;
        r.hi = int64_t(hi);
    } else {
        uint64_t nlo = ~lo + 1ULL;
        uint64_t nhi = ~hi + (nlo == 0ULL ? 1ULL : 0ULL);
        r.lo = nlo;
        r.hi = int64_t(nhi);
    }
#endif
    return r;
}

RI_HD void add_s128(i128& acc, i128 term) {
    uint64_t old = acc.lo;
    acc.lo += term.lo;
    acc.hi += term.hi + (acc.lo < old ? int64_t(1) : int64_t(0));
}

RI_HD void abs_s128(i128 v, bool& neg, uint64_t& m_lo, uint64_t& m_hi) {
    neg = v.hi < 0;
    if (!neg) {
        m_lo = v.lo;
        m_hi = uint64_t(v.hi);
    } else {
        m_lo = ~v.lo + 1ULL;
        m_hi = ~uint64_t(v.hi) + (m_lo == 0ULL ? 1ULL : 0ULL);
    }
}

/* Exact single-rounding RNE(2*sum / (5*2^weight_bits)) = RNE(sum / (5*2^(weight_bits-1))).
 * weight_bits in 1..56, so shift in 0..55. Returns false if result exceeds [-INT64_MAX, INT64_MAX].
 */
RI_HD bool coupled_input_v2(i128 sum, int32_t weight_bits, int64_t& out) {
    bool neg;
    uint64_t m_lo, m_hi;
    abs_s128(sum, neg, m_lo, m_hi);
    int32_t shift = weight_bits - 1; /* 0..55 */
    uint64_t h1 = (shift == 0) ? m_hi : (m_hi >> shift);
    uint64_t h0 = (shift == 0) ? m_lo : ((m_hi << (64 - shift)) | (m_lo >> shift));
    uint64_t low_rem = (shift == 0) ? 0ULL : (m_lo & ((1ULL << shift) - 1ULL));
    /* Divide 128-bit (h1, h0) by 5: 2^64 = 3689348814741910323 * 5 + 1. */
    uint64_t q1 = h1 / 5ULL;
    uint64_t r1 = h1 % 5ULL;
    uint64_t q0_part = h0 / 5ULL;
    uint64_t r0_part = h0 % 5ULL;
    uint64_t t = r1 * 3689348814741910323ULL;
    uint64_t q0 = t + q0_part;
    if (q0 < t) ++q1;
    uint64_t r0 = r1 + r0_part;
    if (r0 >= 5ULL) {
        r0 -= 5ULL;
        ++q0;
        if (q0 == 0ULL) ++q1;
    }
    /* Remainder is r0 * 2^shift + low_rem, denominator is 5 * 2^shift (fits uint64 since shift <= 55). */
    uint64_t scale = 1ULL << shift;
    uint64_t rem = r0 * scale + low_rem;
    uint64_t den = 5ULL * scale;
    if (rem > den - rem || (rem == den - rem && (q0 & 1ULL))) {
        ++q0;
        if (q0 == 0ULL) ++q1;
    }
    if (q1 != 0ULL || q0 > uint64_t(INT64_MAX)) return false;
    out = neg ? -int64_t(q0) : int64_t(q0);
    return true;
}

RI_HD int32_t make_input_v2(i128 sum, int64_t drive, const ri_profile& profile,
                            int64_t& input) {
    int64_t coupled = 0;
    if (!coupled_input_v2(sum, profile.weight_frac_bits, coupled))
        return RI_AMPLITUDE_OVERFLOW;
    int64_t combined = 0;
    if (!checked_add64(coupled, drive, combined))
        return RI_AMPLITUDE_OVERFLOW;
    if (combined == INT64_MIN) return RI_AMPLITUDE_OVERFLOW;
    input = combined;
    return RI_OK;
}

/* Exact unsigned 128-bit modulo PM64 (PM64 < 2^59). */
RI_HD uint64_t u128_mod_pm64(uint64_t hi, uint64_t lo) {
    const uint64_t M = uint64_t(PHASE_MODULUS_64);
    /* 2^32 mod PM64 = 4294967296 (since 2^32 < PM64), 2^64 mod PM64 = 432345564227567616. */
    /* Reduce hi modulo M first (fits in < 2^59), then multiply by 2^64 mod M in two 32-bit halves
     * without overflowing uint64: wait, (hi % M) < 2^59 and 2^32 * 2^59 overflows uint64, so split
     * into 6-bit or 5-bit shifts? Even simpler: shift 5 bits at a time? No, 128-bit mod M using
     * shift-by-5 takes 13 iterations; shift-by-5: (rem << 5) < 2^64 since rem < M < 2^59! */
    uint64_t rem = hi % M;
    /* Multiply rem by 2^64 mod M in 13 steps of 5 bits (12*5 + 4 = 64):
     * Since rem < M < 4.51e17 < 2^59, rem << 5 < 1.44e19 < 2^64 (NO OVERFLOW!). */
    for (int i = 0; i < 12; ++i) {
        rem = (rem << 5) % M;
    }
    rem = (rem << 4) % M;
    uint64_t lo_mod = lo % M;
    rem += lo_mod;
    if (rem >= M) rem -= M;
    return rem;
}

RI_HD int64_t wrap_phase_v2(int64_t raw) {
    int64_t result = raw % PHASE_MODULUS_64;
    if (result < -PHASE_HALF_64) result += PHASE_MODULUS_64;
    if (result >= PHASE_HALF_64) result -= PHASE_MODULUS_64;
    return result;
}

RI_HD int64_t advance_phase_v2(int64_t phase, int64_t input, int32_t amp_bits) {
    i128 prod = mul_s64(input, PHASE_INPUT_NUMERATOR_64);
    bool neg;
    uint64_t m_lo, m_hi;
    abs_s128(prod, neg, m_lo, m_hi);
    int32_t shift = amp_bits + 16; /* 16..72 */
    uint64_t q_hi = 0, q_lo = 0;
    if (shift == 64) {
        q_lo = m_hi;
        const uint64_t half = 1ULL << 63;
        if (m_lo > half || (m_lo == half && (q_lo & 1ULL))) {
            ++q_lo;
            if (q_lo == 0ULL) ++q_hi;
        }
    } else if (shift < 64) {
        q_hi = m_hi >> shift;
        q_lo = (m_hi << (64 - shift)) | (m_lo >> shift);
        uint64_t r = m_lo & ((1ULL << shift) - 1ULL);
        uint64_t half = 1ULL << (shift - 1);
        if (r > half || (r == half && (q_lo & 1ULL))) {
            ++q_lo;
            if (q_lo == 0ULL) ++q_hi;
        }
    } else {
        int32_t s = shift - 64; /* 1..8 */
        q_lo = m_hi >> s;
        uint64_t r_hi = m_hi & ((1ULL << s) - 1ULL);
        uint64_t half_hi = 1ULL << (s - 1);
        bool gt = (r_hi > half_hi) || (r_hi == half_hi && m_lo != 0ULL);
        bool eq = (r_hi == half_hi && m_lo == 0ULL);
        if (gt || (eq && (q_lo & 1ULL))) {
            ++q_lo;
            if (q_lo == 0ULL) ++q_hi;
        }
    }
    /* Fast path (99.99999% of inputs): delta fits safely in int64 without raw overflow. */
    if (q_hi == 0ULL && q_lo <= uint64_t(INT64_MAX - PHASE_MODULUS_64)) {
        int64_t delta = neg ? -int64_t(q_lo) : int64_t(q_lo);
        return wrap_phase_v2(phase + PHASE_BASELINE_64 + delta);
    }
    /* Exact 128-bit modulo reduction for extreme inputs at small amp_bits. */
    int64_t delta_mod = int64_t(u128_mod_pm64(q_hi, q_lo));
    if (neg && delta_mod != 0) delta_mod = -delta_mod;
    return wrap_phase_v2(phase + PHASE_BASELINE_64 + delta_mod);
}

RI_HD int64_t gated_output_v2(int64_t phase, int64_t input) {
    return phase >= -PHASE_QUARTER_64 && phase <= PHASE_QUARTER_64 && input > 0 ? input : 0;
}

RI_HD bool above_threshold_v2(int64_t value, const ri_profile& profile) {
    if (value <= 0) return false;
    /* Compare value * threshold_den > threshold_num * 2^amp_frac_bits in exact 128-bit. */
    i128 lhs = mul_s64(value, int64_t(profile.threshold_den));
    uint64_t tnum = uint64_t(profile.threshold_num);
    int32_t shift = profile.amp_frac_bits; /* 0..56 */
    uint64_t rhs_lo = (shift == 0) ? tnum : (tnum << shift);
    int64_t rhs_hi = (shift == 0) ? 0LL : int64_t(tnum >> (64 - shift));
    return (lhs.hi > rhs_hi) || (lhs.hi == rhs_hi && lhs.lo > rhs_lo);
}

RI_HD void score_v2(const ri_profile& profile, int64_t tick, int64_t value,
                    int32_t& streak, int32_t& first, int32_t& episodes,
                    int32_t& duration, int64_t& maximum) {
    if (tick < profile.warmup_ms) return;
    if (value > maximum) maximum = value;
    if (above_threshold_v2(value, profile)) {
        ++streak;
        if (streak == profile.minimum) {
            if (first < 0) first = int32_t(tick - profile.warmup_ms + 1);
            ++episodes;
            duration += profile.minimum;
        } else if (streak > profile.minimum) {
            ++duration;
        }
    } else {
        streak = 0;
    }
}

} // namespace ri
