#pragma once

#include "api.h"
#include <stdint.h>
#include <limits.h>

#if defined(__CUDACC__)
#define RI_HD __host__ __device__ __forceinline__
#else
#define RI_HD inline
#endif

namespace ri {

static constexpr int32_t PHASE_MODULUS = 1677721600;
static constexpr int32_t PHASE_HALF = 838860800;
static constexpr int32_t PHASE_QUARTER = 419430400;
static constexpr int32_t PHASE_BASELINE = 16777216;
static constexpr int64_t PHASE_INPUT_NUMERATOR = 1093704441;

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

} // namespace ri
