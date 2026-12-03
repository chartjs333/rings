#ifndef RINGS_INTEGER_API_H
#define RINGS_INTEGER_API_H

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <stdint.h>

#if defined(_WIN32)
#define RI_API __declspec(dllexport)
#else
#define RI_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ABI 1. Seven consecutive signed int32 fields, sizeof(ri_profile) == 28.
 * Arithmetic profile 1 (rings-int32-phase-v1):
 *   phase modulus 100*2^24, baseline 2^24,
 *   phase input RNE(U*1093704441 / 2^(amp_frac_bits+12)).
 *   Amplitudes/weights use symmetric int32 range [-INT32_MAX, INT32_MAX].
 * Arithmetic profile 2 (rings-int64-phase-v2):
 *   phase modulus 100*2^52, baseline 2^52,
 *   phase input RNE(U*4697424805251201962 / 2^(amp_frac_bits+16)).
 *   Amplitudes/weights use symmetric int64 range [-INT64_MAX, INT64_MAX],
 *   exact signed 128-bit dot-product accumulation.
 * All rounding is signed round-to-nearest, ties-to-even. No saturation.
 */
typedef struct ri_profile {
    int32_t version;
    int32_t amp_frac_bits;
    int32_t weight_frac_bits;
    int32_t threshold_num;
    int32_t threshold_den;
    int32_t minimum;
    int32_t warmup_ms;
} ri_profile;

enum ri_status {
    RI_OK = 0,
    RI_BAD_ARGUMENT = 1,
    RI_ACCUMULATOR_OVERFLOW = 2,
    RI_AMPLITUDE_OVERFLOW = 3,
    RI_ALLOCATION_ERROR = 4,
    RI_BACKEND_ERROR = 5,
    RI_INVALID_STATE = 6
};

enum ri_field {
    RI_PHASE = 0,
    RI_OUTPUT = 1,
    RI_STREAK = 2,
    RI_FIRST_MS = 3,
    RI_EPISODES = 4,
    RI_DURATION_MS = 5,
    RI_MAX_AMP = 6,
    RI_FIELD_COUNT = 7
};

/* Split field indices for profile v2 (int64 state64[3] + int32 state32[4]). */
enum ri_field64_v2 {
    RI_V2_PHASE = 0,
    RI_V2_OUTPUT = 1,
    RI_V2_MAX_AMP = 2,
    RI_V2_FIELD64_COUNT = 3
};

enum ri_field32_v2 {
    RI_V2_STREAK = 0,
    RI_V2_FIRST_MS = 1,
    RI_V2_EPISODES = 2,
    RI_V2_DURATION_MS = 3,
    RI_V2_FIELD32_COUNT = 4
};

RI_API int32_t ri_abi_version(void);
RI_API const char* ri_backend(void); /* "cpu" or "cuda" */
RI_API const char* ri_last_error(void); /* thread-local; do not free */

/* --- Profile v1 (int32 amplitudes/weights/phase) --- */
RI_API int32_t ri_create(int32_t nodes, int64_t edges,
    const int64_t* row, const int32_t* pre, const int32_t* weight,
    int32_t stimulus, int32_t patients, int32_t channels,
    const ri_profile* profile, void** handle);

RI_API int32_t ri_run(void* handle, int32_t steps, const int32_t* drive,
    const uint8_t* enabled_lanes, int32_t* completed_steps);

/* Layout: state[7, nodes, channels] in ri_field order. */
RI_API int32_t ri_export_patient(void* handle, int32_t patient,
    int64_t* ticks, int32_t* state, int64_t state_count);
/* Channel-first layout: state[7, channels, nodes] in ri_field order. */
RI_API int32_t ri_export_patient_cf(void* handle, int32_t patient,
    int64_t* ticks, int32_t* state, int64_t state_count);
RI_API int32_t ri_import_patient(void* handle, int32_t patient,
    const int64_t* ticks, const int32_t* state, int64_t state_count);

/* --- Profile v2 (int64 amplitudes/weights/phase, int128 dot-product) --- */
RI_API int32_t ri_create_v2(int32_t nodes, int64_t edges,
    const int64_t* row, const int32_t* pre, const int64_t* weight,
    int32_t stimulus, int32_t patients, int32_t channels,
    const ri_profile* profile, void** handle);

RI_API int32_t ri_run_v2(void* handle, int32_t steps, const int64_t* drive,
    const uint8_t* enabled_lanes, int32_t* completed_steps);

/* Layout: state64[3, nodes, channels], state32[4, nodes, channels]. */
RI_API int32_t ri_export_patient_v2(void* handle, int32_t patient,
    int64_t* ticks, int64_t* state64, int64_t count64,
    int32_t* state32, int64_t count32);
/* Channel-first layout: state64[3, channels, nodes], state32[4, channels, nodes]. */
RI_API int32_t ri_export_patient_cf_v2(void* handle, int32_t patient,
    int64_t* ticks, int64_t* state64, int64_t count64,
    int32_t* state32, int64_t count32);
RI_API int32_t ri_import_patient_v2(void* handle, int32_t patient,
    const int64_t* ticks, const int64_t* state64, int64_t count64,
    const int32_t* state32, int64_t count32);

/* Shared handle controls. */
RI_API int32_t ri_set_threads(void* handle, int32_t threads);
RI_API int32_t ri_destroy(void* handle); /* NULL is accepted */

/* Small arithmetic probe for boundary tests; denominator must be positive. */
RI_API int32_t ri_round_even(int64_t numerator, int64_t denominator, int64_t* result);

#ifdef __cplusplus
}
static_assert(sizeof(ri_profile) == 28, "ri_profile ABI size changed");
#endif

#endif
