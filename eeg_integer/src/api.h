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
 * Arithmetic profile 1: phase modulus 100*2^24, baseline 2^24,
 * phase input RNE(U*1093704441 / 2^(amp_frac_bits+12)).
 * Amplitudes/weights use the symmetric range [-INT32_MAX, INT32_MAX].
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

RI_API int32_t ri_abi_version(void);
RI_API const char* ri_backend(void); /* "cpu" or "cuda" */
RI_API const char* ri_last_error(void); /* thread-local; do not free */

/* Copies immutable CSR into the handle. row has nodes+1 elements, pre and
 * weight have edges. State is private to each (patient, channel).
 * Every row must satisfy sum(abs(weight))*INT32_MAX <= INT64_MAX, checked
 * before allocation/launch; this proves all possible partial sums safe.
 * channels is 1..32, patients is 1..32. stimulus is an original node index.
 */
RI_API int32_t ri_create(int32_t nodes, int64_t edges,
    const int64_t* row, const int32_t* pre, const int32_t* weight,
    int32_t stimulus, int32_t patients, int32_t channels,
    const ri_profile* profile, void** handle);

/* drive is contiguous [steps, patients, channels], int32 already quantized.
 * enabled_lanes has patients*channels bytes in {0,1}; NULL means all enabled.
 * Every enabled lane advances its OWN clock by completed_steps. drive[t,p,c]
 * is the sample for that lane's pre-call tick[c]+t, not a global absolute tick.
 * A failing tick commits nothing for ANY lane. Prior completed ticks remain
 * consistent and exportable after arithmetic errors; completed_steps reports
 * exactly how many chunk indices were committed. Backend/device errors can
 * poison a handle; then only destroy is allowed.
 */
RI_API int32_t ri_run(void* handle, int32_t steps, const int32_t* drive,
    const uint8_t* enabled_lanes, int32_t* completed_steps);

/* Patient snapshot layout: state[7, nodes, channels] in ri_field order;
 * ticks[channels], signed int64. All channels need not have the same tick.
 * state_count must equal 7*nodes*channels (number of int32 values, not bytes).
 * Import validates the complete snapshot before modifying CPU/device state.
 * qualified is derived from episodes>0; it is not a separate state field.
 */
RI_API int32_t ri_export_patient(void* handle, int32_t patient,
    int64_t* ticks, int32_t* state, int64_t state_count);
RI_API int32_t ri_import_patient(void* handle, int32_t patient,
    const int64_t* ticks, const int32_t* state, int64_t state_count);

/* CPU: per-handle worker count for builds with OpenMP (1..1024). CUDA: validates
 * and accepts this setting as a no-op. Default CPU value follows OMP_NUM_THREADS.
 * A CPU build without OpenMP remains correct and runs on one worker.
 */
RI_API int32_t ri_set_threads(void* handle, int32_t threads);
RI_API int32_t ri_destroy(void* handle); /* NULL is accepted */

/* Small arithmetic probe for boundary tests; denominator must be positive. */
RI_API int32_t ri_round_even(int64_t numerator, int64_t denominator, int64_t* result);

#ifdef __cplusplus
}
static_assert(sizeof(ri_profile) == 28, "ri_profile ABI size changed");
#endif

#endif
