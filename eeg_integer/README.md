# RINGS integer CPU/CUDA engine and patient checkpoint reduce/apply

Separate implementation based on `eeg-multi-gpu-opt@d133790`, in branch
`eeg-multi-int-delta`. Existing `eeg_multi/`, `eeg2_java/`, `midi2/` and
`eeg_gpu_multi/` are unchanged.

**Status:** native CPU and CUDA (`sm_86`) backends are compiled and verified on
Windows (MSVC 2019 / CUDA 12.8 / RTX 3070 Laptop GPU 8 GiB). All **92/92**
unit and integration tests pass (including `NativeCudaTests` for both profiles
`rings-int32-phase-v1` and `rings-int64-phase-v2`, multi-step post-overflow
continuation on the same GPU handle, and ongoing-pause checkpoint servicing),
together with real FlyWire v783 `CPU == CUDA`, `CPU ↔ GPU` cross-backend
resume, 4×1000 ms and full 60 s (60,000 ms) comparisons against FP64, bounded
GPU burst latency (`--chunk-steps` auto ≈ 0.16–0.33 s/call at `B=8`), batch
scaling, and alternating checkpoint ON/OFF overhead measurements.

## Two profiles: `int64` (default `v2`) and `int32` (`v1`)

Real FlyWire v783 diagnostics identified two exact root causes of small timing
and duration discrepancies in `rings-int32-phase-v1` (`Q24` / 32-bit phase):

1. **Amplitude quantization floor:** at `amp_frac_bits=24` (`1 ULP = 5.96e-8`),
   values in `(0.001, 0.0010000169)` round down below the `0.001` threshold.
   Because cohort peak `|drive|` reaches `67.70`, `int32` (`max = 128` at Q24)
   cannot safely raise `amp_frac_bits` above 24 without overflowing.
2. **Coarse 32-bit phase resolution:** with `PHASE_MODULUS = 100 * 2^24`
   (`1 quantum = 3.75e-9 rad`), any `|u| < 1.87e-6` rounds phase increments to
   zero, leaving silent-drift neurons stuck on the exact `+PHASE_QUARTER`
   boundary where FP64 closes the gate.

`eeg_integer.run` and `eeg_integer.benchmark` therefore default to
**`--profile int64` (`rings-int64-phase-v2`)**:

- `int64` amplitudes (`--amp-frac-bits 48`, range `±32,768`, `1 ULP = 3.55e-15`),
- `int64` weights (`--weight-frac-bits 54`, `1 ULP = 5.55e-17`) with exact
  signed **128-bit** dot-product accumulation and pre-run absolute-weight proof,
- `int64` phase (`PHASE_MODULUS_64 = 100 * 2^52`, exact 100-tick zero period,
  `PHASE_GAIN_64 = 4697424805251201962`, shift `amp_frac_bits + 16`,
  `1 quantum = 1.40e-17 rad`),
- zero floating-point instructions inside simulation ticks, exact single-RNE
  coupling, strict rational threshold, and atomic overflow rollback.

`--profile int32` (`rings-int32-phase-v1`, defaults `24/24`) remains fully
supported and tested. Both profiles share the same slab-major CUDA engine
(per-slab active-source bitset, 32-edge warp-ballot CSR filter, 2-slab edge
reuse, single-buffer in-place phase commit, per-slab `streak_bits`, multi-step
bursts) and non-blocking background DeltaReduce checkpointing.

## Two execution modes

The same program uses `--backend cpu` or `--backend cuda` (`gpu` is an alias).
The native implementations share their arithmetic specification and C ABI.
Both use one immutable CSR graph for all patients in a batch. CPU can use
OpenMP with `--threads`; CUDA keeps graph/state in device memory. There is no
automatic fallback from CUDA to CPU that could disguise a failed GPU test.

Checkpoints have the same schema in both modes. Restart the same command with
the other backend to resume on that backend. Backend and thread count are not
part of the mathematical run identity; graph, input, numerical profile and
scoring/preprocessing configuration are.

### Optional human regional graph

FlyWire remains the default. To run the same 28 independent EEG channels on
a regional graph, prepare it once from the repository root with
`python -m rings_fly import-human --hcp82 --out .runtime/human82` after
`python -m pip install -e .`. In either `eeg_integer.run` or `eeg_integer.benchmark`,
replace the FlyWire graph argument with
`--brain human --graph .runtime/human82 --stimulus-region L_precentral`.
Use a separate output directory. The explicit region overrides any legacy
`stimulus_flywire_id` in the cohort manifest.

Each node represents one region. The drive is a model input at the named
region, with no EEG source localization. Regional metrics use string
`region_id` and the summary includes the ordered region labels. See the
[regional graph guide](../docs/HUMAN_RU.md) for matrix inputs, sources,
limitations and CPU verification. The original FlyWire verification
figures above apply to FlyWire only.

### Windows build

From the repository root, with the existing Python environment:

```powershell
pwsh -NoProfile -File .\eeg_integer\build.ps1 -Backend both `
  -BuildDir D:\rings-multi-patient-study\integer_build `
  -Python C:\rings-eeg\.venv\Scripts\python.exe
```

The script loads the x64 MSVC environment and builds CPU and `sm_86` CUDA DLLs.
Build products and temporary files go to the requested build directory on D:.
To rebuild from an existing x64 Developer PowerShell:

```powershell
C:\rings-eeg\.venv\Scripts\python.exe -m eeg_integer.build `
  --backend both --build-dir D:\rings-multi-patient-study\integer_build --force
```

Linux CPU build requires a C++17 compiler with OpenMP and NumPy:

```bash
python -m eeg_integer.build --backend cpu
```

Linux products default to `.runtime/integer_build/`. Real `.set` preprocessing
also uses the existing SciPy-based `eeg_multi.run_multi` preparation function.

### Run a short real recording

The CPU sensor file below must be supplied by a **live hardware temperature
reader**, refreshed more frequently than once every five seconds. A constant
dummy value is not a temperature measurement.

```powershell
$py = "C:\rings-eeg\.venv\Scripts\python.exe"
& $py -m eeg_integer.run `
  --backend cpu --threads 4 --batch-size 1 --limit 1 --window-ms 1000 `
  --manifest D:\rings-multi-patient-study\audit\manifest.json `
  --graph .\.runtime\java_graph\graph.bin `
  --out-dir D:\rings-multi-patient-study\integer_cpu_short `
  --cpu-temp-file D:\rings-multi-patient-study\cpu_temp.json
```

Use `--backend cuda` and another output directory for a fresh GPU comparison.
To **resume** an interrupted CPU run on CUDA, keep the same output directory
and all numerical/input options, and change only `--backend cuda`.

The default cohort limit is one patient. `--limit 0` explicitly selects the
whole manifest. Do not start the full cohort until the target-machine checks
in [REVIEW.md](REVIEW.md) have passed. `--fresh` requires unused output and
checkpoint directories; auto-resume is on otherwise.

## Exact integer specification

This is a **new numerical model**, not an integer emulation of IEEE-754 binary64.
Do not expect the old float64 phase hashes, response maps or maximum amplitudes
to remain identical. Quantization and phase rounding can change gate decisions.
Existing `RINGSCHK` v2 double checkpoints are deliberately not imported.

For `--profile int32` (`rings-int32-phase-v1`), defaults are
`--amp-frac-bits 24 --weight-frac-bits 24` (symmetric signed int32 range
`[-2147483647,2147483647]`, `1 ULP ≈ 5.96e-8`, max amplitude `< 128`). For the
default `--profile int64` (`rings-int64-phase-v2`), defaults are
`--amp-frac-bits 48 --weight-frac-bits 54` (symmetric signed int64 range,
`1 ULP ≈ 3.55e-15`, max amplitude `< 32,768`, 128-bit signed dot-product
accumulator, 64-bit phase `100 * 2^52`). In both profiles, a real value is
encoded as `RNE(value * 2^bits)`, where RNE means nearest, ties to even.
Out-of-range and nonfinite inputs are rejected, never wrapped, clipped, or
silently rescaled. A different scale or profile requires a different output
directory.

For each neuron/channel and each 1 ms tick:

```text
S = sum(W[e] * previous_output[pre[e]])                # exact signed int64
U = external_drive + RNE(S / (5 * 2^(weight_bits-1))) # coupling 0.4
P = wrap(P + 16777216
           + RNE(U * 1093704441 / 2^(amp_bits+12)))
output = U if U > 0 and abs(P) <= 419430400 else 0
```

External drive is added only at the stimulus node. `wrap` gives a centered
phase in `[-838860800,838860800)`, with full turn `1677721600`. Baseline 10 Hz
is exactly one turn per 100 ticks. The input coefficient is an explicitly
specified rational approximation of the radian conversion. It is not exact
real-number pi arithmetic.

All edges read **previous** output, preserving the one-tick propagation delay.
Negative inputs still change phase. Positive values below the response
threshold still propagate when representable; values below the quantization
resolution can round to zero. A zero-output channel still advances every
phase. Its empty previous output allows skipping the CSR walk exactly.

Graph loading proves `sum(abs(W_row)) * INT32_MAX <= INT64_MAX` for every
row, including all possible partial sums. Overflow of the resulting amplitude
rejects the entire failing tick across the batch. Prior successful ticks remain
exportable. The implementation uses separate compute and commit phases.

The response threshold is an exact rational, default `1/1000`, with strict `>`.
Five consecutive scored ticks qualify by default. `first_ms` is the tick where
the streak first qualifies, matching the existing scorer convention. The
complete resumable state includes phase, previous output, streak, first_ms,
episodes, qualified duration, maximum amplitude, and each channel's clock.
Qualification is derived as `episodes > 0`.

Floating point remains at EEG loading/resampling, initial graph/input
quantization, temperature telemetry and presentation/export boundaries.
**The neural step, phase gate and metric updates use integer arithmetic.**

## Patient-level DeltaReduce adaptation

The relevant ideas were checked against
[`chartjs333/delta@5b75bc5`](https://github.com/chartjs333/delta/tree/5b75bc562f83fd99125ae79d76a6527ef7c716aa):
canonical numerical identity, a specified parent checkpoint, exact shard
coverage, deterministic reduce, checked apply, replay handling and durable
checkpoint installation. Delta's optimizer/gradient averaging is not a RINGS
state update and is not copied.

The implemented flow is:

1. Capture a consistent state for one patient at a completed neural tick.
2. Bind it to patient, graph, complete prepared EEG, profile/configuration and
   the previous checkpoint hash/revision.
3. Make delta shards for **disjoint channels of that patient**. Sparse changes
   use int64 differences of int32 fields. A dense replacement is used when
   sparse index/difference pairs would be larger.
4. Require the exact expected channel set, with no gaps or overlaps. Verify
   identity, parent, schema, payload checksum and monotonic channel clocks.
5. Apply checked additions/replacements, compute the canonical state hash,
   and atomically install the resulting patient checkpoint.
6. On restart, import that full applied state into either native backend.

The runner actually calls `make_delta → reduce_deltas` before queuing each
post-baseline checkpoint, and checks that reduction reconstructs the captured
state. The store applies an immediate-parent compare-and-set. Reapplying an
already-current commit is a no-op. Duplicate shards within a reduction are
rejected instead of being counted twice.

Patients are never averaged together and the FlyWire graph is never trained or
modified. Sequential time intervals of one channel form a parent chain;
nonlinear dynamics do not allow independently computing time intervals and
adding their outputs. The API permits independent channel workers, but this
branch does not introduce a network worker service, Byzantine quorum or
distributed consensus system. A checksum proves integrity, not scientific
correctness of a worker's computation.

### Durable storage and scheduling

Default checkpoint interval is **300 seconds of wall time**, not EEG time.
There is no disk write for each neural step. On CUDA, a separate copy stream,
events and pinned RAM capture a consistent snapshot; compute waits only for
the D2H snapshot, then disk writing can overlap later computation.

One background disk writer is admitted across the whole batch. Per-patient
queues are bounded and cannot discard a required parent revision. Snapshot
copies have independent RAM ownership. Errors are propagated to the runner.

Each generation is logically complete: checksummed manifest plus immutable
channel-state blocks. Unchanged blocks can be hardlinked from the preceding
generation; changed blocks are written fully. **Sparse deltas currently reduce
state in RAM; they are not an on-disk incremental log.** Hardlinks save space
for unchanged blocks but do not provide independent physical copies of those
bytes. There is no dependency on an older generation's manifest/delta chain.

Files are flushed, the prepared generation is read back and checked, then the
directory is atomically installed on the same filesystem. Only the two latest
valid generations are kept. Recovery ignores incomplete staging, falls back
from a corrupt latest generation, and fails explicitly if no valid generation
survives. `CURRENT.json` is a hint, not a single point of recovery failure.

Newly finished patients are saved immediately as `responses.bin` (RINGSEGR),
`metrics.npz`, `summary.json` and a checksum-verified `COMPLETE.json`.
Result directories use opaque patient keys; individual data remain local.
Metrics NPZ stores exact integer amplitudes and responder indices. Multiply
`max_amp` by the reported amplitude unit to obtain its real-valued magnitude.
Completed-patient checkpoint directories are removed by default to limit disk
usage; `--keep-completed-checkpoints` retains them.

Two raw state generations for 32 patients at 138,639 nodes and 28 channels take
about 6.48 GiB before metadata; unchanged hardlinks can lower this. Another
generation must fit while it is being committed. These figures are storage
calculations, not measured GPU memory usage. No 1–2% checkpoint-overhead claim
is made; use the benchmark utility to measure it on the target disk.

### Safe stopping and thermal control

Create `<out-dir>/PAUSE` to pause and remove it to resume, or use
`--pause-mode exit` to checkpoint and exit with code 42. `.STOP`, Ctrl+C, and
`--stop-after-steps N` also preserve resumable state. Remove a `.STOP` file
before restarting if computation should continue.

The independent watchdog polls every 0.5 seconds and gates the next bounded
launch before any checkpoint I/O wait. It cannot preempt an already executing
CUDA kernel. Default GPU hysteresis is 76/68 °C; CPU is 88/76 °C. These are
configurable policies, not claims about universal safe hardware temperatures.

CPU telemetry comes from `--cpu-temp-file`, either a numeric Celsius value
with fresh file mtime, or JSON `{"degreesC":73,"timestamp":<Unix seconds>}`.
Stale/missing/invalid required sensor data pause computation. CPU utilization
is never used as a substitute for temperature. For short synthetic tests only,
`--allow-missing-cpu-sensor` explicitly permits running without CPU protection.

`--gpu-power-limit-w N` uses NVML and checks the requested setting. Unsupported
or permission-denied controls fail explicitly; no driver restriction is
bypassed. It changes the device setting only when explicitly requested. The
requested cap is not automatically restored on exit.

## Verification and performance boundaries

```powershell
# Portable CPU arithmetic, checkpoint, runner and watchdog tests:
& $py -m unittest discover -s eeg_integer/tests -v

# On the RTX 3070 machine after building both libraries; CUDA errors must fail:
$env:RINGS_INTEGER_TEST_CUDA = "1"
& $py -m unittest eeg_integer.tests.test_native.NativeCudaTests -v
```

The CUDA test compares **all seven fields and all clocks**, then imports CPU
snapshots into CUDA and CUDA snapshots into CPU before continuing both runs.
CPU tests also compare with an independent Python integer oracle, exercise
negative/subthreshold signals and gate boundaries, and verify an overflowing
tick leaves every patient's previous state intact.

Use `python -m eeg_integer.compare_results --help` to compare real integer
maps/metrics with existing FP64 results. It reports differences rather than
declaring an arbitrary tolerance scientifically acceptable. Old rounded JSON
amplitudes cannot prove FP64 bit equality, and old summaries may lack graph
identity. Phase-history validation requires state traces, not just final maps.

Use `python -m eeg_integer.benchmark --help` for controlled batch scaling and
checkpoint ON/OFF runs. Every batch size processes the same selected cohort.
Do not quote synthetic timings as real FlyWire throughput.

The initial backend uses dense CSR with exact empty-channel CSR skipping. The
old FP64 `hotCsr`, candidate upper bounds, sparse bursts, compact weight
dictionary and CUDA Graphs have **not** been transplanted into this profile.
FP64 pruning bounds cannot simply be reused after quantization. Integer
arithmetic alone therefore does not promise a speedup over the optimized FP64
engine. Performance, temperatures and long-trajectory map differences require
target-machine measurements before choosing a production backend.
