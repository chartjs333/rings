# RINGS Multi-Patient CUDA GPU Engine (`eeg_gpu_multi`)

Native CUDA C++17 (`sm_86`, strict IEEE-754 non-FMA `--fmad=false`) multi-patient simulator for the FlyWire v783 whole-brain connectome (`138,639` neurons, `15,091,983` directed edges) running up to **32 simultaneous 28-channel EEG patients** (`896` channels) on a single shared graph inside **8 GB VRAM** (tested on NVIDIA GeForce RTX 3070 Laptop GPU).

Preserves 100% bitwise equivalence with the untouched Java CPU reference engines (`eeg2_java/RingsCpu` and `eeg_multi/MultiPatientMain -XX:-UseFMA`):
- Strict IEEE-754 `float64` (`double`), `--fmad=false` + explicit `__dadd_rn` / `__dsub_rn` / `__dmul_rn`.
- Original strictly ascending incoming CSR summation order (`pre[e]` ascending).
- Full phase history, negative inputs, subthreshold propagation, 1 ms synaptic delay, exit rule `(|phase| <= pi/2 && u > 0) ? u : 0.0`, 5 consecutive ms `> 0.001` qualification, and all extended metrics (`first_ms`, `episodes`, `duration_ms`, `max_amp`).

---

## Architecture & Implemented Optimizations

1. **Strict IEEE-754 Upper Bounds (`verify_patient_bounds`)**:
   - Multi-threaded host fixed-point directed-rounding upper-bound solver (`add_up` / `mul_up`) per patient & channel (`~0.12–0.15 s/patient`), narrowing candidate neurons from `138,639` down to typically `~10–150` verified candidates (`< 0.1%` of the connectome).
2. **Compact Lossless Edge Representation (`224,361` unique `float64` weights)**:
   - Frequency-sorted 18-bit weight dictionary (`globalDict`: `1.79 MB`, resident in the 4 MB L2 cache) + contiguous degree-descending compact CSR (`sortedRow`, `sortedPre`, `sortedWidLo` uint16, `sortedWidHi2` 2-bit packed = `96.7 MB`), plus outgoing CSR topology (`outRow` + `outDst` = `61 MB`) without duplicate weights. Total shared graph VRAM: **`151.4 MB`** (or **`241.9 MB`** with adaptive `hotCsr` buffers).
3. **Slab-Major Warp-Across-32-Lanes Dense Kernel (`csr_slab`) + Dynamic Per-Channel Slab Compaction**:
   - Channels across all patients in a wave are clustered by positive-drive density (`cluster_lanes`) and packed into `[numSlabs][N][32]` slabs with independent per-slab double-buffer parity.
   - `dense_step_csr_slab_kernel<1>` uses 60 registers/thread, 0 local-memory spills, 512 threads/block (32 warps/SM, 67% occupancy), 17.3 KB SMEM active bitset, uniform `globalDict[wid]` broadcast across 32 lanes, and 100% coalesced 256-byte state loads.
   - Completed channels immediately free their slots, and `compact_slab_slots_kernel` packs remaining active channels into full 32-lane slabs in ~0.15 ms, dropping empty tail slabs (**90–97% warp utilization** across `B = 8..32`).
   - An optional 4-byte `PackedTile` push kernel (`--kernel packed_tile`) is retained for A/B benchmarking.
4. **Adaptive GPU `hotCsr` Projection**:
   - Tracks active source unions over 64-step windows on GPU (`prepare_active_slabs_kernel` + `hot_count_csr_kernel` + `hot_compact_csr_kernel`), dynamically switching to a compacted hot edge subset when active source coverage `< 72%` and bypassing rebuilds cleanly otherwise.
5. **Exact-Order Sparse Mode & O(1) Zero-Step Skipping**:
   - `silent_skip_kernel` fast-forwards silent intervals in O(1) per tick without touching the graph (`~57–67%` of all real-EEG channel-steps skipped).
   - `bulk_sleep_nodes_kernel` puts awake non-stimulus neurons to sleep lazily on zero-output steps.
   - `sparse_burst_kernel` runs up to 32 consecutive sparse steps per launch in exact ascending `pre[e]` order using a 17 KB SMEM active bitset.
6. **WDDM-TDR-Safe CUDA Graphs**:
   - Captures multi-step dense bursts (`prepare` → `finalize` → chunked `<= 8`-slab `dense_step` → `advance`) into instantiated `cudaGraphExec_t`, dynamically capping slab-steps per submission (`<= 16`) to eliminate Windows WDDM launch overhead while staying safely under Windows' 2-second TDR limit even at `B = 32` under thermal clock throttling.
7. **In-VRAM Extended Metrics Collection**:
   - Collects `qualified`, `streak`, `first_ms`, `episodes`, `duration_ms`, and `max_amp` directly in VRAM on the verified candidate subset (`< 1 MB` VRAM, ~0% compute overhead).
8. **Immediate Saving, Low-Overhead Async Checkpoints & Thermal Watchdog**:
   - **Immediate atomic per-patient saving**: writes `.responses.bin` (`RINGSEGR`) and `.summary.json` atomically the instant all 28 channels of a patient complete.
   - **Async pinned checkpointing (`RINGSCHK` v2)**: snapshots VRAM → pinned host RAM over a dedicated non-blocking CUDA copy stream (`cudaStreamNonBlocking`) + CUDA events, serializes in a background C++ thread, atomically publishes `gen_XXXXXX/COMPLETE`, rotates strictly `<= 2` valid generations (`--checkpoint-keep 2`), and auto-resumes transparently from both GPU rotated generations and standalone Java CPU checkpoints.
   - **NVML Thermal Watchdog & Pacing**: polls GPU temp/power/clocks/VRAM via `nvml.dll` every 500 ms + Windows CPU utilization (`GetSystemTimes`) + optional `--cpu-temp-file`. Immediately parks the GPU at 0% on overheat regardless of disk I/O speed and resumes cleanly on hysteresis cooldown. Supports hardware NVML power/clock caps (`--gpu-power-limit-w`, `--gpu-max-clock-mhz`, requires Administrator PowerShell) and non-admin user-space `--gpu-duty-pct` / `--gpu-target-temp` pacing.

---

## Build & Usage

All build artifacts, temporary files, checkpoints, and outputs should be kept on `D:` when `C:` disk space is constrained.

```powershell
# 1. Build native CUDA binary (auto-invoked by run_gpu.py if missing or updated)
.\eeg_gpu_multi\build_gpu.ps1 -OutDir D:\rings-multi-patient-study\gpu_build -TempDir D:\rings-multi-patient-study\tmp

# 2. Run on a cohort manifest (streams EEG in RAM via RINGSMDV stdin; zero temp EEG files on disk)
python eeg_gpu_multi\run_gpu.py `
  --manifest <PATH_TO_COHORT_MANIFEST> `
  --out-dir D:\rings-multi-patient-study\gpu_out `
  --batch-size 8 --wave-size 8 `
  --checkpoint-every-sec 300 --checkpoint-keep 2 `
  --gpu-pause-temp 80 --gpu-resume-temp 70

# 3. Verify bitwise exactness vs untouched Java CPU references
python eeg_gpu_multi\verify_gpu.py `
  --manifest <PATH_TO_COHORT_MANIFEST> `
  --work-dir D:\rings-multi-patient-study\gpu_verify `
  --num-patients 4 --short-ms 120 --map-ms 1000 --threads 8

# 4. Run unit tests
python -m unittest discover -s eeg_gpu_multi\tests -v
```

### Safe Pause, Resume & Thermal Controls
- **Graceful stop / Ctrl+C**: finishes the current short GPU burst, flushes an exact `RINGSCHK` v2 checkpoint, and exits with code `42`. Re-running the same command resumes automatically.
- **Pause file**: create `<out-dir>/PAUSE` to park the GPU at 0% with an exact checkpoint (`--pause-mode wait` pauses until removed; `--pause-mode exit` checkpoints and exits with code `42`).
- **Thermal controls**:
  - `--gpu-pause-temp 80 --gpu-resume-temp 70` (hysteresis GPU watchdog; on laptops with a 77 °C firmware target, `--gpu-target-temp 74` or `--gpu-pause-temp 76 --gpu-resume-temp 68` helps stay above firmware slowdown clocks).
  - `--gpu-power-limit-w <W>` / `--gpu-max-clock-mhz <MHz>` (hardware NVML limits, automatically restored on exit; requires Administrator PowerShell on Windows).
  - `--gpu-duty-pct <10..100>` / `--gpu-target-temp <C>` (user-space pacing, works without Administrator privileges).
  - `--cpu-temp-file <path>` (optional external CPU temperature file in °C; when unavailable under non-admin Windows without LHM/ACPI, CPU utilization % is still tracked and sensor availability is reported honestly).

---

## Bitwise & Exactness Verification Summary (Real FlyWire v783)

Verified via `verify_gpu.py` against untouched `eeg2_java/RingsCpu` + `eeg_multi/MultiPatientMain -XX:-UseFMA` on 4 diverse real EEG recordings:

| Check | Scope | Result |
|---|---|---|
| `gpu_csr_k1_allopt` (120 ms) | 13,440 step-channels FNV-1a phase+amp hashes, maps, metrics | **0 hash diffs, 0 map diffs, exact metrics** |
| `gpu_csr_k2_allopt` (120 ms) | 13,440 step-channels FNV-1a phase+amp hashes, maps, metrics | **0 hash diffs, 0 map diffs, exact metrics** |
| `gpu_csr_dense_only` (120 ms) | 13,440 step-channels (sparse/zero-skip/hotCsr OFF) | **0 hash diffs, 0 map diffs, exact metrics** |
| `gpu_packed_tile` (120 ms) | 13,440 step-channels (4-byte packed-tile push) | **0 hash diffs, 0 map diffs, exact metrics** |
| Full 1000 ms maps + CUDA Graphs | 15,527,568 response flags + all extended metrics | **0 / 15,527,568 diffs, 100% exact metrics** |
| Patient independence | Mutating patient 0 in simultaneous batch | **0 diffs on unaffected patients 1..3** |
| GPU → GPU async checkpoint/resume | Mid-run stop at 500 ms → auto-resume to 1000 ms | **0 map diffs, 100% exact metrics** |
| CPU → GPU cross-resume | Java CPU checkpoint at 500 ms → GPU resume to 1000 ms | **0 map diffs, 100% exact metrics** |
| Synthetic unit suite (`test_gpu_engine.py`) | Bitwise exactness, 2-gen rotation, thermal watchdog pause/resume | **3 / 3 PASS** |

---

## Benchmark Summary (RTX 3070 Laptop GPU 8 GB vs 16-Thread Intel Core i9 CPU)

> **Laptop Thermal Note**: On this RTX 3070 Laptop GPU (`sm_86`, 40 SMs, 80 FP64 units), NVIDIA firmware sets `GPU Target Temp = 77 °C`. Under short/boost loads (`73–130 W`, `1200–1890 MHz`) the kernel executes at `6.2–10.0 ms/slab-step`; under sustained continuous load at `76–79 °C` firmware `SwThermalSlowdown` caps power to **`53–55 W`** (`~460–750 MHz`, `~20–25 ms/slab-step`), while keeping the laptop far cooler than the 16-thread CPU baseline (~100 °C). Every row below records exact GPU temperature, power, VRAM, and clock-invariant dense slab count.

### 1. Direct Apples-to-Apples Scaling vs CPU Baseline (`250 ms` real EEG, same ordering as `fair_fast_results.json`)

| Engine / Config | Batch `B` | Throughput (`pat-s/s`) | Speedup vs 16T CPU | Dense Slabs / Pat | Peak VRAM / RAM | Thermal / Power |
|---|---:|---:|---:|---:|---:|---|
| CPU Java 4T `sequential` | 1 | `0.0382` | 0.57× | — | ~507 MB RAM | CPU heavy |
| CPU Java 8T `sequential` | 1 | `0.0537` | 0.81× | — | ~507 MB RAM | CPU heavy |
| **CPU Java 16T `sequential` (8 pats)** | **1** | **`0.0666`** | **1.00×** | — | ~507 MB RAM | **CPU ~100 °C** |
| **CPU Java 16T `sequential` (16 pats)** | **1** | **`0.0609`** | **1.00×** | — | ~507 MB RAM | **CPU ~100 °C** |
| GPU `csr_slab` K=1 (8 pats) | 1 | `0.2123` | **3.19×** | 135.0 | 1,526 MB | 78 °C / 102 W, CPU 24% |
| GPU `csr_slab` K=1 (8 pats) | 2 | `0.1888` | **2.83×** | 115.0 | 1,658 MB | 80 °C / 78 W, CPU 26% |
| GPU `csr_slab` K=1 (8 pats) | 4 | `0.2047` | **3.07×** | 103.0 | 1,904 MB | 78 °C / 73 W, CPU 22% |
| **GPU `csr_slab` K=1 (8 pats)** | **8** | **`0.2345`** | **3.52×** | **94.0** | **2,264 MB** | **79 °C / 76 W, CPU 22%** |
| GPU `csr_slab` K=1 (16 pats) | 16 | `0.1449` | **2.38×** (vs 16p CPU) | 77.5 | 3,102 MB | 70 °C / 52 W, CPU 25% |
| GPU `csr_slab` K=1 (32 pats, 896 ch) | 32 | `0.1275` | **2.09×** | **71.2** (-47.3%!) | **4,786 MB** | 76 °C / 53 W, CPU 28% |

### 2. Optimization Ablations (`B = 8`, `250 ms` real EEG, steady 52–55 W laptop envelope)

| Configuration | Throughput (`pat-s/s`) | Sim Time | Dense Slab-Steps | Peak VRAM | Notes |
|---|---:|---:|---:|---:|---|
| `csr_slab` K=2 + CUDA Graphs + all opt | **`0.1267`** | 14.64 s | 688 | 2,264 MB | Fastest at B=8 steady 53 W |
| `csr_slab` K=1 + CUDA Graphs + all opt | `0.1211` | 15.45 s | 688 | 2,264 MB | Default (lower register pressure, 67% occ.) |
| `csr_slab` K=1 (`--no-cuda-graphs`) | `0.1021` | 18.50 s | 688 | 2,264 MB | **-15.7%** slower without CUDA Graphs |
| `csr_slab` K=1 (`--no-sparse`) | `0.0591` | 32.64 s | 748 (+8.7%) | 2,174 MB | Extra dense steps + thermal hit |
| `csr_slab` K=1 (`--no-zero-skip`) | `0.0538` | 35.94 s | **1,727 (+151%)** | 2,264 MB | **2.25× slower** without zero-skip |
| `packed_tile` push (4-byte tiles) | `0.0514` | 37.81 s | 688 | 2,336 MB | **2.46× slower** than `csr_slab` |

### 3. Async Checkpoint Overhead & Controlled Continuous 1-Minute Benchmark

- **Async Pinned Checkpoint Benchmark** (`B = 8`, 4 full checkpoints at aggressive 12 s stress interval = `~2.2 GB` written):
  - Total GPU→Pinned Host D2H copy time: **`0.384 s`** (**`0.096 s` / checkpoint**).
  - Background disk write time (overlapped): `9.79 s`.
  - Strict rotation verified: only `['gen_000003', 'gen_000004']` (`<= 2` generations) remained on `D:`.
  - Projected overhead at **300 s default interval**: **`0.032%` D2H** (~`0.3%` including rare compaction sync — well below the 1–2% target).
- **Controlled Continuous ~1-Minute Benchmark** (`B = 8 × 1000 ms`, `69.77 s` wall / `68.40 s` sim):
  - Sustained throughput: **`0.1147 pat-s/s`** (**1.79× faster** than the 60 s CPU baseline `0.0641 pat-s/s` at 100 °C).
  - Thermal telemetry: GPU **`74.5 °C` avg / `76.0 °C` max**, **`53.6 W` avg / `55.2 W` max**, CPU **`36.9%` avg**, VRAM **`2,264 MB`**, `0` thermal pauses.
  - Immediate saving: **8 / 8** `.responses.bin` + `.summary.json` written atomically as each patient completed; **2** periodic async checkpoints completed (`0.191 s` total D2H = **0.27%** overhead) and cleaned up automatically upon completion.
