# RINGS Multi-Patient Engine (`eeg_multi`)

High-throughput Java CPU engine for simultaneous multi-patient 28-channel EEG processing on a single shared immutable FlyWire v783 connectome (`138,639` neurons, `15,091,983` directed edges), preserving exact IEEE-754 `float64` RINGS dynamics (`-XX:-UseFMA`, exact CSR incoming summation order, 1 ms propagation delay, subthreshold propagation, `threshold = 0.001`, 5 consecutive ms qualification).

## Architecture

- **`java/SharedFlyWireGraph.java`**: Loads `graph.bin` (`RINGSCSR`) once per JVM, builds 64-node-aligned 4-byte packed locality tiles (`PackedTile[]`) with frequency-sorted per-tile weight dictionaries, exact outgoing CSR for sparse bursts, single FlyWire ID mapping, and the shared mathematical upper bound `U1` (`computeUnitBound`) with precomputed upward-rounded edge sums (`u1PosUp`, `u1AbsUp`, `onePosUp`, `oneAbsUp`, `inDeg`) for O(N) strict IEEE-754 per-patient and per-channel upper-bound verification (`verifyChannelBound` / `verifyPatientBounds`, automatic fallback to full scoring if unverified).
- **`java/MultiPatientEngine.java`**: Implements three shared-graph execution strategies inside a single JVM:
  1. `sequential`: 1 patient at a time across `T` threads (baseline matching `eeg-cpu-opt`).
  2. `parallel_shared`: multiple concurrent independent patients sharing the immutable graph, partitioning `T` CPU threads across active patients.
  3. `batch_fused`: unified shared-edge batch kernel pooling all `28 * B` independent `(patient, channel)` lanes into cross-patient 32-lane SIMD super-slabs with activity clustering, dead-channel elimination, parallel sparse bursts, bulk sleep, O(1) silent-tick skipping, dynamic width compression (`32->28->...->4`), shared adaptive `hotTiles`, single `Phaser` barrier per dense step across the entire batch, and edge-fused multi-slab traversal (`fuseK = 1, 2, 4`) decoding each 4-byte packed edge and weight once across 32, 64, or 128 independent states.
- **`java/MultiKernel.java` & `java/MultiVectorKernels.java`**: Pure Java 21 scalar fallback plus zero-boxing AVX2 `SPECIES_256` flat & fused kernels (`pushFlat_{4..32}`, `pushFused2x32`, `pushFused4x32`, `evalNibblesVec`).
- **`java/PatientScorer.java`**: Race-free per-`(candidate, channel)` scoring with toggleable extended metrics (`first_ms`, `episodes`, `duration_ms`, `max_amp`) that never alter neural dynamics.
- **`java/CheckpointIO.java`**: Exact canonical `(origNode, origChannel)` binary checkpoints (`RINGSCHK` v2 with per-channel clocks `channelTick[28]`) with pre-write free-disk-space verification, supporting bit-exact periodic mid-recording checkpoints and cross-mode resume even when channels have independent clocks.
- **`java/LiveVizHub.java`**: Optional lock-free bounded-buffer HTTP streaming server for multi-brain live visualization without blocking compute threads or writing trajectories to disk.

## Reliability, Progress & Laptop Thermal Controls

- **Immediate atomic per-patient persistence**: The instant any patient finishes all 28 channels (in `sequential`, `parallel_shared`, or `batch_fused`), `<pid>.responses.bin` and `<pid>.summary.json` are written atomically (`.tmp -> replace`) and that patient's temporary `.ckpt.bin` is automatically deleted.
- **Periodic mid-recording checkpoints**: Enabled by default in `run_multi.py` (`--checkpoint-every-sec 120`, stored in `<out-dir>/_checkpoints/<pid>.ckpt.bin`, ~81 MB per active patient, verified for free disk space before each write).
- **Live unbuffered terminal progress**: Streams `[START]`, `[PROGRESS]` (every `--progress-every-sec 5` seconds: `min/avg/max ms`, `%`, active channels, elapsed, speed in `pat-s/s`, ETA, heap MB), `[CKPT]`, `[SAVED]`, `[PAUSED]`, and `[COOLDOWN]` directly to the terminal.
- **Automatic resume (ON by default)**: Re-running the same `run_multi.py` command skips strictly validated completed patients and prioritizes/resumes interrupted patients directly from compatible `RINGSCHK` v2 checkpoints (use `--no-resume` / `--fresh` to start over).
- **Safe pause for laptop cooling**:
  - **Sentinel file (`<out-dir>/PAUSE`, configurable via `--pause-file`)**:
    - `--pause-mode wait` (default): finishes current step (<1 s), flushes exact `RINGSCHK` v2 checkpoint, and parks all compute threads at `0% CPU` until `PAUSE` is deleted (resuming immediately in RAM).
    - `--pause-mode exit`: finishes current step (<1 s), flushes exact checkpoint, and exits cleanly with code `42` (zero incomplete `.responses.bin` files).
  - **`Ctrl+C` (SIGINT)**: Intercepted gracefully in both Python and Java to finish the current step, flush exact checkpoint(s), and exit cleanly.
  - **Automatic thermal cooldown**: `--cooldown-every-patients N`, `--cooldown-every-minutes M`, `--cooldown-seconds S` park the CPU at `0%` with countdown.

## Python Tools

- **`audit_cohort.py`**: Generic EEGLAB cohort integrity audit, table cross-check, and group-blind uniform continuous-window manifest builder.
- **`run_multi.py`**: Streams prepared 28-channel 1000 Hz EEG windows directly into Java over stdin (`RINGSMDV` binary protocol, zero intermediate float64 files on disk) with immediate save, periodic checkpointing, live progress, safe pause, thermal cooldown, and automatic resume.
- **`web_ui.py` + `web/` + `start_web_ui.ps1`**: Localhost-only (`127.0.0.1`) browser Control Panel with zero extra dependencies — lets non-programmers pick laptop-cooling presets, start/resume, pause at `0% CPU`, safely stop with checkpoint flush, monitor live progress and per-patient status, audit/import prior results (`import_results.py`), launch the 3D live player, and run group analysis (`analyze_groups.py`) without typing PowerShell commands.
- **`import_results.py`**: Cryptographically verifies (`RINGSEGR` header, window, threshold, `drive_sha256`, extended metrics) and optionally imports completed patient outputs from another results directory.
- **`benchmark_multi.py`**: Benchmarks `sequential`, `parallel_shared`, and `batch_fused` across batch sizes `1..93`, thread counts `4, 8, 16`, fusion widths, metric overhead, and live-viz overhead.
- **`verify_real.py`**: Verifies 0 response-flag differences and 0 bitwise phase/amplitude hash differences against `eeg2_java/RingsCpu` (`eeg-cpu-opt`) plus patient independence.
- **`analyze_groups.py`**: Patient-level group comparison (Fisher's exact test, Wilson/Newcombe 95% CIs, Benjamini-Hochberg FDR, 3D FlyWire coordinates, and EEG/EOG confounder audit).

## Live Multi-Brain 3D WebGL Player

The existing player (`eeg2/play.py`, `eeg2/player/index.html`, `eeg2/player/player.js`) retains full backward compatibility with `--recording <dir>` and adds `--live <URL>`:

```powershell
# 1. Start simulation with live visualization hub enabled:
python eeg_multi/run_multi.py --manifest <LOCAL_MANIFEST> --out-dir <OUT> --live-port 8765 ...

# 2. Open the extended 3D WebGL player in live multi-brain mode (1, 2, 4, or 8 brains, Wildtype vs Heterozygous preset, shared amplitude scale):
python eeg2/play.py --live http://127.0.0.1:8765 --graph .runtime/java_graph/graph.bin --coordinates .runtime/chaconne-coordinates.csv
```

## Testing

```powershell
python -m unittest discover -s eeg_multi/tests -v
```

## Privacy

Never commit raw EEG files (`.set`/`.fdt`), patient identifiers, clinical spreadsheets, cohort manifests, or individual patient results to Git. Store all local study data outside the repository.
