"""Run the integer RINGS model with --backend cpu or --backend cuda.

Checkpoints are patient-local reduce/apply commits, never averages of patients.
Use a distinct output directory from every float64 or different-profile run.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .build import DEFAULT_BUILD_DIR
from .checkpoint import (AsyncCheckpointWriter, Identity, PatientCheckpointStore,
                         PatientSnapshot, make_delta, reduce_deltas, snapshot_hash)
from .graph import Graph, load_graph
from .native import Engine
from .profile import FIELD_NAMES, I32_MAX, Profile, canonical_json, object_hash, quantize
from .results import atomic_write, bind_identity, completed, patient_key, write_result
from .thermal import ThermalWatchdog

REPO = Path(__file__).resolve().parents[1]
EXIT_PAUSED = 42


@dataclass
class Patient:
    identity: dict
    drive: np.ndarray
    result_dir: Path
    store: PatientCheckpointStore
    writer: AsyncCheckpointWriter
    base: PatientSnapshot | None
    last_capture: float
    done: bool = False
    checkpoint_count: int = 0
    periodic_checkpoint_count: int = 0


def snapshot_from_engine(engine: Engine, index: int, patient: Patient,
                         exported: tuple[np.ndarray, np.ndarray] | None = None) -> PatientSnapshot:
    ticks, state = exported if exported is not None else engine.export_patient(index)
    fields = {name: np.ascontiguousarray(state[i].T) for i, name in enumerate(FIELD_NAMES)}
    base = patient.base
    target = PatientSnapshot(patient.identity, 0 if base is None else base.revision + 1,
                             ticks, fields, None if base is None else snapshot_hash(base))
    if base is None:
        return target
    # Actual reduce->apply path. Each independent channel shard owns all neural
    # and scoring state for its channels; all patches bind the same checkpoint.
    patches = [make_delta(base, target, channels=range(c, min(c + 7, engine.channels)),
                          worker_id=f"channels-{c}") for c in range(0, engine.channels, 7)]
    reduced = reduce_deltas(base, patches)
    if snapshot_hash(reduced) != snapshot_hash(target):
        raise RuntimeError("reduced patient state does not match the captured state")
    return reduced


def _check_writers(patients: list[Patient]) -> bool:
    busy = False
    for patient in patients:
        patient.writer.raise_if_failed()
        busy |= patient.writer.busy
    return busy


def _close_writers(patients: list[Patient]) -> None:
    original_error = sys.exc_info()[0] is not None
    errors = []
    for patient in patients:
        try:
            patient.writer.close()
        except BaseException as exc:
            errors.append(exc)
    if errors:
        if original_error:
            print(f"[integer] additionally failed to finish {len(errors)} checkpoint writer(s): {errors[0]}",
                  file=sys.stderr, flush=True)
        else:
            raise RuntimeError(f"failed to finish {len(errors)} checkpoint writer(s)") from errors[0]


def _capture(engine: Engine, index: int, patients: list[Patient], *, force: bool,
             allow_failed_writers: bool = False) -> None:
    patient = patients[index]
    # Only one writer is admitted across the batch. At most one extra generation
    # consumes disk space while two retained generations are still present.
    if force:
        for p in patients:
            if not (allow_failed_writers and p.writer.error is not None):
                p.writer.flush()
    elif _check_writers(patients):
        return
    ticks, state = engine.export_patient(index)
    if patient.base is not None and np.array_equal(ticks, patient.base.channel_tick):
        patient.last_capture = time.monotonic()
        return
    needed = 7 * engine.nodes * engine.channels * 4 + 16 * 1024 * 1024
    patient.store.root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(patient.store.root).free < needed:
        raise OSError("insufficient disk space for a complete checkpoint generation")
    target = snapshot_from_engine(engine, index, patient, (ticks, state))
    if not patient.writer.submit(target):
        raise RuntimeError("checkpoint queue unexpectedly full")
    patient.base = target
    patient.checkpoint_count += 1
    if not force:
        patient.periodic_checkpoint_count += 1
    patient.last_capture = time.monotonic()
    if force:
        patient.writer.flush()


def _load_patients(args: argparse.Namespace, manifest: dict, selected: list[dict],
                   graph: Graph, profile: Profile) -> tuple[list[Patient], int]:
    sys.path.insert(0, str(REPO / "eeg_multi"))
    import run_multi
    channels = manifest.get("canonical_28_channels", run_multi.CANONICAL_28_CHANNELS)
    if len(channels) != 28:
        raise ValueError("the cohort runner expects the canonical 28 EEG channels")
    patients, skipped = [], 0
    try:
        for entry in selected:
            length = args.window_ms or int(entry.get("window_ms", manifest.get("window_ms", 0)))
            if not 1 <= length <= I32_MAX or profile.warmup_ms >= length:
                raise ValueError("window must fit int32 ticks and exceed warmup")
            drive, input_hash, start = run_multi._prepare_manifest_patient_drive(
                entry, channels=channels, window_len_ms=length,
                scale_uv=float(manifest.get("scale_uv", 100.0)))
            if drive.shape != (length, 28):
                raise ValueError("prepared EEG length does not match the requested window")
            config = {"numeric_profile": profile.as_dict(), "channels": channels,
                      "stimulus_index": graph.stimulus, "window_ms": length,
                      "window_start_ms": start, "scale_uv": manifest.get("scale_uv", 100.0),
                      "preprocessing": "eeg_multi.prepare_patient_drive_array@d133790"}
            identity = Identity(str(entry["patient_id"]), graph.source_sha256,
                                input_hash, object_hash(config)).as_dict()
            key = patient_key(identity["patient_id"])
            result_dir = args.out_dir / key
            if args.resume and completed(result_dir, identity):
                skipped += 1
                continue
            store = PatientCheckpointStore(args.checkpoint_dir / key, identity)
            base = store.load_latest() if args.resume else None
            if not args.resume and (store.root.exists() or result_dir.exists()):
                raise ValueError("--fresh requires an unused output/checkpoint directory")
            bind_identity(result_dir, identity)
            if base is not None:
                if set(base.fields) != set(FIELD_NAMES) or any(v.shape != (28, graph.nodes) for v in base.fields.values()):
                    raise ValueError("checkpoint field schema does not match this engine")
                if np.any(base.channel_tick > length):
                    raise ValueError("checkpoint lies beyond the input recording")
            patients.append(Patient(identity, quantize(drive, profile.amp_frac_bits), result_dir,
                                    store, AsyncCheckpointWriter(store), base, time.monotonic()))
        return patients, skipped
    except BaseException:
        _close_writers(patients)
        raise


def run_batch(args: argparse.Namespace, graph: Graph, profile: Profile,
              patients: list[Patient], watchdog: ThermalWatchdog) -> tuple[int, dict]:
    started = time.monotonic()
    start_ticks = np.zeros((len(patients), 28), dtype=np.int64)
    ticks = start_ticks.copy()
    totals = np.array([len(p.drive) for p in patients], dtype=np.int64)[:, None]
    launches = 0
    last_progress = started
    exit_code = 0
    was_paused = False
    pause_started = None
    pause_seconds = 0.0
    snapshot_seconds = 0.0
    with Engine(graph, profile, patients=len(patients), backend=args.backend, threads=args.threads,
                build_dir=args.build_dir) as engine:
        for i, patient in enumerate(patients):
            if patient.base is not None:
                state = np.stack([patient.base.fields[name].T for name in FIELD_NAMES])
                engine.import_patient(i, patient.base.channel_tick, np.ascontiguousarray(state))
                ticks[i] = patient.base.channel_tick
        start_ticks[:] = ticks
        try:
            while not all(p.done for p in patients):
                _check_writers(patients)
                active = ticks < totals
                # Completion is durable even if a thermal/manual pause arrived
                # immediately after the final tick. This launches no computation.
                for i, patient in enumerate(patients):
                    if not patient.done and not active[i].any():
                        for p in patients:
                            p.writer.flush()
                        final = snapshot_from_engine(engine, i, patient)
                        write_result(patient.result_dir, final, graph, profile, len(patient.drive), backend=args.backend)
                        if args.keep_completed_checkpoints:
                            patient.store.save(final)
                        elif patient.store.root.exists():
                            shutil.rmtree(patient.store.root)
                        patient.done = True
                        print(f"[integer] completed patient {i+1}/{len(patients)}; result committed", flush=True)
                if all(p.done for p in patients):
                    break
                status = watchdog.status
                if not status.get("running", True) and status.get("error"):
                    raise RuntimeError(status["error"])
                stop = (args.out_dir / ".STOP").exists()
                paused = watchdog.paused or args.pause_file.exists()
                if stop or paused:
                    # Compute is already stopped BEFORE snapshot capture or disk
                    # wait. The independent watchdog never holds a writer lock.
                    if not was_paused:
                        print(f"[integer] paused: {watchdog.reason if watchdog.paused else 'PAUSE file'}", flush=True)
                        t0 = time.monotonic()
                        for i, p in enumerate(patients):
                            if not p.done:
                                _capture(engine, i, patients, force=True)
                        snapshot_seconds += time.monotonic() - t0
                        pause_started = time.monotonic()
                        was_paused = True
                    if stop or args.pause_mode == "exit":
                        exit_code = EXIT_PAUSED
                        break
                    time.sleep(0.1)
                    continue
                if was_paused:
                    pause_seconds += time.monotonic() - pause_started
                    was_paused = False
                    print("[integer] resumed", flush=True)
                if args.stop_after_steps and launches >= args.stop_after_steps:
                    exit_code = EXIT_PAUSED
                    break
                now = time.monotonic()
                if args.checkpoint_every_sec > 0:
                    for i, patient in enumerate(patients):
                        if not patient.done and now - patient.last_capture >= args.checkpoint_every_sec:
                            t0 = time.monotonic()
                            _capture(engine, i, patients, force=False)
                            snapshot_seconds += time.monotonic() - t0
                # Recheck the gate after any snapshot/preparation work.
                if watchdog.paused:
                    continue
                drive = np.zeros((1, len(patients), 28), dtype=np.int32)
                for i, patient in enumerate(patients):
                    for c in np.flatnonzero(active[i]):
                        drive[0, i, c] = patient.drive[ticks[i, c], c]
                done_steps = engine.run(drive, active)
                ticks += active * done_steps
                launches += done_steps
                if now - last_progress >= args.progress_every_sec:
                    progress = int(ticks.sum() - start_ticks.sum()) / 28000.0
                    print(f"[integer] backend={args.backend} EEG ms={ticks.min()}..{ticks.max()} "
                          f"throughput={progress / max(now-started, 1e-9):.4f} pat-s/s "
                          f"GPU={watchdog.status.get('gpu')} CPU={watchdog.status.get('cpu')}", flush=True)
                    last_progress = now
        except KeyboardInterrupt:
            exit_code = EXIT_PAUSED
            print("[integer] Ctrl+C: computation stopped; committing patient checkpoints", flush=True)
        finally:
            # Export actual native clocks: Ctrl+C may arrive just after a ctypes
            # call committed its tick but before Python updated the counters.
            t0 = time.monotonic()
            original_error = sys.exc_info()[0] is not None
            save_errors = []
            for i, patient in enumerate(patients):
                if not patient.done:
                    try:
                        # On an earlier writer failure, its last accepted base may
                        # be non-durable. Preserve its prior valid generations and
                        # still allow healthy patients to save their own state.
                        patient.writer.raise_if_failed()
                        _capture(engine, i, patients, force=True, allow_failed_writers=True)
                        ticks[i] = patient.base.channel_tick
                    except BaseException as exc:
                        save_errors.append(exc)
            for patient in patients:
                try:
                    patient.writer.flush()
                except BaseException as exc:
                    save_errors.append(exc)
            snapshot_seconds += time.monotonic() - t0
            if was_paused and pause_started is not None:
                pause_seconds += time.monotonic() - pause_started
            if save_errors:
                if original_error:
                    print(f"[integer] checkpoint recovery also failed: {save_errors[0]}", file=sys.stderr, flush=True)
                else:
                    raise RuntimeError("could not commit all stopped patient checkpoints") from save_errors[0]
    elapsed = time.monotonic() - started
    progressed = int(ticks.sum() - start_ticks.sum()) / 28000.0
    return exit_code, {"backend": args.backend, "patients": len(patients),
                       "wall_seconds": elapsed, "patient_seconds": progressed,
                       "throughput_patient_seconds_per_second": progressed / max(elapsed, 1e-9),
                       "checkpoint_capture_and_wait_seconds": snapshot_seconds,
                       "checkpoint_count": sum(p.checkpoint_count for p in patients),
                       "periodic_checkpoint_count": sum(p.periodic_checkpoint_count for p in patients),
                       "pause_seconds": pause_seconds, "launches": launches,
                       "completed": sum(p.done for p in patients), "thermal": watchdog.status}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--graph", type=Path, default=REPO / ".runtime/java_graph/graph.bin")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--backend", choices=("cpu", "cuda", "gpu"), default="cpu")
    p.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--limit", type=int, default=1, help="0=all selected patients; default 1 for validation")
    p.add_argument("--window-ms", type=int, default=0)
    p.add_argument("--amp-frac-bits", type=int, default=24)
    p.add_argument("--weight-frac-bits", type=int, default=24)
    p.add_argument("--threshold", default=None)
    p.add_argument("--min-duration-ms", type=int, default=None)
    p.add_argument("--warmup-ms", type=int, default=None)
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--checkpoint-every-sec", type=float, default=300.0,
                   help="wall time; 0 disables periodic snapshots, not stop/thermal recovery")
    p.add_argument("--keep-completed-checkpoints", action="store_true")
    p.add_argument("--fresh", dest="resume", action="store_false", default=True)
    p.add_argument("--progress-every-sec", type=float, default=5.0)
    p.add_argument("--pause-file", type=Path)
    p.add_argument("--pause-mode", choices=("wait", "exit"), default="wait")
    p.add_argument("--stop-after-steps", type=int, default=0)
    p.add_argument("--cpu-temp-file", type=Path)
    p.add_argument("--allow-missing-cpu-sensor", action="store_true",
                   help="explicitly run without CPU temperature protection (e.g. tiny synthetic tests)")
    p.add_argument("--gpu-pause-temp", type=float, default=76.0)
    p.add_argument("--gpu-resume-temp", type=float, default=68.0)
    p.add_argument("--cpu-pause-temp", type=float, default=88.0)
    p.add_argument("--cpu-resume-temp", type=float, default=76.0)
    p.add_argument("--gpu-power-limit-w", type=float)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.backend == "gpu":
        args.backend = "cuda"
    if not 1 <= args.batch_size <= 32 or args.limit < 0 or args.stop_after_steps < 0:
        raise ValueError("invalid batch, limit, or step count")
    if (not math.isfinite(args.checkpoint_every_sec) or not math.isfinite(args.progress_every_sec)
            or args.checkpoint_every_sec < 0 or args.progress_every_sec <= 0):
        raise ValueError("invalid checkpoint/progress interval")
    if args.cpu_temp_file is None and not args.allow_missing_cpu_sensor:
        raise ValueError("supply --cpu-temp-file with real CPU degrees C, or explicitly --allow-missing-cpu-sensor")
    if args.backend == "cpu" and args.gpu_power_limit_w is not None:
        raise ValueError("GPU power limit requires --backend cuda")
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir = (args.checkpoint_dir or (args.out_dir / "_checkpoints")).resolve()
    args.pause_file = args.pause_file or (args.out_dir / "PAUSE")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = list(manifest["patients"])
    if args.limit:
        selected = selected[:args.limit]
    if not selected or len({str(p["patient_id"]) for p in selected}) != len(selected):
        raise ValueError("selected patients must be nonempty and unique")
    profile = Profile(args.amp_frac_bits, args.weight_frac_bits,
                      str(args.threshold if args.threshold is not None else manifest.get("threshold", "0.001")),
                      args.min_duration_ms if args.min_duration_ms is not None else int(manifest.get("min_duration_ms", 5)),
                      args.warmup_ms if args.warmup_ms is not None else int(manifest.get("warmup_ms", 0)))
    graph = load_graph(args.graph, int(manifest.get("stimulus_flywire_id", "720575940624963786")), profile)
    reports = []
    skipped = 0
    watchdog = ThermalWatchdog(gpu_index=0 if args.backend == "cuda" else None,
                              cpu_temp_file=args.cpu_temp_file, require_cpu=not args.allow_missing_cpu_sensor,
                              gpu_pause=args.gpu_pause_temp, gpu_resume=args.gpu_resume_temp,
                              cpu_pause=args.cpu_pause_temp, cpu_resume=args.cpu_resume_temp,
                              power_limit_w=args.gpu_power_limit_w).start()
    try:
        watchdog.ready_event.wait(3.0)
        if not watchdog.status.get("running", True) and watchdog.status.get("error"):
            raise RuntimeError(watchdog.status["error"])
        rc = 0
        for start in range(0, len(selected), args.batch_size):
            patients, already_done = _load_patients(args, manifest, selected[start:start+args.batch_size], graph, profile)
            skipped += already_done
            if not patients:
                continue
            try:
                rc, report = run_batch(args, graph, profile, patients, watchdog)
                reports.append(report)
                atomic_write(args.out_dir / "run_report.json", canonical_json(
                    {"numeric_profile": profile.as_dict(), "batches": reports, "already_completed": skipped}))
            finally:
                _close_writers(patients)
            if rc:
                break
        print(f"[integer] finished with status {rc}; already completed={skipped}", flush=True)
        return rc
    finally:
        watchdog.close()


if __name__ == "__main__":
    raise SystemExit(main())
