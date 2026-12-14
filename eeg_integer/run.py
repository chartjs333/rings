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
from .graph import Graph, graph_identity_file, load_graph, load_human_graph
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


def _fields_from_export(engine: Engine, exported) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if engine.profile.is_v2:
        ticks, state64, state32 = exported
        fields = {
            "phase": np.ascontiguousarray(state64[0].T),
            "output": np.ascontiguousarray(state64[1].T),
            "max_amp": np.ascontiguousarray(state64[2].T),
            "streak": np.ascontiguousarray(state32[0].T),
            "first_ms": np.ascontiguousarray(state32[1].T),
            "episodes": np.ascontiguousarray(state32[2].T),
            "duration_ms": np.ascontiguousarray(state32[3].T),
        }
        return ticks, fields
    ticks, state = exported
    fields = {name: np.ascontiguousarray(state[i].T) for i, name in enumerate(FIELD_NAMES)}
    return ticks, fields


def snapshot_from_engine(engine: Engine, index: int, patient: Patient,
                         exported=None) -> PatientSnapshot:
    if exported is None:
        ticks, fields = engine.export_patient_fields(index)
    else:
        ticks, fields = _fields_from_export(engine, exported)
    schema = engine.profile.version
    base = patient.writer.last_snapshot if patient.writer.last_snapshot is not None else patient.base
    base_digest = None if base is None else snapshot_hash(base)
    target = PatientSnapshot(patient.identity, 0 if base is None else base.revision + 1,
                             ticks, fields, base_digest, state_schema=schema)
    if base is None:
        return target
    patches = [make_delta(base, target, channels=range(c, min(c + 7, engine.channels)),
                          worker_id=f"channels-{c}", base_digest=base_digest)
               for c in range(0, engine.channels, 7)]
    reduced = reduce_deltas(base, patches, base_digest=base_digest)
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
    ticks, fields = engine.export_patient_fields(index)
    last_ticks = patient.writer.last_ticks
    if last_ticks is not None and np.array_equal(ticks, last_ticks):
        patient.last_capture = time.perf_counter()
        return
    bytes_per_cell = 40 if engine.profile.is_v2 else 28
    needed = bytes_per_cell * engine.nodes * engine.channels + 16 * 1024 * 1024
    patient.store.root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(patient.store.root).free < needed:
        raise OSError("insufficient disk space for a complete checkpoint generation")
    if not patient.writer.submit_delta_capture(
        patient.identity, ticks, fields, state_schema=engine.profile.version
    ):
        raise RuntimeError("checkpoint queue unexpectedly full")
    patient.checkpoint_count += 1
    if not force:
        patient.periodic_checkpoint_count += 1
    patient.last_capture = time.perf_counter()
    if force:
        patient.writer.flush()
        patient.base = patient.writer.last_snapshot


def _format_thermal(status: dict) -> str:
    gpu = status.get("gpu")
    cpu = status.get("cpu")
    if isinstance(gpu, dict) and gpu.get("temperature_c") is not None:
        g = f"{gpu['temperature_c']:.0f}C"
        if gpu.get("power_w") is not None:
            g += f"/{gpu['power_w']:.1f}W"
    else:
        g = "n/a"
    if isinstance(cpu, dict) and cpu.get("temperature_c") is not None:
        c = f"{cpu['temperature_c']:.0f}C"
    else:
        c = "n/a"
    return f"GPU={g} CPU={c}"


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
                if (set(base.fields) != set(FIELD_NAMES)
                        or base.state_schema != profile.version
                        or any(v.shape != (28, graph.nodes) for v in base.fields.values())):
                    raise ValueError("checkpoint field schema does not match this engine")
                if np.any(base.channel_tick > length):
                    raise ValueError("checkpoint lies beyond the input recording")
            q_drive = quantize(drive, profile.amp_frac_bits, width=profile.bit_width)
            patients.append(Patient(identity, q_drive, result_dir,
                                    store, AsyncCheckpointWriter(store, initial_base=base),
                                    base, time.perf_counter()))
        return patients, skipped
    except BaseException:
        _close_writers(patients)
        raise


def _resolve_chunk_steps(args: argparse.Namespace, batch_len: int, profile: Profile) -> int:
    if 0 < args.checkpoint_every_sec < 0.5:
        return 1
    if args.chunk_steps > 0:
        return args.chunk_steps
    if args.backend == "cuda":
        # Keep each synchronous GPU burst around ~200-400 ms so the 0.5 s
        # thermal watchdog reacts promptly and Windows WDDM TDR stays safe.
        if profile.is_v2:
            return max(2, min(32, 64 // batch_len))
        return max(4, min(64, 128 // batch_len))
    return 8


def run_batch(args: argparse.Namespace, graph: Graph, profile: Profile,
              patients: list[Patient], watchdog: ThermalWatchdog) -> tuple[int, dict]:
    started = time.perf_counter()
    start_ticks = np.zeros((len(patients), 28), dtype=np.int64)
    ticks = start_ticks.copy()
    totals = np.array([len(p.drive) for p in patients], dtype=np.int64)[:, None]
    launches = 0
    gpu_calls = 0
    gpu_call_wall_total = 0.0
    gpu_call_wall_max = 0.0
    last_progress = started
    exit_code = 0
    was_paused = False
    forced_in_pause = False
    pause_started = None
    pause_seconds = 0.0
    snapshot_seconds = 0.0
    chunk_steps = _resolve_chunk_steps(args, len(patients), profile)
    drive_dtype = np.int64 if profile.is_v2 else np.int32
    drive_buf = np.zeros((chunk_steps, len(patients), 28), dtype=drive_dtype)

    with Engine(graph, profile, patients=len(patients), backend=args.backend, threads=args.threads,
                build_dir=args.build_dir) as engine:
        for i, patient in enumerate(patients):
            if patient.base is not None:
                engine.import_patient_fields(i, patient.base.channel_tick, patient.base.fields)
                ticks[i] = patient.base.channel_tick
        start_ticks[:] = ticks
        try:
            while not all(p.done for p in patients):
                _check_writers(patients)
                active = ticks < totals
                for i, patient in enumerate(patients):
                    if not patient.done and not active[i].any():
                        for p in patients:
                            p.writer.flush()
                        if args.keep_completed_checkpoints:
                            final = snapshot_from_engine(engine, i, patient)
                            write_result(patient.result_dir, final, graph, profile, len(patient.drive), backend=args.backend)
                            patient.store.save(final)
                        else:
                            f_ticks, f_fields = engine.export_patient_fields(i)
                            base = patient.writer.last_snapshot
                            parent_digest = patient.writer._worker_base_digest if base is not None else None
                            final = PatientSnapshot(patient.identity,
                                                    0 if base is None else base.revision + 1,
                                                    f_ticks, f_fields, parent_digest,
                                                    state_schema=profile.version)
                            write_result(patient.result_dir, final, graph, profile, len(patient.drive), backend=args.backend)
                            if patient.store.root.exists():
                                shutil.rmtree(patient.store.root)
                        patient.done = True
                        print(f"[integer] completed patient {i+1}/{len(patients)}; result committed", flush=True)
                if all(p.done for p in patients):
                    break
                status = watchdog.status
                if not status.get("running", True) and status.get("error"):
                    raise RuntimeError(status["error"])
                stop = (args.out_dir / ".STOP").exists()
                manual_pause = args.pause_file.exists()
                paused = watchdog.paused or manual_pause
                if stop or paused:
                    if not was_paused:
                        print(f"[integer] paused: {watchdog.reason if watchdog.paused else 'PAUSE file'}", flush=True)
                        pause_started = time.perf_counter()
                        was_paused = True
                        forced_in_pause = False
                    # Always service checkpoints while paused:
                    # - Force-checkpoint immediately on exit/.STOP/manual PAUSE
                    #   (even if PAUSE appears mid-thermal-cooldown).
                    # - Continue honoring the periodic checkpoint timer during a
                    #   prolonged thermal wait so progress is not left unsaved.
                    _check_writers(patients)
                    need_force = (stop or args.pause_mode == "exit" or manual_pause) and not forced_in_pause
                    now_p = time.perf_counter()
                    if need_force:
                        for i, p in enumerate(patients):
                            if not p.done:
                                t0 = time.perf_counter()
                                _capture(engine, i, patients, force=True)
                                snapshot_seconds += time.perf_counter() - t0
                        forced_in_pause = True
                    elif args.checkpoint_every_sec > 0:
                        for i, p in enumerate(patients):
                            if not p.done and now_p - p.last_capture >= args.checkpoint_every_sec:
                                if p.writer.last_ticks is not None and np.array_equal(ticks[i], p.writer.last_ticks):
                                    p.last_capture = now_p
                                else:
                                    t0 = time.perf_counter()
                                    _capture(engine, i, patients, force=False)
                                    snapshot_seconds += time.perf_counter() - t0
                    if stop or args.pause_mode == "exit":
                        exit_code = EXIT_PAUSED
                        break
                    time.sleep(0.1)
                    continue
                if was_paused:
                    pause_seconds += time.perf_counter() - pause_started
                    was_paused = False
                    forced_in_pause = False
                    print("[integer] resumed", flush=True)
                if args.stop_after_steps and launches >= args.stop_after_steps:
                    exit_code = EXIT_PAUSED
                    break
                now = time.perf_counter()
                if args.checkpoint_every_sec > 0:
                    for i, patient in enumerate(patients):
                        if not patient.done and now - patient.last_capture >= args.checkpoint_every_sec:
                            t0 = time.perf_counter()
                            _capture(engine, i, patients, force=False)
                            snapshot_seconds += time.perf_counter() - t0
                if watchdog.paused:
                    continue
                remaining = totals - ticks
                min_rem = int(remaining[active].min())
                steps_to_run = min(chunk_steps, min_rem)
                if args.stop_after_steps:
                    steps_to_run = min(steps_to_run, args.stop_after_steps - launches)
                drive = drive_buf[:steps_to_run]
                drive.fill(0)
                for i, patient in enumerate(patients):
                    act_i = active[i]
                    if not act_i.any():
                        continue
                    t_row = ticks[i]
                    if act_i.all() and np.all(t_row == t_row[0]):
                        t0_idx = int(t_row[0])
                        drive[:, i, :] = patient.drive[t0_idx:t0_idx + steps_to_run, :]
                    else:
                        for c in np.flatnonzero(act_i):
                            t0_idx = int(t_row[c])
                            drive[:, i, c] = patient.drive[t0_idx:t0_idx + steps_to_run, c]
                t_call = time.perf_counter()
                done_steps = engine.run(drive, active)
                call_dt = time.perf_counter() - t_call
                gpu_calls += 1
                gpu_call_wall_total += call_dt
                if call_dt > gpu_call_wall_max:
                    gpu_call_wall_max = call_dt
                ticks += active * done_steps
                launches += done_steps
                now = time.perf_counter()
                if now - last_progress >= args.progress_every_sec:
                    progress = int(ticks.sum() - start_ticks.sum()) / 28000.0
                    print(f"[integer] backend={args.backend} profile=v{profile.version} EEG ms={ticks.min()}..{ticks.max()} "
                          f"throughput={progress / max(now-started, 1e-9):.4f} pat-s/s "
                          f"{_format_thermal(watchdog.status)}", flush=True)
                    last_progress = now
        except KeyboardInterrupt:
            exit_code = EXIT_PAUSED
            print("[integer] Ctrl+C: computation stopped; committing patient checkpoints", flush=True)
        finally:
            t0 = time.perf_counter()
            original_error = sys.exc_info()[0] is not None
            save_errors = []
            for i, patient in enumerate(patients):
                if not patient.done:
                    try:
                        patient.writer.raise_if_failed()
                        _capture(engine, i, patients, force=True, allow_failed_writers=True)
                        if patient.writer.last_ticks is not None:
                            ticks[i] = patient.writer.last_ticks
                    except BaseException as exc:
                        save_errors.append(exc)
            for patient in patients:
                try:
                    patient.writer.flush()
                except BaseException as exc:
                    save_errors.append(exc)
            snapshot_seconds += time.perf_counter() - t0
            if was_paused and pause_started is not None:
                pause_seconds += time.perf_counter() - pause_started
            if save_errors:
                if original_error:
                    print(f"[integer] checkpoint recovery also failed: {save_errors[0]}", file=sys.stderr, flush=True)
                else:
                    raise RuntimeError("could not commit all stopped patient checkpoints") from save_errors[0]
    elapsed = time.perf_counter() - started
    progressed = int(ticks.sum() - start_ticks.sum()) / 28000.0
    return exit_code, {"backend": args.backend, "patients": len(patients),
                       "wall_seconds": elapsed, "patient_seconds": progressed,
                       "throughput_patient_seconds_per_second": progressed / max(elapsed, 1e-9),
                       "checkpoint_capture_and_wait_seconds": snapshot_seconds,
                       "checkpoint_count": sum(p.checkpoint_count for p in patients),
                       "periodic_checkpoint_count": sum(p.periodic_checkpoint_count for p in patients),
                       "pause_seconds": pause_seconds, "launches": launches,
                       "chunk_steps": chunk_steps,
                       "engine_calls": gpu_calls,
                       "avg_engine_call_seconds": gpu_call_wall_total / max(gpu_calls, 1),
                       "max_engine_call_seconds": gpu_call_wall_max,
                       "completed": sum(p.done for p in patients), "thermal": watchdog.status}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--brain", choices=("flywire", "human"), default="flywire")
    p.add_argument("--graph", type=Path, default=REPO / ".runtime/java_graph/graph.bin",
                   help="FlyWire RINGSCSR file or import-human bundle directory")
    p.add_argument("--stimulus-region", help="Exact input region label, required for --brain human")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--backend", choices=("cpu", "cuda", "gpu"), default="cpu")
    p.add_argument("--profile", choices=("int64", "int32"), default="int64",
                   help="int64=rings-int64-phase-v2 (default, Q48/Q54, 64-bit phase); int32=rings-int32-phase-v1")
    p.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--chunk-steps", type=int, default=0,
                   help="ticks per native call; 0=auto (targets ~200-400 ms per CUDA call; 8 CPU)")
    p.add_argument("--limit", type=int, default=1, help="0=all selected patients; default 1 for validation")
    p.add_argument("--window-ms", type=int, default=0)
    p.add_argument("--amp-frac-bits", type=int, default=None)
    p.add_argument("--weight-frac-bits", type=int, default=None)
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
    if not 1 <= args.batch_size <= 32 or args.limit < 0 or args.stop_after_steps < 0 or args.chunk_steps < 0:
        raise ValueError("invalid batch, limit, chunk_steps, or step count")
    if (not math.isfinite(args.checkpoint_every_sec) or not math.isfinite(args.progress_every_sec)
            or args.checkpoint_every_sec < 0 or args.progress_every_sec <= 0):
        raise ValueError("invalid checkpoint/progress interval")
    if args.cpu_temp_file is None and not args.allow_missing_cpu_sensor:
        raise ValueError("supply --cpu-temp-file with real CPU degrees C, or explicitly --allow-missing-cpu-sensor")
    if args.backend == "cpu" and args.gpu_power_limit_w is not None:
        raise ValueError("GPU power limit requires --backend cuda")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = list(manifest["patients"])
    if args.limit:
        selected = selected[:args.limit]
    if not selected or len({str(p["patient_id"]) for p in selected}) != len(selected):
        raise ValueError("selected patients must be nonempty and unique")
    version = 2 if args.profile == "int64" else 1
    amp_bits = args.amp_frac_bits if args.amp_frac_bits is not None else (48 if version == 2 else 24)
    weight_bits = args.weight_frac_bits if args.weight_frac_bits is not None else (54 if version == 2 else 24)
    profile = Profile(amp_bits, weight_bits,
                      str(args.threshold if args.threshold is not None else manifest.get("threshold", "0.001")),
                      args.min_duration_ms if args.min_duration_ms is not None else int(manifest.get("min_duration_ms", 5)),
                      args.warmup_ms if args.warmup_ms is not None else int(manifest.get("warmup_ms", 0)),
                      version=version)
    if args.brain == "human":
        graph = load_human_graph(args.graph, args.stimulus_region, profile)
    else:
        path = graph_identity_file(args.graph, args.brain, args.stimulus_region)
        graph = load_graph(path, int(manifest.get("stimulus_flywire_id", "720575940624963786")), profile)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir = (args.checkpoint_dir or (args.out_dir / "_checkpoints")).resolve()
    args.pause_file = args.pause_file or (args.out_dir / "PAUSE")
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
                run_report = {"numeric_profile": profile.as_dict(), "batches": reports, "already_completed": skipped}
                if graph.human is not None:
                    run_report["connectome"] = graph.human
                atomic_write(args.out_dir / "run_report.json", canonical_json(run_report))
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
