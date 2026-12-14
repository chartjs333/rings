"""Controlled local benchmarking of the separate integer RINGS engine.

Every batch size processes the same distinct selected patients and EEG window.
Runs use fresh, unique output directories and stop on a thermal pause. The
default is the first 32 patients, not an entire cohort. This script makes no
claim about GPU performance until it is run on the target machine and inputs.

Checkpoint comparison alternates OFF/ON order, normally with two pairs for each
batch size. A ratio is called observed checkpoint overhead only when the ON run
actually performed a periodic checkpoint and the OFF run performed none.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import uuid

from .build import DEFAULT_BUILD_DIR, build
from .graph import file_hash, graph_identity_file
from .profile import I32_MAX, canonical_json, object_hash
from .results import atomic_write, completed, patient_key


REPO = Path(__file__).resolve().parents[1]


class BenchmarkError(RuntimeError):
    """The requested runs do not provide a complete comparable measurement."""


def parse_batches(value: str) -> tuple[int, ...]:
    try:
        batches = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("batches must be comma-separated integers") from exc
    if not batches or len(set(batches)) != len(batches) or any(not 1 <= item <= 32 for item in batches):
        raise argparse.ArgumentTypeError("batch sizes must be unique integers in 1..32")
    return batches


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--brain", choices=("flywire", "human"), default="flywire")
    result.add_argument("--graph", type=Path, required=True, help="RINGSCSR file or import-human directory")
    result.add_argument("--stimulus-region", help="Exact input region label for --brain human")
    result.add_argument("--out-dir", type=Path, required=True)
    result.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    result.add_argument("--profile", choices=("int64", "int32"), default="int64")
    result.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    result.add_argument("--threads", type=int, default=4)
    result.add_argument("--batches", type=parse_batches, default="1,2,4,8,16,32")
    result.add_argument("--limit", type=int, default=32,
                        help="same first N distinct patients in every run; never duplicates inputs")
    result.add_argument("--window-ms", type=int, default=250)
    result.add_argument("--checkpoint-interval", type=float, default=300.0,
                        help="monotonic wall seconds; a short run may contain no periodic checkpoint")
    result.add_argument("--compare-checkpoint-overhead", action="store_true")
    result.add_argument("--repeats", type=int,
                        help="default 1; default 2 with checkpoint comparison to balance pair order")
    result.add_argument("--cpu-temp-file", type=Path)
    result.add_argument("--allow-missing-cpu-sensor", action="store_true",
                        help="explicit exception for tiny synthetic tests without CPU temperature protection")
    result.add_argument("--gpu-pause-temp", type=float, default=76.0)
    result.add_argument("--gpu-resume-temp", type=float, default=68.0)
    result.add_argument("--cpu-pause-temp", type=float, default=88.0)
    result.add_argument("--cpu-resume-temp", type=float, default=76.0)
    result.add_argument("--gpu-power-limit-w", type=float)
    result.add_argument("--amp-frac-bits", type=int, default=None)
    result.add_argument("--weight-frac-bits", type=int, default=None)
    result.add_argument("--threshold")
    result.add_argument("--min-duration-ms", type=int)
    result.add_argument("--warmup-ms", type=int)
    return result


def _validate(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    if args.limit < 1:
        raise BenchmarkError("--limit must be positive; this benchmark never interprets 0 as the full cohort")
    if max(args.batches) > args.limit:
        raise BenchmarkError(f"largest requested batch is {max(args.batches)}, but --limit is {args.limit}; "
                             "select enough distinct patients or reduce --batches")
    if not 1 <= args.window_ms <= I32_MAX or args.threads < 1:
        raise BenchmarkError("window must fit positive int32 ticks and threads must be positive")
    if not math.isfinite(args.checkpoint_interval) or args.checkpoint_interval < 0:
        raise BenchmarkError("checkpoint interval must be finite and nonnegative")
    if args.compare_checkpoint_overhead and args.checkpoint_interval <= 0:
        raise BenchmarkError("checkpoint comparison requires a positive --checkpoint-interval")
    if args.repeats is None:
        args.repeats = 2 if args.compare_checkpoint_overhead else 1
    if args.repeats < 1:
        raise BenchmarkError("--repeats must be positive")
    if args.cpu_temp_file is None and not args.allow_missing_cpu_sensor:
        raise BenchmarkError("supply --cpu-temp-file or explicitly --allow-missing-cpu-sensor for a synthetic test")
    if args.backend == "cpu" and args.gpu_power_limit_w is not None:
        raise BenchmarkError("GPU power limiting requires --backend cuda")
    args.manifest = args.manifest.resolve()
    args.graph = args.graph.resolve()
    args.out_dir = args.out_dir.resolve()
    args.build_dir = args.build_dir.resolve()
    if args.cpu_temp_file is not None:
        args.cpu_temp_file = args.cpu_temp_file.resolve()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        candidates = manifest["patients"]
    except (OSError, ValueError, KeyError) as exc:
        raise BenchmarkError("cannot read the patient manifest") from exc
    if not isinstance(candidates, list) or len(candidates) < args.limit:
        available = len(candidates) if isinstance(candidates, list) else 0
        raise BenchmarkError(f"requested {args.limit} distinct patients, but the manifest contains {available}; "
                             "choose an explicit smaller --limit and matching --batches. "
                             "Patients are never duplicated to fill a batch")
    selected = candidates[:args.limit]
    try:
        ids = [str(entry["patient_id"]) for entry in selected]
    except (TypeError, KeyError) as exc:
        raise BenchmarkError("each selected patient needs a patient_id") from exc
    if len(set(ids)) != args.limit or any(not value for value in ids):
        raise BenchmarkError("selected patient identities must be distinct and nonempty")
    try:
        args.graph_identity = graph_identity_file(args.graph, args.brain, args.stimulus_region)
    except ValueError as exc:
        raise BenchmarkError(str(exc)) from exc
    if not args.graph_identity.is_file():
        raise BenchmarkError("graph file does not exist")
    return manifest, selected


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkError(f"{label} is missing or not numeric")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (positive and value <= 0):
        raise BenchmarkError(f"{label} is not a valid measured duration/count")
    return value


def _count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BenchmarkError(f"{label} must be a nonnegative integer")
    return value


def aggregate_report(report: dict, *, expected_count: int, window_ms: int,
                     batch_size: int) -> dict:
    """Use sums of observed work/time, never an unweighted mean of batch rates."""
    if report.get("already_completed") != 0:
        raise BenchmarkError("benchmark reused completed patients; fresh equal-work timing is required")
    batches = report.get("batches")
    if not isinstance(batches, list) or not batches:
        raise BenchmarkError("runner report contains no measured batches")
    walls, patient_seconds, sizes, checkpoints, periodic = [], [], [], [], []
    thermals = []
    for index, batch in enumerate(batches):
        if not isinstance(batch, dict):
            raise BenchmarkError("runner batch report is malformed")
        count = _count(batch.get("patients"), "patients")
        done = _count(batch.get("completed"), "completed")
        if count == 0 or done != count:
            raise BenchmarkError("partial patient batch cannot be used for performance comparison")
        walls.append(_number(batch.get("wall_seconds"), "wall_seconds", positive=True))
        patient_seconds.append(_number(batch.get("patient_seconds"), "patient_seconds", positive=True))
        sizes.append(count)
        checkpoints.append(_count(batch.get("checkpoint_count"), "checkpoint_count"))
        periodic.append(_count(batch.get("periodic_checkpoint_count"), "periodic_checkpoint_count"))
        if periodic[-1] > checkpoints[-1]:
            raise BenchmarkError("periodic checkpoint count exceeds total checkpoint count")
        thermals.append({"batch_index": index, "sample": batch.get("thermal")})
    expected_sizes = [min(batch_size, expected_count - start)
                      for start in range(0, expected_count, batch_size)]
    if sizes != expected_sizes or sum(sizes) != expected_count:
        raise BenchmarkError("actual completed patient batches differ from the requested fixed cohort")
    wall = math.fsum(walls)
    work = math.fsum(patient_seconds)
    expected_work = expected_count * window_ms / 1000.0
    if not math.isclose(work, expected_work, rel_tol=1e-12, abs_tol=1e-12):
        raise BenchmarkError("reported patient-seconds do not equal the complete requested EEG workload")
    return {"wall_seconds": wall, "patient_seconds": work,
            "throughput_patient_seconds_per_second": work / wall,
            "actual_patient_count": sum(sizes), "actual_batch_sizes": sizes,
            "checkpoint_count": sum(checkpoints), "periodic_checkpoint_count": sum(periodic),
            "thermal_end_samples": thermals, "numeric_profile": report.get("numeric_profile")}


def compare_checkpoint_runs(off: dict, on: dict) -> dict:
    """Describe an observed matched pair; never turn no-checkpoint noise into overhead."""
    for key in ("workload_sha256", "actual_patient_count", "window_ms", "patient_seconds", "batch_size"):
        if off.get(key) != on.get(key):
            raise BenchmarkError(f"checkpoint comparison has unequal work/settings: {key}")
    off_wall = _number(off.get("wall_seconds"), "OFF wall_seconds", positive=True)
    on_wall = _number(on.get("wall_seconds"), "ON wall_seconds", positive=True)
    ratio = on_wall / off_wall
    measured = on["periodic_checkpoint_count"] > 0 and off["checkpoint_count"] == 0
    reason = None
    if on["periodic_checkpoint_count"] == 0:
        reason = "ON run performed no periodic checkpoint; no checkpoint overhead was measured"
    elif off["checkpoint_count"] != 0:
        reason = "OFF run also captured checkpoints; this pair does not isolate periodic checkpoint overhead"
    return {"batch_size": on["batch_size"], "repeat": on["repeat"],
            "off_run": off["run_id"], "on_run": on["run_id"],
            "workload_sha256": on["workload_sha256"],
            "status": "observed_matched_pair" if measured else "not_measured",
            "reason": reason, "off_wall_seconds": off_wall, "on_wall_seconds": on_wall,
            "on_off_wall_ratio": ratio,
            "observed_checkpoint_overhead_percent": (ratio - 1.0) * 100.0 if measured else None,
            "off_checkpoint_count": off["checkpoint_count"],
            "on_checkpoint_count": on["checkpoint_count"],
            "on_periodic_checkpoint_count": on["periodic_checkpoint_count"],
            "thermal_comparability": "not_established_from_end_samples",
            "guarantee": False}


def _command(args: argparse.Namespace, output: Path, batch_size: int, interval: float) -> list[str]:
    command = [sys.executable, "-m", "eeg_integer.run", "--manifest", str(args.manifest),
               "--graph", str(args.graph), "--out-dir", str(output), "--backend", args.backend,
               "--profile", args.profile, "--build-dir", str(args.build_dir),
               "--threads", str(args.threads), "--batch-size", str(batch_size),
               "--limit", str(args.limit), "--window-ms", str(args.window_ms),
               "--checkpoint-every-sec", str(interval), "--fresh", "--pause-mode", "exit",
               "--gpu-pause-temp", str(args.gpu_pause_temp), "--gpu-resume-temp", str(args.gpu_resume_temp),
               "--cpu-pause-temp", str(args.cpu_pause_temp), "--cpu-resume-temp", str(args.cpu_resume_temp)]
    if args.brain == "human":
        command.extend(("--brain", "human", "--stimulus-region", args.stimulus_region))
    if args.cpu_temp_file is not None:
        command.extend(("--cpu-temp-file", str(args.cpu_temp_file)))
    if args.allow_missing_cpu_sensor:
        command.append("--allow-missing-cpu-sensor")
    for flag, value in (("--amp-frac-bits", args.amp_frac_bits), ("--weight-frac-bits", args.weight_frac_bits),
                        ("--threshold", args.threshold), ("--min-duration-ms", args.min_duration_ms),
                        ("--warmup-ms", args.warmup_ms), ("--gpu-power-limit-w", args.gpu_power_limit_w)):
        if value is not None:
            command.extend((flag, str(value)))
    return command


def _result_workload(output: Path, selected: list[dict], args: argparse.Namespace,
                     manifest_hash: str, graph_hash: str, numeric_profile: Any) -> str:
    records = []
    for entry in selected:
        key = patient_key(str(entry["patient_id"]))
        path = output / key
        try:
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            identity = summary["identity"]
            if identity["patient_id"] != str(entry["patient_id"]) or identity["graph_sha256"] != graph_hash:
                raise BenchmarkError("result identity does not match the requested patient/graph")
            if summary["total_steps"] != args.window_ms or summary["channels"] != 28:
                raise BenchmarkError("result window/channels differ from the requested workload")
            if summary["numeric_profile"] != numeric_profile:
                raise BenchmarkError("result numeric profile differs from its runner report")
            if not completed(path, identity):
                raise BenchmarkError("result files or completion hashes are invalid")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise BenchmarkError("a patient result is missing, corrupt, or mismatched") from exc
        records.append({"patient_key": key, "identity_sha256": object_hash(identity),
                        "total_steps": summary["total_steps"], "channels": summary["channels"]})
    return object_hash({"manifest_sha256": manifest_hash, "graph_sha256": graph_hash,
                        "window_ms": args.window_ms, "actual_count": len(records),
                        "numeric_profile": numeric_profile,
                        "patients": sorted(records, key=lambda record: record["patient_key"])})


def _run_one(args: argparse.Namespace, selected: list[dict], session: Path,
             batch_size: int, repeat: int, mode: str, interval: float,
             manifest_hash: str, graph_hash: str) -> dict:
    if file_hash(args.manifest) != manifest_hash or file_hash(args.graph_identity) != graph_hash:
        raise BenchmarkError("manifest or graph changed after the benchmark selection was fixed")
    run_id = f"b{batch_size:02d}-r{repeat:02d}-{mode}"
    output = session / run_id
    if output.exists():
        raise BenchmarkError("benchmark run directory is not fresh")
    command = _command(args, output, batch_size, interval)
    print(f"[integer-benchmark] {run_id}: {args.limit} distinct patients × {args.window_ms} ms; "
          f"checkpoint interval={interval:g} wall seconds", flush=True)
    started = time.perf_counter()
    process = subprocess.run(command, cwd=REPO, check=False)
    process_wall = time.perf_counter() - started
    if process.returncode != 0:
        suffix = " (paused/partial; not benchmark data)" if process.returncode == run_exit_paused() else ""
        raise BenchmarkError(f"{run_id} exited with status {process.returncode}{suffix}; no ratio will use this run")
    try:
        raw_report = json.loads((output / "run_report.json").read_text(encoding="utf-8"))
        aggregate = aggregate_report(raw_report, expected_count=args.limit,
                                     window_ms=args.window_ms, batch_size=batch_size)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise BenchmarkError(f"{run_id} did not produce a valid complete runner report") from exc
    workload = _result_workload(output, selected, args, manifest_hash, graph_hash, aggregate["numeric_profile"])
    return {"run_id": run_id, "repeat": repeat, "mode": mode, "backend": args.backend,
            "profile": args.profile, "threads": args.threads, "batch_size": batch_size,
            "window_ms": args.window_ms, "checkpoint_interval_seconds": interval,
            "output_dir": str(output), "workload_sha256": workload,
            "manifest_sha256": manifest_hash, "process_wall_seconds": process_wall,
            "process_throughput_patient_seconds_per_second": aggregate["patient_seconds"] / process_wall,
            **aggregate}


def run_exit_paused() -> int:
    from .run import EXIT_PAUSED
    return EXIT_PAUSED


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    _manifest, selected = _validate(args)
    manifest_hash, graph_hash = file_hash(args.manifest), file_hash(args.graph_identity)
    session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12]
    session = args.out_dir / session_id
    session.mkdir(parents=True, exist_ok=False)
    report_path = session / "benchmark_results.json"
    report = {
        "format": "RINGS-INTEGER-BENCHMARK", "version": 1, "status": "running",
        "session_id": session_id, "manifest_sha256": manifest_hash, "graph_sha256": graph_hash,
        "selected_patient_count": args.limit, "window_ms": args.window_ms,
        "batch_sizes": list(args.batches), "repeats": args.repeats,
        "backend": args.backend, "profile": args.profile,
        "checkpoint_interval_seconds": args.checkpoint_interval,
        "compare_checkpoint_overhead": args.compare_checkpoint_overhead,
        "wall_seconds_definition": "sum of runner run_batch wall times, including state/results I/O; "
                                   "excludes subprocess startup, graph loading and EEG preparation outside run_batch",
        "process_wall_seconds_definition": "observed subprocess lifetime including startup and input preparation",
        "patient_seconds_definition": "sum of completed EEG seconds across distinct patients; not wall time",
        "thermal_measurement": "runner end sample for each batch only; no average, maximum or matched-regime claim",
        "checkpoint_interpretation": "observed matched-run difference only when an ON periodic capture occurred; "
                                     "noise and thermal conditions can affect the ratio; no 1–2% guarantee",
        "runs": [], "checkpoint_comparisons": [],
    }
    if args.brain == "human":
        report.update(brain="human", stimulus_region=args.stimulus_region)
    atomic_write(report_path, canonical_json(report))
    try:
        print(f"[integer-benchmark] fixed cohort: first {args.limit} distinct manifest patients, "
              f"{args.window_ms} ms each, batch sizes {','.join(map(str, args.batches))}", flush=True)
        build(args.backend, args.build_dir)
        expected_workload = None
        pair_index = 0
        for batch_size in args.batches:
            for repeat in range(1, args.repeats + 1):
                if args.compare_checkpoint_overhead:
                    modes = ("off", "on") if pair_index % 2 == 0 else ("on", "off")
                    pair_index += 1
                else:
                    modes = ("configured",)
                pair = {}
                for mode in modes:
                    interval = 0.0 if mode == "off" else args.checkpoint_interval
                    observed = _run_one(args, selected, session, batch_size, repeat, mode, interval,
                                        manifest_hash, graph_hash)
                    if expected_workload is None:
                        expected_workload = observed["workload_sha256"]
                    elif observed["workload_sha256"] != expected_workload:
                        raise BenchmarkError("input/profile/workload identity changed across benchmark runs")
                    report["runs"].append(observed)
                    pair[mode] = observed
                    atomic_write(report_path, canonical_json(report))
                if args.compare_checkpoint_overhead:
                    comparison = compare_checkpoint_runs(pair["off"], pair["on"])
                    report["checkpoint_comparisons"].append(comparison)
                    if comparison["status"] == "not_measured":
                        print(f"[integer-benchmark] B={batch_size} repeat={repeat}: {comparison['reason']}", flush=True)
                    atomic_write(report_path, canonical_json(report))
        report["status"] = "complete"
        report["workload_sha256"] = expected_workload
        atomic_write(report_path, canonical_json(report))
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        atomic_write(report_path, canonical_json(report))
        raise
    print(f"[integer-benchmark] results: {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
