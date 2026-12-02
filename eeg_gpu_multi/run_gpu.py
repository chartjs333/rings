#!/usr/bin/env python3
"""Python orchestrator for the RINGS Multi-Patient CUDA GPU Engine (eeg_gpu_multi).

Streams prepared 28-channel 1000 Hz EEG windows directly into rings_gpu_multi.exe over stdin
(RINGSMDV binary protocol) so zero intermediate float64 EEG files are written to disk.

Reliability, performance & thermal safety features:
  - Single shared FlyWire v783 graph resident once in VRAM across up to 32 simultaneous patients.
  - Immediate atomic save of every completed patient (.responses.bin + .summary.json).
  - Low-overhead asynchronous checkpointing via pinned host RAM & non-blocking CUDA copy stream
    (default every 300s wall-clock), keeping strictly the 2 latest valid checkpoint generations.
  - Automatic resume ON by default from compatible RINGSCHK v2 checkpoints (both GPU rotated
    generations and standalone Java CPU checkpoints).
  - Native NVML Thermal Watchdog for GPU (+ CPU load/sensor monitoring) with immediate auto-pause
    regardless of disk write speed, hysteresis cooldown, hardware NVML power/clock limiting (when
    permitted), and user-space GPU duty-cycle / adaptive target-temp pacing.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SRC_DIR = HERE / "src"
sys.path.insert(0, str(REPO / "eeg_multi"))
import run_multi  # noqa: E402

EXIT_PAUSED = 42
DEFAULT_BUILD_DIR = Path(os.environ.get("RINGS_GPU_BUILD_DIR", r"D:\rings-multi-patient-study\gpu_build"))
DEFAULT_TEMP_DIR = Path(os.environ.get("RINGS_GPU_TEMP_DIR", r"D:\rings-multi-patient-study\tmp"))


def ensure_gpu_binary(build_dir: Path = DEFAULT_BUILD_DIR, arch: str = "sm_86") -> Path:
    """Compiles rings_gpu_multi.exe into build_dir (on D:) when missing or sources changed."""
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / "rings_gpu_multi.exe"
    stamp = build_dir / ".gpu_compile_stamp.json"

    src_files = sorted(SRC_DIR.glob("*"))
    sig = {
        "arch": arch,
        "mtimes": {p.name: p.stat().st_mtime_ns for p in src_files if p.is_file()},
    }
    if exe.is_file() and stamp.is_file():
        try:
            old = json.loads(stamp.read_text(encoding="utf-8"))
            if old.get("sig") == sig:
                return exe
        except Exception:
            pass

    cmd = [
        "pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(HERE / "build_gpu.ps1"),
        "-OutDir", str(build_dir),
        "-TempDir", str(DEFAULT_TEMP_DIR),
        "-Arch", arch,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"CUDA build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    stamp.write_text(json.dumps({"sig": sig}), encoding="utf-8")
    return exe


def find_latest_patient_ckpt(ckpt_dir: Path, patient_id: str) -> Path | None:
    """Finds newest valid checkpoint for patient_id across rotated gen_* dirs and standalone files."""
    if not ckpt_dir or not ckpt_dir.is_dir():
        return None
    gens: list[tuple[int, Path]] = []
    for entry in ckpt_dir.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        if not name.startswith("gen_") or ".tmp" in name:
            continue
        if not (entry / "COMPLETE").is_file():
            continue
        try:
            gens.append((int(name[4:]), entry))
        except ValueError:
            pass
    gens.sort(key=lambda x: x[0], reverse=True)
    for _seq, gdir in gens:
        cand = gdir / f"{patient_id}.ckpt.bin"
        if cand.is_file():
            return cand
    standalone = ckpt_dir / f"{patient_id}.ckpt.bin"
    return standalone if standalone.is_file() else None


def run_gpu_streaming(cmd: list[str], payload: bytes, stop_file: Path | None) -> tuple[int, str, bool]:
    """Runs rings_gpu_multi.exe streaming RINGSMDV over stdin while inheriting stderr live."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
    )
    feed_err: list[BaseException] = []

    def _feed() -> None:
        try:
            assert proc.stdin is not None
            proc.stdin.write(payload)
            proc.stdin.flush()
            proc.stdin.close()
        except BrokenPipeError:
            pass
        except BaseException as exc:
            feed_err.append(exc)

    out_chunks: list[bytes] = []

    def _read() -> None:
        assert proc.stdout is not None
        out_chunks.append(proc.stdout.read())

    t_in = threading.Thread(target=_feed, daemon=True)
    t_out = threading.Thread(target=_read, daemon=True)
    t_in.start()
    t_out.start()

    interrupted = False
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        interrupted = True
        sys.stderr.write("\n[run_gpu] Ctrl+C received - waiting for GPU engine to flush exact checkpoint...\n")
        sys.stderr.flush()
        if stop_file is not None:
            try:
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                stop_file.write_text("SIGINT\n", encoding="utf-8")
            except Exception:
                pass
        try:
            rc = proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.terminate()
            rc = proc.wait(timeout=10)

    t_in.join(timeout=5)
    t_out.join(timeout=5)
    if feed_err and rc == 0:
        raise feed_err[0]
    stdout_text = b"".join(out_chunks).decode("utf-8", errors="replace")
    return rc, stdout_text, interrupted


def main() -> None:
    ap = argparse.ArgumentParser(description="Run RINGS Multi-Patient CUDA GPU Engine")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--graph", type=Path, default=REPO / ".runtime/java_graph/graph.bin")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--arch", default="sm_86")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--wave-size", type=int, default=8, help="Patients streamed per GPU wave (default: 8)")
    ap.add_argument("--kernel", choices=("csr_slab", "packed_tile", "chunked_pull"), default="csr_slab")
    ap.add_argument("--fuse-k", type=int, default=0, help="0=auto, 1, or 2")
    ap.add_argument("--no-cuda-graphs", action="store_true")
    ap.add_argument("--graph-burst", type=int, default=8)
    ap.add_argument("--no-hot-tiles", action="store_true")
    ap.add_argument("--no-sparse", action="store_true")
    ap.add_argument("--no-zero-skip", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--window-ms", type=int, default=0)
    ap.add_argument("--warmup-ms", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.001)
    ap.add_argument("--min-duration-ms", type=int, default=5)
    ap.add_argument("--collect-metrics", action="store_true", default=True)
    ap.add_argument("--no-metrics", dest="collect_metrics", action="store_false")
    ap.add_argument("--save-candidate-ids", action="store_true", default=True)
    ap.add_argument("--no-candidate-ids", dest="save_candidate_ids", action="store_false")
    ap.add_argument("--checkpoint-dir", type=Path)
    ap.add_argument("--checkpoint-every-sec", type=int, default=300)
    ap.add_argument("--checkpoint-keep", type=int, default=2)
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--no-resume", "--fresh", dest="resume", action="store_false", default=True)
    ap.add_argument("--progress-every-sec", type=int, default=5)
    ap.add_argument("--pause-file", type=Path)
    ap.add_argument("--pause-mode", choices=("wait", "exit"), default="wait")
    ap.add_argument("--gpu-pause-temp", type=float, default=80.0)
    ap.add_argument("--gpu-resume-temp", type=float, default=70.0)
    ap.add_argument("--cpu-pause-temp", type=float, default=88.0)
    ap.add_argument("--cpu-resume-temp", type=float, default=76.0)
    ap.add_argument("--gpu-power-limit-w", type=float, default=0.0)
    ap.add_argument("--gpu-max-clock-mhz", type=int, default=0)
    ap.add_argument("--gpu-duty-pct", type=int, default=100)
    ap.add_argument("--gpu-target-temp", type=float, default=0.0)
    ap.add_argument("--cpu-temp-file", type=str, default="")
    ap.add_argument("--no-thermal-watchdog", action="store_true")
    ap.add_argument("--stop-after-steps", type=int, default=0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.checkpoint_dir or (args.out_dir / "_checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pause_file = args.pause_file or (args.out_dir / "PAUSE")
    stop_file = args.out_dir / ".STOP"
    if stop_file.exists():
        stop_file.unlink()

    exe = ensure_gpu_binary(args.build_dir, arch=args.arch)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    channels = manifest.get("canonical_28_channels", run_multi.CANONICAL_28_CHANNELS)
    stimulus = str(manifest.get("stimulus_flywire_id", "720575940624963786"))
    scale_uv = float(manifest.get("scale_uv", 100.0))
    window_len_ms = args.window_ms if args.window_ms > 0 else int(manifest["window_ms"])
    expected_nodes = run_multi.read_graph_nodes(args.graph)

    patients = list(manifest["patients"])
    if args.limit > 0:
        patients = patients[:args.limit]
    total_cohort = len(patients)

    already_done = 0
    pending: list[dict] = []
    for p in patients:
        if args.resume and run_multi.is_patient_completed(
            args.out_dir, p,
            expected_steps=window_len_ms,
            expected_warmup=args.warmup_ms,
            expected_threshold=args.threshold,
            expected_min_dur=args.min_duration_ms,
            expected_nodes=expected_nodes,
            require_metrics=args.collect_metrics,
            require_candidate_ids=args.save_candidate_ids,
        ):
            already_done += 1
        else:
            pending.append(p)

    # Prioritize patients with existing valid checkpoints so interrupted work finishes first
    resumed_pats, fresh_pats = [], []
    for p in pending:
        ck = find_latest_patient_ckpt(ckpt_dir, p["patient_id"]) if args.resume else None
        if ck is not None:
            resumed_pats.append(p)
        else:
            fresh_pats.append(p)
    pending = resumed_pats + fresh_pats

    free_mb = run_multi.check_free_space_mb(args.out_dir)
    sys.stderr.write(
        f"[run_gpu] binary={exe.name} | total={total_cohort} completed={already_done} "
        f"pending={len(pending)} (resumable={len(resumed_pats)}) | batch={args.batch_size} "
        f"wave={args.wave_size} | free_disk={free_mb:.0f} MB\n"
    )
    sys.stderr.flush()

    if not pending:
        sys.stderr.write("[run_gpu] All requested patients are already completed and verified!\n")
        return

    wave_size = max(1, args.wave_size)
    wave_tels = []
    cohort_done = already_done
    t_all = time.perf_counter()

    for w_idx, w_start in enumerate(range(0, len(pending), wave_size), start=1):
        wave = pending[w_start : w_start + wave_size]
        items = []
        for p in wave:
            arr, sha, w_start_ms = run_multi._prepare_manifest_patient_drive(
                p, channels=channels, window_len_ms=window_len_ms, scale_uv=scale_uv
            )
            ck_path = ""
            if args.resume:
                ck_f = find_latest_patient_ckpt(ckpt_dir, p["patient_id"])
                if ck_f is not None:
                    hdr = run_multi.inspect_checkpoint_header(ck_f)
                    if run_multi.is_checkpoint_compatible(
                        hdr,
                        patient_id=p["patient_id"],
                        drive_sha256=sha,
                        total_steps=window_len_ms,
                        warmup=args.warmup_ms,
                        threshold=args.threshold,
                        minimum=args.min_duration_ms,
                        collect_metrics=args.collect_metrics,
                        expected_nodes=expected_nodes,
                    ):
                        ck_path = str(ck_f)
            items.append({
                "patient_id": p["patient_id"],
                "group": p["group"],
                "drive_sha256": sha,
                "start_ms": w_start_ms,
                "end_ms": w_start_ms + arr.shape[0],
                "drive": arr,
                "checkpoint_in": ck_path,
            })

        payload = run_multi.pack_ringsmdv_stream(items)
        tel_path = args.out_dir / f"_gpu_telemetry_wave_{w_idx:03d}.json"
        cmd = [
            str(exe),
            "--graph", str(args.graph),
            "--stimulus", stimulus,
            "--stream-stdin",
            "--batch-size", str(min(args.batch_size, len(items))),
            "--kernel", args.kernel,
            "--fuse-k", str(args.fuse_k),
            "--graph-burst", str(args.graph_burst),
            "--threshold", str(args.threshold),
            "--min-duration-ms", str(args.min_duration_ms),
            "--warmup-ms", str(args.warmup_ms),
            "--out-dir", str(args.out_dir),
            "--checkpoint-dir", str(ckpt_dir),
            "--checkpoint-every-sec", str(args.checkpoint_every_sec),
            "--checkpoint-keep", str(args.checkpoint_keep),
            "--progress-every-sec", str(args.progress_every_sec),
            "--pause-file", str(pause_file),
            "--stop-file", str(stop_file),
            "--pause-mode", args.pause_mode,
            "--gpu-pause-temp", str(args.gpu_pause_temp),
            "--gpu-resume-temp", str(args.gpu_resume_temp),
            "--cpu-pause-temp", str(args.cpu_pause_temp),
            "--cpu-resume-temp", str(args.cpu_resume_temp),
            "--gpu-power-limit-w", str(args.gpu_power_limit_w),
            "--gpu-max-clock-mhz", str(args.gpu_max_clock_mhz),
            "--gpu-duty-pct", str(args.gpu_duty_pct),
            "--gpu-target-temp", str(args.gpu_target_temp),
            "--cohort-done", str(cohort_done),
            "--cohort-total", str(total_cohort),
            "--telemetry-json", str(tel_path),
        ]
        if args.collect_metrics:
            cmd.append("--collect-metrics")
        if args.save_candidate_ids:
            cmd.append("--save-candidate-ids")
        if not args.keep_checkpoints:
            cmd.append("--delete-ckpt-on-complete")
        if args.no_cuda_graphs:
            cmd.append("--no-cuda-graphs")
        if args.no_hot_tiles:
            cmd.append("--no-hot-tiles")
        if args.no_sparse:
            cmd.append("--no-sparse")
        if args.no_zero_skip:
            cmd.append("--no-zero-skip")
        if args.no_thermal_watchdog:
            cmd.append("--no-thermal-watchdog")
        if args.cpu_temp_file:
            cmd.extend(["--cpu-temp-file", args.cpu_temp_file])
        if args.stop_after_steps > 0:
            cmd.extend(["--stop-after-steps", str(args.stop_after_steps), "--export-final-ckpt"])

        rc, _stdout, interrupted = run_gpu_streaming(cmd, payload, stop_file)
        if tel_path.is_file():
            wave_tels.append(json.loads(tel_path.read_text(encoding="utf-8")))
        if rc == EXIT_PAUSED or interrupted:
            sys.stderr.write("[run_gpu] Paused safely. Re-run the same command to resume.\n")
            sys.exit(EXIT_PAUSED)
        if rc != 0:
            raise RuntimeError(f"rings_gpu_multi.exe failed with exit code {rc}")
        cohort_done += len(items)

    total_sec = time.perf_counter() - t_all
    (args.out_dir / "gpu_study_telemetry.json").write_text(
        json.dumps({"total_wall_seconds": total_sec, "waves": wave_tels}, indent=2),
        encoding="utf-8",
    )
    sys.stderr.write(f"[run_gpu] DONE in {total_sec:.2f}s.\n")


if __name__ == "__main__":
    main()
