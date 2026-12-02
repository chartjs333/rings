#!/usr/bin/env python3
"""Python orchestrator for the RINGS Multi-Patient Java CPU Engine.

Streams prepared 28-channel 1000 Hz EEG windows directly into the Java engine over stdin
(RINGSMDV binary stream) so zero intermediate float64 EEG files are written to disk.

Reliability & usability features:
  - Immediate atomic save of every completed patient (.responses.bin + .summary.json)
    with automatic cleanup of that patient's temporary mid-recording .ckpt.bin.
  - Periodic mid-recording RINGSCHK v2 checkpointing (default every 120s) preserving exact
    independent per-channel clocks for 100% bit-identical resume.
  - Live unbuffered terminal progress (patient index/total, min/avg/max ms, active channels,
    speed in pat-s/s, patient & cohort ETA, heap MB).
  - Automatic resume ON by default: skips valid completed patients and automatically resumes
    interrupted patients from compatible RINGSCHK v2 checkpoints.
  - Safe laptop-cooling pause via sentinel file (<out-dir>/PAUSE, wait or exit mode),
    graceful Ctrl+C checkpoint flush, and optional automatic thermal cooldowns.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
JAVA_SRC_DIR = HERE / "java"
sys.path.insert(0, str(REPO / "eeg"))
import eeg_input  # noqa: E402

EXIT_PAUSED = 42

CANONICAL_28_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
    "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8",
    "Fz", "Cz", "Pz", "FC1", "FC2", "CP1", "CP2", "FC5",
    "FC6", "CP5", "CP6", "Fcz",
]

CORE_JAVA_FILES = [
    "SharedFlyWireGraph.java",
    "PatientScorer.java",
    "LiveVizHub.java",
    "CheckpointIO.java",
    "MultiKernel.java",
    "MultiPatientEngine.java",
    "MultiPatientMain.java",
]


def compile_multi_java(build_dir: Path, *, scalar_only: bool = False) -> tuple[list[str], bool]:
    """Compiles MultiPatientEngine (with AVX2 Vector API if available, else pure Java 21)."""
    java = shutil.which("java")
    javac = shutil.which("javac")
    if not java:
        raise RuntimeError("JDK 21+ required on PATH (java not found)")
    build_dir.mkdir(parents=True, exist_ok=True)

    sources = [str(JAVA_SRC_DIR / name) for name in CORE_JAVA_FILES]
    vec_src = JAVA_SRC_DIR / "MultiVectorKernels.java"
    stamp_file = build_dir / ".compile_stamp.json"

    all_inputs = [Path(s) for s in sources] + ([] if scalar_only else [vec_src])
    sig = {
        "scalar_only": scalar_only,
        "mtimes": {p.name: p.stat().st_mtime_ns for p in all_inputs if p.is_file()},
    }
    if stamp_file.is_file():
        try:
            old = json.loads(stamp_file.read_text(encoding="utf-8"))
            if old.get("sig") == sig:
                use_vec = bool(old.get("use_vec"))
                base_cmd = [java]
                if use_vec:
                    base_cmd.extend(["--add-modules", "jdk.incubator.vector"])
                return base_cmd, use_vec
        except Exception:
            pass

    use_vec = False
    if not scalar_only and vec_src.is_file():
        compiler = [javac] if javac else [java, "-m", "jdk.compiler/com.sun.tools.javac.Main"]
        res = subprocess.run(
            [*compiler, "--add-modules", "jdk.incubator.vector", "-encoding", "UTF-8",
             "-d", str(build_dir), *sources, str(vec_src)],
            capture_output=True, text=True,
        )
        if res.returncode == 0:
            use_vec = True

    if not use_vec:
        compiler = [javac, "--release", "21"] if javac else [java, "-m", "jdk.compiler/com.sun.tools.javac.Main", "--release", "21"]
        subprocess.run(
            [*compiler, "-encoding", "UTF-8", "-d", str(build_dir), *sources],
            check=True,
        )

    stamp_file.write_text(json.dumps({"sig": sig, "use_vec": use_vec}), encoding="utf-8")
    base_cmd = [java]
    if use_vec:
        base_cmd.extend(["--add-modules", "jdk.incubator.vector"])
    return base_cmd, use_vec


def load_ringseeg_drive(drive_path: Path) -> tuple[np.ndarray, str]:
    """Loads a pre-built RINGSEEG binary drive file and computes its exact SHA-256."""
    raw = Path(drive_path).read_bytes()
    if len(raw) < 16:
        raise ValueError(f"Truncated RINGSEEG file: {drive_path}")
    magic, samples, ch = struct.unpack("<8sII", raw[:16])
    if magic != b"RINGSEEG" or ch != 28 or len(raw) != 16 + 8 * samples * ch:
        raise ValueError(f"Invalid RINGSEEG header/size in {drive_path}")
    arr = np.frombuffer(raw[16:], dtype="<f8").reshape((samples, ch)).copy()
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in {drive_path}")
    return arr, hashlib.sha256(raw).hexdigest()


def prepare_patient_drive_array(
    recording_path: Path,
    *,
    channels: list[str] = CANONICAL_28_CHANNELS,
    window_start_ms: int,
    window_ms: int,
    scale_uv: float = 100.0,
) -> tuple[np.ndarray, str, dict]:
    """Prepares an exact 28-channel 1000 Hz float64 drive matrix strictly in RAM.

    Reuses eeg_input._read_eeglab, eeg_input._window, and exact scipy.signal.resample_poly
    (Kaiser 5.0, linear boundary extension, signed uV / scale_uv) so output bytes and SHA-256
    are 100% bit-identical to eeg_input.prepare_drive without writing intermediate float64 files.
    """
    from fractions import Fraction
    from scipy.signal import resample_poly

    recording_path = Path(recording_path)
    names = eeg_input._labels(channels, "montage_names")
    scale = eeg_input._number(scale_uv, "scale_uv", positive=True)
    values, info, _sources = eeg_input._read_eeglab(recording_path, epoch=None)
    source_names = eeg_input._labels(info["source_channels"], "recording")
    lookup = {name.casefold(): i for i, name in enumerate(source_names)}
    missing = [name for name in names if name.casefold() not in lookup]
    if missing:
        raise ValueError("Missing montage channels: " + ", ".join(missing))
    picks = [lookup[name.casefold()] for name in names]
    start, stop, window = eeg_input._window(
        info, len(values),
        event_code=None, event_occurrence=1,
        window_start_ms=window_start_ms, window_ms=window_ms,
        max_seconds=None, epoch=None,
    )
    selected = np.array(values[start:stop, picks], dtype=np.float64, copy=True)
    if selected.ndim != 2 or selected.shape[1] != 28 or not np.isfinite(selected).all():
        raise ValueError("Selected EEG data must be finite")
    rate = eeg_input._number(info["source_sfreq_hz"], "source sampling rate", positive=True)
    ratio = Fraction(1000 / rate).limit_denominator(10000)
    extension = "edge" if len(selected) == 1 else "line"
    if ratio != 1:
        selected = resample_poly(
            selected, ratio.numerator, ratio.denominator, axis=0,
            window=("kaiser", 5.0), padtype=extension,
        )
    limit_s = window["requested_duration_s"]
    if limit_s is not None:
        selected = selected[: int(math.floor(limit_s * 1000 + 1e-9))]
    drive = np.ascontiguousarray(selected / scale, dtype="<f8")
    if not np.isfinite(drive).all() or drive.shape != (window_ms, 28):
        raise ValueError(f"Expected finite drive ({window_ms}, 28), got {drive.shape}")

    h = hashlib.sha256()
    h.update(struct.pack("<8sII", b"RINGSEEG", drive.shape[0], drive.shape[1]))
    h.update(drive.tobytes(order="C"))
    return drive, h.hexdigest(), {"window": window, "srate": rate, "channels": names}


def pack_ringsmdv_stream(items: list[dict]) -> bytes:
    """Packs multiple prepared drives into a single RINGSMDV binary buffer for zero-disk stdin streaming."""
    chunks = [b"RINGSMDV", struct.pack("<i", len(items))]
    for it in items:
        arr = np.ascontiguousarray(it["drive"], dtype="<f8")
        steps, ch = arr.shape
        for field in (it["patient_id"], it["group"], it["drive_sha256"]):
            b = field.encode("utf-8")
            chunks.append(struct.pack("<i", len(b)))
            chunks.append(b)
        chunks.append(struct.pack("<iiii", int(it["start_ms"]), int(it["end_ms"]), int(steps), int(ch)))
        ck_b = str(it.get("checkpoint_in") or "").encode("utf-8")
        chunks.append(struct.pack("<i", len(ck_b)))
        chunks.append(ck_b)
        chunks.append(arr.tobytes())
    return b"".join(chunks)


def check_free_space_mb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / 1048576.0


def read_graph_nodes(graph_path: Path) -> int | None:
    try:
        with Path(graph_path).open("rb") as f:
            hdr = f.read(24)
        if len(hdr) < 24:
            return None
        magic, nodes, _edges = struct.unpack("<8sQQ", hdr)
        return int(nodes) if magic == b"RINGSCSR" else None
    except Exception:
        return None


def _read_java_utf(f) -> str:
    raw_len = f.read(2)
    if len(raw_len) < 2:
        raise EOFError("Truncated Java UTF length")
    (n,) = struct.unpack(">H", raw_len)
    data = f.read(n)
    if len(data) < n:
        raise EOFError("Truncated Java UTF payload")
    return data.decode("utf-8")


def inspect_checkpoint_header(ckpt_path: Path) -> dict | None:
    """Reads and validates the header of a RINGSCHK v1/v2 checkpoint file without loading node arrays."""
    if not ckpt_path.is_file():
        return None
    try:
        size = ckpt_path.stat().st_size
        with ckpt_path.open("rb") as f:
            magic = f.read(8)
            if magic != b"RINGSCHK":
                return None
            (version,) = struct.unpack(">i", f.read(4))
            if version not in (1, 2):
                return None
            patient_id = _read_java_utf(f)
            group = _read_java_utf(f)
            drive_sha256 = _read_java_utf(f)
            nodes, completed_steps = struct.unpack(">ii", f.read(8))
            if version >= 2:
                ch_tick = list(struct.unpack(">28i", f.read(28 * 4)))
            else:
                ch_tick = [completed_steps] * 28
            total_steps, warmup, threshold, minimum, collect_metrics = struct.unpack(">iidi?", f.read(21))
        # Quick sanity check that the file is not truncated before the dynamic arrays
        min_body_bytes = nodes * 28 * (8 + 8 + 4 + 1)
        if nodes <= 0 or size < min_body_bytes:
            return None
        return {
            "version": int(version),
            "patient_id": patient_id,
            "group": group,
            "drive_sha256": drive_sha256,
            "nodes": int(nodes),
            "completed_steps": int(completed_steps),
            "channel_tick": ch_tick,
            "avg_steps": sum(ch_tick) / 28.0,
            "max_steps": max(ch_tick),
            "total_steps": int(total_steps),
            "warmup": int(warmup),
            "threshold": float(threshold),
            "minimum": int(minimum),
            "collect_metrics": bool(collect_metrics),
            "bytes": size,
        }
    except Exception:
        return None


def is_checkpoint_compatible(
    hdr: dict | None,
    *,
    patient_id: str,
    drive_sha256: str,
    total_steps: int,
    warmup: int,
    threshold: float,
    minimum: int,
    collect_metrics: bool,
    expected_nodes: int | None = None,
) -> bool:
    if hdr is None:
        return False
    if expected_nodes is not None and hdr["nodes"] != expected_nodes:
        return False
    if hdr["patient_id"] != patient_id:
        return False
    if drive_sha256 and hdr["drive_sha256"] and hdr["drive_sha256"].lower() != drive_sha256.lower():
        return False
    return (
        hdr["total_steps"] == total_steps
        and hdr["warmup"] == warmup
        and math.isclose(hdr["threshold"], threshold, rel_tol=0.0, abs_tol=1e-15)
        and hdr["minimum"] == minimum
        and hdr["collect_metrics"] == collect_metrics
    )


def is_patient_completed(
    out_dir: Path,
    patient: str | dict,
    *,
    expected_steps: int | None = None,
    expected_warmup: int | None = None,
    expected_threshold: float | None = None,
    expected_min_dur: int | None = None,
    expected_nodes: int | None = None,
    require_metrics: bool = False,
    require_candidate_ids: bool = False,
) -> bool:
    """Checks that both <pid>.responses.bin and <pid>.summary.json exist, are non-corrupt, and match run settings."""
    patient_id = patient if isinstance(patient, str) else patient["patient_id"]
    map_f = out_dir / f"{patient_id}.responses.bin"
    sum_f = out_dir / f"{patient_id}.summary.json"
    if not (map_f.is_file() and sum_f.is_file()):
        return False
    map_size = map_f.stat().st_size
    if map_size < 32:
        return False
    try:
        with map_f.open("rb") as f:
            raw_hdr = f.read(32)
        magic, nodes, ch, scored, minimum, thresh = struct.unpack("<8sIIIId", raw_hdr)
        if magic != b"RINGSEGR" or ch != 28 or map_size != 32 + nodes * ch:
            return False
        if expected_nodes is not None and nodes != expected_nodes:
            return False
        meta = json.loads(sum_f.read_text(encoding="utf-8"))
        if meta.get("patient_id") != patient_id or not isinstance(meta.get("responders"), list):
            return False
        if isinstance(patient, dict):
            if "window_start_ms" in patient and int(meta.get("window_start_ms", -1)) != int(patient["window_start_ms"]):
                return False
            if "group" in patient and meta.get("group") != patient["group"]:
                return False
        if expected_steps is not None:
            if int(meta.get("steps", -1)) != expected_steps:
                return False
            if isinstance(patient, dict) and "window_start_ms" in patient:
                if int(meta.get("window_end_ms", -1)) != int(patient["window_start_ms"]) + expected_steps:
                    return False
        if expected_warmup is not None:
            if int(meta.get("warmup_ms", -1)) != expected_warmup:
                return False
            if expected_steps is not None and scored != expected_steps - expected_warmup:
                return False
        if expected_min_dur is not None:
            if minimum != expected_min_dur or int(meta.get("min_duration_ms", -1)) != expected_min_dur:
                return False
        if expected_threshold is not None:
            if not math.isclose(thresh, expected_threshold, rel_tol=0.0, abs_tol=1e-15):
                return False
            if not math.isclose(float(meta.get("threshold", -1.0)), expected_threshold, rel_tol=0.0, abs_tol=1e-15):
                return False
        if require_metrics and not bool(meta.get("collect_metrics")):
            return False
        if require_candidate_ids:
            chs = meta.get("channels", [])
            if len(chs) != 28 or not all("potential_candidate_flywire_ids" in c for c in chs):
                return False
        return True
    except Exception:
        return False


def _prepare_manifest_patient_drive(
    p: dict, *, channels: list[str], window_len_ms: int, scale_uv: float
) -> tuple[np.ndarray, str, int]:
    """Loads EEG drive either from prebuilt RINGSEEG drive_bin (synthetic tests) or raw EEGLAB .set in RAM."""
    w_start_ms = int(p.get("window_start_ms", 0))
    if p.get("drive_bin"):
        arr, sha = load_ringseeg_drive(Path(p["drive_bin"]))
        if window_len_ms > 0 and arr.shape[0] > window_len_ms:
            arr = np.ascontiguousarray(arr[:window_len_ms], dtype="<f8")
            h = hashlib.sha256()
            h.update(struct.pack("<8sII", b"RINGSEEG", arr.shape[0], arr.shape[1]))
            h.update(arr.tobytes(order="C"))
            sha = h.hexdigest()
        return arr, sha, w_start_ms
    arr, sha, _meta = prepare_patient_drive_array(
        Path(p["path"]),
        channels=channels,
        window_start_ms=w_start_ms,
        window_ms=window_len_ms,
        scale_uv=scale_uv,
    )
    return arr, sha, w_start_ms


def _run_java_streaming(
    cmd: list[str],
    payload: bytes,
    stop_file: Path | None,
) -> tuple[int, str, bool]:
    """Launches Java streaming stdin payload & inheriting stderr live, handling Ctrl+C gracefully."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,  # Stream Java live progress/saved/ckpt/pause messages directly to terminal!
    )

    feed_err: list[BaseException] = []

    def _feed_stdin() -> None:
        try:
            assert proc.stdin is not None
            proc.stdin.write(payload)
            proc.stdin.flush()
            proc.stdin.close()
        except BrokenPipeError:
            pass
        except BaseException as exc:  # pragma: no cover
            feed_err.append(exc)

    stdout_lines: list[str] = []

    def _read_stdout() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace")
            if line.startswith("LIVE_VIZ_URL="):
                sys.stdout.write(line)
                sys.stdout.flush()
            else:
                stdout_lines.append(line)

    t_in = threading.Thread(target=_feed_stdin, daemon=True)
    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_in.start()
    t_out.start()

    interrupted = False
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        interrupted = True
        sys.stderr.write(
            "\n[run_multi] Ctrl+C received - waiting for Java to finish current step & flush exact checkpoint...\n"
        )
        sys.stderr.flush()
        if stop_file is not None:
            try:
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                stop_file.write_text("stop\n", encoding="utf-8")
            except Exception:
                pass
        # Wait up to 45s while ignoring any stray duplicate SIGINT unless user hits Ctrl+C again after delay
        deadline = time.monotonic() + 45.0
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                sys.stderr.write("[run_multi] Timeout waiting for Java graceful exit; terminating.\n")
                sys.stderr.flush()
                proc.terminate()
                rc = proc.wait(timeout=10)
                break
            try:
                rc = proc.wait(timeout=min(1.0, rem))
                break
            except subprocess.TimeoutExpired:
                continue
            except KeyboardInterrupt:
                sys.stderr.write("[run_multi] Second Ctrl+C received - still waiting briefly for checkpoint flush...\n")
                sys.stderr.flush()
                continue
    finally:
        t_in.join(timeout=2.0)
        t_out.join(timeout=5.0)
        if stop_file is not None:
            try:
                stop_file.unlink(missing_ok=True)
            except Exception:
                pass

    if feed_err and rc == 0:
        raise RuntimeError(f"Failed feeding stdin to Java: {feed_err[0]}")
    return rc, "".join(stdout_lines), interrupted


def run_manifest_study(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    patients = list(manifest["patients"])
    if args.limit > 0:
        patients = patients[: args.limit]
    if args.patient_ids:
        wanted = set(args.patient_ids.split(","))
        patients = [p for p in patients if p["patient_id"] in wanted]
    if not patients:
        raise ValueError("No patients selected from manifest")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir: Path | None
    if args.no_checkpoints:
        ckpt_dir = None
    elif args.checkpoint_dir is not None:
        ckpt_dir = args.checkpoint_dir.resolve()
    else:
        ckpt_dir = out_dir / "_checkpoints"
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    pause_file: Path | None = None
    if args.pause_file:
        pause_file = Path(args.pause_file).resolve()
    elif args.pause_file is None:
        pause_file = out_dir / "PAUSE"

    stop_file = (ckpt_dir / ".STOP") if ckpt_dir is not None else (out_dir / ".STOP")
    stop_file.unlink(missing_ok=True)

    free_mb = check_free_space_mb(out_dir)
    min_req_mb = max(300.0, len(patients) * 4.5 + (150.0 if ckpt_dir is not None else 0.0))
    if free_mb < min_req_mb:
        raise RuntimeError(
            f"Insufficient free disk space in {out_dir}: {free_mb:.1f} MB < {min_req_mb:.1f} MB required"
        )

    build_dir = args.build_dir.resolve() if args.build_dir else (out_dir / "_java_classes")
    java_base, use_vec = compile_multi_java(build_dir, scalar_only=args.scalar)

    channels = manifest.get("canonical_28_channels", CANONICAL_28_CHANNELS)
    stimulus = str(manifest.get("stimulus_flywire_id", "720575940624963786"))
    scale_uv = float(manifest.get("scale_uv", 100.0))
    threshold = float(args.threshold if args.threshold is not None else manifest.get("threshold", 0.001))
    min_dur = int(args.min_duration_ms if args.min_duration_ms is not None else manifest.get("min_duration_ms", 5))
    window_ms_override = args.window_ms
    expected_nodes = read_graph_nodes(args.graph)

    require_metrics = bool(args.collect_metrics and not args.allow_missing_metrics)
    require_cand_ids = bool(args.save_candidate_ids and not args.allow_missing_metrics)

    pending_resumed = []
    pending_fresh = []
    skipped_done = 0
    for p in patients:
        exp_steps = int(window_ms_override if window_ms_override > 0 else p["window_ms"])
        if args.resume and is_patient_completed(
            out_dir,
            p,
            expected_steps=exp_steps,
            expected_warmup=args.warmup_ms,
            expected_threshold=threshold,
            expected_min_dur=min_dur,
            expected_nodes=expected_nodes,
            require_metrics=require_metrics,
            require_candidate_ids=require_cand_ids,
        ):
            skipped_done += 1
            # Clean any orphaned checkpoint of an already completed patient
            if ckpt_dir is not None and not args.keep_checkpoints:
                (ckpt_dir / f"{p['patient_id']}.ckpt.bin").unlink(missing_ok=True)
            continue
        ck_path = (ckpt_dir / f"{p['patient_id']}.ckpt.bin") if ckpt_dir is not None else None
        if args.resume and ck_path is not None and ck_path.is_file():
            pending_resumed.append(p)
        else:
            pending_fresh.append(p)

    # Prioritize patients with existing mid-recording checkpoints first so interrupted work completes immediately!
    pending = pending_resumed + pending_fresh

    print(
        f"[run_multi] total={len(patients)}, already_done={skipped_done}, pending={len(pending)} "
        f"(with_ckpt={len(pending_resumed)}), mode={args.mode}, threads={args.threads}, "
        f"batch_size={args.batch_size}, fuse_k={args.fuse_k}, wave_size={args.wave_size}, "
        f"kernel={'vector-256' if use_vec else 'scalar'}, free_disk={free_mb:.1f} MB",
        flush=True,
    )
    if ckpt_dir is not None:
        print(
            f"[run_multi] Checkpoints: {ckpt_dir} (every {args.checkpoint_every_sec}s, "
            f"{'kept' if args.keep_checkpoints else 'auto-deleted on patient save'})",
            flush=True,
        )
    if pause_file is not None:
        print(
            f"[run_multi] Safe pause ({args.pause_mode}): create '{pause_file}' to park at 0% CPU "
            f"(delete to resume), or press Ctrl+C to flush checkpoint & exit safely.",
            flush=True,
        )
    if args.cooldown_seconds > 0 and (args.cooldown_every_patients > 0 or args.cooldown_every_minutes > 0):
        print(
            f"[run_multi] Thermal cooldown: {args.cooldown_seconds}s at 0% CPU "
            f"(every_patients={args.cooldown_every_patients}, every_minutes={args.cooldown_every_minutes})",
            flush=True,
        )

    if not pending:
        print("[run_multi] All selected patients already completed. Nothing to run.", flush=True)
        return 0

    wave_size = args.wave_size if args.wave_size > 0 else len(pending)
    study_t0 = time.perf_counter()
    wave_reports = []
    done_before_wave = skipped_done

    for w_idx, w_start in enumerate(range(0, len(pending), wave_size), 1):
        wave_pats = pending[w_start : w_start + wave_size]
        prep_t0 = time.perf_counter()
        stream_items = []
        resumed_in_wave = 0
        for p in wave_pats:
            w_len_ms = int(window_ms_override if window_ms_override > 0 else p["window_ms"])
            arr, sha, w_start_ms = _prepare_manifest_patient_drive(
                p, channels=channels, window_len_ms=w_len_ms, scale_uv=scale_uv
            )
            ckpt_in = ""
            if args.resume and ckpt_dir is not None:
                cand_ck = ckpt_dir / f"{p['patient_id']}.ckpt.bin"
                if cand_ck.is_file():
                    hdr = inspect_checkpoint_header(cand_ck)
                    if is_checkpoint_compatible(
                        hdr,
                        patient_id=p["patient_id"],
                        drive_sha256=sha,
                        total_steps=arr.shape[0],
                        warmup=args.warmup_ms,
                        threshold=threshold,
                        minimum=min_dur,
                        collect_metrics=bool(args.collect_metrics),
                        expected_nodes=expected_nodes,
                    ):
                        assert hdr is not None
                        ckpt_in = str(cand_ck)
                        resumed_in_wave += 1
                        print(
                            f"[run_multi] Auto-resume {p['patient_id']} from checkpoint "
                            f"min={hdr['completed_steps']}/avg={hdr['avg_steps']:.0f}/max={hdr['max_steps']} "
                            f"/ {hdr['total_steps']} ms ({100.0 * hdr['avg_steps'] / hdr['total_steps']:.1f}%)",
                            flush=True,
                        )
                    else:
                        print(
                            f"[run_multi] WARNING: ignoring incompatible/corrupt checkpoint {cand_ck.name}; "
                            f"starting {p['patient_id']} from 0 ms.",
                            flush=True,
                        )
            stream_items.append({
                "patient_id": p["patient_id"],
                "group": p["group"],
                "drive_sha256": sha,
                "start_ms": w_start_ms,
                "end_ms": w_start_ms + arr.shape[0],
                "drive": arr,
                "checkpoint_in": ckpt_in,
            })
        payload = pack_ringsmdv_stream(stream_items)
        prep_sec = time.perf_counter() - prep_t0
        del stream_items

        tel_file = out_dir / f"_telemetry_wave_{w_idx:03d}.json"
        cmd = [
            *java_base,
            f"-Xmx{args.xmx}",
            "-Dfile.encoding=UTF-8",
            "-XX:-UseFMA",
            f"-Drings.multi.tileDepth={args.tile_depth}",
            *(["-Drings.multi.scalar=true"] if args.scalar else []),
            "-cp", str(build_dir),
            "MultiPatientMain",
            "--graph", str(args.graph),
            "--stimulus", stimulus,
            "--stream-stdin",
            "--mode", args.mode,
            "--threads", str(args.threads),
            "--batch-size", str(args.batch_size),
            "--fuse-k", str(args.fuse_k),
            "--threshold", str(threshold),
            "--min-duration-ms", str(min_dur),
            "--warmup-ms", str(args.warmup_ms),
            "--jit-warmup-steps", str(args.jit_warmup_steps),
            "--out-dir", str(out_dir),
            "--telemetry-json", str(tel_file),
            "--progress-every-sec", str(args.progress_every_sec),
            "--cohort-done", str(done_before_wave),
            "--cohort-total", str(len(patients)),
            *(["--checkpoint-dir", str(ckpt_dir), "--checkpoint-every-sec", str(args.checkpoint_every_sec)] if ckpt_dir is not None else []),
            *(["--delete-ckpt-on-complete"] if (ckpt_dir is not None and not args.keep_checkpoints) else []),
            *(["--pause-file", str(pause_file), "--pause-mode", args.pause_mode] if pause_file is not None else []),
            "--stop-file", str(stop_file),
            *(["--cooldown-every-patients", str(args.cooldown_every_patients)] if args.cooldown_every_patients > 0 else []),
            *(["--cooldown-every-minutes", str(args.cooldown_every_minutes)] if args.cooldown_every_minutes > 0 else []),
            *(["--cooldown-seconds", str(args.cooldown_seconds)] if args.cooldown_seconds > 0 else []),
            *(["--collect-metrics"] if args.collect_metrics else []),
            *(["--save-candidate-ids"] if args.save_candidate_ids else []),
            *(["--no-save-maps"] if args.no_save_maps else []),
            *(["--quiet-progress"] if args.quiet_progress else []),
            *(["--live-port", str(args.live_port), "--live-sample-ms", str(args.live_sample_ms)] if args.live_port >= 0 else []),
        ]

        print(
            f"[run_multi] Wave {w_idx}: {len(wave_pats)} patient(s) prepared in {prep_sec:.2f}s "
            f"({len(payload) / 1048576.0:.1f} MB in RAM, resumed={resumed_in_wave}), launching Java...",
            flush=True,
        )
        run_t0 = time.perf_counter()
        rc, _stdout_txt, interrupted = _run_java_streaming(cmd, payload, stop_file)
        run_sec = time.perf_counter() - run_t0
        del payload

        if rc in (EXIT_PAUSED, 130) or interrupted:
            completed_now = sum(
                1
                for p in patients
                if is_patient_completed(
                    out_dir,
                    p,
                    expected_steps=int(window_ms_override if window_ms_override > 0 else p["window_ms"]),
                    expected_warmup=args.warmup_ms,
                    expected_threshold=threshold,
                    expected_min_dur=min_dur,
                    expected_nodes=expected_nodes,
                    require_metrics=require_metrics,
                    require_candidate_ids=require_cand_ids,
                )
            )
            ck_count = len(list(ckpt_dir.glob("*.ckpt.bin"))) if ckpt_dir is not None else 0
            print(
                f"[run_multi] Safely paused (exit={rc}): completed={completed_now}/{len(patients)}, "
                f"saved_checkpoints={ck_count}. Re-run the exact same command to resume automatically.",
                flush=True,
            )
            return EXIT_PAUSED if rc == EXIT_PAUSED else 130

        if rc != 0:
            raise RuntimeError(f"Java wave {w_idx} failed with exit code {rc}")

        if tel_file.is_file():
            tel = json.loads(tel_file.read_text(encoding="utf-8"))
            tel["prep_seconds"] = round(prep_sec, 4)
            tel["subprocess_wall_seconds"] = round(run_sec, 4)
            tel["wave_index"] = w_idx
            tel["patient_count"] = len(wave_pats)
            wave_reports.append(tel)
            r0 = tel["runs"][-1]
            done_before_wave += len(wave_pats)
            elapsed_total = time.perf_counter() - study_t0
            print(
                f"[run_multi] Wave {w_idx} DONE ({done_before_wave}/{len(patients)}): "
                f"sim={r0['simulation_seconds']:.2f}s, wall={r0['total_wall_seconds']:.2f}s, "
                f"throughput={r0['throughput']:.4f} pat-s/s, heap={r0['used_heap_mb']:.0f} MB, "
                f"gc={r0['gc_count']} ({r0['gc_time_seconds']:.2f}s), total_elapsed={elapsed_total:.1f}s",
                flush=True,
            )
        else:
            done_before_wave += len(wave_pats)

        # Inter-wave cooldown if configured and more waves remain
        has_more_waves = (w_start + wave_size) < len(pending)
        if has_more_waves and args.cooldown_every_patients > 0 and args.cooldown_seconds > 0:
            if len(wave_pats) >= args.cooldown_every_patients or (
                (w_start + len(wave_pats)) % args.cooldown_every_patients == 0
            ):
                print(
                    f"[run_multi] Thermal cooldown between waves: sleeping {args.cooldown_seconds}s at 0% CPU...",
                    flush=True,
                )
                try:
                    time.sleep(args.cooldown_seconds)
                except KeyboardInterrupt:
                    print("[run_multi] Stopped cleanly during inter-wave cooldown.", flush=True)
                    return 130

    summary_path = out_dir / "study_run_telemetry.json"
    summary_path.write_text(
        json.dumps({"total_elapsed_seconds": time.perf_counter() - study_t0, "waves": wave_reports}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[run_multi] Finished all pending patients in {time.perf_counter() - study_t0:.2f}s. "
        f"Telemetry: {summary_path}",
        flush=True,
    )
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="RINGS Multi-Patient Engine orchestrator")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--graph", type=Path, default=REPO / ".runtime/java_graph/graph.bin")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--mode", default="batch_fused", choices=["sequential", "parallel_shared", "batch_fused"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--wave-size", type=int, default=8, help="Patients per JVM wave (0 = all pending in one JVM)")
    ap.add_argument("--fuse-k", type=int, default=2)
    ap.add_argument("--tile-depth", type=int, default=8)
    ap.add_argument("--xmx", default="6g")
    ap.add_argument("--window-ms", type=int, default=0, help="Override window length in ms (0 = use manifest)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--min-duration-ms", type=int, default=None)
    ap.add_argument("--warmup-ms", type=int, default=0)
    ap.add_argument("--jit-warmup-steps", type=int, default=0)
    ap.add_argument("--collect-metrics", action="store_true")
    ap.add_argument("--save-candidate-ids", action="store_true")
    ap.add_argument("--no-save-maps", action="store_true")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True,
                    help="Auto-skip completed patients and resume from checkpoints (default: ON)")
    ap.add_argument("--no-resume", "--fresh", dest="resume", action="store_false",
                    help="Disable auto-resume and recompute all selected patients from 0 ms")
    ap.add_argument("--allow-missing-metrics", action="store_true",
                    help="Treat verified existing maps without collect_metrics as completed when resuming")
    ap.add_argument("--checkpoint-dir", type=Path, default=None,
                    help="Directory for periodic & pause checkpoints (default: <out-dir>/_checkpoints)")
    ap.add_argument("--no-checkpoints", action="store_true",
                    help="Disable periodic mid-recording checkpoints")
    ap.add_argument("--checkpoint-every-sec", type=int, default=120,
                    help="Periodic mid-recording checkpoint interval in seconds (default: 120, 0 = only on pause/stop)")
    ap.add_argument("--keep-checkpoints", action="store_true",
                    help="Keep per-patient .ckpt.bin files after patient completion (default: auto-delete)")
    ap.add_argument("--progress-every-sec", type=int, default=5,
                    help="Live terminal progress interval in seconds (default: 5, 0 = disabled)")
    ap.add_argument("--quiet-progress", action="store_true",
                    help="Suppress live [START]/[PROGRESS]/[SAVED] status lines")
    ap.add_argument("--pause-file", default=None,
                    help="Sentinel file path for safe pause (default: <out-dir>/PAUSE; pass '' to disable)")
    ap.add_argument("--pause-mode", default="wait", choices=["wait", "exit"],
                    help="Action when pause file appears: 'wait' (save ckpt + 0%% CPU until deleted) or 'exit' (save ckpt + exit 42)")
    ap.add_argument("--cooldown-every-patients", type=int, default=0,
                    help="Automatic thermal cooldown every N completed patients (0 = disabled)")
    ap.add_argument("--cooldown-every-minutes", type=int, default=0,
                    help="Automatic mid-patient thermal cooldown every M minutes (0 = disabled)")
    ap.add_argument("--cooldown-seconds", type=int, default=0,
                    help="Duration of each 0%% CPU thermal cooldown in seconds")
    ap.add_argument("--scalar", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--patient-ids", default="", help="Optional comma-separated subset of patient IDs")
    ap.add_argument("--live-port", type=int, default=-1)
    ap.add_argument("--live-sample-ms", type=int, default=5)
    args = ap.parse_args()
    rc = run_manifest_study(args)
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
