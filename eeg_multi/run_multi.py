#!/usr/bin/env python3
"""Python orchestrator for the RINGS Multi-Patient Java CPU Engine.

Streams prepared 28-channel 1000 Hz EEG windows directly into the Java engine over stdin
(RINGSMDV binary stream) so zero intermediate float64 EEG files are written to disk,
supports patient-level automatic resume (skipping already completed patients), enforces
pre-run free-disk-space checks, and compiles the Java engine automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
JAVA_SRC_DIR = HERE / "java"
sys.path.insert(0, str(REPO / "eeg"))
import eeg_input  # noqa: E402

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
    import math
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


def is_patient_completed(out_dir: Path, patient_id: str) -> bool:
    map_f = out_dir / f"{patient_id}.responses.bin"
    sum_f = out_dir / f"{patient_id}.summary.json"
    if not (map_f.is_file() and sum_f.is_file()):
        return False
    if map_f.stat().st_size < 32:
        return False
    try:
        meta = json.loads(sum_f.read_text(encoding="utf-8"))
        return meta.get("patient_id") == patient_id and "responders" in meta
    except Exception:
        return False


def run_manifest_study(args: argparse.Namespace) -> None:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    patients = list(manifest["patients"])
    if args.limit > 0:
        patients = patients[:args.limit]
    if args.patient_ids:
        wanted = set(args.patient_ids.split(","))
        patients = [p for p in patients if p["patient_id"] in wanted]
    if not patients:
        raise ValueError("No patients selected from manifest")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    free_mb = check_free_space_mb(out_dir)
    min_req_mb = max(300.0, len(patients) * 5.0)
    if free_mb < min_req_mb:
        raise RuntimeError(f"Insufficient free disk space in {out_dir}: {free_mb:.1f} MB < {min_req_mb:.1f} MB required")

    build_dir = args.build_dir.resolve() if args.build_dir else (out_dir / "_java_classes")
    java_base, use_vec = compile_multi_java(build_dir, scalar_only=args.scalar)

    pending = []
    skipped_done = 0
    for p in patients:
        if args.resume and is_patient_completed(out_dir, p["patient_id"]):
            skipped_done += 1
        else:
            pending.append(p)

    print(
        f"[run_multi] total={len(patients)}, already_done={skipped_done}, pending={len(pending)}, "
        f"mode={args.mode}, threads={args.threads}, batch_size={args.batch_size}, fuse_k={args.fuse_k}, "
        f"kernel={'vector-256' if use_vec else 'scalar'}, free_disk={free_mb:.1f} MB",
        flush=True,
    )
    if not pending:
        print("[run_multi] All selected patients already completed. Nothing to run.", flush=True)
        return

    channels = manifest.get("canonical_28_channels", CANONICAL_28_CHANNELS)
    stimulus = str(manifest.get("stimulus_flywire_id", "720575940624963786"))
    scale_uv = float(manifest.get("scale_uv", 100.0))
    threshold = float(args.threshold if args.threshold is not None else manifest.get("threshold", 0.001))
    min_dur = int(args.min_duration_ms if args.min_duration_ms is not None else manifest.get("min_duration_ms", 5))
    window_ms_override = args.window_ms

    # Process in waves of wave_size patients (default = args.wave_size or args.batch_size) so memory stays bounded!
    # Notice: each wave streams drives directly over stdin (0 intermediate disk files), and inside each wave
    # Java loads the shared FlyWire graph ONCE (takes ~1.8 s) and runs all wave patients on it.
    wave_size = args.wave_size if args.wave_size > 0 else len(pending)
    study_t0 = time.perf_counter()
    wave_reports = []

    for w_idx, w_start in enumerate(range(0, len(pending), wave_size), 1):
        wave_pats = pending[w_start : w_start + wave_size]
        prep_t0 = time.perf_counter()
        stream_items = []
        for p in wave_pats:
            w_start_ms = int(p["window_start_ms"])
            w_len_ms = int(window_ms_override if window_ms_override > 0 else p["window_ms"])
            arr, sha, _meta = prepare_patient_drive_array(
                Path(p["path"]),
                channels=channels,
                window_start_ms=w_start_ms,
                window_ms=w_len_ms,
                scale_uv=scale_uv,
            )
            stream_items.append({
                "patient_id": p["patient_id"],
                "group": p["group"],
                "drive_sha256": sha,
                "start_ms": w_start_ms,
                "end_ms": w_start_ms + w_len_ms,
                "drive": arr,
                "checkpoint_in": "",
            })
        payload = pack_ringsmdv_stream(stream_items)
        prep_sec = time.perf_counter() - prep_t0
        del stream_items

        tel_file = out_dir / f"_telemetry_wave_{w_idx:03d}.json"
        cmd = [
            *java_base,
            f"-Xmx{args.xmx}",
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
            *(["--collect-metrics"] if args.collect_metrics else []),
            *(["--save-candidate-ids"] if args.save_candidate_ids else []),
            *(["--no-save-maps"] if args.no_save_maps else []),
            *(["--live-port", str(args.live_port), "--live-sample-ms", str(args.live_sample_ms)] if args.live_port >= 0 else []),
        ]

        print(
            f"[run_multi] Wave {w_idx}: {len(wave_pats)} patients prepared in {prep_sec:.2f}s "
            f"({len(payload)/1048576.0:.1f} MB in RAM), launching Java...",
            flush=True,
        )
        run_t0 = time.perf_counter()
        proc = subprocess.run(cmd, input=payload, capture_output=True)
        run_sec = time.perf_counter() - run_t0
        del payload
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
            raise RuntimeError(f"Java wave {w_idx} failed with exit code {proc.returncode}")

        tel = json.loads(tel_file.read_text(encoding="utf-8"))
        tel["prep_seconds"] = round(prep_sec, 4)
        tel["subprocess_wall_seconds"] = round(run_sec, 4)
        tel["wave_index"] = w_idx
        tel["patient_count"] = len(wave_pats)
        wave_reports.append(tel)

        r0 = tel["runs"][-1]
        done_now = skipped_done + w_start + len(wave_pats)
        elapsed_total = time.perf_counter() - study_t0
        print(
            f"[run_multi] Wave {w_idx} DONE ({done_now}/{len(patients)}): "
            f"sim={r0['simulation_seconds']:.2f}s, wall={r0['total_wall_seconds']:.2f}s, "
            f"throughput={r0['throughput']:.4f} pat-s/s, heap={r0['used_heap_mb']:.0f} MB, "
            f"gc={r0['gc_count']} ({r0['gc_time_seconds']:.2f}s), total_elapsed={elapsed_total:.1f}s",
            flush=True,
        )

    summary_path = out_dir / "study_run_telemetry.json"
    summary_path.write_text(
        json.dumps({"total_elapsed_seconds": time.perf_counter() - study_t0, "waves": wave_reports}, indent=2),
        encoding="utf-8",
    )
    print(f"[run_multi] Finished all pending patients in {time.perf_counter() - study_t0:.2f}s. Telemetry: {summary_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="RINGS Multi-Patient Engine orchestrator")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--graph", type=Path, default=REPO / ".runtime/java_graph/graph.bin")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--mode", default="batch_fused", choices=["sequential", "parallel_shared", "batch_fused"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--wave-size", type=int, default=0, help="Patients per JVM wave (0 = all pending in one JVM)")
    ap.add_argument("--fuse-k", type=int, default=2)
    ap.add_argument("--tile-depth", type=int, default=8)
    ap.add_argument("--xmx", default="12g")
    ap.add_argument("--window-ms", type=int, default=0, help="Override window length in ms (0 = use manifest)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--min-duration-ms", type=int, default=None)
    ap.add_argument("--warmup-ms", type=int, default=0)
    ap.add_argument("--jit-warmup-steps", type=int, default=0)
    ap.add_argument("--collect-metrics", action="store_true")
    ap.add_argument("--save-candidate-ids", action="store_true")
    ap.add_argument("--no-save-maps", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--scalar", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--patient-ids", default="", help="Optional comma-separated subset of patient IDs")
    ap.add_argument("--live-port", type=int, default=-1)
    ap.add_argument("--live-sample-ms", type=int, default=5)
    args = ap.parse_args()
    run_manifest_study(args)


if __name__ == "__main__":
    main()
