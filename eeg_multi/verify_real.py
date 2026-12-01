#!/usr/bin/env python3
"""Generic real-FlyWire exactness & patient-independence verifier.

Compares MultiPatientEngine (sequential, parallel_shared, batch_fused K=1/2/4)
against single-patient eeg-cpu-opt (eeg2_java/RingsCpuMain) on real EEG windows
from a local manifest:
  - 100% identical 28-channel response maps across all 3,881,892 (neuron, channel) pairs
  - 100% bit-identical per-step phase & amplitude FNV-1a hashes on short fragments
  - Strict patient independence (altering one patient produces 0 diffs on all others)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import run_multi  # noqa: E402


def read_ringsegr(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    magic, n, ch, scored, minimum, thresh = struct.unpack("<8sIIIId", raw[:32])
    if magic != b"RINGSEGR":
        raise ValueError(f"Bad RINGSEGR header in {path}")
    return np.frombuffer(raw[32:], dtype=np.uint8).reshape((ch, n)).copy()


def write_ringseeg(path: Path, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype="<f8")
    with path.open("wb") as f:
        f.write(struct.pack("<8sII", b"RINGSEEG", arr.shape[0], arr.shape[1]))
        f.write(arr.tobytes())


def read_hashes(path: Path) -> dict[tuple[int, int], tuple[str, str]]:
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines()[1:]:
        if not ln.strip():
            continue
        p = ln.split("\t")
        out[(int(p[0]), int(p[1]))] = (p[2], p[3])
    return out


def compile_ref(build_dir: Path) -> tuple[list[str], list[str]]:
    java = shutil.which("java")
    javac = shutil.which("javac")
    build_dir.mkdir(parents=True, exist_ok=True)
    src = REPO / "eeg2_java"
    subprocess.run(
        [javac, "--add-modules", "jdk.incubator.vector", "-encoding", "UTF-8", "-d", str(build_dir),
         str(src / "RingsCpu.java"), str(src / "RingsVectorKernels.java"),
         str(src / "RingsCpuMain.java"), str(HERE / "tests" / "RefHashHarness.java")],
        check=True,
    )
    base = [java, "--add-modules", "jdk.incubator.vector", "-Xmx4g", "-XX:-UseFMA", "-cp", str(build_dir)]
    return [*base, "RingsCpuMain"], [*base, "RefHashHarness"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify real-FlyWire bit-exactness vs eeg-cpu-opt")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--graph", type=Path, default=REPO / ".runtime/java_graph/graph.bin")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--num-patients", type=int, default=4)
    ap.add_argument("--short-ms", type=int, default=120, help="Short fragment length for bitwise phase/amp check")
    ap.add_argument("--map-ms", type=int, default=1000, help="Full-second window length for 3,881,892 map check")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    channels = manifest.get("canonical_28_channels", run_multi.CANONICAL_28_CHANNELS)
    stimulus = str(manifest.get("stimulus_flywire_id", "720575940624963786"))
    scale_uv = float(manifest.get("scale_uv", 100.0))

    # Select balanced Wildtype + Heterozygous patients spanning low/high RMS amplitudes
    wts = sorted([p for p in manifest["patients"] if p["group"] == "Wildtype"],
                 key=lambda x: x["window_stats"]["rms_uv"])
    hets = sorted([p for p in manifest["patients"] if p["group"] == "Heterozygous"],
                  key=lambda x: x["window_stats"]["rms_uv"])
    chosen = []
    half = max(1, args.num_patients // 2)
    for grp_list in (wts, hets):
        if len(grp_list) >= half:
            idxs = np.linspace(0, len(grp_list) - 1, half, dtype=int)
            for idx in idxs:
                chosen.append(grp_list[int(idx)])
    chosen = chosen[:args.num_patients]

    ref_cmd, ref_hash_cmd = compile_ref(args.work_dir / "build_ref")
    java_vec, _ = run_multi.compile_multi_java(args.work_dir / "build_vec", scalar_only=False)

    report = {"patients": [p["patient_id"] for p in chosen], "short_ms": args.short_ms, "map_ms": args.map_ms, "checks": []}

    # --- CHECK 1: Bitwise phase & amplitude hashes on real FlyWire short fragment ---
    short_dir = args.work_dir / "short_bitwise"
    short_dir.mkdir(exist_ok=True)
    tsv_lines = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
    ref_short_maps = {}
    ref_short_hashes = {}
    short_drives = {}
    for p in chosen:
        pid = p["patient_id"]
        arr, sha, _ = run_multi.prepare_patient_drive_array(
            Path(p["path"]), channels=channels, window_start_ms=int(p["window_start_ms"]),
            window_ms=args.short_ms, scale_uv=scale_uv)
        short_drives[pid] = arr
        dp = short_dir / f"{pid}.drive.bin"
        write_ringseeg(dp, arr)
        tsv_lines.append(f"{pid}\t{p['group']}\t{dp}\t{p['window_start_ms']}\t{int(p['window_start_ms']) + args.short_ms}")

        ref_pref = short_dir / f"ref_{pid}"
        ref_h = short_dir / f"ref_{pid}.hashes.tsv"
        subprocess.run(
            [*ref_cmd, "--graph", str(args.graph), "--drive", str(dp),
             "--stimulus", stimulus, "--output", str(ref_pref),
             "--threads", str(args.threads), "--threshold", "0.001", "--min-duration-ms", "5",
             "--jit-warmup-steps", "0"],
            check=True, capture_output=True, text=True,
        )
        subprocess.run(
            [*ref_hash_cmd, str(args.graph), stimulus, str(dp),
             str(args.threads), "0.001", "5", str(ref_h)],
            check=True, capture_output=True, text=True,
        )
        ref_short_maps[pid] = read_ringsegr(Path(str(ref_pref) + ".responses.bin"))
        ref_short_hashes[pid] = read_hashes(ref_h)

    tsv_short = short_dir / "batch.tsv"
    tsv_short.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    for label, mode, fk in [("sequential", "sequential", 1), ("parallel_shared", "parallel_shared", 1),
                            ("batch_fused_k2", "batch_fused", 2), ("batch_fused_k4", "batch_fused", 4)]:
        od = short_dir / f"out_{label}"
        hd = short_dir / f"hash_{label}"
        subprocess.run(
            [*java_vec, "-Xmx6g", "-XX:-UseFMA", "-cp", str(args.work_dir / "build_vec"), "MultiPatientMain",
             "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(tsv_short),
             "--mode", mode, "--threads", str(args.threads), "--batch-size", str(len(chosen)),
             "--fuse-k", str(fk), "--collect-metrics", "--out-dir", str(od), "--step-hashes-dir", str(hd)],
            check=True, capture_output=True, text=True,
        )
        map_diffs = 0
        hash_diffs = 0
        total_step_ch = 0
        for p in chosen:
            pid = p["patient_id"]
            gm = read_ringsegr(od / f"{pid}.responses.bin")
            map_diffs += int((gm != ref_short_maps[pid]).sum())
            gh = read_hashes(hd / f"{pid}.hashes.tsv")
            for k, v in ref_short_hashes[pid].items():
                total_step_ch += 1
                if gh.get(k) != v:
                    hash_diffs += 1
        report["checks"].append({
            "check": f"real_short_bitwise_{label}",
            "map_flag_diffs": map_diffs,
            "bitwise_hash_diffs": hash_diffs,
            "total_step_channels_checked": total_step_ch,
            "passed": (map_diffs == 0 and hash_diffs == 0),
        })
        print(f"[verify_real] {label} ({args.short_ms} ms): map_diffs={map_diffs}, bitwise_hash_diffs={hash_diffs}/{total_step_ch}", flush=True)

    # --- CHECK 2: 1000 ms Full-Map Exactness (3,881,892 pairs per patient!) ---
    map_dir = args.work_dir / "full_1000ms"
    map_dir.mkdir(exist_ok=True)
    tsv_lines_m = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
    ref_full_maps = {}
    for p in chosen:
        pid = p["patient_id"]
        arr, sha, _ = run_multi.prepare_patient_drive_array(
            Path(p["path"]), channels=channels, window_start_ms=int(p["window_start_ms"]),
            window_ms=args.map_ms, scale_uv=scale_uv)
        dp = map_dir / f"{pid}.drive.bin"
        write_ringseeg(dp, arr)
        tsv_lines_m.append(f"{pid}\t{p['group']}\t{dp}\t{p['window_start_ms']}\t{int(p['window_start_ms']) + args.map_ms}")
        ref_pref = map_dir / f"ref_{pid}"
        subprocess.run(
            [*ref_cmd, "--graph", str(args.graph), "--drive", str(dp),
             "--stimulus", stimulus, "--output", str(ref_pref),
             "--threads", str(args.threads), "--threshold", "0.001", "--min-duration-ms", "5",
             "--jit-warmup-steps", "0"],
            check=True, capture_output=True, text=True,
        )
        ref_full_maps[pid] = read_ringsegr(Path(str(ref_pref) + ".responses.bin"))

    tsv_map = map_dir / "batch.tsv"
    tsv_map.write_text("\n".join(tsv_lines_m) + "\n", encoding="utf-8")

    od_fused = map_dir / "out_batch_fused_k2"
    subprocess.run(
        [*java_vec, "-Xmx6g", "-XX:-UseFMA", "-cp", str(args.work_dir / "build_vec"), "MultiPatientMain",
         "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(tsv_map),
         "--mode", "batch_fused", "--threads", str(args.threads), "--batch-size", str(len(chosen)),
         "--fuse-k", "2", "--collect-metrics", "--out-dir", str(od_fused)],
        check=True, capture_output=True, text=True,
    )
    total_pairs = 0
    total_diffs = 0
    per_pat_resp = {}
    for p in chosen:
        pid = p["patient_id"]
        gm = read_ringsegr(od_fused / f"{pid}.responses.bin")
        diffs = int((gm != ref_full_maps[pid]).sum())
        total_pairs += gm.size
        total_diffs += diffs
        per_pat_resp[pid] = {"responders": int(gm.sum()), "diffs": diffs}
    report["checks"].append({
        "check": "real_1000ms_full_map_batch_fused_k2",
        "total_pairs_checked": total_pairs,
        "total_map_diffs": total_diffs,
        "per_patient": per_pat_resp,
        "passed": (total_diffs == 0),
    })
    print(f"[verify_real] 1000ms full map: total_diffs={total_diffs}/{total_pairs}, per_patient={per_pat_resp}", flush=True)

    # --- CHECK 3: Real-data patient independence (mutate patient 0, check patients 1..N-1) ---
    mut_tsv = short_dir / "batch_mut.tsv"
    mut_lines = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
    for idx, p in enumerate(chosen):
        pid = p["patient_id"]
        if idx == 0:
            mp = short_dir / f"{pid}_mut.drive.bin"
            write_ringseeg(mp, -4.0 * short_drives[pid] + 1.5)
            mut_lines.append(f"{pid}\t{p['group']}\t{mp}\t0\t{args.short_ms}")
        else:
            dp = short_dir / f"{pid}.drive.bin"
            mut_lines.append(f"{pid}\t{p['group']}\t{dp}\t0\t{args.short_ms}")
    mut_tsv.write_text("\n".join(mut_lines) + "\n", encoding="utf-8")

    od_mut = short_dir / "out_mut"
    hd_mut = short_dir / "hash_mut"
    subprocess.run(
        [*java_vec, "-Xmx6g", "-XX:-UseFMA", "-cp", str(args.work_dir / "build_vec"), "MultiPatientMain",
         "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(mut_tsv),
         "--mode", "batch_fused", "--threads", str(args.threads), "--batch-size", str(len(chosen)),
         "--fuse-k", "2", "--collect-metrics", "--out-dir", str(od_mut), "--step-hashes-dir", str(hd_mut)],
        check=True, capture_output=True, text=True,
    )
    ind_diffs = 0
    for p in chosen[1:]:
        pid = p["patient_id"]
        if not np.array_equal(read_ringsegr(short_dir / "out_batch_fused_k2" / f"{pid}.responses.bin"),
                              read_ringsegr(od_mut / f"{pid}.responses.bin")):
            ind_diffs += 1
        if read_hashes(short_dir / "hash_batch_fused_k2" / f"{pid}.hashes.tsv") != read_hashes(hd_mut / f"{pid}.hashes.tsv"):
            ind_diffs += 1
    report["checks"].append({
        "check": "real_patient_independence_batch_fused_k2",
        "unaffected_patients_changed": ind_diffs,
        "passed": (ind_diffs == 0),
    })
    print(f"[verify_real] patient independence: unaffected_changed={ind_diffs}", flush=True)

    out_json = args.work_dir / "verify_real_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    all_ok = all(c["passed"] for c in report["checks"])
    print(f"[verify_real] ALL_PASSED={all_ok} -> {out_json}", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
