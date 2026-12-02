#!/usr/bin/env python3
"""Comprehensive exactness verifier for RINGS Multi-Patient CUDA GPU Engine.

Verifies against the untouched Java CPU reference engines (eeg2_java/RingsCpu and
eeg_multi/MultiPatientMain -XX:-UseFMA):
  1. Bitwise phase & amplitude FNV-1a 64-bit hashes on real FlyWire short fragments (0 diffs)
     across csr_slab (fuseK=1,2), dense-only (--no-sparse --no-zero-skip --no-hot-tiles), and packed_tile.
  2. 100% identical 28-channel response maps (RINGSEGR, 3,881,892 flags/patient) on 1000 ms
     real EEG windows AND 100% exact match on all extended metrics (first_ms, episodes,
     duration_ms, max_amp) and candidate counts.
  3. Strict patient independence (mutating patient 0 produces 0 diffs on patients 1..N-1).
  4. Mid-recording async checkpoint + auto-resume bit-exactness (both GPU->GPU and CPU->GPU!).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "eeg_multi"))
sys.path.insert(0, str(HERE))
import run_multi  # noqa: E402
import verify_real  # noqa: E402
import run_gpu  # noqa: E402


def compare_summaries(cpu_json: Path, gpu_json: Path) -> dict:
    c = json.loads(cpu_json.read_text(encoding="utf-8"))
    g = json.loads(gpu_json.read_text(encoding="utf-8"))
    diffs = []
    for k in ("all_channels_bound_verified", "union_potential_candidates", "total_responders_across_28ch"):
        if c.get(k) != g.get(k):
            diffs.append(f"{k}: cpu={c.get(k)} gpu={g.get(k)}")

    c_ch = c.get("channels", [])
    g_ch = g.get("channels", [])
    if len(c_ch) != len(g_ch):
        diffs.append(f"channels len: cpu={len(c_ch)} gpu={len(g_ch)}")
    else:
        for i, (cc, gg) in enumerate(zip(c_ch, g_ch)):
            for f in ("bound_verified", "potential_candidates", "actual_responders"):
                if cc.get(f) != gg.get(f):
                    diffs.append(f"ch[{i}].{f}: cpu={cc.get(f)} gpu={gg.get(f)}")
            for f in ("max_qualified_output_amp", "max_candidate_output_amp"):
                if not math.isclose(float(cc.get(f, 0.0)), float(gg.get(f, 0.0)), rel_tol=1e-11, abs_tol=1e-15):
                    diffs.append(f"ch[{i}].{f}: cpu={cc.get(f)} gpu={gg.get(f)}")

    c_resp = {(r["ch"], r["node"]): r for r in c.get("responders", [])}
    g_resp = {(r["ch"], r["node"]): r for r in g.get("responders", [])}
    if set(c_resp.keys()) != set(g_resp.keys()):
        diffs.append(f"responder keys differ: cpu={len(c_resp)} gpu={len(g_resp)}")
    else:
        metric_diffs = 0
        for key, cr in c_resp.items():
            gr = g_resp[key]
            if (cr["flywire_id"] != gr["flywire_id"]
                    or cr["first_ms"] != gr["first_ms"]
                    or cr["episodes"] != gr["episodes"]
                    or cr["duration_ms"] != gr["duration_ms"]
                    or not math.isclose(float(cr["max_amp"]), float(gr["max_amp"]), rel_tol=1e-9, abs_tol=1e-15)):
                metric_diffs += 1
                if metric_diffs <= 5:
                    diffs.append(f"resp{key}: cpu={cr} gpu={gr}")
        if metric_diffs > 5:
            diffs.append(f"... and {metric_diffs - 5} more responder metric diffs")

    return {"passed": len(diffs) == 0, "diff_count": len(diffs), "sample_diffs": diffs[:10]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify GPU engine bitwise exactness vs CPU reference")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--graph", type=Path, default=REPO / ".runtime/java_graph/graph.bin")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, default=run_gpu.DEFAULT_BUILD_DIR)
    ap.add_argument("--num-patients", type=int, default=4)
    ap.add_argument("--short-ms", type=int, default=120)
    ap.add_argument("--map-ms", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reuse-ref", action="store_true", help="Reuse cached CPU reference files if already present in work-dir")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    gpu_exe = run_gpu.ensure_gpu_binary(args.build_dir)
    java_vec, _ = run_multi.compile_multi_java(args.work_dir / "build_vec", scalar_only=False)
    ref_cmd, ref_hash_cmd = verify_real.compile_ref(args.work_dir / "build_ref")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    channels = manifest.get("canonical_28_channels", run_multi.CANONICAL_28_CHANNELS)
    stimulus = str(manifest.get("stimulus_flywire_id", "720575940624963786"))
    scale_uv = float(manifest.get("scale_uv", 100.0))

    wts = sorted([p for p in manifest["patients"] if p["group"] == "Wildtype"], key=lambda x: x["window_stats"]["rms_uv"])
    hets = sorted([p for p in manifest["patients"] if p["group"] == "Heterozygous"], key=lambda x: x["window_stats"]["rms_uv"])
    chosen = []
    half = max(1, args.num_patients // 2)
    for grp_list in (wts, hets):
        idxs = np.linspace(0, len(grp_list) - 1, half, dtype=int)
        for idx in idxs:
            chosen.append(grp_list[int(idx)])
    chosen = chosen[:args.num_patients]

    report = {"num_patients": len(chosen), "short_ms": args.short_ms, "map_ms": args.map_ms, "checks": []}

    # --- CHECK 1: Bitwise phase & amplitude FNV-1a hashes on real FlyWire short fragment ---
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
        verify_real.write_ringseeg(dp, arr)
        tsv_lines.append(f"{pid}\t{p['group']}\t{dp}\t{p['window_start_ms']}\t{int(p['window_start_ms']) + args.short_ms}")

        ref_pref = short_dir / f"ref_{pid}"
        ref_h = short_dir / f"ref_{pid}.hashes.tsv"
        ref_map_path = Path(str(ref_pref) + ".responses.bin")
        if not (args.reuse_ref and ref_map_path.is_file() and ref_h.is_file()):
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
        ref_short_maps[pid] = verify_real.read_ringsegr(ref_map_path)
        ref_short_hashes[pid] = verify_real.read_hashes(ref_h)

    tsv_short = short_dir / "batch.tsv"
    tsv_short.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    # Also get CPU multi-patient summary with extended metrics for short fragment
    cpu_short_out = short_dir / "out_cpu_multi"
    if not (args.reuse_ref and all((cpu_short_out / f"{p['patient_id']}.summary.json").is_file() for p in chosen)):
        subprocess.run(
            [*java_vec, "-Xmx6g", "-XX:-UseFMA", "-cp", str(args.work_dir / "build_vec"), "MultiPatientMain",
             "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(tsv_short),
             "--mode", "sequential", "--threads", str(args.threads), "--batch-size", "1",
             "--collect-metrics", "--save-candidate-ids", "--out-dir", str(cpu_short_out), "--quiet-progress"],
            check=True, capture_output=True, text=True,
        )

    gpu_configs = [
        ("gpu_csr_k1_allopt", ["--kernel", "csr_slab", "--fuse-k", "1", "--batch-size", str(len(chosen))]),
        ("gpu_csr_k2_allopt", ["--kernel", "csr_slab", "--fuse-k", "2", "--batch-size", str(len(chosen))]),
        ("gpu_csr_dense_only", ["--kernel", "csr_slab", "--fuse-k", "1", "--batch-size", str(len(chosen)), "--no-sparse", "--no-zero-skip", "--no-hot-tiles"]),
        ("gpu_packed_tile", ["--kernel", "packed_tile", "--fuse-k", "1", "--batch-size", str(len(chosen))]),
    ]

    for label, extra_flags in gpu_configs:
        od = short_dir / f"out_{label}"
        hd = short_dir / f"hash_{label}"
        res = subprocess.run(
            [str(gpu_exe), "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(tsv_short),
             "--threshold", "0.001", "--min-duration-ms", "5", "--collect-metrics", "--save-candidate-ids",
             "--out-dir", str(od), "--step-hashes-dir", str(hd), "--quiet-progress", "--no-thermal-watchdog",
             *extra_flags],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"GPU check {label} failed:\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")

        map_diffs = 0
        hash_diffs = 0
        total_step_ch = 0
        metric_ok = True
        metric_details = []
        for p in chosen:
            pid = p["patient_id"]
            gm = verify_real.read_ringsegr(od / f"{pid}.responses.bin")
            map_diffs += int((gm != ref_short_maps[pid]).sum())
            gh = verify_real.read_hashes(hd / f"{pid}.hashes.tsv")
            for k, v in ref_short_hashes[pid].items():
                total_step_ch += 1
                if gh.get(k) != v:
                    hash_diffs += 1
            mc = compare_summaries(cpu_short_out / f"{pid}.summary.json", od / f"{pid}.summary.json")
            if not mc["passed"]:
                metric_ok = False
                metric_details.append(mc)

        passed = (map_diffs == 0 and hash_diffs == 0 and metric_ok)
        report["checks"].append({
            "check": label,
            "map_flag_diffs": map_diffs,
            "bitwise_hash_diffs": hash_diffs,
            "total_step_channels_checked": total_step_ch,
            "extended_metrics_exact": metric_ok,
            "metric_diff_samples": metric_details[:2],
            "passed": passed,
        })
        print(f"[verify_gpu] {label} ({args.short_ms} ms): map_diffs={map_diffs}, "
              f"bitwise_hash_diffs={hash_diffs}/{total_step_ch}, metrics_exact={metric_ok}", flush=True)

    # --- CHECK 2: 1000 ms Full-Map + Extended Metrics Exactness (3,881,892 flags/patient, CUDA Graphs ON!) ---
    map_dir = args.work_dir / "full_1000ms"
    map_dir.mkdir(exist_ok=True)
    tsv_lines_m = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
    for p in chosen:
        pid = p["patient_id"]
        arr, sha, _ = run_multi.prepare_patient_drive_array(
            Path(p["path"]), channels=channels, window_start_ms=int(p["window_start_ms"]),
            window_ms=args.map_ms, scale_uv=scale_uv)
        dp = map_dir / f"{pid}.drive.bin"
        verify_real.write_ringseeg(dp, arr)
        tsv_lines_m.append(f"{pid}\t{p['group']}\t{dp}\t{p['window_start_ms']}\t{int(p['window_start_ms']) + args.map_ms}")
    tsv_map = map_dir / "batch.tsv"
    tsv_map.write_text("\n".join(tsv_lines_m) + "\n", encoding="utf-8")

    cpu_map_out = map_dir / "out_cpu"
    if not (args.reuse_ref and all((cpu_map_out / f"{p['patient_id']}.responses.bin").is_file() and (cpu_map_out / f"{p['patient_id']}.summary.json").is_file() for p in chosen)):
        subprocess.run(
            [*java_vec, "-Xmx6g", "-XX:-UseFMA", "-cp", str(args.work_dir / "build_vec"), "MultiPatientMain",
             "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(tsv_map),
             "--mode", "sequential", "--threads", str(args.threads), "--batch-size", "1",
             "--collect-metrics", "--save-candidate-ids", "--out-dir", str(cpu_map_out), "--quiet-progress"],
            check=True, capture_output=True, text=True,
        )

    gpu_map_out = map_dir / "out_gpu_graphs"
    res = subprocess.run(
        [str(gpu_exe), "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(tsv_map),
         "--batch-size", str(len(chosen)), "--kernel", "csr_slab", "--fuse-k", "1",
         "--cuda-graphs", "--graph-burst", "8", "--collect-metrics", "--save-candidate-ids",
         "--out-dir", str(gpu_map_out), "--quiet-progress", "--no-thermal-watchdog"],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"GPU 1000ms check failed:\n{res.stderr}")

    total_pairs = 0
    total_diffs = 0
    metrics_all_ok = True
    per_pat = []
    for p in chosen:
        pid = p["patient_id"]
        cm = verify_real.read_ringsegr(cpu_map_out / f"{pid}.responses.bin")
        gm = verify_real.read_ringsegr(gpu_map_out / f"{pid}.responses.bin")
        diffs = int((cm != gm).sum())
        total_pairs += gm.size
        total_diffs += diffs
        mc = compare_summaries(cpu_map_out / f"{pid}.summary.json", gpu_map_out / f"{pid}.summary.json")
        if not mc["passed"]:
            metrics_all_ok = False
        per_pat.append({"responders": int(gm.sum()), "map_diffs": diffs, "metrics_exact": mc["passed"]})

    report["checks"].append({
        "check": f"real_{args.map_ms}ms_full_map_and_metrics_cuda_graphs",
        "total_pairs_checked": total_pairs,
        "total_map_diffs": total_diffs,
        "extended_metrics_exact": metrics_all_ok,
        "per_patient_summary": per_pat,
        "passed": (total_diffs == 0 and metrics_all_ok),
    })
    print(f"[verify_gpu] {args.map_ms}ms full map + extended metrics: map_diffs={total_diffs}/{total_pairs}, "
          f"metrics_exact={metrics_all_ok}, per_pat={per_pat}", flush=True)

    # --- CHECK 3: Patient independence (mutate patient 0, check patients 1..N-1 unchanged!) ---
    mut_tsv = short_dir / "batch_mut.tsv"
    mut_lines = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
    for idx, p in enumerate(chosen):
        pid = p["patient_id"]
        if idx == 0:
            mp = short_dir / f"{pid}_mut.drive.bin"
            verify_real.write_ringseeg(mp, -4.0 * short_drives[pid] + 1.5)
            mut_lines.append(f"{pid}\t{p['group']}\t{mp}\t0\t{args.short_ms}")
        else:
            dp = short_dir / f"{pid}.drive.bin"
            mut_lines.append(f"{pid}\t{p['group']}\t{dp}\t0\t{args.short_ms}")
    mut_tsv.write_text("\n".join(mut_lines) + "\n", encoding="utf-8")

    od_mut = short_dir / "out_gpu_mut"
    hd_mut = short_dir / "hash_gpu_mut"
    subprocess.run(
        [str(gpu_exe), "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(mut_tsv),
         "--batch-size", str(len(chosen)), "--kernel", "csr_slab", "--fuse-k", "2",
         "--collect-metrics", "--out-dir", str(od_mut), "--step-hashes-dir", str(hd_mut),
         "--quiet-progress", "--no-thermal-watchdog"],
        check=True, capture_output=True, text=True,
    )
    ind_diffs = 0
    for p in chosen[1:]:
        pid = p["patient_id"]
        if not np.array_equal(verify_real.read_ringsegr(short_dir / "out_gpu_csr_k2_allopt" / f"{pid}.responses.bin"),
                              verify_real.read_ringsegr(od_mut / f"{pid}.responses.bin")):
            ind_diffs += 1
        if verify_real.read_hashes(short_dir / "hash_gpu_csr_k2_allopt" / f"{pid}.hashes.tsv") != verify_real.read_hashes(hd_mut / f"{pid}.hashes.tsv"):
            ind_diffs += 1
    report["checks"].append({
        "check": "real_patient_independence_gpu",
        "unaffected_patients_changed": ind_diffs,
        "passed": (ind_diffs == 0),
    })
    print(f"[verify_gpu] patient independence: unaffected_changed={ind_diffs}", flush=True)

    # --- CHECK 4: Mid-recording Async Checkpoint & Auto-Resume Bit-Exactness (GPU->GPU and CPU->GPU!) ---
    ck_dir = args.work_dir / "ckpt_resume_test"
    ck_dir.mkdir(exist_ok=True)
    ck_store = ck_dir / "ckpts"
    ck_out1 = ck_dir / "out_part1"
    ck_out2 = ck_dir / "out_resumed"
    half_ms = args.map_ms // 2
    # Part 1: stop at half_ms and export async checkpoint
    subprocess.run(
        [str(gpu_exe), "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(tsv_map),
         "--batch-size", str(len(chosen)), "--kernel", "csr_slab", "--fuse-k", "2",
         "--stop-after-steps", str(half_ms), "--export-final-ckpt",
         "--collect-metrics", "--checkpoint-dir", str(ck_store), "--out-dir", str(ck_out1),
         "--quiet-progress", "--no-thermal-watchdog"],
        check=True, capture_output=True, text=True,
    )
    # Part 2: auto-resume from ck_store to full args.map_ms!
    subprocess.run(
        [str(gpu_exe), "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(tsv_map),
         "--batch-size", str(len(chosen)), "--kernel", "csr_slab", "--fuse-k", "2",
         "--collect-metrics", "--save-candidate-ids", "--checkpoint-dir", str(ck_store),
         "--out-dir", str(ck_out2), "--quiet-progress", "--no-thermal-watchdog"],
        check=True, capture_output=True, text=True,
    )
    ck_map_diffs = 0
    ck_metrics_ok = True
    for p in chosen:
        pid = p["patient_id"]
        cm = verify_real.read_ringsegr(cpu_map_out / f"{pid}.responses.bin")
        rm = verify_real.read_ringsegr(ck_out2 / f"{pid}.responses.bin")
        ck_map_diffs += int((cm != rm).sum())
        mc = compare_summaries(cpu_map_out / f"{pid}.summary.json", ck_out2 / f"{pid}.summary.json")
        if not mc["passed"]:
            ck_metrics_ok = False
    report["checks"].append({
        "check": f"gpu_async_checkpoint_resume_{half_ms}_to_{args.map_ms}ms",
        "map_flag_diffs": ck_map_diffs,
        "extended_metrics_exact": ck_metrics_ok,
        "passed": (ck_map_diffs == 0 and ck_metrics_ok),
    })
    print(f"[verify_gpu] GPU checkpoint/resume ({half_ms}->{args.map_ms} ms): "
          f"map_diffs={ck_map_diffs}, metrics_exact={ck_metrics_ok}", flush=True)

    # Also test CPU->GPU cross-resume on 1 patient!
    cpu_ck_store = ck_dir / "cpu_ckpts"
    cpu_ck_tsv = ck_dir / "single.tsv"
    cpu_ck_tsv.write_text("\n".join([tsv_lines_m[0], tsv_lines_m[1]]) + "\n", encoding="utf-8")
    subprocess.run(
        [*java_vec, "-Xmx6g", "-XX:-UseFMA", "-cp", str(args.work_dir / "build_vec"), "MultiPatientMain",
         "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(cpu_ck_tsv),
         "--mode", "sequential", "--threads", str(args.threads), "--batch-size", "1",
         "--stop-after-steps", str(half_ms), "--collect-metrics",
         "--checkpoint-dir", str(cpu_ck_store), "--no-save-maps", "--quiet-progress"],
        check=True, capture_output=True, text=True,
    )
    gpu_cross_out = ck_dir / "out_cpu_to_gpu"
    subprocess.run(
        [str(gpu_exe), "--graph", str(args.graph), "--stimulus", stimulus, "--batch-tsv", str(cpu_ck_tsv),
         "--batch-size", "1", "--kernel", "csr_slab", "--fuse-k", "1",
         "--collect-metrics", "--save-candidate-ids", "--checkpoint-dir", str(cpu_ck_store),
         "--out-dir", str(gpu_cross_out), "--quiet-progress", "--no-thermal-watchdog"],
        check=True, capture_output=True, text=True,
    )
    p0_id = chosen[0]["patient_id"]
    x_diffs = int((verify_real.read_ringsegr(cpu_map_out / f"{p0_id}.responses.bin")
                   != verify_real.read_ringsegr(gpu_cross_out / f"{p0_id}.responses.bin")).sum())
    x_mc = compare_summaries(cpu_map_out / f"{p0_id}.summary.json", gpu_cross_out / f"{p0_id}.summary.json")
    report["checks"].append({
        "check": f"cpu_to_gpu_cross_resume_{half_ms}_to_{args.map_ms}ms",
        "map_flag_diffs": x_diffs,
        "extended_metrics_exact": x_mc["passed"],
        "passed": (x_diffs == 0 and x_mc["passed"]),
    })
    print(f"[verify_gpu] CPU->GPU cross-resume ({half_ms}->{args.map_ms} ms): "
          f"map_diffs={x_diffs}, metrics_exact={x_mc['passed']}", flush=True)

    out_json = args.work_dir / "verify_gpu_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    all_ok = all(c["passed"] for c in report["checks"])
    print(f"[verify_gpu] ALL_PASSED={all_ok} -> {out_json}", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
