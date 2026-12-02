#!/usr/bin/env python3
"""Comprehensive GPU benchmark, ablation, checkpoint-overhead, and thermal test suite.

Benchmarks the RINGS Multi-Patient CUDA GPU Engine (eeg_gpu_multi) across:
  - Phase 1: Batch size scaling B = 1, 2, 4, 8, 16, 32 simultaneous real EEG patients within 8 GB VRAM
             (both 250 ms for direct fair comparison with fair_fast_results.json and 1000 ms!).
  - Phase 2: Optimization ablations (csr_slab vs packed_tile, fuseK=1 vs 2, CUDA Graphs ON/OFF,
             graph-burst=8/16, adaptive hotCsr ON/OFF, sparse ON/OFF, zero-skip ON/OFF, metrics ON/OFF).
  - Phase 3: Direct apples-to-apples comparison vs CPU baseline (eeg_multi @ beb8260) on identical
             real EEG recordings.
  - Phase 4: Low-overhead async pinned checkpoint ON vs OFF benchmark (verifying <= 1-2% overhead
             and strict <= 2 checkpoint generation rotation on disk D:).
  - Phase 5: Thermal safety test (NVML power/clock control check, watchdog immediate pause test,
             duty-cycle pacing check) + controlled continuous 1-minute benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "eeg_multi"))
sys.path.insert(0, str(HERE))
import run_multi  # noqa: E402
import run_gpu  # noqa: E402


def select_ordered_patients(manifest: dict) -> list[dict]:
    """Exact same RMS-interleaved Wildtype/Heterozygous ordering as eeg_multi/benchmark_multi.py."""
    pats = list(manifest["patients"])
    wts = sorted([p for p in pats if p["group"] == "Wildtype"], key=lambda x: x["window_stats"]["rms_uv"])
    hets = sorted([p for p in pats if p["group"] == "Heterozygous"], key=lambda x: x["window_stats"]["rms_uv"])

    def spread(lst):
        out = []
        lo, hi = 0, len(lst) - 1
        while lo <= hi:
            out.append(lst[hi])
            if lo < hi:
                out.append(lst[lo])
            lo += 1
            hi -= 1
        return out

    s_wt, s_het = spread(wts), spread(hets)
    ordered = []
    i = j = 0
    while i < len(s_wt) or j < len(s_het):
        if i < len(s_wt):
            ordered.append(s_wt[i]); i += 1
        if j < len(s_het):
            ordered.append(s_het[j]); j += 1
    return ordered


def prepare_items(patients: list[dict], *, channels: list[str], window_ms: int, scale_uv: float) -> list[dict]:
    items = []
    for p in patients:
        arr, sha, _ = run_multi.prepare_patient_drive_array(
            Path(p["path"]), channels=channels,
            window_start_ms=int(p["window_start_ms"]),
            window_ms=window_ms, scale_uv=scale_uv,
        )
        items.append({
            "patient_id": p["patient_id"],
            "group": p["group"],
            "drive_sha256": sha,
            "start_ms": int(p["window_start_ms"]),
            "end_ms": int(p["window_start_ms"]) + window_ms,
            "drive": arr,
            "checkpoint_in": "",
        })
    return items


def run_gpu_bench_one(
    exe: Path,
    graph: Path,
    stimulus: str,
    payload: bytes,
    *,
    batch_size: int,
    kernel: str = "csr_slab",
    fuse_k: int = 1,
    cuda_graphs: bool = True,
    graph_burst: int = 8,
    hot_tiles: bool = True,
    sparse: bool = True,
    zero_skip: bool = True,
    collect_metrics: bool = True,
    save_maps: bool = False,
    repeats: int = 1,
    tel_path: Path,
    extra_args: list[str] | None = None,
    show_stderr: bool = False,
) -> dict:
    cmd = [
        str(exe),
        "--graph", str(graph),
        "--stimulus", stimulus,
        "--stream-stdin",
        "--batch-size", str(batch_size),
        "--kernel", kernel,
        "--fuse-k", str(fuse_k),
        "--graph-burst", str(graph_burst),
        "--threshold", "0.001",
        "--min-duration-ms", "5",
        "--repeat", str(repeats),
        "--telemetry-json", str(tel_path),
    ]
    if not save_maps:
        cmd.append("--no-save-maps")
    if not show_stderr:
        cmd.append("--quiet-progress")
    if collect_metrics:
        cmd.append("--collect-metrics")
    if cuda_graphs:
        cmd.append("--cuda-graphs")
    else:
        cmd.append("--no-cuda-graphs")
    if not hot_tiles:
        cmd.append("--no-hot-tiles")
    if not sparse:
        cmd.append("--no-sparse")
    if not zero_skip:
        cmd.append("--no-zero-skip")
    if extra_args:
        cmd.extend(extra_args)

    proc = subprocess.run(cmd, input=payload, capture_output=not show_stderr)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace") if proc.stderr else ""
        out = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
        raise RuntimeError(f"GPU benchmark failed ({kernel} B={batch_size} K={fuse_k}, rc={proc.returncode}):\nSTDERR:\n{err}\nSTDOUT:\n{out[:500]}")
    return json.loads(tel_path.read_text(encoding="utf-8"))


def fmt_entry(tag: str, tel: dict) -> dict:
    r = tel["runs"][len(tel["runs"]) // 2]
    th = tel.get("thermal", {})
    return {
        "tag": tag,
        "kernel": tel["kernel"],
        "batch_size_req": tel["batch_size_requested"],
        "batch_size_eff": tel["batch_size_effective"],
        "num_patients": tel["num_patients"],
        "fuse_k": tel["fuse_k"],
        "cuda_graphs": tel["cuda_graphs"],
        "graph_burst": tel["graph_burst"],
        "hot_tiles_enabled": tel["hot_tiles_enabled"],
        "sparse_enabled": tel["sparse_enabled"],
        "zero_skip_enabled": tel["zero_skip_enabled"],
        "repeats": tel["repeats"],
        "median_throughput": tel["median_throughput_patient_sec_per_sec"],
        "median_wall_s": tel["median_wall_seconds"],
        "sim_s": r["simulation_seconds"],
        "bound_s": r["bound_verify_seconds"],
        "upload_s": r["upload_seconds"],
        "dense_steps": r["dense_steps"],
        "dense_slab_steps": r.get("dense_slab_steps", 0),
        "sparse_steps": r["sparse_steps"],
        "skipped_steps": r["skipped_steps"],
        "slab_compactions": r.get("slab_compactions", 0),
        "hot_hits": r["hot_hits"],
        "hot_misses": r["hot_misses"],
        "hot_rebuilds": r["hot_rebuilds"],
        "last_hot_edges": r["last_hot_edges"],
        "cuda_graph_launches": r["cuda_graph_launches"],
        "ckpt_count": r["ckpt_count"],
        "ckpt_d2h_s": r["ckpt_d2h_seconds"],
        "ckpt_disk_s": r["ckpt_disk_seconds"],
        "graph_vram_mb": tel["graph_vram_mb"],
        "peak_vram_mb": r["peak_vram_mb"],
        "max_gpu_temp_c": th.get("max_gpu_temp_c", 0.0),
        "avg_gpu_temp_c": th.get("avg_gpu_temp_c", 0.0),
        "max_gpu_power_w": th.get("max_gpu_power_w", 0.0),
        "avg_gpu_power_w": th.get("avg_gpu_power_w", 0.0),
        "max_cpu_util_pct": th.get("max_cpu_util_pct", 0.0),
        "avg_cpu_util_pct": th.get("avg_cpu_util_pct", 0.0),
        "thermal_pauses": th.get("thermal_pauses", 0),
        "thermal": th,
        "runs": tel["runs"],
    }


def print_row(e: dict) -> None:
    print(
        f"  [{e['tag']:<30}] B={e['batch_size_eff']:>2} K={e['fuse_k']} cg={int(e['cuda_graphs'])} "
        f"hot={int(e['hot_tiles_enabled'])} sp={int(e['sparse_enabled'])} zs={int(e['zero_skip_enabled'])} "
        f"-> tp={e['median_throughput']:7.4f} pat-s/s | wall={e['median_wall_s']:6.2f}s sim={e['sim_s']:6.2f}s | "
        f"vram={e['peak_vram_mb']:6.0f}MB | GPU={e['max_gpu_temp_c']:.0f}C/{e['avg_gpu_power_w']:.0f}W "
        f"CPU={e['avg_cpu_util_pct']:.0f}%",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark RINGS Multi-Patient CUDA GPU Engine")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--graph", type=Path, default=REPO / ".runtime/java_graph/graph.bin")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build-dir", type=Path, default=run_gpu.DEFAULT_BUILD_DIR)
    ap.add_argument("--phase", choices=("all", "scaling", "ablation", "ckpt_overhead", "thermal_1min"), default="all")
    ap.add_argument("--window-ms", type=int, default=1000)
    ap.add_argument("--fair250-ms", type=int, default=250)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gpu-pause-temp", type=float, default=82.0)
    ap.add_argument("--gpu-resume-temp", type=float, default=72.0)
    ap.add_argument("--skip-existing", action="store_true", help="Skip benchmark tags already saved in gpu_benchmark_results.json")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    exe = run_gpu.ensure_gpu_binary(args.build_dir)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    channels = manifest.get("canonical_28_channels", run_multi.CANONICAL_28_CHANNELS)
    stimulus = str(manifest.get("stimulus_flywire_id", "720575940624963786"))
    scale_uv = float(manifest.get("scale_uv", 100.0))

    ordered = select_ordered_patients(manifest)
    report_path = args.out_dir / "gpu_benchmark_results.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        report = {"results": [], "ckpt_overhead": {}, "thermal_tests": {}, "continuous_1min": {}}

    def save_report():
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    existing_tags = {e["tag"] for e in report.get("results", [])} if args.skip_existing else set()

    # Prepare 32 real patients at 1000 ms (and slice 250 ms in RAM!)
    need_n = 32
    print(f"[gpu_bench] Preparing {need_n} x {args.window_ms} ms real EEG drives in RAM...", flush=True)
    t0 = time.perf_counter()
    items_1000 = prepare_items(ordered[:need_n], channels=channels, window_ms=args.window_ms, scale_uv=scale_uv)
    items_250 = []
    for it in items_1000[:8]:
        sub = np.ascontiguousarray(it["drive"][:args.fair250_ms], dtype="<f8")
        items_250.append({**it, "end_ms": it["start_ms"] + args.fair250_ms, "drive": sub})
    print(f"[gpu_bench] Prepared {need_n} drives in {time.perf_counter() - t0:.2f}s.", flush=True)

    payload_1000: dict[int, bytes] = {}
    def get_p1000(n: int) -> bytes:
        if n not in payload_1000:
            payload_1000[n] = run_multi.pack_ringsmdv_stream(items_1000[:n])
        return payload_1000[n]

    payload_250_8 = run_multi.pack_ringsmdv_stream(items_250[:8])

    # Warmup GPU clock/driver once
    _ = run_gpu_bench_one(
        exe, args.graph, stimulus, get_p1000(1),
        batch_size=1, repeats=1, tel_path=args.out_dir / "_warmup.json",
        extra_args=["--stop-after-steps", "50", "--no-thermal-watchdog"],
    )

    if args.phase in ("all", "scaling"):
        print("\n=== Phase 1A: Exact Fair Comparison on 8 Patients x 250 ms (same as CPU fair_fast_results.json) ===", flush=True)
        for B in (1, 2, 4, 8):
            tag = f"fair250_8pat_B{B}"
            if tag in existing_tags:
                print(f"  [SKIP {tag}] already recorded", flush=True)
                continue
            fk = 1
            tel = run_gpu_bench_one(
                exe, args.graph, stimulus, payload_250_8,
                batch_size=B, kernel="csr_slab", fuse_k=fk, cuda_graphs=True, graph_burst=8,
                repeats=args.repeats, tel_path=args.out_dir / f"tel_fair250_B{B}.json",
                extra_args=["--gpu-pause-temp", str(args.gpu_pause_temp), "--gpu-resume-temp", str(args.gpu_resume_temp)],
            )
            e = fmt_entry(tag, tel)
            report["results"].append(e)
            print_row(e)
            save_report()

        print(f"\n=== Phase 1B: Multi-Patient Scaling B = 1, 2, 4, 8, 16, 32 ({args.window_ms} ms real EEG) ===", flush=True)
        for B in (1, 2, 4, 8, 16, 32):
            fk = 1
            tag = f"scale_1000ms_B{B}_K{fk}"
            if tag in existing_tags:
                print(f"  [SKIP {tag}] already recorded", flush=True)
                continue
            reps = args.repeats if B <= 4 else (min(args.repeats, 2) if B <= 8 else 1)
            tel = run_gpu_bench_one(
                exe, args.graph, stimulus, get_p1000(B),
                batch_size=B, kernel="csr_slab", fuse_k=fk, cuda_graphs=True, graph_burst=8,
                repeats=reps, tel_path=args.out_dir / f"tel_scale_B{B}_K{fk}.json",
                extra_args=["--gpu-pause-temp", str(args.gpu_pause_temp), "--gpu-resume-temp", str(args.gpu_resume_temp)],
            )
            e = fmt_entry(tag, tel)
            report["results"].append(e)
            print_row(e)
            save_report()

        # Also compare fuseK=2 vs K=1 at B=8!
        print("\n=== Phase 1C: Edge-Fusion Width Comparison (fuseK=2 vs K=1 at B=8) ===", flush=True)
        for B in (8,):
            tag = f"fuse_1000ms_B{B}_K2"
            if tag in existing_tags:
                print(f"  [SKIP {tag}] already recorded", flush=True)
                continue
            tel = run_gpu_bench_one(
                exe, args.graph, stimulus, get_p1000(B),
                batch_size=B, kernel="csr_slab", fuse_k=2, cuda_graphs=True, graph_burst=8,
                repeats=1, tel_path=args.out_dir / f"tel_fuse_B{B}_K2.json",
                extra_args=["--gpu-pause-temp", str(args.gpu_pause_temp), "--gpu-resume-temp", str(args.gpu_resume_temp)],
            )
            e = fmt_entry(tag, tel)
            report["results"].append(e)
            print_row(e)
            save_report()

    if args.phase in ("all", "ablation"):
        print(f"\n=== Phase 2: Optimization Ablations (B=8, {args.window_ms} ms real EEG) ===", flush=True)
        p8 = get_p1000(8)
        ablations = [
            ("ablate_full_csr_k1_cg8",   dict(kernel="csr_slab",    fuse_k=1, cuda_graphs=True,  graph_burst=8,  hot_tiles=True,  sparse=True,  zero_skip=True,  collect_metrics=True)),
            ("ablate_csr_k2_cg8",        dict(kernel="csr_slab",    fuse_k=2, cuda_graphs=True,  graph_burst=8,  hot_tiles=True,  sparse=True,  zero_skip=True,  collect_metrics=True)),
            ("ablate_cg16",              dict(kernel="csr_slab",    fuse_k=1, cuda_graphs=True,  graph_burst=16, hot_tiles=True,  sparse=True,  zero_skip=True,  collect_metrics=True)),
            ("ablate_no_cuda_graphs",    dict(kernel="csr_slab",    fuse_k=1, cuda_graphs=False, graph_burst=8,  hot_tiles=True,  sparse=True,  zero_skip=True,  collect_metrics=True)),
            ("ablate_no_hot_tiles",      dict(kernel="csr_slab",    fuse_k=1, cuda_graphs=True,  graph_burst=8,  hot_tiles=False, sparse=True,  zero_skip=True,  collect_metrics=True)),
            ("ablate_no_sparse",         dict(kernel="csr_slab",    fuse_k=1, cuda_graphs=True,  graph_burst=8,  hot_tiles=True,  sparse=False, zero_skip=True,  collect_metrics=True)),
            ("ablate_no_zero_skip",      dict(kernel="csr_slab",    fuse_k=1, cuda_graphs=True,  graph_burst=8,  hot_tiles=True,  sparse=True,  zero_skip=False, collect_metrics=True)),
            ("ablate_metrics_off",       dict(kernel="csr_slab",    fuse_k=1, cuda_graphs=True,  graph_burst=8,  hot_tiles=True,  sparse=True,  zero_skip=True,  collect_metrics=False)),
            ("ablate_packed_tile_push",  dict(kernel="packed_tile", fuse_k=1, cuda_graphs=True,  graph_burst=8,  hot_tiles=False, sparse=True,  zero_skip=True,  collect_metrics=True)),
        ]
        for tag, kw in ablations:
            if tag in existing_tags:
                print(f"  [SKIP {tag}] already recorded", flush=True)
                continue
            tel = run_gpu_bench_one(
                exe, args.graph, stimulus, p8,
                batch_size=8, repeats=1, tel_path=args.out_dir / f"tel_{tag}.json",
                extra_args=["--gpu-pause-temp", str(args.gpu_pause_temp), "--gpu-resume-temp", str(args.gpu_resume_temp)],
                **kw,
            )
            e = fmt_entry(tag, tel)
            report["results"].append(e)
            print_row(e)
            save_report()

    if args.phase in ("all", "ckpt_overhead"):
        print("\n=== Phase 4: Async Pinned Checkpoint ON vs OFF Overhead Benchmark ===", flush=True)
        # Use 8 patients x 800 ms (6.4 pat-s -> ~50s wall-clock) so periodic checkpoints
        # trigger 3-4 times at 12s interval (proving <= 2 rotation AND measuring exact overhead + 300s projection!)
        items_ck = prepare_items(ordered[:8], channels=channels, window_ms=800, scale_uv=scale_uv)
        pay_ck = run_multi.pack_ringsmdv_stream(items_ck)
        ck_dir = args.out_dir / "_ckpt_bench_store"
        if ck_dir.exists():
            shutil.rmtree(ck_dir)

        tel_off = run_gpu_bench_one(
            exe, args.graph, stimulus, pay_ck,
            batch_size=8, kernel="csr_slab", fuse_k=1, cuda_graphs=True, graph_burst=8,
            repeats=1, tel_path=args.out_dir / "tel_ckpt_off.json",
            extra_args=["--gpu-pause-temp", str(args.gpu_pause_temp), "--gpu-resume-temp", str(args.gpu_resume_temp)],
        )
        tel_on = run_gpu_bench_one(
            exe, args.graph, stimulus, pay_ck,
            batch_size=8, kernel="csr_slab", fuse_k=1, cuda_graphs=True, graph_burst=8,
            repeats=1, tel_path=args.out_dir / "tel_ckpt_on.json",
            extra_args=[
                "--checkpoint-dir", str(ck_dir),
                "--checkpoint-every-sec", "12",
                "--checkpoint-keep", "2",
                "--gpu-pause-temp", str(args.gpu_pause_temp),
                "--gpu-resume-temp", str(args.gpu_resume_temp),
            ],
        )
        gens_on_disk = sorted([d.name for d in ck_dir.iterdir() if d.is_dir() and d.name.startswith("gen_")]) if ck_dir.is_dir() else []
        w_off = tel_off["runs"][0]["simulation_seconds"]
        w_on = tel_on["runs"][0]["simulation_seconds"]
        overhead_pct = (100.0 * (w_on - w_off) / w_off) if w_off > 0 else 0.0
        ckpt_cnt = tel_on["runs"][0]["ckpt_count"]
        d2h_s = tel_on["runs"][0]["ckpt_d2h_seconds"]
        disk_s = tel_on["runs"][0]["ckpt_disk_seconds"]
        est_300s_pct = (100.0 * (d2h_s / max(1, ckpt_cnt)) / 300.0) if ckpt_cnt > 0 else 0.0
        report["ckpt_overhead"] = {
            "patients": 8,
            "window_ms": 800,
            "ckpt_interval_sec_tested": 12,
            "sim_sec_off": w_off,
            "sim_sec_on": w_on,
            "measured_overhead_pct_at_12s_interval": overhead_pct,
            "ckpt_count": ckpt_cnt,
            "ckpt_d2h_seconds": d2h_s,
            "ckpt_disk_seconds": disk_s,
            "projected_overhead_pct_at_300s_default": est_300s_pct,
            "generations_kept_on_disk": gens_on_disk,
            "rotation_enforced_le_2": len(gens_on_disk) <= 2,
        }
        print(f"  [CKPT OFF] sim={w_off:.2f}s tp={tel_off['runs'][0]['throughput']:.4f} pat-s/s", flush=True)
        print(f"  [CKPT ON (12s)] sim={w_on:.2f}s tp={tel_on['runs'][0]['throughput']:.4f} pat-s/s | "
              f"overhead={overhead_pct:+.2f}% | ckpts={ckpt_cnt} (D2H={d2h_s:.3f}s, bg_disk={disk_s:.2f}s) | "
              f"gens_on_disk={gens_on_disk} | proj_300s_overhead={est_300s_pct:.3f}%", flush=True)
        # Clean up large bench ckpt files to keep D: spacious!
        if ck_dir.exists():
            shutil.rmtree(ck_dir)
        save_report()

    if args.phase in ("all", "thermal_1min"):
        print("\n=== Phase 5A: Thermal Watchdog & GPU Power/Clock Limit Probe ===", flush=True)
        # Test 1: Hardware NVML power & clock limit request (reports honestly if admin required)
        tel_pl = run_gpu_bench_one(
            exe, args.graph, stimulus, get_p1000(4),
            batch_size=4, repeats=1, tel_path=args.out_dir / "tel_power_probe.json",
            extra_args=["--gpu-power-limit-w", "90", "--gpu-max-clock-mhz", "1500", "--stop-after-steps", "200"],
        )
        # Test 2: User-space GPU duty-cycle pacing (60% duty)
        tel_duty = run_gpu_bench_one(
            exe, args.graph, stimulus, get_p1000(4),
            batch_size=4, repeats=1, tel_path=args.out_dir / "tel_duty60.json",
            extra_args=["--gpu-duty-pct", "60"],
        )
        # Test 3: Thermal Watchdog automatic pause test via mock CPU temp file exceeding threshold then cooling!
        cpu_tf = args.out_dir / "mock_cpu_temp.txt"
        cpu_tf.write_text("95.0\n", encoding="utf-8")
        # Background timer cools mock CPU temp after 3.0s so watchdog must pause immediately then resume!
        import threading
        def _cool():
            time.sleep(3.5)
            cpu_tf.write_text("65.0\n", encoding="utf-8")
        t_cool = threading.Thread(target=_cool, daemon=True)
        t_cool.start()
        tel_wd = run_gpu_bench_one(
            exe, args.graph, stimulus, get_p1000(2),
            batch_size=2, repeats=1, tel_path=args.out_dir / "tel_watchdog_test.json",
            extra_args=[
                "--cpu-temp-file", str(cpu_tf),
                "--cpu-pause-temp", "85",
                "--cpu-resume-temp", "70",
                "--thermal-poll-ms", "200",
                "--stop-after-steps", "200",
            ],
            show_stderr=True,
        )
        t_cool.join(timeout=5)
        if cpu_tf.exists():
            cpu_tf.unlink()

        report["thermal_tests"] = {
            "nvml_power_limit_applied": tel_pl["thermal"]["gpu_power_limit_applied"],
            "nvml_power_limit_note": tel_pl["thermal"]["gpu_power_limit_note"],
            "nvml_clock_limit_applied": tel_pl["thermal"]["gpu_clock_limit_applied"],
            "nvml_clock_limit_note": tel_pl["thermal"]["gpu_clock_limit_note"],
            "duty60_avg_power_w": tel_duty["thermal"]["avg_gpu_power_w"],
            "duty60_max_gpu_temp_c": tel_duty["thermal"]["max_gpu_temp_c"],
            "duty60_throughput": tel_duty["median_throughput_patient_sec_per_sec"],
            "watchdog_pause_triggered": tel_wd["thermal"]["thermal_pauses"] >= 1,
            "watchdog_pause_count": tel_wd["thermal"]["thermal_pauses"],
            "watchdog_pause_seconds": tel_wd["thermal"]["total_thermal_pause_seconds"],
        }
        print(f"  [THERMAL TESTS] {json.dumps(report['thermal_tests'], indent=2)}", flush=True)
        save_report()

        print("\n=== Phase 5B: Controlled Continuous ~1-Minute Real-EEG Benchmark ===", flush=True)
        # Use B=8 x 1000 ms (8.0 pat-s -> ~60s continuous real-EEG run under steady laptop thermal envelope!)
        win_ms_1m = 1000
        print(f"  [1-MIN BENCH] Targeting ~60s continuous load: B=8 x {win_ms_1m} ms (with live progress, immediate saving, async ckpt)", flush=True)
        items_1m = prepare_items(ordered[:8], channels=channels, window_ms=win_ms_1m, scale_uv=scale_uv)
        pay_1m = run_multi.pack_ringsmdv_stream(items_1m)
        ck_1m = args.out_dir / "_ckpt_1min"
        if ck_1m.exists():
            shutil.rmtree(ck_1m)
        out_1m = args.out_dir / "_out_1min"
        if out_1m.exists():
            shutil.rmtree(out_1m)

        tel_1m = run_gpu_bench_one(
            exe, args.graph, stimulus, pay_1m,
            batch_size=8, kernel="csr_slab", fuse_k=1, cuda_graphs=True, graph_burst=8,
            save_maps=True, repeats=1, tel_path=args.out_dir / "tel_continuous_1min.json",
            extra_args=[
                "--out-dir", str(out_1m),
                "--save-candidate-ids",
                "--checkpoint-dir", str(ck_1m),
                "--checkpoint-every-sec", "30",
                "--checkpoint-keep", "2",
                "--delete-ckpt-on-complete",
                "--progress-every-sec", "5",
                "--gpu-pause-temp", str(args.gpu_pause_temp),
                "--gpu-resume-temp", str(args.gpu_resume_temp),
            ],
            show_stderr=True,
        )
        saved_maps = len(list(out_1m.glob("*.responses.bin"))) if out_1m.is_dir() else 0
        saved_sums = len(list(out_1m.glob("*.summary.json"))) if out_1m.is_dir() else 0
        report["continuous_1min"] = fmt_entry("continuous_1min_B8", tel_1m)
        report["continuous_1min"]["window_ms"] = win_ms_1m
        report["continuous_1min"]["saved_responses_bin"] = saved_maps
        report["continuous_1min"]["saved_summary_json"] = saved_sums
        print(f"  [1-MIN SAVED] responses={saved_maps}/8, summaries={saved_sums}/8", flush=True)
        print_row(report["continuous_1min"])
        if ck_1m.exists():
            shutil.rmtree(ck_1m)
        if out_1m.exists():
            shutil.rmtree(out_1m)
        save_report()

    print(f"\n[gpu_bench] COMPLETE -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
