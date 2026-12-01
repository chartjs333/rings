#!/usr/bin/env python3
"""Generic benchmark suite for the RINGS Multi-Patient Java CPU Engine.

Benchmarks all three approaches (sequential, parallel_shared, batch_fused with fuseK=1/2/4)
across batch sizes 1, 2, 4, 8, 16, 32, 64, 93 (subject to available OS RAM) and thread counts
4, 8, 16 using real EEG fragments spanning diverse neural activity densities. Also measures
metric-collection overhead and live-visualization overhead separately, and runs >= 3 repeats
for the top configurations.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import run_multi  # noqa: E402


def available_ram_gb() -> tuple[float, float]:
    """Returns (available_gb, total_gb) on Windows without external packages."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        return ms.ullAvailPhys / (1024**3), ms.ullTotalPhys / (1024**3)
    return 16.0, 32.0


def estimated_heap_gb(batch_size: int, mode: str) -> float:
    if mode == "sequential":
        return 2.0
    if mode == "parallel_shared":
        return min(18.0, 1.5 + 0.20 * min(batch_size, 16))
    # batch_fused: ~126.5 MB per 32-lane slab + 0.5 GB shared graph + headroom
    slabs = (batch_size * 28 + 31) // 32
    return 1.2 + slabs * 0.145


def run_one_config(
    java_base: list[str],
    build_dir: Path,
    graph: Path,
    stimulus: str,
    payload: bytes,
    *,
    mode: str,
    threads: int,
    batch_size: int,
    fuse_k: int,
    tile_depth: int,
    repeats: int,
    jit_warmup: int,
    collect_metrics: bool,
    live_viz: bool,
    tel_path: Path,
    xmx_gb: int,
) -> dict:
    cmd = [
        *java_base,
        f"-Xmx{xmx_gb}g",
        "-XX:-UseFMA",
        f"-Drings.multi.tileDepth={tile_depth}",
        "-cp", str(build_dir),
        "MultiPatientMain",
        "--graph", str(graph),
        "--stimulus", stimulus,
        "--stream-stdin",
        "--mode", mode,
        "--threads", str(threads),
        "--batch-size", str(batch_size),
        "--fuse-k", str(fuse_k),
        "--threshold", "0.001",
        "--min-duration-ms", "5",
        "--jit-warmup-steps", str(jit_warmup),
        "--repeat", str(repeats),
        "--no-save-maps",
        "--telemetry-json", str(tel_path),
        *(["--collect-metrics"] if collect_metrics else []),
        *(["--live-port", "0", "--live-sample-ms", "5"] if live_viz else []),
    ]

    if not live_viz:
        proc = subprocess.run(cmd, input=payload, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Benchmark failed ({mode} B={batch_size} T={threads} K={fuse_k}):\n"
                               + proc.stderr.decode("utf-8", errors="replace"))
        return json.loads(tel_path.read_text(encoding="utf-8"))

    # With live_viz enabled, actively poll /live/info and /live/frame at 20 Hz from a client thread
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None
    def feeder():
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
        except Exception:
            pass
    t_feed = threading.Thread(target=feeder, daemon=True)
    t_feed.start()

    live_url = None
    frames_polled = 0
    stop_poll = threading.Event()

    def poller():
        nonlocal frames_polled
        while not stop_poll.is_set() and live_url:
            try:
                with urllib.request.urlopen(f"{live_url}/live/frame?p=0&c=0", timeout=1.0) as r:
                    r.read()
                with urllib.request.urlopen(f"{live_url}/live/frame?p=1&c=0", timeout=1.0) as r:
                    r.read()
                frames_polled += 2
            except Exception:
                pass
            time.sleep(0.05)

    t_poll = None
    for raw_line in proc.stdout:
        ln = raw_line.decode("utf-8", errors="replace").strip()
        if ln.startswith("LIVE_VIZ_URL="):
            live_url = ln.split("=", 1)[1].strip()
            t_poll = threading.Thread(target=poller, daemon=True)
            t_poll.start()
            break
    # Drain remaining stdout
    proc.stdout.read()
    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    rc = proc.wait()
    stop_poll.set()
    t_feed.join(timeout=2.0)
    if t_poll:
        t_poll.join(timeout=2.0)
    if rc != 0:
        raise RuntimeError(f"Live-viz benchmark failed:\n{stderr_bytes.decode('utf-8', errors='replace')}")
    tel = json.loads(tel_path.read_text(encoding="utf-8"))
    tel["live_frames_polled"] = frames_polled
    return tel


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark RINGS Multi-Patient Engine")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--graph", type=Path, default=REPO / ".runtime/java_graph/graph.bin")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--window-ms", type=int, default=250, help="Short fragment length per patient for wide matrix (default: 250)")
    ap.add_argument("--top-window-ms", type=int, default=1000, help="Longer window for 3x repeats on top configs (default: 1000)")
    ap.add_argument("--threads-list", default="4,8,16")
    ap.add_argument("--batches-list", default="1,2,4,8,16,32,64,93")
    ap.add_argument("--top-repeats", type=int, default=3)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_dir = args.out_dir / "_build_vec"
    java_base, use_vec = run_multi.compile_multi_java(build_dir, scalar_only=False)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    channels = manifest.get("canonical_28_channels", run_multi.CANONICAL_28_CHANNELS)
    stimulus = str(manifest.get("stimulus_flywire_id", "720575940624963786"))
    scale_uv = float(manifest.get("scale_uv", 100.0))

    # Order patients interleaved across RMS quantiles & Wildtype/Heterozygous so EVERY prefix 1..93
    # spans diverse neural activity densities!
    pats = list(manifest["patients"])
    wts = sorted([p for p in pats if p["group"] == "Wildtype"], key=lambda x: x["window_stats"]["rms_uv"])
    hets = sorted([p for p in pats if p["group"] == "Heterozygous"], key=lambda x: x["window_stats"]["rms_uv"])
    ordered = []
    # Interleave high/low/medium across both groups so even B=2, 4, 8 cover diverse activity densities!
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

    s_wt = spread(wts)
    s_het = spread(hets)
    i = j = 0
    while i < len(s_wt) or j < len(s_het):
        if i < len(s_wt):
            ordered.append(s_wt[i]); i += 1
        if j < len(s_het):
            ordered.append(s_het[j]); j += 1

    print(f"[bench] Preparing {len(ordered)} x {args.window_ms} ms real EEG windows in RAM...", flush=True)
    prep_t0 = time.perf_counter()
    prepared = []
    for p in ordered:
        arr, sha, _ = run_multi.prepare_patient_drive_array(
            Path(p["path"]), channels=channels,
            window_start_ms=int(p["window_start_ms"]),
            window_ms=args.window_ms, scale_uv=scale_uv,
        )
        prepared.append({
            "patient_id": p["patient_id"],
            "group": p["group"],
            "drive_sha256": sha,
            "start_ms": int(p["window_start_ms"]),
            "end_ms": int(p["window_start_ms"]) + args.window_ms,
            "drive": arr,
            "checkpoint_in": "",
        })
    print(f"[bench] Prepared {len(prepared)} drives in {time.perf_counter() - prep_t0:.2f}s.", flush=True)

    avail_gb, tot_gb = available_ram_gb()
    print(f"[bench] OS RAM: available={avail_gb:.2f} GB / total={tot_gb:.2f} GB, kernel={'vector-256' if use_vec else 'scalar'}", flush=True)

    threads_list = [int(x) for x in args.threads_list.split(",") if x.strip()]
    batches_list = [int(x) for x in args.batches_list.split(",") if x.strip()]

    results = []
    payload_cache: dict[int, bytes] = {}
    def get_payload(n: int) -> bytes:
        if n not in payload_cache:
            payload_cache[n] = run_multi.pack_ringsmdv_stream(prepared[:n])
        return payload_cache[n]

    def record(tag: str, tel: dict, extra: dict | None = None):
        r = tel["runs"][len(tel["runs"]) // 2]
        entry = {
            "tag": tag,
            "mode": tel["mode"],
            "threads": tel["threads"],
            "batch_size": tel["batch_size"],
            "num_patients": tel["num_patients"],
            "fuse_k": tel["fuse_k"],
            "tiles": tel["tiles"],
            "repeats": tel["repeats"],
            "median_throughput": tel["median_throughput_patient_sec_per_sec"],
            "median_wall_s": tel["median_wall_seconds"],
            "sim_s": r["simulation_seconds"],
            "graph_load_s": tel["graph_load_seconds"],
            "graph_prep_s": tel["graph_prepare_seconds"],
            "jit_warmup_s": tel["jit_warmup_seconds"],
            "bound_s": r["bound_verify_seconds"],
            "push_thr_s": r["push_thread_seconds"],
            "node_thr_s": r["node_phase_thread_seconds"],
            "barrier_thr_s": r["barrier_thread_seconds"],
            "sparse_s": r["sparse_wall_seconds"],
            "dense_steps": r["dense_steps"],
            "sparse_steps": r["sparse_steps"],
            "skipped_steps": r["skipped_steps"],
            "dead_steps": r["dead_channel_steps"],
            "hot_rebuilds": r["hot_tiles_rebuilds"],
            "hot_hits": r["hot_tiles_hits"],
            "hot_misses": r["hot_tiles_misses"],
            "used_heap_mb": r["used_heap_mb"],
            "gc_count": r["gc_count"],
            "gc_s": r["gc_time_seconds"],
            "runs": tel["runs"],
            **(extra or {}),
        }
        results.append(entry)
        print(
            f"  [{tag}] {entry['mode']} T={entry['threads']} B={entry['batch_size']} K={entry['fuse_k']} "
            f"tiles={entry['tiles']} -> tp={entry['median_throughput']:.4f} pat-s/s | "
            f"wall={entry['median_wall_s']:.2f}s sim={entry['sim_s']:.2f}s | "
            f"heap={entry['used_heap_mb']:.0f}MB gc={entry['gc_count']}({entry['gc_s']:.2f}s) | "
            f"hot={entry['hot_hits']}/{entry['hot_hits']+entry['hot_misses']}",
            flush=True,
        )
        # Persist incremental benchmark results after every run!
        (args.out_dir / "benchmark_results.json").write_text(
            json.dumps({"ram_avail_gb": avail_gb, "ram_total_gb": tot_gb, "results": results}, indent=2),
            encoding="utf-8",
        )

    # 1. Approach 1 (sequential baseline) on 4, 8, 16 threads using B=4 diverse patients (fast & representative)
    #    and also B=1 for exact single-patient reference!
    print("\n=== Phase 1: Approach 1 (Sequential eeg-cpu-opt Baseline) ===", flush=True)
    for T in threads_list:
        for B in (1, 4):
            tel = run_one_config(
                java_base, build_dir, args.graph, stimulus, get_payload(B),
                mode="sequential", threads=T, batch_size=1, fuse_k=1, tile_depth=8,
                repeats=1, jit_warmup=30, collect_metrics=True, live_viz=False,
                tel_path=args.out_dir / f"tel_seq_T{T}_B{B}.json", xmx_gb=4,
            )
            record(f"seq_T{T}_B{B}", tel)

    # 2. Approach 2 (parallel_shared) across threads 4, 8, 16 and batches 2, 4, 8, 16, 32, 64, 93
    print("\n=== Phase 2: Approach 2 (Parallel Independent Patients on Shared Graph) ===", flush=True)
    for T in threads_list:
        # For T=4/8 test up to B=16; for T=16 test all batch sizes 2..93!
        b_sweep = [b for b in batches_list if b >= 2 and (T == 16 or b <= 16)]
        for B in b_sweep:
            need_gb = estimated_heap_gb(B, "parallel_shared")
            av, _ = available_ram_gb()
            if av < need_gb + 2.0:
                print(f"  [SKIP] parallel_shared T={T} B={B}: need {need_gb:.1f}GB, avail {av:.1f}GB", flush=True)
                continue
            xmx = max(4, min(18, int(np.ceil(need_gb + 2.0))))
            tel = run_one_config(
                java_base, build_dir, args.graph, stimulus, get_payload(B),
                mode="parallel_shared", threads=T, batch_size=B, fuse_k=1, tile_depth=8,
                repeats=1, jit_warmup=30, collect_metrics=True, live_viz=False,
                tel_path=args.out_dir / f"tel_par_T{T}_B{B}.json", xmx_gb=xmx,
            )
            record(f"par_T{T}_B{B}", tel)

    # 3. Approach 3 (batch_fused unified shared-edge kernel) across batches 1..93 and threads 4, 8, 16
    print("\n=== Phase 3: Approach 3 (Unified Shared-Edge Batch Kernel) ===", flush=True)
    for T in threads_list:
        b_sweep = [b for b in batches_list if (T == 16 or b <= 16)]
        for B in b_sweep:
            need_gb = estimated_heap_gb(B, "batch_fused")
            av, _ = available_ram_gb()
            if av < need_gb + 2.5:
                print(f"  [SKIP] batch_fused T={T} B={B}: need {need_gb:.1f}GB, avail {av:.1f}GB", flush=True)
                continue
            xmx = max(4, min(20, int(np.ceil(need_gb + 2.5))))
            fk = 2 if B >= 2 else 1
            tel = run_one_config(
                java_base, build_dir, args.graph, stimulus, get_payload(B),
                mode="batch_fused", threads=T, batch_size=B, fuse_k=fk, tile_depth=8,
                repeats=1, jit_warmup=30, collect_metrics=True, live_viz=False,
                tel_path=args.out_dir / f"tel_fusedK{fk}_T{T}_B{B}.json", xmx_gb=xmx,
            )
            record(f"fusedK{fk}_T{T}_B{B}", tel)

    # 4. Ablation on fuseK=1 vs 2 vs 4 and tileDepth=8 vs 9 at T=8 and T=16, B=2, 4, 8
    print("\n=== Phase 4: Shared-Edge Fusion & L2 Tiling Ablation (T=8 & T=16, B=2, 4, 8) ===", flush=True)
    for T in (8, 16):
        for B, combos in [(2, [(1, 8), (2, 8), (2, 9)]),
                          (4, [(1, 8), (2, 8), (4, 8), (2, 9)]),
                          (8, [(2, 8), (2, 9)])]:
            for fk, depth in combos:
                need_gb = estimated_heap_gb(B, "batch_fused")
                xmx = max(6, int(np.ceil(need_gb + 2.5)))
                tel = run_one_config(
                    java_base, build_dir, args.graph, stimulus, get_payload(B),
                    mode="batch_fused", threads=T, batch_size=B, fuse_k=fk, tile_depth=depth,
                    repeats=1, jit_warmup=30, collect_metrics=True, live_viz=False,
                    tel_path=args.out_dir / f"tel_ablate_T{T}_B{B}_K{fk}_D{depth}.json", xmx_gb=xmx,
                )
                record(f"ablate_T{T}_B{B}_K{fk}_D{depth}", tel, {"tile_depth": depth})

    # 5. Repeat >= 3 times on 1000 ms real windows for top configurations across all 3 approaches!
    print(f"\n=== Phase 5: {args.top_repeats}-Repeat Verification ({args.top_window_ms} ms) of Top Configurations ===", flush=True)
    top_n_prep = 8
    prepared_top = []
    for p in ordered[:top_n_prep]:
        arr, sha, _ = run_multi.prepare_patient_drive_array(
            Path(p["path"]), channels=channels,
            window_start_ms=int(p["window_start_ms"]),
            window_ms=args.top_window_ms, scale_uv=scale_uv,
        )
        prepared_top.append({
            "patient_id": p["patient_id"], "group": p["group"], "drive_sha256": sha,
            "start_ms": int(p["window_start_ms"]), "end_ms": int(p["window_start_ms"]) + args.top_window_ms,
            "drive": arr, "checkpoint_in": "",
        })
    top_payload_cache: dict[int, bytes] = {}
    def get_top_payload(n: int) -> bytes:
        n = min(n, len(prepared_top))
        if n not in top_payload_cache:
            top_payload_cache[n] = run_multi.pack_ringsmdv_stream(prepared_top[:n])
        return top_payload_cache[n]

    def best_of(mode_name: str):
        cands = [r for r in results if r["mode"] == mode_name]
        return max(cands, key=lambda x: x["median_throughput"]) if cands else None

    top_configs = []
    for m in ("sequential", "parallel_shared", "batch_fused"):
        b = best_of(m)
        if b:
            top_configs.append(b)
    # Also ensure we compare best T=8 vs best T=16 for batch_fused!
    for T_chk in (8, 16):
        cands_t = [r for r in results if r["mode"] == "batch_fused" and r["threads"] == T_chk]
        if cands_t:
            bt = max(cands_t, key=lambda x: x["median_throughput"])
            if not any(x["mode"] == bt["mode"] and x["threads"] == bt["threads"]
                       and x["batch_size"] == bt["batch_size"] and x["fuse_k"] == bt["fuse_k"]
                       and x.get("tile_depth", 8) == bt.get("tile_depth", 8) for x in top_configs):
                top_configs.append(bt)

    for cfg in top_configs:
        B_eval = min(top_n_prep, max(4, cfg["batch_size"]))
        B_bs = min(cfg["batch_size"], B_eval)
        mode = cfg["mode"]
        T = cfg["threads"]
        fk = cfg["fuse_k"]
        depth = cfg.get("tile_depth", 8)
        need_gb = estimated_heap_gb(B_bs, mode)
        xmx = max(6, min(20, int(np.ceil(need_gb + 2.5))))
        tel = run_one_config(
            java_base, build_dir, args.graph, stimulus, get_top_payload(B_eval),
            mode=mode, threads=T, batch_size=B_bs, fuse_k=fk, tile_depth=depth,
            repeats=args.top_repeats, jit_warmup=30, collect_metrics=True, live_viz=False,
            tel_path=args.out_dir / f"tel_top3x_{mode}_T{T}_B{B_bs}_K{fk}_D{depth}.json", xmx_gb=xmx,
        )
        record(f"top3x_{mode}_T{T}_B{B_bs}_K{fk}_D{depth}", tel, {"tile_depth": depth, "is_top_repeat": True})

    # 6. Measure metric-collection overhead AND Live Visualization overhead on top config!
    best_overall = max([r for r in results if r.get("is_top_repeat")], key=lambda x: x["median_throughput"])
    B_ov = min(4, max(2, best_overall["batch_size"]))
    mode_ov = best_overall["mode"]
    T_ov = best_overall["threads"]
    fk_ov = best_overall["fuse_k"]
    depth_ov = best_overall.get("tile_depth", 8)
    print(f"\n=== Phase 6: Metric-Collection & Live-Viz Overhead ({mode_ov} T={T_ov} B={B_ov} K={fk_ov} D={depth_ov}) ===", flush=True)
    for label, cm, lv in [("overhead_base_metricsOFF_vizOFF", False, False),
                          ("overhead_metricsON_vizOFF", True, False),
                          ("overhead_metricsON_vizON", True, True)]:
        tel = run_one_config(
            java_base, build_dir, args.graph, stimulus, get_top_payload(B_ov),
            mode=mode_ov, threads=T_ov, batch_size=B_ov, fuse_k=fk_ov, tile_depth=depth_ov,
            repeats=args.top_repeats, jit_warmup=30, collect_metrics=cm, live_viz=lv,
            tel_path=args.out_dir / f"tel_{label}.json", xmx_gb=8,
        )
        record(label, tel, {"collect_metrics": cm, "live_viz": lv,
                            "live_frames_polled": tel.get("live_frames_polled", 0)})

    print(f"\n[bench] COMPLETE! Results saved to {args.out_dir / 'benchmark_results.json'}", flush=True)


if __name__ == "__main__":
    main()
