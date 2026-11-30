"""Benchmark the Java CPU engine on saved EEG2 maps or on a fresh 28-channel window."""
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PureWindowsPath

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eeg"))
import group_response as gr
from eeg_input import prepare_drive
from run_eeg import dump, file_hash, identifier, recordings
from scalp_audio import load_montage

PREP_KEYS = ("scale_uv", "reference", "csv_unit", "allow_extra_channels", "epoch",
             "event_code", "event_occurrence", "window_start_ms", "window_ms")


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def load_reference(root, graph_hash):
    summary = read_json(root / "summary.json")
    metas = {}
    for source in sorted(root.glob("*/run.json")):
        rid = source.parent.name
        if not identifier(rid):
            raise ValueError(f"Unexpected recording directory: {rid}")
        meta = read_json(gr._safe_result(root, rid, "run.json"))
        cfg = meta["config"]
        if (rid != meta["recording_id"] or meta["graph_sha256"] != graph_hash
                or cfg.get("backend") != "eeg2-csr-28" or cfg.get("maps_only") is not True
                or cfg.get("sparse_backend") != "queue" or cfg.get("simulation_hz") != 1000
                or cfg.get("model") != "RINGS-default-float64"
                or cfg.get("response") != "positive_output_strict_consecutive"
                or cfg.get("warmup_ms", 0) != 0):
            raise ValueError(f"{rid}: expected an EEG2 queue maps-only run on this graph")
        metas[rid] = meta
    if (not metas or summary["recordings"] != len(metas) or summary["graph_sha256"] != graph_hash
            or summary["channels"] != 28):
        raise ValueError("Saved map results incomplete or graph/channel mismatch")
    return metas


def sources(args, metas):
    if args.manifest:
        rows = recordings(argparse.Namespace(manifest=args.manifest, recording=None))
        if metas and {r["recording_id"] for r in rows} != set(metas):
            raise ValueError("The manifest and reference must contain the same recording IDs")
        return rows
    if not args.data_dir or not metas or not args.data_dir.is_dir():
        raise ValueError("Supply --manifest, or --reference-results together with --data-dir")
    # Only the recordings named in the reference are eligible, including in subfolders.
    names = {meta["source_file"].casefold() for meta in metas.values()}
    paths = {name: [] for name in names}
    for path in args.data_dir.rglob("*"):
        if path.name.casefold() in names and path.is_file():
            paths[path.name.casefold()].append(path)
    rows = []
    for rid, meta in metas.items():
        name = meta["source_file"]
        found = paths[name.casefold()]
        if PureWindowsPath(name).name != name or len(found) != 1:
            raise ValueError(f"{rid}: expected one source named {name}, found {len(found)}. Supply --manifest with explicit paths.")
        rows.append({**{k: meta[k] for k in ("recording_id", "participant_id", "group", "split")},
                     "path": found[0]})
    return rows


def compile_engine(classes):
    java = shutil.which("java")
    if not java:
        raise ValueError("Install JDK 21+ and add java to PATH")
    javac = shutil.which("javac")
    vec_source = HERE / "RingsVectorKernels.java"
    use_vector = False
    if vec_source.exists():
        vec_compiler = ([javac, "--add-modules", "jdk.incubator.vector"] if javac else
                        [java, "-m", "jdk.compiler/com.sun.tools.javac.Main",
                         "--add-modules", "jdk.incubator.vector"])
        attempt = subprocess.run([*vec_compiler, "-encoding", "UTF-8", "-d", str(classes),
                                  str(HERE / "RingsCpu.java"), str(HERE / "RingsCpuMain.java"),
                                  str(vec_source)], capture_output=True, text=True)
        use_vector = (attempt.returncode == 0)
    if not use_vector:
        compiler = ([javac, "--release", "21"] if javac else
                    [java, "-m", "jdk.compiler/com.sun.tools.javac.Main", "-source", "21", "-target", "21"])
        subprocess.run([*compiler, "-encoding", "UTF-8", "-d", str(classes),
                        str(HERE / "RingsCpu.java"), str(HERE / "RingsCpuMain.java")], check=True)
    cmd = [java, "-Xmx4g", "-XX:-UseFMA"]
    if use_vector:
        cmd.extend(["--add-modules", "jdk.incubator.vector"])
    cmd.extend(["-cp", str(classes), "RingsCpuMain"])
    return cmd


def gpu_timings(values, metas):
    times = {}
    lookup = {}
    for rid in metas:
        name = rid.casefold()
        if name in lookup:
            raise ValueError("Saved recording IDs are ambiguous when matched without case")
        lookup[name] = rid
    for entry in values:
        name, sep, raw = entry.partition("=")
        rid = lookup.get(name.casefold())
        if not sep or rid is None or rid in times:
            raise ValueError("--gpu-seconds needs distinct saved recording IDs, e.g. recA=10.868 recB=13.318")
        seconds = float(raw)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("--gpu-seconds values must be positive, finite simulation times")
        times[rid] = seconds
    return times


def setup_inputs(args, metas):
    montage = list(load_montage(args.montage, "Cz").channels) if args.montage else None
    if metas:
        if args.window_start_ms is not None or args.window_ms is not None:
            raise ValueError("The saved GPU run supplies its exact window; omit window overrides")
        first = next(iter(metas.values()))
        channels = first["channel_names"]
        if len(channels) != 28 or (montage is not None and montage != channels):
            raise ValueError("Ordered 28 EEG channel names must match the reference")
        return channels
    if not montage:
        raise ValueError("CPU-only input requires --manifest and --montage")
    return montage


def cpu_config(args, path):
    return dict(scale_uv=100., reference="as_recorded", csv_unit="uV", allow_extra_channels=True,
                epoch=0 if path.suffix.lower() == ".set" else None, event_code=None, event_occurrence=1,
                window_start_ms=4 if args.window_start_ms is None else args.window_start_ms,
                window_ms=1000 if args.window_ms is None else args.window_ms,
                stimulus="720575940624963786", threshold=.001, min_duration_ms=5,
                model="RINGS-default-float64", simulation_hz=1000, response="positive_output_strict_consecutive")


def run_java(command, args, graph, drive, cfg, prefix, *, all_phases=False):
    invocation = [*command, "--graph", str(graph), "--drive", str(drive), "--output", str(prefix),
                  "--stimulus", str(cfg["stimulus"]), "--threads", str(args.threads),
                  "--jit-warmup-steps", str(args.jit_warmup_steps), "--warmup-ms", "0",
                  "--min-duration-ms", str(cfg["min_duration_ms"]), "--threshold", str(cfg["threshold"])]
    if all_phases:
        invocation.append("--all-phases")
    before = time.perf_counter()
    subprocess.run(invocation, check=True)
    wall = time.perf_counter() - before
    timing = read_json(prefix.with_suffix(".timing.json"))
    seconds = timing["simulation_seconds"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid Java simulation timing")
    return timing, wall


def response_flags(prefix, nodes, samples, cfg):
    expected = gr.RESPONSE_HEADER.pack(b"RINGSEGR", nodes, 28, samples,
                                       cfg["min_duration_ms"], cfg["threshold"])
    with prefix.with_suffix(".responses.bin").open("rb") as stream:
        if stream.read(len(expected)) != expected:
            raise ValueError("Java response map has an unexpected header")
        flags = np.fromfile(stream, dtype=np.uint8)
    if flags.size != nodes*28 or np.any(flags > 1):
        raise ValueError("Java response map has invalid flags or length")
    return flags.reshape(28, nodes)


def benchmark(args):
    started = time.perf_counter()
    if args.threads < 0 or args.jit_warmup_steps < 0:
        raise ValueError("Invalid worker count or JIT warmup length")
    graph = args.graph.resolve(strict=True)
    roots, _, graph_hash = gr._read_graph(graph)
    ref = args.reference_results.resolve(strict=True) if args.reference_results else None
    metas = load_reference(ref, graph_hash) if ref else {}
    rows = sources(args, metas)
    channels = setup_inputs(args, metas)
    gpu_seconds = gpu_timings(args.gpu_seconds, metas)
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(tempfile.mkdtemp(prefix="eeg2-java-", dir=Path.cwd()))
    print(f"Output: {out}", flush=True)
    entries = []
    reference_header, reference_config = None, None
    with tempfile.TemporaryDirectory(prefix=".java-", dir=out) as directory:
        command = compile_engine(Path(directory))
        for row in rows:
            rid = row["recording_id"]
            print(f"Preparing {rid}...", flush=True)
            meta = metas.get(rid)
            cfg = meta["config"] if meta else cpu_config(args, row["path"])
            reference = None
            if meta:
                reference, _, reference_header, reference_config = gr._load_record(
                    row, ref, len(roots), graph_hash, channels, meta["demo"], reference_header, reference_config)
            try:
                with tempfile.TemporaryDirectory(prefix=".record-", dir=out) as scratch:
                    work = Path(scratch)
                    drive = work / "drive.bin"
                    stage = work / "result"
                    stage.mkdir()
                    info = prepare_drive(row["path"], channels, drive, **{k: cfg[k] for k in PREP_KEYS})
                    if meta and (info["samples"] != meta["samples"]
                                 or info["output_sha256"] != meta["drive_sha256"]
                                 or info["sources"] != meta["preprocessing"]["sources"]):
                        raise ValueError(f"{rid}: current source files or exact float64 drive differ from the saved run")
                    prefix = stage / "run"
                    timing, java_wall = run_java(command, args, graph, drive, cfg, prefix)
                    cpu_seconds = timing["simulation_seconds"]
                    flags = response_flags(prefix, len(roots), info["samples"], cfg)
                    entry = dict(recording_id=rid, graph_sha256=graph_hash, drive_sha256=info["output_sha256"],
                                 samples=info["samples"], nodes=len(roots), channels=28, threads=timing["threads"],
                                 simulation_seconds=cpu_seconds, java_wall_seconds=java_wall, timing=timing,
                                 response_sha256=file_hash(prefix.with_suffix(".responses.bin")))
                    print(f"{rid}: CPU simulation {cpu_seconds:.3f} s; Java process {java_wall:.3f} s", flush=True)
                    if reference is not None:
                        mismatch = flags != reference.flags
                        counts = mismatch.sum(axis=1)
                        entry.update(flags_compared=int(flags.size), response_flags_different=int(counts.sum()),
                                     differences_by_channel=dict(zip(channels, counts.tolist())),
                                     reference_response_sha256=reference.response_sha256,
                                     reference_run_sha256=reference.metadata_sha256)
                        print(f"{rid}: {int(counts.sum())}/{flags.size} response flags differ from the saved GPU map", flush=True)
                        if rid in gpu_seconds:
                            entry["gpu_simulation_seconds_from_log"] = gpu_seconds[rid]
                            if not counts.any():
                                ratio = gpu_seconds[rid] / cpu_seconds
                                entry["gpu_seconds_divided_by_cpu_seconds"] = ratio
                                print(f"{rid}: GPU {gpu_seconds[rid]:.3f} s / CPU {cpu_seconds:.3f} s = {ratio:.2f}x", flush=True)
                    if args.compare_all_phases:
                        base = stage / "all-phases"
                        full, _ = run_java(command, args, graph, drive, cfg, base, all_phases=True)
                        full_flags = response_flags(base, len(roots), info["samples"], cfg)
                        difference = int(np.count_nonzero(flags != full_flags))
                        entry.update(java_run_order=["shared", "all"], all_phases_timing=full,
                                     all_phases_flags_different=difference)
                        if difference:
                            print(f"{rid}: Java shared/all-phase maps differ at {difference} flags", flush=True)
                        else:
                            seconds = full["simulation_seconds"]
                            entry["all_phase_seconds_divided_by_shared_seconds"] = seconds / cpu_seconds
                            print(f"{rid}: identical Java maps. All phases {seconds:.3f} s / shared {cpu_seconds:.3f} s"
                                  f" = {seconds/cpu_seconds:.2f}x (simulation, shared run first)", flush=True)
                    dump(stage / "benchmark.json", {**entry, "input": {k:cfg[k] for k in PREP_KEYS},
                         "sources": info["sources"], "channel_names": channels,
                         "stimulus": cfg["stimulus"], "threshold": cfg["threshold"],
                         "min_duration_ms": cfg["min_duration_ms"]})
                    stage.rename(out / rid)
                    entries.append(entry)
            finally:
                if reference is not None:
                    reference.close()
    dump(out / "benchmark.json", dict(reference_results=str(ref) if ref else None, graph_sha256=graph_hash,
                                      elapsed_seconds=time.perf_counter()-started, recordings=entries))
    print(f"Report: {out / 'benchmark.json'}", flush=True)
    if any(e.get("response_flags_different", 0) or e.get("all_phases_flags_different", 0) for e in entries):
        raise ValueError("Map mismatch; see benchmark.json for counts")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="EEG pilot manifest with explicit source paths")
    source.add_argument("--data-dir", type=Path, help="Find the saved GPU reference's recording filenames here")
    p.add_argument("--reference-results", type=Path, help="Completed EEG2 --maps-only output directory")
    p.add_argument("--montage", type=Path, help="28-channel montage CSV (required without saved results)")
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--out", type=Path, help="New directory (default: a unique directory in the current folder)")
    p.add_argument("--threads", type=int, default=0,
                   help="Worker threads (0 = auto, uses available CPU processors up to 16)")
    p.add_argument("--jit-warmup-steps", type=int, default=100)
    p.add_argument("--compare-all-phases", action="store_true",
                   help="Also time a second JVM with identical inputs and the shared-phase optimization disabled")
    p.add_argument("--gpu-seconds", nargs="+", default=[], metavar="ID=SECONDS",
                   help="Per-recording GPU simulation times from the saved run's console")
    p.add_argument("--window-start-ms", type=int, help="CPU-only window start (default 4)")
    p.add_argument("--window-ms", type=int, help="CPU-only window length (default 1000)")
    try:
        benchmark(p.parse_args())
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, subprocess.CalledProcessError) as e:
        p.exit(1, f"EEG2 Java: {e}\n")


if __name__ == "__main__":
    main()
