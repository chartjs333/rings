"""Render MIDI-driven FlyWire activity, amplitude journals and a synchronized WAV."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "eeg2"))
import engine
import events

TRACK_ENTRY = np.dtype([("node", ">i4"), ("amplitude", ">f8")])


def simulate(cp, kernel, graph, nodes, stimulus, threshold, duration, notes, pitches, tracks, folder, seen):
    shape = (nodes, 28)
    old, new, phase, peak = (cp.zeros(shape, "d") for _ in range(4))
    timing = [cp.zeros(shape, "int64") for _ in range(3)]
    runs = [cp.zeros(shape, "int32") for _ in range(2)]
    gate = cp.empty(shape, "uint8")
    keys = np.zeros((duration, len(pitches)), dtype=bool)
    for lane, pitch in enumerate(pitches):
        for start, stop in notes.get(pitch, []):
            keys[start:stop, lane] = True
    with ExitStack() as stack:
        streams = [stack.enter_context((tracks/f"pitch-{p}.bin").open("wb")) for p in pitches]
        journal = stack.enter_context((folder/"amplitudes.bin").open("wb", buffering=1<<20))
        journal.write(events.HEADER.pack(events.AMP_MAGIC, nodes, 28, duration, threshold))
        for begin in range(0, duration, 256):
            count = min(256, duration-begin)
            block = np.zeros((count,28))
            block[:, :len(pitches)] = keys[begin:begin+count]
            inputs = cp.asarray(block)
            for t in range(count):
                step = begin+t+1
                kernel(((nodes+7)//8,), (256,), (np.int32(nodes), *graph, old, new, phase,
                       gate, inputs[t], np.int32(stimulus), np.float64(threshold), np.int32(1),
                       np.int64(step), peak, *timing, *runs))
                active = new > threshold
                if not bool(cp.isfinite(new).all()):
                    raise ArithmeticError("Nonfinite model output")
                changed = cp.flatnonzero(((new != old) & (active | (old > threshold))).ravel())
                if changed.size:
                    events.write_amplitudes(journal, step, changed.get(), new.ravel()[changed].get())
                ix = cp.flatnonzero(active.ravel())
                if ix.size:
                    values = new.ravel()[ix].get()
                    indices = ix.get()
                    cells, lanes = np.divmod(indices, 28)
                    seen[cells] = 1
                    for lane in np.unique(lanes):
                        mask = lanes == lane
                        entries = np.empty(mask.sum(), dtype=TRACK_ENTRY)
                        entries["node"], entries["amplitude"] = cells[mask], values[mask]
                        streams[lane].write(struct.pack(">ii", step, len(entries)))
                        streams[lane].write(entries.tobytes())
                old, new = new, old


def compile_java(classes, backend):
    java = shutil.which("java")
    if not java:
        raise ValueError("Install JDK 21 or newer and add java to PATH")
    javac = shutil.which("javac")
    compiler = [javac] if javac else [java, "-m", "jdk.compiler/com.sun.tools.javac.Main"]
    options = ["-encoding", "UTF-8", "-d", str(classes)]
    if backend == "java":
        sources = [ROOT / "java" / "ChaconneScore.java", ROOT / "java" / "ChaconneAudio.java",
                   HERE / "MidiCpu.java"]
        vector = ["--add-modules", "jdk.incubator.vector"]
        attempt = subprocess.run([*compiler, *vector, *options, *sources,
                                  HERE / "MidiVectorKernels.java"],
                                 capture_output=True, text=True, errors="replace")
        if attempt.returncode == 0:
            return [java, *vector, "-cp", str(classes)]
        print("Vector API compilation unavailable. Trying the scalar CPU kernel.", file=sys.stderr)
        if attempt.stderr:
            print(attempt.stderr.rstrip(), file=sys.stderr)
        release = ["--release", "21"] if javac else ["-source", "21", "-target", "21"]
        subprocess.run([*compiler, *release, *options, *sources], check=True)
        return [java, "-cp", str(classes)]
    sources = [ROOT / "java" / (name + ".java") for name in
               ("RingsBenchmark", "ChaconneScore", "ChaconneAudio", "ChaconneSimulation", "Chaconne")]
    sources.append(HERE / "MidiBridge.java")
    # A modular JDK can provide javac through java -m without a javac executable.
    release = ["--release", "21"] if javac else ["-source", "21", "-target", "21"]
    subprocess.run([*compiler, *release, *options, *sources], check=True)
    return [java, "-cp", str(classes)]


def gpu_batches(args, cp, duration, notes, batches, stage, tracks, seen_path):
    setup = time.perf_counter()
    ids, row, pre, weight = engine.graph(args.graph)
    match = np.flatnonzero(ids == args.stimulus)
    if len(match) != 1:
        raise ValueError("Expected one stimulus root ID")
    stimulus = int(match[0])
    graph = tuple(cp.asarray(x) for x in (row, pre, weight))
    seen = np.zeros(len(ids), "uint8")
    kernel = cp.RawKernel((ROOT / "eeg2/matrix.cu").read_text(), "matrix_step", options=("--fmad=false",))
    cp.cuda.get_current_stream().synchronize()
    setup_seconds = time.perf_counter() - setup
    measured = []
    for i, batch in enumerate(batches, 1):
        start = time.perf_counter()
        simulate(cp, kernel, graph, len(ids), stimulus, args.threshold, duration, notes, batch,
                 tracks, stage / f"voices-{i:02d}", seen)
        cp.cuda.get_current_stream().synchronize()
        measured.append({"pitches": batch, "simulation_seconds": time.perf_counter() - start})
    seen.tofile(seen_path)
    return {"backend": "gpu", "stimulus_index": stimulus, "voice_batches": len(measured),
            "graph_setup_seconds": setup_seconds, "batches": measured,
            "simulation_seconds": sum(batch["simulation_seconds"] for batch in measured)}


def _hash_file(path, result_box):
    try:
        with path.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1048576), b""):
                digest.update(chunk)
        result_box[0] = digest.hexdigest()
    except BaseException as exc:
        result_box[1] = exc


def render(args):
    start = time.perf_counter()
    backend = getattr(args, "backend", "gpu")
    threads = getattr(args, "threads", 0)
    if args.out.exists():
        raise FileExistsError(args.out)
    if not math.isfinite(args.threshold) or args.threshold < 0 or not 0 <= args.spread_cents <= 50:
        raise ValueError("Invalid threshold or spread")
    if args.tail_ms < 0 or (args.duration_ms is not None and args.duration_ms < 1):
        raise ValueError("Invalid duration")
    if threads < 0:
        raise ValueError("--threads must be 0 (automatic) or positive")
    if backend == "gpu":
        import cupy as cp
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        tmp = Path(temp)
        stage = tmp / "result"
        stage.mkdir()
        tracks = tmp / "tracks"
        tracks.mkdir()
        # Hash graph.bin concurrently while javac compiles Java sources.
        sha_box = [None, None]
        sha_thread = threading.Thread(target=_hash_file, args=(args.graph, sha_box), daemon=True)
        sha_thread.start()
        compile_start = time.perf_counter()
        java = compile_java(tmp, backend)
        compile_seconds = time.perf_counter() - compile_start
        sha_thread.join()
        if sha_box[1] is not None:
            raise sha_box[1]
        graph_sha256 = sha_box[0]

        if backend == "java":
            duration_arg = str(args.duration_ms) if args.duration_ms is not None else "0"
            cpu_command = [java[0], "-Xmx4g", "-XX:-UseFMA", *java[1:], "MidiCpu"]
            subprocess.run([*cpu_command, args.graph, args.coordinates, args.midi, duration_arg,
                            str(args.tail_ms), str(args.stimulus), str(args.threshold),
                            str(args.spread_cents), str(threads), graph_sha256, tracks, stage], check=True)
            cpu_timing = stage / "cpu-timing.json"
            timing = json.loads(cpu_timing.read_text(encoding="utf-8"))
            cpu_timing.unlink()
            duration = timing["duration_ms"]
            batches = [b["pitches"] for b in timing["batches"]]
            for i, batch in enumerate(batches, 1):
                folder = stage / f"voices-{i:02d}"
                folder.mkdir(exist_ok=True)
                names = [f"MIDI {p}" for p in batch] + ["—"] * (28 - len(batch))
                meta = dict(samples=duration, channel_names=names, graph_sha256=graph_sha256,
                            pitches=batch, midi=args.midi.name, threshold=args.threshold)
                (folder / "run.json").write_text(json.dumps(meta), encoding="utf-8")
            timing.update(compile_seconds=compile_seconds, render_seconds=time.perf_counter() - start)
            (stage / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
            stage.rename(args.out)
        else:
            bridge = [java[0], "-cp", str(tmp), "MidiBridge"]
            score = tmp / "score.txt"
            subprocess.run([*bridge, "score", args.midi, score], check=True)
            with score.open() as f:
                duration = int(f.readline()) + args.tail_ms
                if args.duration_ms is not None:
                    duration = min(args.duration_ms, duration)
                if not 0 < duration < 2**31 or (duration+1)*44100//1000*2 > 0xfffffff0-44:
                    raise ValueError("Duration outside PCM WAV limits")
                notes = {}
                for line in f:
                    pitch, begin, end = map(int, line.split())
                    if begin < min(end, duration):
                        notes.setdefault(pitch, []).append((begin, min(end, duration)))
            # An all-rest excerpt still has a silent WAV and a viewable time axis.
            pitches = sorted(notes) or [0]
            batches = [pitches[off:off+28] for off in range(0, len(pitches), 28)]
            for i, batch in enumerate(batches, 1):
                folder = stage / f"voices-{i:02d}"
                folder.mkdir()
                names = [f"MIDI {p}" for p in batch] + ["—"] * (28-len(batch))
                meta = dict(samples=duration, channel_names=names, graph_sha256=graph_sha256,
                            pitches=batch, midi=args.midi.name, threshold=args.threshold)
                (folder / "run.json").write_text(json.dumps(meta), encoding="utf-8")

            seen = tmp / "seen"
            timing = gpu_batches(args, cp, duration, notes, batches, stage, tracks, seen)
            audio_start = time.perf_counter()
            subprocess.run([*bridge, "audio", args.graph, args.coordinates, str(timing["stimulus_index"]),
                            seen, tracks, stage / "music.wav", str(duration), str(args.spread_cents)], check=True)
            timing.update(duration_ms=duration, compile_seconds=compile_seconds,
                          audio_seconds=time.perf_counter() - audio_start, render_seconds=time.perf_counter() - start)
            (stage / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
            stage.rename(args.out)
    print(f"Simulation: {timing['simulation_seconds']:.3f} s | "
          f"Render: {timing['render_seconds']:.3f} s | Music: {duration/1000:g} s | "
          f"Voice batches: {len(batches)}")
    print(f"WAV: {(args.out / 'music.wav').resolve()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("gpu", "java"), default="gpu",
                   help="GPU (CuPy, default) or multithreaded Java CPU")
    p.add_argument("--threads", type=int, default=0, help="Java CPU workers (0 = automatic, up to 16)")
    p.add_argument("--midi",type=Path,default=ROOT/"music/bach-chaconne-bwv1004.mid")
    p.add_argument("--graph",type=Path,default=ROOT/".runtime/java_graph/graph.bin")
    p.add_argument("--coordinates",type=Path,default=ROOT/".runtime/chaconne-coordinates.csv")
    p.add_argument("--stimulus",type=int,default=720575940624963786)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--duration-ms",type=int)
    p.add_argument("--tail-ms",type=int,default=250)
    p.add_argument("--threshold",type=float,default=.001)
    p.add_argument("--spread-cents",type=float,default=50)
    render(p.parse_args())
