"""Render MIDI-driven FlyWire activity in independent GPU pitch batches."""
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


def render(args):
    import cupy as cp
    if args.out.exists():
        raise FileExistsError(args.out)
    if not math.isfinite(args.threshold) or args.threshold < 0 or not 0 <= args.spread_cents <= 50:
        raise ValueError("Invalid threshold or spread")
    if args.tail_ms < 0 or (args.duration_ms is not None and args.duration_ms < 1):
        raise ValueError("Invalid duration")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        tmp = Path(temp)
        stage = tmp/"result"; stage.mkdir()
        tracks = tmp/"tracks"; tracks.mkdir()
        compiler = ["javac","--release","21"] if shutil.which("javac") else ["java","-m","jdk.compiler/com.sun.tools.javac.Main"]
        sources = ["RingsBenchmark","ChaconneScore","ChaconneAudio","ChaconneSimulation","Chaconne"]
        subprocess.run([*compiler,"-encoding","UTF-8","-d",str(tmp),
                        *(str(ROOT/"java"/(s+".java")) for s in sources),str(HERE/"MidiBridge.java")],check=True)
        bridge = ["java","-cp",str(tmp),"MidiBridge"]
        score = tmp/"score.txt"
        subprocess.run([*bridge,"score",str(args.midi),str(score)],check=True)
        with score.open() as f:
            duration = int(f.readline()) + args.tail_ms
            if args.duration_ms is not None:
                duration = min(args.duration_ms, duration)
            if not 0 < duration < 2**31 or (duration+1)*44100//1000*2 > 0xfffffff0-44:
                raise ValueError("Duration outside PCM WAV limits")
            notes = {}
            for line in f:
                pitch,start,end = map(int,line.split())
                if start < min(end,duration):
                    notes.setdefault(pitch,[]).append((start,min(end,duration)))
        ids,row,pre,weight = engine.graph(args.graph)
        match = np.flatnonzero(ids == args.stimulus)
        if len(match)!=1:
            raise ValueError("Expected one stimulus root ID")
        with args.graph.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda:f.read(1048576),b""): digest.update(chunk)
        graph = tuple(cp.asarray(x) for x in (row,pre,weight))
        seen = np.zeros(len(ids),"uint8")
        kernel = cp.RawKernel((ROOT/"eeg2/matrix.cu").read_text(), "matrix_step", options=("--fmad=false",))
        pitches = sorted(notes)
        # An all-rest excerpt still has a silent WAV and a viewable time axis.
        for off in range(0,max(1,len(pitches)),28):
            batch = pitches[off:off+28] or [0]
            folder = stage/f"voices-{off//28+1:02d}"; folder.mkdir()
            names = [f"MIDI {p}" for p in batch] + ["—"]*(28-len(batch))
            (folder/"run.json").write_text(json.dumps(dict(samples=duration,channel_names=names,
                graph_sha256=digest.hexdigest(), pitches=batch, midi=args.midi.name,threshold=args.threshold)),encoding="utf-8")
            simulate(cp,kernel,graph,len(ids),match[0],args.threshold,duration,notes,batch,tracks,folder,seen)
        seen.tofile(tmp/"seen")
        subprocess.run([*bridge,"audio",str(args.graph),str(args.coordinates),str(match[0]),str(tmp/"seen"),
                        str(tracks),str(stage/"music.wav"),str(duration),str(args.spread_cents)],check=True)
        stage.rename(args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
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
