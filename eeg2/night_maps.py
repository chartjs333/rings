"""Run/resume two EEGLAB recordings on the GPU, resetting only at real boundaries."""
import argparse
import csv
from contextlib import contextmanager
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eeg"))
from eeg_input import prepare_drive
from overnight import atomic_text, queue_lock, signature, write_json
from overnight_plan import plan_recording
from run_eeg import file_hash, recordings
from scalp_audio import load_montage

RESPONSE = struct.Struct("<8sIIIId")
MINIMUM = 5
THRESHOLD = .001
STIMULUS = "720575940624963786"


def stable(files):
    for file in files:
        stat = Path(file["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (file["size"], file["mtime_ns"]):
            raise ValueError(f'Source changed: {file["path"]}')


def make_plan(args, rows, channels):
    stat_groups = []
    records = []
    for row in rows:
        detail = plan_recording(row["path"], args.first_seconds)
        info = detail["info"]
        types = {name.casefold(): kind for name, kind in zip(info["source_channels"], info["channel_types"])}
        if any(types.get(name.casefold()) not in ("", "eeg") for name in channels):
            raise ValueError(f'Missing or invalid EEG channels: {row["recording_id"]}')
        files = detail["source_fingerprints"]
        stable(files)
        hashes = {file["path"]: file_hash(Path(file["path"])) for file in files}
        stable(files)
        stat_groups.append(files)
        records.append(dict(recording_id=row["recording_id"], participant_id=row["participant_id"],
                            group=row["group"], path=str(row["path"]), source_hashes=hashes,
                            source_reference=info.get("source_reference"), segments=detail["segments"],
                            segment_ms=detail["segment_ms"], rate=info["source_sfreq_hz"]))
    if records[0]["source_reference"] != records[1]["source_reference"]:
        raise ValueError("The two recordings have different acquisition references")
    with args.graph.open("rb") as stream:
        magic, nodes, edges = struct.unpack("<8sQQ", stream.read(24))
    if magic != b"RINGSCSR" or nodes < 1 or args.graph.stat().st_size != 32 + 16*nodes + 12*edges:
        raise ValueError("Invalid graph")
    scripts = [Path(__file__), HERE/"engine.py", HERE/"maps.cu", HERE/"matrix.cu",
               HERE.parent/"eeg/eeg_input.py", HERE.parent/"eeg/overnight_plan.py"]
    return dict(records=records, graph_sha256=file_hash(args.graph), nodes=nodes,
                montage_sha256=file_hash(args.montage), channels=channels,
                backend="queue/maps-only", initial_state="reset per epoch and continuous segment",
                scale_uv=100.0, reference="as_recorded", minimum_ms=MINIMUM, threshold=THRESHOLD,
                stimulus=STIMULUS, code={p.name: file_hash(p) for p in scripts}), stat_groups


def save_state(path, key, segments, packed):
    fd, name = tempfile.mkstemp(prefix=".state-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, key=key, segments=segments, packed=packed)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_state(path, key, n_segments, nodes):
    width = (nodes+7)//8
    if not path.exists():
        return 0, np.zeros((28, width), dtype=np.uint8)
    with np.load(path, allow_pickle=False) as state:
        count = int(state["segments"].item())
        packed = state["packed"]
        if (state["key"].item() != key or not 0 <= count <= n_segments
                or packed.shape != (28, width) or packed.dtype != np.uint8):
            raise ValueError(f"Invalid checkpoint: {path}")
    return count, packed


def run_part(args, record, index, channels, nodes, directory):
    epoch, start, stop = record["segments"][index]
    ticks = record["segment_ms"][index]
    # A reset starts the streak at zero. A segment shorter than the required streak cannot qualify.
    if ticks < MINIMUM:
        return None
    drive = directory/"drive.bin"
    details = prepare_drive(Path(record["path"]), channels, drive, epoch=epoch,
                            sample_range=(start, stop), allow_extra_channels=True, scale_uv=100.)
    if details["samples"] != ticks:
        raise ValueError("Prepared drive length differs from source plan")
    subprocess.run([sys.executable, str(HERE/"engine.py"), "--maps-only", "--graph", str(args.graph),
                    "--drive", str(drive), "--stimulus", STIMULUS, "--threshold", str(THRESHOLD),
                    "--min-duration-ms", str(MINIMUM), "--output", str(directory/"run")],
                   env=dict(os.environ, RINGS_EEG2_BACKEND="queue"), check=True)
    with (directory/"run.responses.bin").open("rb") as stream:
        if RESPONSE.unpack(stream.read(RESPONSE.size)) != (b"RINGSEGR", nodes, 28, ticks, MINIMUM, THRESHOLD):
            raise ValueError("Unexpected response-map header")
        flags = np.fromfile(stream, dtype=np.uint8)
    if flags.size != nodes*28 or np.any(flags > 1):
        raise ValueError("Invalid segment flags")
    return np.packbits(flags.reshape(28, nodes), axis=1, bitorder="little")


def run(args):
    rows = sorted(recordings(argparse.Namespace(recording=None, manifest=args.manifest)), key=lambda r:r["group"])
    if len(rows) != 2 or [r["group"] for r in rows] != ["A", "B"]:
        raise ValueError("This paired benchmark expects one recording in A and one in B")
    channels = list(load_montage(args.montage, "Cz").channels)
    args.out.mkdir(parents=True, exist_ok=True)
    with queue_lock(args.out):
        plan_file = args.out/"plan.json"
        if not plan_file.exists() and any(p.name != ".queue.lock" for p in args.out.iterdir()):
            raise ValueError("Output contains files from another run. Use a new directory.")
        plan, sources = make_plan(args, rows, channels)
        key = signature(plan)
        if not plan_file.exists() and any(path.name != ".queue.lock" for path in args.out.iterdir()):
            raise ValueError("Output directory contains files from another task. Use a new directory.")
        if plan_file.exists() and signature(json.loads(plan_file.read_text("utf-8"))) != key:
            raise ValueError("Input, configuration or engine changed. Use a new output directory.")
        write_json(plan_file, plan)
        records = plan["records"]
        paths = [args.out/("map-" + r["group"] + ".npz") for r in records]
        states = [read_state(path, key, len(r["segments"]), plan["nodes"]) for path, r in zip(paths, records)]
        totals = [sum(r["segment_ms"]) for r in records]
        counts = [s[0] for s in states]
        packed = [s[1] for s in states]
        completed = [sum(r["segment_ms"][:n]) for r, n in zip(records, counts)]

        def publish(active=None):
            status = [dict(group=r["group"], recording=r["recording_id"], completed_segments=counts[i],
                           total_segments=len(r["segments"]), completed_eeg_seconds=completed[i]/1000,
                           planned_eeg_seconds=totals[i]/1000) for i, r in enumerate(records)]
            write_json(args.out/"progress.json", dict(recordings=status, active=active,
                       finished=all(completed[i] == totals[i] for i in range(2))))
            if active is not None:
                return
            bits = np.array([v.bit_count() for v in range(256)], dtype=np.uint8)
            a, b = packed
            count_a, count_b, shared = (bits[v].sum(axis=1) for v in (a, b, a & b))
            with atomic_text(args.out/"channels.csv") as stream:
                writer = csv.writer(stream)
                writer.writerow(["channel","a_observed_s","b_observed_s","a_responsive","b_responsive","shared","a_only","b_only"])
                for i, ch in enumerate(channels):
                    writer.writerow([ch, completed[0]/1000, completed[1]/1000,
                                     int(count_a[i]) if counts[0] else "", int(count_b[i]) if counts[1] else "",
                                     *([int(shared[i]),int(count_a[i]-shared[i]),int(count_b[i]-shared[i])]
                                       if all(counts) else ["","",""])])

        publish()
        print("Planned EEG seconds: " + ", ".join(f'{r["recording_id"]}={t/1000:g}' for r,t in zip(records,totals)), flush=True)
        while any(completed[i] < totals[i] for i in range(2)):
            i = min((i for i in range(2) if completed[i] < totals[i]), key=lambda j: completed[j]/totals[j])
            r, index = records[i], counts[i]
            ticks = r["segment_ms"][index]
            active = dict(recording=r["recording_id"], segment=index+1, eeg_seconds=ticks/1000)
            publish(active)
            print(f'{r["recording_id"]}: segment {index+1}/{len(r["segments"])} ({ticks/1000:g} EEG s)', flush=True)
            stable(sources[i])
            with tempfile.TemporaryDirectory(dir=args.out, prefix=".part-") as directory:
                new = run_part(args, r, index, channels, plan["nodes"], Path(directory))
            stable(sources[i])
            if new is not None:
                packed[i] |= new
            save_state(paths[i], key, index+1, packed[i])
            counts[i] += 1
            completed[i] += ticks
            publish()
        print(f'Done: {args.out / "channels.csv"}', flush=True)


@contextmanager
def keep_awake():
    """Keep an unattended Windows run awake while allowing the display to turn off."""
    if os.name != "nt":
        yield
        return
    import ctypes
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.argtypes = [ctypes.c_uint32]
    set_state.restype = ctypes.c_uint32
    continuous = 0x80000000
    active = set_state(continuous | 0x1)
    if not active:
        print("Automatic sleep could not be inhibited. Check Windows power settings.", flush=True)
    try:
        yield
    finally:
        if active:
            set_state(continuous)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","graph","montage","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--first-seconds",type=float, help="Optional stored seconds per recording, including real segment boundaries")
    args = p.parse_args()
    try:
        with keep_awake():
            run(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.exit(1, f"Overnight GPU run failed: {exc}\n")


if __name__ == "__main__":
    main()
