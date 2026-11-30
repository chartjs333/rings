"""Replay an independently initialized EEG window on the original night-run drive."""
from pathlib import Path
import os
import struct
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eeg"))
from eeg_input import prepare_drive

DRIVE_HEADER = struct.Struct("<8sII")
GRAPH_HEADER = struct.Struct("<8sQQ")
MAP_HEADER = struct.Struct("<8sIIIId")


def run_window(record, window, channels, graph_path, work_dir, *,
               stimulus, threshold, minimum_ms, scale_uv, reference, warmup_ms=500, observation_ms=1000,
               prepared_drives=None):
    """Return (channel, node) bool flags only for the scored suffix.

    work_dir is private temporary storage, owned by the caller. A dictionary passed
    as prepared_drives may be reused across sequential windows in that directory.
    The cached drives use their original night segment's resampling boundaries.
    """
    graph_path, work_dir = Path(graph_path), Path(work_dir)
    channels = list(channels)
    epoch, start, stop = window["epoch"], window["start"], window["stop"]
    if len(channels) != 28 or start >= stop:
        raise ValueError("Empty EEG window or invalid montage")
    for i, (part_epoch, first, last) in enumerate(record["segments"]):
        if part_epoch == epoch and first <= start < stop <= last:
            break
    else:
        raise ValueError("Window outside the original night segment")
    if prepared_drives is None:
        prepared_drives = {}
    key = (str(work_dir.resolve()), record["path"], epoch, first, last, tuple(channels), scale_uv, reference)
    if key not in prepared_drives:
        full_path = work_dir / f"source-{len(prepared_drives)}.bin"
        info = prepare_drive(Path(record["path"]), channels, full_path, epoch=epoch,
                             sample_range=(first, last), allow_extra_channels=True,
                             scale_uv=scale_uv, reference=reference)
        expected_hashes = {Path(k).name: v for k, v in record["source_hashes"].items()}
        actual_hashes = {f["filename"]: f["sha256"] for f in info["sources"]}
        if expected_hashes != actual_hashes:
            raise ValueError("Source changed between night plan, EOG selection and drive preparation")
        if info["samples"] != record["segment_ms"][i]:
            raise ValueError("Night plan and prepared segment lengths differ")
        prep = info["preprocessing"]
        prepared_drives[key] = (full_path, info["samples"], prep["up"], prep["down"])
    full_path, full_ticks, up, down = prepared_drives[key]
    # Half-open interval of native samples mapped to the existing 1000-Hz grid.
    first_tick = ((start - first) * up + down - 1) // down
    last_tick = ((stop - first) * up + down - 1) // down
    samples = warmup_ms + observation_ms
    if not (warmup_ms >= 0 and observation_ms >= minimum_ms and
            0 <= first_tick < first_tick + samples <= last_tick <= full_ticks):
        raise ValueError("Window has insufficient scored samples")
    path = work_dir / "window.bin"
    frame_bytes = 8 * len(channels)
    with full_path.open("rb") as src, path.open("wb") as dst:
        if src.read(DRIVE_HEADER.size) != DRIVE_HEADER.pack(b"RINGSEEG", full_ticks, len(channels)):
            raise ValueError("Invalid prepared drive header")
        src.seek(DRIVE_HEADER.size + first_tick * frame_bytes)
        data = src.read(samples * frame_bytes)
        if len(data) != samples * frame_bytes:
            raise ValueError("Truncated prepared drive")
        dst.write(DRIVE_HEADER.pack(b"RINGSEEG", samples, len(channels)))
        dst.write(data)
    prefix = work_dir / "window"
    output = work_dir / "window.responses.bin"
    output.unlink(missing_ok=True)
    subprocess.run([sys.executable, str(HERE / "engine.py"), "--maps-only", "--graph", str(graph_path),
                    "--drive", str(path), "--stimulus", str(stimulus), "--threshold", str(threshold),
                    "--min-duration-ms", str(minimum_ms), "--warmup-ms", str(warmup_ms),
                    "--output", str(prefix)], env=dict(os.environ, RINGS_EEG2_BACKEND="queue"), check=True)
    with graph_path.open("rb") as graph:
        magic, nodes, edges = GRAPH_HEADER.unpack(graph.read(GRAPH_HEADER.size))
        if magic != b"RINGSCSR" or nodes == 0 or graph_path.stat().st_size != 32 + 16*nodes + 12*edges:
            raise ValueError("Invalid graph")
    with output.open("rb") as stream:
        if stream.read(MAP_HEADER.size) != MAP_HEADER.pack(b"RINGSEGR", nodes, 28, samples - warmup_ms,
                                                          minimum_ms, threshold):
            raise ValueError("Unexpected scored-window response header")
        flags = np.fromfile(stream, dtype=np.uint8)
    if len(flags) != 28 * nodes or np.any(flags > 1):
        raise ValueError("Invalid window response flags")
    return flags.reshape(28, nodes).view(np.bool_)
