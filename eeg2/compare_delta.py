"""Compare EEG2 response flags and per-channel aggregate activity for matched runs."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np


RESPONSES = struct.Struct("<8sIIIId")
ACTIVITY = struct.Struct("<8sII")
CHUNK = 131072


def recordings(root):
    result = {p.parent.name: p.parent for p in root.glob("*/run.json")}
    if not result:
        raise ValueError(f"No recording directories with run.json in {root}")
    return result


def metadata(folder):
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if record["recording_id"] != folder.name:
        raise ValueError(f"Recording ID disagrees with directory name in {folder}")
    return record


def checked_header(left, right, layout):
    a, b = left.read(layout.size), right.read(layout.size)
    if len(a) != layout.size or a != b:
        raise ValueError(f"Incomplete or mismatched headers in {left.name} and {right.name}")
    return layout.unpack(a)


def chunks(left, right, dtype, count):
    while count:
        n = min(CHUNK, count)
        a = np.fromfile(left, dtype, n)
        b = np.fromfile(right, dtype, n)
        if len(a) != n or len(b) != n:
            raise ValueError(f"Truncated payload in {left.name} or {right.name}")
        yield a, b
        count -= n
    if left.read(1) or right.read(1):
        raise ValueError(f"Unexpected trailing data in {left.name} or {right.name}")


def compare(reference, candidate):
    ref, test = metadata(reference), metadata(candidate)
    for key in ("recording_id", "participant_id", "group", "split", "graph_sha256",
                "drive_sha256", "channel_names", "samples"):
        if ref[key] != test[key]:
            raise ValueError(f"{reference.name}: mismatched {key}")
    for key in ("stimulus", "threshold", "min_duration_ms", "model", "response", "simulation_hz"):
        if ref["config"][key] != test["config"][key]:
            raise ValueError(f"{reference.name}: mismatched config.{key}")

    missing = gained = 0
    with (reference / "run.responses.bin").open("rb") as left, (candidate / "run.responses.bin").open("rb") as right:
        magic, nodes, channels, steps, duration, threshold = checked_header(left, right, RESPONSES)
        if (magic != b"RINGSEGR" or nodes < 1 or steps < 1 or channels != 28
                or len(ref["channel_names"]) != channels or ref["samples"] != steps
                or ref["config"]["threshold"] != threshold or ref["config"]["min_duration_ms"] != duration):
            raise ValueError(f"{reference.name}: invalid response header")
        for a, b in chunks(left, right, np.uint8, nodes * channels):
            if np.any(a > 1) or np.any(b > 1):
                raise ValueError(f"{reference.name}: invalid response flag")
            missing += int(np.count_nonzero(a > b))
            gained += int(np.count_nonzero(a < b))

    largest = 0.0
    with (reference / "run.activity.bin").open("rb") as left, (candidate / "run.activity.bin").open("rb") as right:
        if checked_header(left, right, ACTIVITY) != (b"RINGSEGA", steps, channels):
            raise ValueError(f"{reference.name}: invalid aggregate activity header")
        for a, b in chunks(left, right, "<f8", steps * channels):
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError(f"{reference.name}: non-finite aggregate activity")
            largest = max(largest, float(np.abs(a - b).max()))

    return dict(recording=reference.name, response_flags_different=missing + gained,
                reference_only=missing, candidate_only=gained, max_abs_aggregate_difference=largest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.reference.resolve() == args.candidate.resolve():
            raise ValueError("Reference and candidate must be distinct result directories")
        refs, tests = recordings(args.reference), recordings(args.candidate)
        if refs.keys() != tests.keys():
            raise ValueError(f"Recording sets differ: {sorted(refs.keys() ^ tests.keys())}")
        for rid in sorted(refs):
            print(json.dumps(compare(refs[rid], tests[rid]), allow_nan=False))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")


if __name__ == "__main__":
    main()
