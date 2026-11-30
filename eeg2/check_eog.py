"""Compare frontal EEG and EOG in the original intervals saved by night_maps.py."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eeg"))
from eeg_input import _read_eeglab

NAMES = ("Fp1", "Fp2", "F7", "F8", "VEOG", "HEOG")


def read_segments(record):
    path = Path(record["path"])
    expected = {Path(k).resolve(): v for k, v in record["source_hashes"].items()}
    for source, digest in expected.items():
        with source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Source hash differs from the night plan: {source}")
    pieces = []
    loaded_epoch = None
    for epoch, start, stop in record["segments"]:
        epoch = 0 if epoch is None else epoch
        if loaded_epoch != epoch:
            values, info, sources = _read_eeglab(path, epoch)
            if {s.resolve() for s in sources} != set(expected) or info["source_sfreq_hz"] != record["rate"]:
                raise ValueError(f"Source files or sampling rate differ for {path.name}")
            lookup = {n.casefold(): i for i, n in enumerate(info["source_channels"])}
            missing = [n for n in NAMES if n.casefold() not in lookup]
            if missing:
                raise ValueError(f"{path.name}: missing channels {', '.join(missing)}")
            indexes = [lookup[n.casefold()] for n in NAMES]
            loaded_epoch = epoch
        if not 0 <= start < stop <= len(values):
            raise ValueError(f"Invalid segment in plan for {path.name}")
        selected = values[start:stop, indexes]
        if not np.isfinite(selected).all():
            raise ValueError(f"Nonfinite samples in {path.name}, epoch {epoch}, samples {start}:{stop}")
        # Remove each channel's DC offset independently inside each uninterrupted segment.
        pieces.append(selected - np.median(selected, axis=0))
    if not pieces:
        raise ValueError(f"No planned segments for {path.name}")
    return pieces


def peaks_for(x, height, spacing):
    # Symmetric deflections; allow a peak even at a genuine segment endpoint.
    padded = np.pad(np.abs(x), 1, constant_values=-np.inf)
    peaks = find_peaks(padded, height=height, distance=spacing)[0]
    return peaks - 1


def near_mask(length, peaks, radius):
    diff = np.zeros(length + 1, dtype=np.int32)
    np.add.at(diff, np.maximum(0, peaks - radius), 1)
    np.add.at(diff, np.minimum(length, peaks + radius + 1), -1)
    return diff[:-1].cumsum() > 0


def analyze(record):
    parts = read_segments(record)
    rate = record["rate"]
    absolute = np.abs(np.concatenate(parts))
    samples = len(absolute)
    mad, p99, maximum = np.percentile(absolute, [50, 99, 100], axis=0)
    thresholds = 5.0 * 1.4826 * mad
    # A flat or quantized channel with zero MAD has no meaningful MAD-scaled peak detector.
    peaks = [[peaks_for(x[:, c], thresholds[c], max(1, math.ceil(.25 * rate)))
              if thresholds[c] > 0 else np.empty(0, dtype=int) for x in parts] for c in range(len(NAMES))]
    for eog in (4, 5):
        masks = [near_mask(len(x), pp, math.floor(.1 * rate + 1e-9)) for x, pp in zip(parts, peaks[eog])]
        coverage = 100 * sum(int(m.sum()) for m in masks) / samples
        for eeg in range(4):
            n = sum(len(v) for v in peaks[eeg])
            matches = sum(int(m[ix].sum()) for m, ix in zip(masks, peaks[eeg]))
            valid = bool(mad[eeg] and mad[eog])
            yield dict(recording=record["recording_id"], group=record["group"], eeg=NAMES[eeg], eog=NAMES[eog],
                       seconds=samples/rate, eeg_mad_uv=mad[eeg], eeg_p99_abs_uv=p99[eeg],
                       eeg_max_abs_uv=maximum[eeg], eeg_peak_threshold_uv=thresholds[eeg],
                       eog_peak_threshold_uv=thresholds[eog], eeg_peaks=n if mad[eeg] else "",
                       eog_peaks=sum(map(len, peaks[eog])) if mad[eog] else "",
                       coincident_peaks=matches if valid else "",
                       coincident_pct=round(100 * matches/n, 2) if valid and n else "",
                       eog_window_coverage_pct=round(coverage, 2) if mad[eog] else "",
                       status="ok" if valid and n else ("no_eeg_peaks" if valid else "zero_mad"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    rows = []
    for record in plan["records"]:
        print(f"Checking {record['recording_id']}...", flush=True)
        rows.extend(analyze(record))
    if not rows:
        parser.error("No recordings in night plan")
    target = args.plan.with_name("eog-check.csv")
    fd, name = tempfile.mkstemp(dir=target.parent, prefix=".eog-")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)
    print(f"Report: {target}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"EOG check failed: {error}")
