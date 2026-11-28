"""Read-only inventory, source plans and compute estimates for overnight EEG runs.

One filename prefix identifies one participant. Ambiguity is reported and
excluded, never resolved by choosing a file. Estimates cover the 28-channel
Java simulation only; a short pilot is not a guaranteed completion time.
"""
from __future__ import annotations

import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re

try:
    from . import eeg_input
except ImportError:  # Direct scripts run with eeg/ on sys.path.
    import eeg_input


_PREFIX = re.compile(r"([A-Za-z]+[0-9]+)(?:_.*)?\Z")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")


def _positive_number(value, label, *, zero=False):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a finite number") from error
    if not math.isfinite(number) or number < 0 or (number == 0 and not zero):
        raise ValueError(f"{label} must be finite and {'nonnegative' if zero else 'positive'}")
    return number


def _integer(value, label, *, minimum=0):
    number = _positive_number(value, label, zero=True)
    if not number.is_integer() or number < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(number)


def _sha(value, label):
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{label} must be a SHA256 hexadecimal digest")
    return value.lower()


def discover(data_dir, *, top_level_only=False):
    """Return accepted records and explicit issues, excluding every ambiguous ID.

    Result: records=[{participant_id,path}], issues=[{code,participant_id,
    paths,message}], set_files=N. IDs are uppercase for display and matched
    case-insensitively. A duplicate participant produces exactly one issue.
    Symlink directories are not traversed, and symlink files are not accepted.
    With top_level_only=True, subdirectories are neither scanned nor reported.
    """
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"EEG data directory does not exist: {root}")
    candidates, issues = [], []

    def traversal_error(error):
        raise ValueError(f"Cannot inventory EEG directory: {error}") from error

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=traversal_error):
        if top_level_only:
            dirs.clear()
        dirs.sort(key=str.casefold)
        for name in list(dirs):
            path = Path(directory) / name
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                issues.append(dict(code="ambiguous_directory", participant_id=None,
                                   paths=[str(path)], message="Symlink directory excluded; select its real directory explicitly"))
                dirs.remove(name)
        for name in sorted(files, key=lambda value: (value.casefold(), value)):
            path = Path(directory) / name
            if path.suffix.casefold() != ".set":
                continue
            match = _PREFIX.fullmatch(path.stem)
            participant = match.group(1).upper() if match else None
            row = dict(participant_id=participant, path=path, reasons=set(), identity=None)
            if participant is None:
                row["reasons"].add("unknown_filename")
            if path.is_symlink():
                row["reasons"].add("ambiguous_path")
            try:
                stat = path.stat()
                if not path.is_file():
                    row["reasons"].add("unreadable_path")
                elif stat.st_ino:
                    row["identity"] = (stat.st_dev, stat.st_ino)
            except OSError:
                row["reasons"].add("unreadable_path")
            candidates.append(row)

    by_id, by_path, by_identity = {}, {}, {}
    for row in candidates:
        if row["participant_id"]:
            by_id.setdefault(row["participant_id"].casefold(), []).append(row)
        by_path.setdefault(str(row["path"].resolve()).casefold(), []).append(row)
        if row["identity"] is not None:
            by_identity.setdefault(row["identity"], []).append(row)
    for rows in by_id.values():
        if len(rows) > 1:
            for row in rows:
                row["reasons"].add("duplicate_participant")
    for group in (by_path, by_identity):
        for rows in group.values():
            if len(rows) > 1:
                for row in rows:
                    row["reasons"].add("ambiguous_path")

    records = []
    for rows in by_id.values():
        reasons = set().union(*(row["reasons"] for row in rows))
        if reasons:
            code = "duplicate_participant" if "duplicate_participant" in reasons else sorted(reasons)[0]
            issues.append(dict(code=code, participant_id=rows[0]["participant_id"],
                               paths=sorted(str(row["path"]) for row in rows),
                               message="Excluded until resolved: " + ", ".join(sorted(reasons))))
        else:
            records.append(dict(participant_id=rows[0]["participant_id"], path=str(rows[0]["path"].resolve())))
    for row in candidates:
        if row["participant_id"] is None:
            issues.append(dict(code="unknown_filename", participant_id=None, paths=[str(row["path"])],
                               message="Expected letters+digits followed by underscore or filename end; excluded"))
    records.sort(key=lambda row: row["participant_id"].casefold())
    issues.sort(key=lambda row: ((row["participant_id"] or "").casefold(), row["paths"]))
    return dict(records=records, issues=issues, set_files=len(candidates))


def _pilot_recording_dir(pilot):
    path = Path(pilot).expanduser().resolve()
    if path.is_file():
        if path.name != "run.json":
            raise ValueError("A pilot file must be run.json")
        return path.parent
    choices = [candidate for candidate in (path, path / "recording") if (candidate / "run.json").is_file()]
    if len(choices) != 1:
        raise ValueError("Supply one pilot result directory, recording directory, or recording/run.json")
    return choices[0]


def pilot_settings(pilot_dir):
    """Validate a completed single-recording pilot and its 28 channel timings."""
    recording = _pilot_recording_dir(pilot_dir)
    metadata_path = recording / "run.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    config = metadata.get("config")
    if not isinstance(config, dict):
        raise ValueError("Pilot run.json has no model config")
    if config.get("model") != "RINGS-default-float64" or config.get("simulation_hz") != 1000:
        raise ValueError("Pilot must use RINGS-default-float64 at 1000 Hz")
    if config.get("response") != "positive_output_strict_consecutive":
        raise ValueError("Pilot response rule is unsupported")
    _positive_number(config.get("scale_uv"), "Pilot scale_uv")
    _positive_number(config.get("threshold"), "Pilot threshold", zero=True)
    _integer(config.get("min_duration_ms"), "Pilot min_duration_ms", minimum=1)
    if config.get("reference") not in ("as_recorded", "average"):
        raise ValueError("Pilot electrical reference is unsupported")
    names = metadata.get("channel_names")
    if not isinstance(names, list) or len(names) != 28 or any(
            not isinstance(name, str) or not name or name != name.strip() for name in names):
        raise ValueError("Pilot must have 28 ordered channel names")
    if len({name.casefold() for name in names}) != 28:
        raise ValueError("Pilot channel names must be unique ignoring case")
    samples = _integer(metadata.get("samples"), "Pilot samples", minimum=1)
    preprocessing = metadata.get("preprocessing", {})
    if not isinstance(preprocessing, dict):
        raise ValueError("Pilot preprocessing metadata is invalid")
    for key, expected in (("samples", samples), ("sfreq_hz", 1000), ("n_channels", 28)):
        if key in preprocessing and preprocessing[key] != expected:
            raise ValueError(f"Pilot preprocessing {key} disagrees with the run")
    if "channels" in preprocessing and preprocessing["channels"] != names:
        raise ValueError("Pilot preprocessing channel order disagrees with the run")
    for key in ("scale_uv", "reference"):
        if key in preprocessing and preprocessing[key] != config[key]:
            raise ValueError(f"Pilot preprocessing {key} disagrees with the run")
    if "electrical_reference" in metadata and metadata["electrical_reference"] != config["reference"]:
        raise ValueError("Pilot electrical reference disagrees with the config")
    transforms = preprocessing.get("preprocessing", {})
    if not isinstance(transforms, dict) or any(transforms.get(key) is True for key in ("rectification", "clipping")):
        raise ValueError("Pilot must preserve the signed input without rectification or clipping")
    graph_hash = _sha(metadata.get("graph_sha256"), "Pilot graph_sha256")
    montage_hash = _sha(metadata.get("montage_sha256"), "Pilot montage_sha256")
    warnings = []
    for key in ("model_sha256", "engine_sha256", "preprocessing_sha256"):
        if key in config:
            _sha(config[key], "Pilot " + key)
        else:
            warnings.append(f"Pilot does not record {key}; compare engine provenance before reuse")
    metrics_path = recording / "run.metrics.csv"
    with metrics_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)) or not {
                "channel", "samples", "simulation_seconds"}.issubset(reader.fieldnames):
            raise ValueError("Pilot metrics need unique channel,samples,simulation_seconds columns")
        metrics = list(reader)
    if len(metrics) != 28:
        raise ValueError("Pilot metrics must have exactly 28 channel rows")
    channels, timings = set(), []
    for row in metrics:
        channel = _integer(row.get("channel"), "Pilot metric channel")
        if channel not in range(28) or channel in channels:
            raise ValueError("Pilot metric channels must be exactly 0..27 without duplicates")
        channels.add(channel)
        if _integer(row.get("samples"), "Pilot metric samples", minimum=1) != samples:
            raise ValueError("Pilot metric samples disagree with run.json")
        timings.append(_positive_number(row.get("simulation_seconds"), "Pilot simulation_seconds"))
    seconds = math.fsum(timings)
    if not math.isfinite(seconds):
        raise ValueError("Pilot total simulation_seconds is nonfinite")
    signal_seconds = samples / 1000
    timing_rate = seconds / signal_seconds
    if not math.isfinite(timing_rate):
        raise ValueError("Pilot timing ratio overflow")
    if signal_seconds < 10:
        warnings.append("A short pilot includes startup/JIT costs; full-recording compute estimate is approximate")
    warnings.append("Simulation estimate excludes preprocessing, compilation, graph loading and audio; it is not total wall time")
    return dict(seconds_per_signal_second=timing_rate,
                simulation_seconds=seconds, signal_seconds=signal_seconds, samples=samples,
                channel_names=list(names), config=dict(config), graph_sha256=graph_hash,
                montage_sha256=montage_hash, source_reference=preprocessing.get("source_reference"),
                demo=bool(metadata.get("demo", False)), recording_dir=str(recording),
                run_json=str(metadata_path), warnings=warnings,
                baseline_fingerprints=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                                       for path in (metadata_path, metrics_path)])


def fingerprint_sources(path, info=None):
    """Return exact SET/FDT stat fingerprints; callers re-stat around execution."""
    path = Path(path).expanduser().resolve()
    info = eeg_input.inspect_eeglab(path) if info is None else info
    sources = [path]
    sidecar = info.get("sidecar")
    if sidecar is not None:
        if not isinstance(sidecar, dict) or not sidecar.get("filename"):
            raise ValueError("Invalid source sidecar metadata")
        name = str(sidecar["filename"])
        if Path(name).name != name or "\\" in name or Path(name).suffix.lower() != ".fdt":
            raise ValueError("Sidecar must name a local .fdt beside the .set")
        target = path.parent / name
        if not target.is_file():
            raise ValueError(f"Missing EEGLAB sidecar: {target}")
        expected = _integer(sidecar.get("expected_bytes"), "Expected FDT size", minimum=1)
        if target.stat().st_size != expected:
            raise ValueError("EEGLAB .fdt size does not match metadata")
        sources.append(target)
    result = []
    for source in sources:
        if not source.is_file():
            raise ValueError(f"Source is not a regular file: {source}")
        stat = source.stat()
        result.append(dict(path=str(source.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return result


def plan_recording(path, first_seconds=None):
    """Plan independent epoch/continuous segments, matching uncropped resampling.

    segments are (epoch,start_sample,stop_sample) with half-open local indices.
    segment_ms contains the corresponding ceil(N*up/down) 1 ms ticks.
    """
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".set" or not path.is_file():
        raise ValueError("Planning requires an existing .set file")
    if first_seconds is not None:
        first_seconds = _positive_number(first_seconds, "first_seconds")
    info = eeg_input.inspect_eeglab(path)
    rate = _positive_number(info.get("source_sfreq_hz"), "Source sample rate")
    points = _integer(info.get("pnts"), "Source points per epoch", minimum=1)
    trials = _integer(info.get("trials"), "Source trials", minimum=1)
    requested_samples = (points * trials if first_seconds is None else
                         math.floor(Fraction(str(first_seconds)) * Fraction(str(rate))))
    if requested_samples < 1:
        raise ValueError("first_seconds retains no complete source samples")
    if requested_samples > points * trials:
        raise ValueError("Recording is too short to fulfill first_seconds")
    ratio = Fraction(1000 / rate).limit_denominator(10000)
    if max(ratio.numerator, ratio.denominator) > 20000 or not math.isclose(
            float(ratio), 1000 / rate, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Sampling rate cannot be represented safely for 1000 Hz polyphase resampling")
    segments = list(eeg_input.recording_segments(info, first_seconds=first_seconds))
    last_stop, segment_ms, selected_samples = {}, [], 0
    for epoch, start, stop in segments:
        if epoch is not None:
            epoch = _integer(epoch, "Segment epoch")
            if epoch >= trials:
                raise ValueError("Segment epoch is outside the recording")
        elif trials != 1 or info.get("is_epoched", False):
            raise ValueError("An epoched segment must identify its epoch")
        start, stop = _integer(start, "Segment start"), _integer(stop, "Segment stop")
        if stop > points or stop - start < 1:
            raise ValueError("A segment must contain at least one sample within one epoch")
        epoch_key = 0 if epoch is None else epoch
        if start < last_stop.get(epoch_key, 0):
            raise ValueError("Segment plan overlaps or is not sorted within an epoch")
        last_stop[epoch_key] = stop
        count = stop - start
        ticks = (count * ratio.numerator + ratio.denominator - 1) // ratio.denominator
        if ticks < 1 or ticks > 2**32 - 1:
            raise ValueError("Planned segment output does not fit uint32 simulation ticks")
        selected_samples += count
        segment_ms.append(ticks)
    if not segments or selected_samples != requested_samples:
        raise ValueError("Segment plan does not cover exactly the requested source samples")
    total_ms = sum(segment_ms)
    return dict(path=str(path), segments=segments, segment_ms=segment_ms,
                source_duration_s=points * trials / rate, planned_source_duration_s=selected_samples / rate,
                simulation_ms=total_ms, planned_signal_seconds=total_ms / 1000,
                source_fingerprints=fingerprint_sources(path, info), info=info)
