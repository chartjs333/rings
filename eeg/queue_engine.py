"""Atomic per-segment EEG/RINGS execution and bounded participant aggregation.

Segments have independent initial states. A responder is a (channel, root_id)
pair that satisfies the Java threshold-duration rule within at least one segment.
Segment counts are not counts of unique neurons or independent participants.
"""
from __future__ import annotations

from collections import deque
from contextlib import closing
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import tempfile
from typing import Any, Iterable, Sequence

if __package__:
    from .eeg_input import prepare_drive
    from .scalp_audio import render_wav
else:
    from eeg_input import prepare_drive
    from scalp_audio import render_wav

_CHANNELS = 28
_GRAPH_HEADER = struct.Struct("<8sQQ")
_RESPONSE_HEADER = struct.Struct("<8sIIIId")
_ACTIVITY_HEADER = struct.Struct("<8sII")
_UINT = re.compile(r"[0-9]+\Z")


def _channel_names(values: Sequence[str]) -> list[str]:
    names = list(values)
    if (len(names) != _CHANNELS or any(not isinstance(n, str) or not n.strip() for n in names)
            or len({n.casefold() for n in names}) != _CHANNELS):
        raise ValueError("Exactly 28 distinct nonempty channel names are required")
    return names


@lru_cache(maxsize=8)
def _hashed_file(path: str, size: int, modified_ns: int, inode: int) -> str:
    # Stat values are part of the cache key; one unchanged graph is reused.
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash(path: Path) -> str:
    stat = path.stat()
    return _hashed_file(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino)


def _graph(path: Path) -> tuple[int, int, str]:
    with path.open("rb") as source:
        header = source.read(_GRAPH_HEADER.size)
    if len(header) != _GRAPH_HEADER.size:
        raise ValueError("Truncated graph header")
    magic, nodes, edges = _GRAPH_HEADER.unpack(header)
    if magic != b"RINGSCSR" or not 0 < nodes < 2**31:
        raise ValueError("Invalid RINGSCSR graph dimensions")
    if path.stat().st_size != 24 + nodes * 8 + (nodes + 1) * 8 + edges * 12:
        raise ValueError("Graph file size mismatch")
    return nodes, edges, _hash(path)


def _verify_outputs(stage: Path, nodes: int, samples: int, threshold: float, minimum: int) -> None:
    response = stage / "run.responses.bin"
    with response.open("rb") as source:
        header = source.read(_RESPONSE_HEADER.size)
        if len(header) != _RESPONSE_HEADER.size:
            raise ValueError("Java response header is truncated")
        if _RESPONSE_HEADER.unpack(header) != (b"RINGSEGR", nodes, _CHANNELS, samples, minimum, threshold):
            raise ValueError("Java response header does not match the requested segment")
        if response.stat().st_size != _RESPONSE_HEADER.size + nodes * _CHANNELS:
            raise ValueError("Java response size mismatch")
        for block in iter(lambda: source.read(1 << 20), b""):
            if any(value > 1 for value in block):
                raise ValueError("Java response contains a nonbinary flag")
            if samples < minimum and any(block):
                raise ValueError("A segment shorter than k cannot qualify")
    activity = stage / "run.activity.bin"
    with activity.open("rb") as source:
        header = source.read(_ACTIVITY_HEADER.size)
    if len(header) != _ACTIVITY_HEADER.size or _ACTIVITY_HEADER.unpack(header) != (b"RINGSEGA", samples, _CHANNELS):
        raise ValueError("Java activity header mismatch")
    if activity.stat().st_size != _ACTIVITY_HEADER.size + samples * _CHANNELS * 8:
        raise ValueError("Java activity size mismatch")
    with (stage / "run.metrics.csv").open(newline="", encoding="utf-8") as source:
        metrics = list(csv.DictReader(source))
    if (len(metrics) != _CHANNELS
            or {row.get("channel") for row in metrics} != {str(i) for i in range(_CHANNELS)}
            or any(int(row["samples"]) != samples for row in metrics)):
        raise ValueError("Java metrics do not cover all 28 channels")
    if not (stage / "responders.csv").is_file():
        raise ValueError("Java responder CSV is missing")


def run_segment(java, graph, recording, montage, channel_names, output, epoch, start, stop, *,
                threads, threshold, min_duration_ms, scale_uv, stimulus, audio) -> dict[str, Any]:
    """Run one exact half-open source-sample range and publish a complete directory.

    java is the list returned by run_eeg.compile_java(). epoch is the zero-based
    EEGLAB epoch or None. Source ranges are passed without rounding to prepare_drive;
    it handles 1 kHz resampling and one-sample segments. Even when resampled length
    is less than k, Java runs normally and all qualifying flags remain zero.

    Existing output directories are never changed. A failed attempt leaves no
    completed output directory. Successful return is the run.json metadata dict;
    samples and simulation_ms equal the number of 1 ms model steps.
    """
    names = _channel_names(channel_names)
    if montage is None and audio:
        raise ValueError("Audio rendering requires a montage")
    if montage is not None and list(montage.channels) != names:
        raise ValueError("Montage signal order differs from channel_names")
    if (not isinstance(java, (list, tuple)) or not java
            or any(not isinstance(arg, (str, Path)) or not str(arg) for arg in java)):
        raise ValueError("java must be the compiled Java command list")
    if (type(start) is not int or type(stop) is not int or not 0 <= start < stop
            or epoch is not None and (type(epoch) is not int or epoch < 0)):
        raise ValueError("Expected a nonempty integer source range and valid epoch")
    if type(threads) is not int or not 1 <= threads <= 1024:
        raise ValueError("threads must be in [1,1024]")
    if type(min_duration_ms) is not int or not 1 <= min_duration_ms < 2**31:
        raise ValueError("min_duration_ms must be positive")
    threshold, scale_uv = float(threshold), float(scale_uv)
    if not math.isfinite(threshold) or threshold < 0 or not math.isfinite(scale_uv) or scale_uv <= 0:
        raise ValueError("Invalid threshold or input scale")
    stimulus = str(stimulus)
    if not _UINT.fullmatch(stimulus) or not 0 <= int(stimulus) < 2**64:
        raise ValueError("stimulus must be an unsigned 64-bit root ID")
    if type(audio) is not bool:
        raise ValueError("audio must be bool")
    graph, recording = Path(graph).resolve(strict=True), Path(recording).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Segment output already exists: {output}")
    if not recording.is_file():
        raise ValueError("Recording must be a file")
    nodes, edges, graph_hash = _graph(graph)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eeg-segment-", dir=output.parent) as temporary:
        work = Path(temporary)
        stage = work / "complete"
        stage.mkdir()
        drive = work / "drive.bin"
        info = prepare_drive(recording, names, drive, epoch=epoch, sample_range=(start, stop),
                             reference="as_recorded", allow_extra_channels=True, scale_uv=scale_uv)
        samples = int(info["samples"])
        if not 1 <= samples < 2**32:
            raise ValueError("Resampled segment must contain 1..2^32-1 model steps")
        command = [str(arg) for arg in java] + [
            "--graph", str(graph), "--drive", str(drive), "--stimulus", stimulus,
            "--threads", str(threads), "--threshold", repr(threshold),
            "--min-duration-ms", str(min_duration_ms), "--output", str(stage / "run"),
            "--responders-csv", str(stage / "responders.csv")]
        recent: deque[str] = deque(maxlen=12)
        with (stage / "java.log").open("w", encoding="utf-8", newline="") as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                    recent.append(line.rstrip())
                returncode = process.wait()
        if returncode:
            raise RuntimeError(f"Java segment failed with exit code {returncode}:\n" + "\n".join(recent))
        _verify_outputs(stage, nodes, samples, threshold, min_duration_ms)
        # Keep reproducibility fields, not coordinate tables or deleted temp paths.
        preprocessing = {key: value for key, value in info.items()
                         if key not in {"output", "chanlocs", "chaninfo", "events"}}
        metadata = {
            "schema_version": 1, "completed": True, "output": str(output),
            "recording": str(recording), "source_file": recording.name,
            "epoch": epoch, "source_start_sample": start, "source_stop_sample": stop,
            "source_samples": stop - start, "samples": samples, "simulation_ms": samples,
            "channel_names": names, "channels": _CHANNELS, "nodes": nodes, "edges": edges,
            "graph_sha256": graph_hash, "drive_sha256": _hash(drive),
            "config": {"stimulus": stimulus, "threshold": threshold,
                       "min_duration_ms": min_duration_ms, "scale_uv": scale_uv,
                       "reference": "as_recorded", "allow_extra_channels": True,
                       "simulation_hz": 1000, "model": "RINGS-default-float64",
                       "response": "positive_output_strict_consecutive"},
            "threads": threads, "preprocessing": preprocessing, "java_log": "java.log"}
        if audio:
            result = render_wav(stage / "run.activity.bin", montage, stage / "scalp.wav")
            metadata["audio"] = {**result.to_dict(), "output": "scalp.wav"}
        (stage / "run.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Segment output appeared during execution: {output}")
        stage.rename(output)
    return metadata


def participant_responses(segment_dirs: Iterable[str | Path], channel_names: Sequence[str],
                          output: str | Path) -> dict[str, int]:
    """Union completed segment responders using bounded SQLite disk storage.

    CSV columns: channel (montage NAME), root_id (exact decimal text),
    responding_segments (number of distinct supplied segments qualifying).
    Duplicate rows within one segment count once. Rows are ordered by montage
    index, then numeric unsigned root ID. Returns unique_root_count, pair_count,
    and segments. Recording/participant duration accounting remains the caller's
    responsibility; nodes can recur in many channels and segments.
    """
    names = _channel_names(channel_names)
    segments = [Path(path).resolve(strict=True) for path in segment_dirs]
    if not segments or len(set(segments)) != len(segments):
        raise ValueError("Supply one or more distinct completed segment directories")
    output = Path(output).absolute()
    for directory in segments:
        if not directory.is_dir() or output.resolve().is_relative_to(directory):
            raise ValueError("Aggregate output must be outside each completed segment")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_dir():
        raise IsADirectoryError(output)
    common = None
    with tempfile.TemporaryDirectory(prefix=".eeg-union-", dir=output.parent) as temporary:
        work = Path(temporary)
        with closing(sqlite3.connect(work / "pairs.sqlite")) as database:
            database.execute("PRAGMA cache_size=-8192")
            database.execute("PRAGMA temp_store=FILE")
            database.execute("PRAGMA journal_mode=OFF")
            database.execute("PRAGMA synchronous=OFF")
            database.execute("CREATE TABLE counts(channel INTEGER, root_key TEXT, responding_segments INTEGER NOT NULL,"
                             " PRIMARY KEY(channel,root_key)) WITHOUT ROWID")
            database.execute("CREATE TABLE seen(channel INTEGER, root_key TEXT, PRIMARY KEY(channel,root_key)) WITHOUT ROWID")
            database.execute("CREATE TABLE roots(root_key TEXT PRIMARY KEY) WITHOUT ROWID")
            for directory in segments:
                metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
                if metadata.get("completed") is not True or metadata.get("channel_names") != names:
                    raise ValueError(f"Segment is incomplete or channel order differs: {directory}")
                signature = (metadata["graph_sha256"],
                             json.dumps(metadata["config"], sort_keys=True, allow_nan=False),
                             json.dumps(metadata.get("preprocessing", {}).get("source_reference"), sort_keys=True))
                if common is None:
                    common = signature
                elif signature != common:
                    raise ValueError("Segment graph, inference configuration or electrical reference differs")
                database.execute("DELETE FROM seen")
                with (directory / "responders.csv").open(newline="", encoding="utf-8-sig") as source:
                    reader = csv.DictReader(source)
                    if (not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames)
                            or not {"channel", "root_id"}.issubset(reader.fieldnames)):
                        raise ValueError(f"Invalid responder CSV headers: {directory}")
                    batch: list[tuple[int, str]] = []
                    for line, row in enumerate(reader, 2):
                        channel, root = (row.get("channel") or "").strip(), (row.get("root_id") or "").strip()
                        if (None in row or not _UINT.fullmatch(channel) or not 0 <= int(channel) < _CHANNELS
                                or not _UINT.fullmatch(root) or not 0 <= int(root) < 2**64):
                            raise ValueError(f"Invalid responder identity at {directory}, line {line}")
                        batch.append((int(channel), str(int(root)).zfill(20)))
                        if len(batch) == 4096:
                            database.executemany("INSERT OR IGNORE INTO seen VALUES (?,?)", batch)
                            batch.clear()
                    if batch:
                        database.executemany("INSERT OR IGNORE INTO seen VALUES (?,?)", batch)
                database.execute("INSERT INTO counts SELECT channel,root_key,1 FROM seen WHERE true"
                                 " ON CONFLICT(channel,root_key) DO UPDATE SET"
                                 " responding_segments=counts.responding_segments+1")
                database.execute("INSERT OR IGNORE INTO roots SELECT root_key FROM seen")
                database.commit()
            pair_count = database.execute("SELECT COUNT(*) FROM counts").fetchone()[0]
            unique_root_count = database.execute("SELECT COUNT(*) FROM roots").fetchone()[0]
            staged_csv = work / "responders.csv"
            with staged_csv.open("w", newline="", encoding="utf-8") as target:
                writer = csv.writer(target, lineterminator="\n")
                writer.writerow(["channel", "root_id", "responding_segments"])
                for channel, root, count in database.execute(
                        "SELECT channel,root_key,responding_segments FROM counts ORDER BY channel,root_key"):
                    writer.writerow([names[channel], str(int(root)), count])
        os.replace(staged_csv, output)
    return {"unique_root_count": unique_root_count, "pair_count": pair_count, "segments": len(segments)}

