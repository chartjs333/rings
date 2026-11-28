"""Descriptive, subject-aware A/B screening of independent RINGS EEG channels.

No EEG source file is read here. Inputs are the explicitly supplied graph and
per-recording result files. Response thresholds do not modify RINGS dynamics.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


RESPONSE_HEADER = struct.Struct("<8sIIIId")
GRAPH_HEADER = struct.Struct("<8sQQ")
CHANNEL_COUNT = 28
_RECORDING_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


@dataclass
class _Record:
    row: dict[str, str]
    flags: np.memmap
    response_sha256: str
    metadata_sha256: str

    def close(self) -> None:
        self.flags._mmap.close()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _required_text(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"Manifest {field} must be nonempty text")
    return str(value).strip()


def _manifest(rows: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, str]], bool]:
    normalized: list[dict[str, str]] = []
    recording_ids: set[str] = set()
    source_paths: set[str] = set()
    participant_assignment: dict[str, tuple[str, str]] = {}
    for row in rows:
        participant = _required_text(row, "participant_id")
        recording = _required_text(row, "recording_id")
        group = _required_text(row, "group")
        source_path = _required_text(row, "path")  # Identity check only; never opened/resolved.
        split_value = row.get("split", "")
        split = "" if split_value is None else str(split_value).strip()
        if not _RECORDING_ID.fullmatch(recording):
            raise ValueError("recording_id must use letters/digits/underscore/dot/hyphen and cannot traverse paths")
        if group not in {"A", "B"}:
            raise ValueError("Groups must be exactly A or B")
        if split not in {"", "discovery", "validation"}:
            raise ValueError("split must be discovery, validation, or absent")
        if recording in recording_ids:
            raise ValueError(f"Duplicate recording_id: {recording}")
        if source_path in source_paths:
            raise ValueError("Duplicate EEG source path under different recording IDs")
        assignment = (group, split)
        if participant in participant_assignment and participant_assignment[participant] != assignment:
            raise ValueError("A participant cannot cross groups or discovery/validation splits")
        participant_assignment[participant] = assignment
        recording_ids.add(recording)
        source_paths.add(source_path)
        normalized.append({"participant_id": participant, "recording_id": recording,
                           "group": group, "path": source_path, "split": split})
    if not normalized:
        raise ValueError("Manifest is empty")
    has_split = any(row["split"] for row in normalized)
    if has_split and any(not row["split"] for row in normalized):
        raise ValueError("Every recording must have a split when any split is specified")
    selection = "discovery" if has_split else "all"
    for row in normalized:
        if not has_split:
            row["split"] = "all"
    for split in {selection} | ({"validation"} if any(r["split"] == "validation" for r in normalized) else set()):
        if {row["group"] for row in normalized if row["split"] == split} != {"A", "B"}:
            raise ValueError(f"Both groups A and B are required in {split}")
    return normalized, has_split


def _safe_result(root: Path, recording: str, filename: str) -> Path:
    path = (root / recording / filename).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Result path must be a regular file inside result_dir")
    return path


def _read_graph(path: Path) -> tuple[np.ndarray, int, str]:
    with path.open("rb") as handle:
        header = handle.read(GRAPH_HEADER.size)
        if len(header) != GRAPH_HEADER.size:
            raise ValueError("Truncated graph header")
        magic, nodes, edges = GRAPH_HEADER.unpack(header)
        if magic != b"RINGSCSR" or nodes < 1 or nodes >= 2**32:
            raise ValueError("Invalid RINGSCSR graph")
        expected = GRAPH_HEADER.size + nodes * 8 + (nodes + 1) * 8 + edges * 12
        if path.stat().st_size != expected:
            raise ValueError("Graph file size mismatch")
        roots = np.fromfile(handle, dtype="<u8", count=nodes)
    if len(np.unique(roots)) != nodes:
        raise ValueError("Graph root IDs must be unique")
    return roots, edges, _sha256(path)


def _load_record(row: dict[str, str], result_root: Path, nodes: int,
                 graph_hash: str, channel_names: list[str], demo: bool,
                 reference_header: tuple[int, int, int, int, bytes] | None,
                 reference_config: str | None) -> tuple[_Record, dict[str, Any], tuple[int, int, int, int, bytes], str]:
    response_path = _safe_result(result_root, row["recording_id"], "run.responses.bin")
    metadata_path = _safe_result(result_root, row["recording_id"], "run.json")
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError("run.json must contain an object")
    required = {"graph_sha256", "channel_names", "config", "demo"}
    if not required.issubset(metadata):
        raise ValueError("run.json lacks graph_sha256, channel_names, config, or demo provenance")
    if metadata["graph_sha256"] != graph_hash:
        raise ValueError("Graph hash mismatch between supplied graph and run.json")
    if metadata["channel_names"] != channel_names:
        raise ValueError("Ordered montage/channel_names mismatch")
    if type(metadata["demo"]) is not bool or metadata["demo"] != demo:
        raise ValueError("Demo/real data provenance mismatch")
    if not isinstance(metadata["config"], dict):
        raise ValueError("run.json config must be an object")
    config = _canonical(metadata["config"])
    if reference_config is not None and config != reference_config:
        raise ValueError("Inference/preprocessing/calibration config mismatch across recordings")
    for field in ("recording_id", "participant_id", "group"):
        if field in metadata and metadata[field] != row[field]:
            raise ValueError(f"run.json {field} does not match manifest")
    if "split" in metadata:
        recorded_split = metadata["split"]
        if row["split"] == "all" and recorded_split in (None, ""):
            recorded_split = "all"  # Internal name for a manifest without splits.
        if recorded_split != row["split"]:
            raise ValueError("run.json split does not match manifest")
    with response_path.open("rb") as handle:
        header = handle.read(RESPONSE_HEADER.size)
    if len(header) != RESPONSE_HEADER.size:
        raise ValueError("Truncated RINGSEGR response header")
    magic, file_nodes, channels, samples, k, threshold = RESPONSE_HEADER.unpack(header)
    if magic != b"RINGSEGR" or file_nodes != nodes or channels != CHANNEL_COUNT:
        raise ValueError("Response graph dimensions, channel count, or magic mismatch")
    if samples < 1 or k < 1 or k > samples or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid response sample count, consecutive-sample k, or threshold")
    # Header values are the executed response rule. Equal JSON configurations
    # across recordings are insufficient if all of them contradict the bytes.
    for container, key, expected, name in (
        (metadata["config"], "threshold", threshold, "config.threshold"),
        (metadata["config"], "min_duration_ms", k, "config.min_duration_ms"),
        (metadata, "samples", samples, "samples"),
    ):
        if key in container:
            stated = container[key]
            if type(stated) not in (int, float) or not math.isfinite(stated) or stated != expected:
                raise ValueError(f"run.json {name} does not match response binary header")
    signature = (file_nodes, channels, samples, k, struct.pack("<d", threshold))
    if reference_header is not None and signature != reference_header:
        raise ValueError("Response parameters or observation lengths differ across recordings")
    if response_path.stat().st_size != RESPONSE_HEADER.size + nodes * channels:
        raise ValueError("Response file size mismatch")
    flags = np.memmap(response_path, dtype=np.uint8, mode="r", offset=RESPONSE_HEADER.size,
                      shape=(channels, nodes))
    try:
        flat = flags.reshape(-1)
        for first in range(0, flat.size, 1024 * 1024):
            if np.any(flat[first:first + 1024 * 1024] > 1):
                raise ValueError("Response flags must be binary 0 or 1")
        record = _Record(row, flags, _sha256(response_path), _sha256(metadata_path))
        return record, metadata, signature, config
    except BaseException:
        flags._mmap.close()
        raise


def _group(records: list[_Record], split: str, group: str) -> dict[str, list[_Record]]:
    participants: dict[str, list[_Record]] = {}
    for record in records:
        if record.row["split"] == split and record.row["group"] == group:
            participants.setdefault(record.row["participant_id"], []).append(record)
    return participants


def _denominator(participants: dict[str, list[_Record]]) -> dict[str, Any]:
    return {"participants": len(participants),
            "recordings": sum(len(rows) for rows in participants.values()),
            "sessions_per_participant": {key: len(participants[key]) for key in sorted(participants)}}


def _coverage(participants: dict[str, list[_Record]], channel: int, first: int, stop: int) -> dict[str, np.ndarray]:
    responding = np.zeros(stop - first, dtype=np.uint32)
    all_respond = np.zeros(stop - first, dtype=np.uint32)
    all_silent = np.zeros(stop - first, dtype=np.uint32)
    for sessions in participants.values():
        every_session = np.ones(stop - first, dtype=bool)
        any_session = np.zeros(stop - first, dtype=bool)
        for record in sessions:
            response = record.flags[channel, first:stop] != 0
            responding += response
            every_session &= response
            any_session |= response
        all_respond += every_session
        all_silent += ~any_session
    return {"responding_recordings": responding, "all_sessions_respond_participants": all_respond,
            "all_sessions_silent_participants": all_silent}


def _coverage_fields(prefix: str) -> list[str]:
    return [prefix + suffix for suffix in (
        "participants", "recordings", "responding_recordings",
        "all_sessions_respond_participants", "all_sessions_silent_participants",
        "recording_response_fraction", "consistent_participant_response_fraction")]


def _coverage_row(prefix: str, counts: dict[str, np.ndarray], denominator: dict[str, Any], index: int) -> dict[str, Any]:
    record_count, people = denominator["recordings"], denominator["participants"]
    responsive = int(counts["responding_recordings"][index])
    consistent = int(counts["all_sessions_respond_participants"][index])
    return {prefix + "participants": people, prefix + "recordings": record_count,
            prefix + "responding_recordings": responsive,
            prefix + "all_sessions_respond_participants": consistent,
            prefix + "all_sessions_silent_participants": int(counts["all_sessions_silent_participants"][index]),
            prefix + "recording_response_fraction": responsive / record_count,
            prefix + "consistent_participant_response_fraction": consistent / people}


def analyze(manifest_rows: Iterable[Mapping[str, Any]], result_dir: Path, graph: Path,
            channel_names: list[str], report_dir: Path, *, chunk_nodes: int = 65_536,
            demo: bool = False, threshold_source: str = "predeclared",
            threshold_fit_participant_ids: Sequence[str] = (), overwrite: bool = False) -> dict[str, Any]:
    """Find strict observed A-only/B-only responses separately for every channel.

    A participant responds consistently only if every supplied session responds.
    A strict A-only candidate requires all A sessions positive and every B session
    negative; B-only is symmetric. Sessions never increase the participant count.
    With splits, discovery alone selects candidates and validation only evaluates
    them. Threshold selection provenance is a caller declaration, not inferred
    from response values; values selected using validation are disallowed.

    Required run.json keys: graph_sha256, channel_names, config (the complete
    shared preprocessing/inference/calibration configuration), and demo (bool).
    Recording-specific identifiers belong outside config. Results are written to
    group_candidates.csv and group_report.json. Existing files require overwrite.
    """
    if type(demo) is not bool or type(chunk_nodes) is not int or chunk_nodes < 1:
        raise ValueError("demo must be bool and chunk_nodes a positive integer")
    if (len(channel_names) != CHANNEL_COUNT or len(set(channel_names)) != CHANNEL_COUNT
            or any(not isinstance(name, str) or not name.strip() for name in channel_names)):
        raise ValueError("Exactly 28 distinct nonempty ordered channel names are required")
    if threshold_source not in {"predeclared", "discovery"}:
        raise ValueError("Threshold source must be predeclared or discovery; validation selection is forbidden")
    rows, has_split = _manifest(manifest_rows)
    selection_split = "discovery" if has_split else "all"
    has_validation = any(row["split"] == "validation" for row in rows)
    fit_ids = set(threshold_fit_participant_ids)
    selection_ids = {row["participant_id"] for row in rows if row["split"] == selection_split}
    if threshold_source == "predeclared" and fit_ids:
        raise ValueError("A predeclared threshold cannot also list fitted participants")
    if not fit_ids.issubset(selection_ids):
        raise ValueError("Threshold fitting IDs must belong exclusively to discovery/selection participants")
    result_root = Path(result_dir).resolve(strict=True)
    if not result_root.is_dir():
        raise ValueError("result_dir must be a directory")
    graph_path = Path(graph).resolve(strict=True)
    roots, edges, graph_hash = _read_graph(graph_path)
    destination = Path(report_dir).resolve()
    csv_path, report_path = destination / "group_candidates.csv", destination / "group_report.json"
    if not overwrite and (csv_path.exists() or report_path.exists()):
        raise FileExistsError("Group report already exists; choose a new directory or overwrite=True")
    records: list[_Record] = []
    temporary_csv: Path | None = None
    temporary_report: Path | None = None
    reference_header = None
    reference_config = None
    first_metadata: dict[str, Any] | None = None
    try:
        for row in rows:
            record, metadata, signature, config = _load_record(
                row, result_root, len(roots), graph_hash, channel_names, demo,
                reference_header, reference_config)
            records.append(record)
            if reference_header is None:
                reference_header, reference_config, first_metadata = signature, config, metadata
        assert reference_header is not None and first_metadata is not None
        stated_source = first_metadata["config"].get("threshold_source")
        if stated_source is not None and stated_source != threshold_source:
            raise ValueError("Declared threshold source conflicts with run.json config")
        grouped = {selection_split: {group: _group(records, selection_split, group) for group in ("A", "B")}}
        if has_validation:
            grouped["validation"] = {group: _group(records, "validation", group) for group in ("A", "B")}
        denominators = {split: {group: _denominator(people) for group, people in groups.items()}
                        for split, groups in grouped.items()}
        fields = ["data_kind", "channel_index", "channel", "root_id", "direction", "candidate_split"]
        for split in ("selection", "validation"):
            for group in ("A", "B"):
                fields.extend(_coverage_fields(f"{split}_{group}_"))
        fields.append("validation_pass")
        totals = {"A_only": 0, "B_only": 0}
        validated_totals = {"A_only": 0, "B_only": 0}
        per_channel = []
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=destination,
                                         prefix="group-candidates-", suffix=".tmp", delete=False) as output:
            temporary_csv = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for channel, name in enumerate(channel_names):
                channel_totals = {"channel_index": channel, "channel": name, "A_only": 0, "B_only": 0,
                                  "validation_A_only": 0, "validation_B_only": 0}
                for first in range(0, len(roots), chunk_nodes):
                    stop = min(first + chunk_nodes, len(roots))
                    selected = {group: _coverage(grouped[selection_split][group], channel, first, stop)
                                for group in ("A", "B")}
                    a_only = ((selected["A"]["responding_recordings"] == denominators[selection_split]["A"]["recordings"])
                              & (selected["B"]["responding_recordings"] == 0))
                    b_only = ((selected["B"]["responding_recordings"] == denominators[selection_split]["B"]["recordings"])
                              & (selected["A"]["responding_recordings"] == 0))
                    indexes = np.flatnonzero(a_only | b_only)
                    if not len(indexes):
                        continue
                    held_out = ({group: _coverage(grouped["validation"][group], channel, first, stop)
                                 for group in ("A", "B")} if has_validation else None)
                    for index in indexes:
                        direction = "A_only" if a_only[index] else "B_only"
                        totals[direction] += 1
                        channel_totals[direction] += 1
                        row_out: dict[str, Any] = {
                            "data_kind": "synthetic_demo" if demo else "recordings",
                            "channel_index": channel, "channel": name,
                            "root_id": str(int(roots[first + int(index)])),
                            "direction": direction, "candidate_split": selection_split,
                            "validation_pass": ""}
                        for group in ("A", "B"):
                            row_out.update(_coverage_row(f"selection_{group}_", selected[group],
                                                         denominators[selection_split][group], int(index)))
                            if held_out is not None:
                                row_out.update(_coverage_row(f"validation_{group}_", held_out[group],
                                                             denominators["validation"][group], int(index)))
                        if held_out is not None:
                            positive, negative = ("A", "B") if direction == "A_only" else ("B", "A")
                            passed = (int(held_out[positive]["responding_recordings"][index])
                                      == denominators["validation"][positive]["recordings"]
                                      and int(held_out[negative]["responding_recordings"][index]) == 0)
                            row_out["validation_pass"] = str(passed).lower()
                            if passed:
                                validated_totals[direction] += 1
                                channel_totals["validation_" + direction] += 1
                        writer.writerow(row_out)
                per_channel.append(channel_totals)
        threshold = struct.unpack("<d", reference_header[4])[0]
        report: dict[str, Any] = {
            "schema_version": 1,
            "analysis": "strict observed group exclusivity, separately per channel and graph node",
            "demo": demo,
            "data_kind": "synthetic_demo" if demo else "recordings",
            "graph": {"nodes": len(roots), "edges": edges, "sha256": graph_hash},
            "channel_names": list(channel_names),
            "channels_pooled": False,
            "common_config": first_metadata["config"],
            "response_rule": {"activity_comparison": ">", "threshold": threshold,
                              "consecutive_samples": reference_header[3],
                              "observation_samples": reference_header[2], "sample_period_seconds": .001,
                              "observation_seconds": reference_header[2] * .001,
                              "event": "at least one run of k consecutive samples above threshold",
                              "zero_flag_meaning": "no qualifying event within this recording, not proof of absent activity"},
            "selection": {"candidate_split": selection_split, "held_out_validation": has_validation,
                          "threshold_source": threshold_source,
                          "threshold_fit_participant_ids": sorted(fit_ids),
                          "selection_history_is_caller_declared": True,
                          "validation_used_to_select_candidates": False,
                          "criterion": "every session of every participant in one group responds; every session in the other group has no qualifying response"},
            "denominators": denominators,
            "candidate_counts": totals,
            "candidate_count": sum(totals.values()),
            "candidate_count_unit": "channel/root_id pairs; the same root may occur in multiple channels",
            "validation_confirmed_counts": validated_totals if has_validation else None,
            "per_channel": per_channel,
            "records": [{"participant_id": record.row["participant_id"],
                         "recording_id": record.row["recording_id"], "group": record.row["group"],
                         "split": record.row["split"], "response_sha256": record.response_sha256,
                         "metadata_sha256": record.metadata_sha256} for record in records],
            "geometry": "Electrode coordinates are not used in this analysis or the fixed RINGS dynamics; geometric rendering must not be interpreted as a changed model response.",
            "limitations": [
                "Always means every supplied recording of every supplied participant, not all possible future people or recordings.",
                "Repeated sessions count once per participant; recordings and participants have separate denominators.",
                "Candidates are a descriptive screen over many channel/node pairs; no p-value, statistical significance, population exclusivity, or clinical conclusion is claimed.",
                "Independent channel simulations do not establish statistical independence of the EEG channels.",
                "An equal response flag does not establish equal response amplitude, latency, or complete time course.",
                "Without held-out participants the result is exploratory; a held-out pass is observed replication only.",
                "Identical provenance/configuration is checked, but acquisition confounding and the truth of caller-declared threshold-selection history cannot be inferred from binary flags.",
                "An unchanged numeric threshold may still be unsuitable if preprocessing/calibration or observation windows differ; these must be identical in run.json config and headers.",
            ],
            "files": {"candidates_csv": str(csv_path), "report_json": str(report_path)},
        }
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination,
                                         prefix="group-report-", suffix=".tmp", delete=False) as output:
            temporary_report = Path(output.name)
            output.write(serialized)
        temporary_csv.replace(csv_path)
        temporary_csv = None
        temporary_report.replace(report_path)
        temporary_report = None
        return report
    finally:
        for record in records:
            record.close()
        for temporary in (temporary_csv, temporary_report):
            if temporary is not None:
                temporary.unlink(missing_ok=True)
