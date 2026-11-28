"""Compare completed local queue participants using a strict observed A/B rule.

A participant responds when a channel/root pair qualifies in at least one of
that participant's completed independent segments. This is descriptive evidence
within one observation protocol, not a population or clinical inference.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

try:
    from .build_manifest import groups_from_files
except ImportError:  # Direct script invocation on Windows and Linux.
    from build_manifest import groups_from_files


_HEX = re.compile(r"[0-9a-fA-F]{64}\Z")
_UINT = re.compile(r"[0-9]+\Z")
_ROOT = re.compile(r"[1-9][0-9]*\Z")
_PARTICIPANT = re.compile(r"[A-Za-z]+[0-9]+\Z")
_PARTICIPANT_FIELDS = {
    "participant_id", "status", "recordings", "selection", "observation_seconds",
    "simulation_ms", "segment_lengths_sha256", "source_reference_sha256",
    "completed_segments", "total_segments",
}
_CANDIDATE_FIELDS = [
    "channel", "root_id", "direction", "responding_A", "total_A", "fraction_A",
    "responding_B", "total_B", "fraction_B", "simulation_ms", "selection",
    "total_segments",
]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _integer(value, name, *, positive=True):
    if not isinstance(value, str) or not _UINT.fullmatch(value):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if positive and result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _hash(value, name, *, optional=False):
    if optional and value in ("", "None", "null"):
        return None
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return value.lower()


def _rows(path, required):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if fields is None or len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError(f"Missing or duplicate required CSV headers in {path.name}")
        for line, row in enumerate(reader, 2):
            if None in row or any(row.get(key) is None for key in fields):
                raise ValueError(f"Malformed row {line} in {path.name}")
            yield row


def _inside_queue(queue, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(queue):
        raise ValueError("Queue input resolves outside the selected queue")
    return resolved


def _config(queue):
    path = _inside_queue(queue, queue / "queue.json")
    before = _sha256(path)
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"),
                              parse_constant=lambda value: (_ for _ in ()).throw(
                                  ValueError(f"Nonfinite JSON value: {value}")))
    except json.JSONDecodeError as error:
        raise ValueError("Invalid queue.json") from error
    if _sha256(path) != before:
        raise ValueError("queue.json changed while reading; stop queue writes and retry")
    if not isinstance(metadata, dict) or type(metadata.get("schema_version")) is not int or metadata["schema_version"] != 1:
        raise ValueError("Expected queue.json schema_version 1")
    config = metadata.get("config")
    required = {"first_seconds", "channel_names", "graph_sha256", "stimulus",
                "threshold", "min_duration_ms", "scale_uv", "reference"}
    if not isinstance(config, dict) or not required.issubset(config):
        raise ValueError("Queue configuration is missing the common inference/selection protocol")
    names = config["channel_names"]
    if (not isinstance(names, list) or len(names) != 28
            or any(not isinstance(name, str) or not name or name.strip() != name for name in names)
            or len({name.casefold() for name in names}) != 28):
        raise ValueError("Queue must declare exactly 28 unique channel names")
    _hash(config["graph_sha256"], "config.graph_sha256")
    for name in ("threshold", "scale_uv"):
        value = config[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (name == "scale_uv" and value == 0):
            raise ValueError(f"Invalid config.{name}")
    if type(config["min_duration_ms"]) is not int or config["min_duration_ms"] < 1:
        raise ValueError("Invalid config.min_duration_ms")
    if not isinstance(config["stimulus"], str) or not config["stimulus"]:
        raise ValueError("Missing config.stimulus")
    if config["reference"] not in ("as_recorded", "average"):
        raise ValueError("Invalid config.reference")
    first = config["first_seconds"]
    if first is not None and (type(first) not in (int, float) or not math.isfinite(first) or first <= 0):
        raise ValueError("config.first_seconds must be null or a positive duration")
    return config, before


def _complete(row, queue, expected_selection):
    participant = row["participant_id"]
    if _integer(row["recordings"], f"{participant}.recordings") != 1:
        raise ValueError(f"{participant}: this queue protocol requires one recording per participant")
    duration = _integer(row["simulation_ms"], f"{participant}.simulation_ms")
    try:
        seconds = Decimal(row["observation_seconds"])
    except InvalidOperation as error:
        raise ValueError(f"{participant}: invalid observation_seconds") from error
    if not seconds.is_finite() or seconds <= 0 or seconds * 1000 != duration:
        raise ValueError(f"{participant}: observation_seconds disagrees with simulation_ms")
    if row["selection"] != expected_selection:
        raise ValueError(f"{participant}: selection differs from the queue protocol")
    total = _integer(row["total_segments"], f"{participant}.total_segments")
    completed = _integer(row["completed_segments"], f"{participant}.completed_segments")
    if completed != total:
        raise ValueError(f"{participant}: complete status disagrees with segment coverage")
    pattern = _hash(row["segment_lengths_sha256"], f"{participant}.segment_lengths_sha256")
    reference = _hash(row["source_reference_sha256"], f"{participant}.source_reference_sha256", optional=True)
    path = _inside_queue(queue, queue / "participants" / participant / "responders.csv")
    if not path.is_file():
        raise ValueError(f"{participant}: completed participant has no responders.csv; absence is not silence")
    marker_path = _inside_queue(queue, queue / "participants" / participant / "complete.json")
    marker_hash, expected_hash = None, None
    if marker_path.exists():
        if not marker_path.is_file():
            raise ValueError(f"{participant}: complete.json must be a file")
        marker_hash = _sha256(marker_path)
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"{participant}: invalid complete.json") from error
        if not isinstance(marker, dict):
            raise ValueError(f"{participant}: invalid complete.json object")
        expected_hash = _hash(marker.get("responders_sha256"), f"{participant}.complete.json responders_sha256")
        if _sha256(marker_path) != marker_hash or _sha256(path) != expected_hash:
            raise ValueError(f"{participant}: responders.csv does not match its stable complete.json marker")
    return dict(participant_id=participant, path=path, simulation_ms=duration,
                observation_seconds=float(seconds), selection=row["selection"],
                total_segments=total, segment_lengths_sha256=pattern,
                source_reference_sha256=reference, marker_path=marker_path,
                complete_marker_sha256=marker_hash, responders_expected_sha256=expected_hash)


def _responders(person, names):
    pairs, roots = set(), set()
    for row in _rows(person["path"], {"channel", "root_id", "responding_segments"}):
        channel, root = row["channel"], row["root_id"]
        if channel not in names:
            raise ValueError(f"{person['participant_id']}: unknown channel {channel!r}")
        if not _ROOT.fullmatch(root) or int(root) > (1 << 64) - 1:
            raise ValueError("root_id must be an exact canonical positive uint64 decimal string")
        count = _integer(row["responding_segments"], "responding_segments")
        if count > person["total_segments"]:
            raise ValueError("responding_segments exceeds completed segment coverage")
        pair = (channel, root)
        if pair in pairs:
            raise ValueError(f"{person['participant_id']}: duplicate channel/root responder row")
        pairs.add(pair)
        roots.add(root)
    return pairs, len(roots)


def compare(queue, group_list, out, *, assignments=None, allow_subset=False):
    """Publish strict_candidates.csv and comparison.json for one local queue."""
    queue = Path(queue).resolve()
    if not queue.is_dir():
        raise ValueError("--queue must name one existing queue directory")
    out = Path(out).resolve()
    if out.exists():
        raise ValueError("--out must be a new output directory; existing results are protected")
    group_hash = _sha256(group_list)
    assignment_hash = _sha256(assignments) if assignments else None
    people, checked = groups_from_files(group_list, assignments)
    if (_sha256(group_list) != group_hash
            or (assignments and _sha256(assignments) != assignment_hash)):
        raise ValueError("Group assignments changed while reading; retry with stable inputs")
    config, queue_hash = _config(queue)
    expected_selection = "full" if config["first_seconds"] is None else "first_seconds"
    table_path = _inside_queue(queue, queue / "participants.csv")
    table_hash = _sha256(table_path)
    table, seen_queue_ids, excluded_queue = {}, set(), []
    for row in _rows(table_path, _PARTICIPANT_FIELDS):
        participant = row["participant_id"]
        key = participant.casefold()
        if key in seen_queue_ids:
            raise ValueError(f"Duplicate participant in queue: {participant}")
        seen_queue_ids.add(key)
        if row["status"] not in {"complete", "planned", "running", "failed"}:
            raise ValueError(f"Unknown participant status: {row['status']}")
        reason = ("unresolved_participant_id" if not _PARTICIPANT.fullmatch(participant)
                  else "unassigned_participant" if key not in people else None)
        if reason is not None:
            if not allow_subset:
                raise ValueError(f"Unassigned or unresolved queue participant {participant!r}; no group is inferred. "
                                 "Correct the local group assignment or explicitly request --allow-subset to exclude/report this queue entry.")
            excluded_queue.append({"participant_id": participant, "status": row["status"], "reason": reason})
            continue
        table[key] = row
    missing = [identifier for key, (identifier, _) in people.items() if key not in table]
    incomplete = [{"participant_id": people[key][0], "status": row["status"]}
                  for key, row in table.items() if row["status"] != "complete"]
    if (missing or incomplete) and not allow_subset:
        raise ValueError(f"Incomplete study coverage: {len(missing)} missing, {len(incomplete)} unfinished. "
                         "Finish the queue or explicitly request --allow-subset for an exploratory completed subset.")
    included = []
    input_paths, input_files = set(), set()
    for key, row in table.items():
        if row["status"] == "complete":
            person = _complete(row, queue, expected_selection)
            stat = person["path"].stat()
            identity = (stat.st_dev, stat.st_ino) if stat.st_ino else None
            if person["path"] in input_paths or (identity is not None and identity in input_files):
                raise ValueError("Different participants alias the same responder file; independent people require independent inputs")
            input_paths.add(person["path"])
            if identity is not None:
                input_files.add(identity)
            person["group"] = people[key][1]
            included.append(person)
    totals = {group: sum(person["group"] == group for person in included) for group in ("A", "B")}
    if not all(totals.values()):
        raise ValueError("Both groups need at least one completed participant")
    common = included[0]
    for person in included[1:]:
        if person["simulation_ms"] != common["simulation_ms"]:
            raise ValueError("Participants have unequal simulation_ms; use the same observation duration")
        if (person["segment_lengths_sha256"], person["total_segments"]) != (common["segment_lengths_sha256"], common["total_segments"]):
            raise ValueError("Segment/reset patterns differ; use harmonized epochs and observation conditions")
        if person["source_reference_sha256"] != common["source_reference_sha256"]:
            raise ValueError("Acquisition reference fingerprints differ; harmonize the electrical reference")

    # At most two first-participant candidate sets plus one input set are held.
    candidates, seed_hashes = {}, {}
    for group in ("A", "B"):
        first = next(person for person in included if person["group"] == group)
        before = _sha256(first["path"])
        candidates[group] = _responders(first, config["channel_names"])[0]
        if _sha256(first["path"]) != before:
            raise ValueError("A responder CSV changed while initializing candidates; retry with stable inputs")
        seed_hashes[first["path"]] = before
    inputs = []
    for person in included:
        before = _sha256(person["path"])
        if person["responders_expected_sha256"] is not None and before != person["responders_expected_sha256"]:
            raise ValueError("A responder CSV no longer matches its complete.json marker")
        if person["complete_marker_sha256"] is not None and _sha256(person["marker_path"]) != person["complete_marker_sha256"]:
            raise ValueError("A completion marker changed during comparison; retry with stable inputs")
        if person["path"] in seed_hashes and seed_hashes[person["path"]] != before:
            raise ValueError("A responder CSV changed during comparison; stop queue writes and retry")
        pairs, root_count = _responders(person, config["channel_names"])
        if _sha256(person["path"]) != before:
            raise ValueError("A responder CSV changed during comparison; stop queue writes and retry")
        group = person["group"]
        candidates[group].intersection_update(pairs)
        candidates["B" if group == "A" else "A"].difference_update(pairs)
        inputs.append({"participant_id": person["participant_id"], "group": group,
                       "responding_pairs": len(pairs), "unique_responding_roots": root_count,
                       "responders_sha256": before,
                       "complete_marker_sha256": person["complete_marker_sha256"]})
    if _sha256(table_path) != table_hash or _sha256(queue / "queue.json") != queue_hash:
        raise ValueError("Queue metadata changed during comparison; stop queue writes and retry")
    if (_sha256(group_list) != group_hash
            or (assignments and _sha256(assignments) != assignment_hash)):
        raise ValueError("Group assignments changed during comparison; retry with stable inputs")
    channel_order = {name: index for index, name in enumerate(config["channel_names"])}
    candidate_rows = []
    for group in ("A", "B"):
        for channel, root in sorted(candidates[group], key=lambda pair: (channel_order[pair[0]], int(pair[1]))):
            candidate_rows.append(dict(channel=channel, root_id=root, direction=f"{group}_only",
                responding_A=totals["A"] if group == "A" else 0, total_A=totals["A"],
                fraction_A=1 if group == "A" else 0,
                responding_B=totals["B"] if group == "B" else 0, total_B=totals["B"],
                fraction_B=1 if group == "B" else 0, simulation_ms=common["simulation_ms"],
                selection=expected_selection, total_segments=common["total_segments"]))
    warnings = [
        "Descriptive all-versus-none applies only to included participants under this observation protocol; it is not a population, diagnostic, significance, or independent replication claim.",
        "Ever responded means at least one qualifying independent segment; responding_segments is segment coverage, not event count or continuous activity.",
        "A missing pair means no qualifying response only for a completed participant with a validated responder CSV; subthreshold activity may remain.",
        "Equal queue settings, durations and reset patterns do not establish equal behavioral/experimental conditions; verify those conditions independently.",
        "Electrode geometry controls audio postprocessing only and does not alter RINGS dynamics or this response criterion.",
    ]
    if common["source_reference_sha256"] is None:
        warnings.append("Acquisition reference is unspecified; equality of source reference is not verified.")
    if missing or incomplete or excluded_queue:
        warnings.append("This comparison explicitly excludes incomplete/missing study participants and/or unassigned queue entries; inspect coverage and group denominators before interpretation.")
    report = {
        "schema": "rings-eeg-queue-comparison-v1", "rule": "participant_ever_strict_all_vs_none",
        "scope": "exploratory_completed_subset" if missing or incomplete or excluded_queue else "full_group_list",
        "allow_subset": bool(allow_subset), "listed_participants": len(people),
        "queue_rows": len(seen_queue_ids), "assigned_queue_participants": len(table),
        "listed_by_group": {group: sum(value[1] == group for value in people.values()) for group in ("A", "B")},
        "included_participants": len(included), "included_by_group": totals,
        "missing_participant_ids": missing, "incomplete_participants": incomplete,
        "excluded_queue_participants": excluded_queue,
        "candidate_pairs": len(candidate_rows),
        "candidate_pairs_by_direction": {f"{group}_only": len(candidates[group]) for group in ("A", "B")},
        "simulation_ms": common["simulation_ms"], "observation_seconds": common["observation_seconds"],
        "selection": expected_selection, "total_segments": common["total_segments"],
        "segment_lengths_sha256": common["segment_lengths_sha256"],
        "source_reference_sha256": common["source_reference_sha256"],
        "source_reference_verified_nonempty": common["source_reference_sha256"] is not None,
        "common_config": config, "queue_json_sha256": queue_hash,
        "participants_csv_sha256": table_hash, "group_list_sha256": group_hash,
        "assignments_sha256": assignment_hash,
        "supplemental_assignments_checked": checked, "participant_inputs": inputs,
        "warnings": warnings,
    }
    # Build all output bytes before creating the new directory. There is no
    # overwrite mode and no input source is modified.
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=_CANDIDATE_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(candidate_rows)
    csv_bytes = buffer.getvalue().encode("utf-8")
    report["strict_candidates_csv_sha256"] = hashlib.sha256(csv_bytes).hexdigest()
    json_bytes = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".compare-", dir=out.parent) as stage:
        staged = Path(stage) / "result"
        staged.mkdir()
        (staged / "strict_candidates.csv").write_bytes(csv_bytes)
        (staged / "comparison.json").write_bytes(json_bytes)
        if out.exists():
            raise ValueError("Output appeared during comparison; existing results are protected")
        staged.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--group-list", type=Path, required=True)
    parser.add_argument("--assignments", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New comparison output directory")
    parser.add_argument("--allow-subset", action="store_true", help="Explicitly compare completed assigned participants and report missing, incomplete or unassigned exclusions")
    args = parser.parse_args()
    try:
        report = compare(args.queue, args.group_list, args.out, assignments=args.assignments,
                         allow_subset=args.allow_subset)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Comparison failed: {error}\n")
    print(json.dumps({key: report[key] for key in ("scope", "included_by_group", "candidate_pairs_by_direction")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
