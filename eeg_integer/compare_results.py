"""Compare integer results (v1 int32 or v2 int64) with the existing CPU/GPU FP64 summary and map.

This compares published response maps and responder metrics, not trajectories or
FP64 bit patterns. Legacy max_amp values have only ten significant decimal digits;
differences below that reporting precision cannot establish FP64 equivalence.
No numerical acceptance tolerance is applied. Missing legacy graph identity is
reported explicitly, never inferred from matching dimensions or responders.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import struct
import sys
import zipfile

import numpy as np

from .graph import file_hash
from .results import atomic_write, completed, patient_key


_HEADER = struct.Struct("<8sIIIId")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_METRICS = ("first_ms", "episodes", "duration_ms", "max_amp")
_SUPPORTED_PROFILES = {
    "rings-int32-phase-v1": (30, 4),
    "rings-int64-phase-v2": (56, 8),
}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _nonfinite(_):
    raise ValueError("nonfinite JSON number")


def _json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal,
                           parse_constant=_nonfinite, object_pairs_hook=_object)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read valid {label}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _integer(value, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"invalid {label}")
    return int(value)


def _rational(value, label: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise ValueError(f"invalid {label}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"invalid {label}")
    try:
        finite_binary64 = math.isfinite(float(value))
    except OverflowError:
        finite_binary64 = False
    if not finite_binary64:
        raise ValueError(f"{label} exceeds finite FP64 range")
    result = Fraction(value)
    if result < 0:
        raise ValueError(f"negative {label}")
    return result


def _sha(value, label: str) -> str:
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(f"invalid {label}")
    return value


def _map(path: Path, label: str, *, nodes: int, channels: int,
         scored_steps: int, minimum: int, threshold: Fraction) -> np.ndarray:
    try:
        if path.stat().st_size != _HEADER.size + nodes * channels:
            raise ValueError(f"{label} size does not match expected shape")
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {label}") from exc
    if len(raw) != _HEADER.size + nodes * channels:
        raise ValueError(f"{label} changed while reading")
    magic, n, c, scored, duration, cut = _HEADER.unpack_from(raw)
    if (magic, n, c, scored, duration) != (b"RINGSEGR", nodes, channels, scored_steps, minimum):
        raise ValueError(f"{label} header disagrees with dimensions or scoring settings")
    if not math.isfinite(cut) or cut != float(threshold):
        raise ValueError(f"{label} threshold disagrees with summary")
    values = np.frombuffer(raw, dtype=np.uint8, offset=_HEADER.size).reshape(channels, nodes)
    if np.any(values > 1):
        raise ValueError(f"{label} contains a nonboolean response flag")
    return values.astype(bool)


def _node_identity(ids: dict[int, int], node: int, value) -> int:
    flywire_id = _integer(value, "FlyWire node identity")
    if node in ids and ids[node] != flywire_id:
        raise ValueError("FlyWire node identity mismatch")
    ids[node] = flywire_id
    return flywire_id


def _integer_metrics(path: Path, flags: np.ndarray, node_ids: dict[int, int],
                     scored_steps: int, *, max_amp_width: int = 4) -> dict:
    names = ("channel", "node", "flywire_id") + _METRICS
    count = int(flags.sum())
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in names}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError("cannot read integer responder metrics") from exc
    for name, array in arrays.items():
        if name == "flywire_id":
            width = 8
        elif name == "max_amp":
            width = max_amp_width
        else:
            width = 4
        if array.shape != (count,) or array.dtype.kind != "i" or array.dtype.itemsize != width:
            raise ValueError("integer metrics shape or dtype mismatch")
    records = {}
    for i in range(count):
        c, n = int(arrays["channel"][i]), int(arrays["node"][i])
        if not (0 <= c < flags.shape[0] and 0 <= n < flags.shape[1]) or not flags[c, n]:
            raise ValueError("integer metrics disagree with response map")
        if (c, n) in records:
            raise ValueError("duplicate integer responder")
        _node_identity(node_ids, n, arrays["flywire_id"][i])
        record = {name: _integer(arrays[name][i], f"integer {name}", 0 if name == "max_amp" else 1)
                  for name in _METRICS}
        if any(record[name] > scored_steps for name in _METRICS[:3]):
            raise ValueError("integer responder timing exceeds scored steps")
        records[c, n] = record
    return records


def _reference_metrics(summary: dict, flags: np.ndarray, node_ids: dict[int, int],
                       scored_steps: int) -> tuple[dict, bool]:
    collected = summary.get("collect_metrics")
    if not isinstance(collected, bool):
        raise ValueError("reference collect_metrics must be a boolean")
    responders = summary.get("responders")
    if not isinstance(responders, list) or len(responders) != int(flags.sum()):
        raise ValueError("reference responder count disagrees with response map")
    if _integer(summary.get("total_responders_across_28ch"), "reference responder count") != len(responders):
        raise ValueError("reference total responder count disagrees with response map")
    channels = summary.get("channels")
    if not isinstance(channels, list) or len(channels) != flags.shape[0]:
        raise ValueError("reference channel count disagrees with response map")
    seen_channels = set()
    for record in channels:
        if not isinstance(record, dict):
            raise ValueError("invalid reference channel record")
        c = _integer(record.get("channel_index"), "reference channel index")
        if c >= flags.shape[0] or c in seen_channels:
            raise ValueError("duplicate or out-of-range reference channel")
        seen_channels.add(c)
        if _integer(record.get("actual_responders"), "reference channel responder count") != int(flags[c].sum()):
            raise ValueError("reference channel responder count disagrees with response map")
    records = {}
    for record in responders:
        if not isinstance(record, dict):
            raise ValueError("invalid reference responder")
        c = _integer(record.get("ch"), "reference responder channel")
        n = _integer(record.get("node"), "reference responder node")
        if c >= flags.shape[0] or n >= flags.shape[1] or not flags[c, n]:
            raise ValueError("reference metrics disagree with response map")
        if (c, n) in records:
            raise ValueError("duplicate reference responder")
        _node_identity(node_ids, n, record.get("flywire_id"))
        values = {}
        if collected:
            values = {name: _integer(record.get(name), f"reference {name}", 1) for name in _METRICS[:3]}
            if any(value > scored_steps for value in values.values()):
                raise ValueError("reference responder timing exceeds scored steps")
            values["max_amp"] = _rational(record.get("max_amp"), "reference max_amp")
        records[c, n] = values
    return records, collected


def _metric_difference(integer_records: dict, reference_records: dict,
                       common: list[tuple[int, int]], name: str,
                       amplitude_scale: int, channels: int) -> dict:
    different = [0] * channels
    maximum = None
    maximum_pair = None
    for pair in common:
        left = integer_records[pair][name]
        if name == "max_amp":
            left = Fraction(left, amplitude_scale)
        difference = abs(left - reference_records[pair][name])
        if difference:
            different[pair[0]] += 1
        if maximum is None or difference > maximum:
            maximum, maximum_pair = difference, pair
    result = {"compared_pairs": len(common), "different_pairs": sum(different),
              "different_by_channel": different,
              "max_abs_difference": None if maximum is None else (
                  float(maximum) if name == "max_amp" else int(maximum)),
              "max_abs_difference_pair": None if maximum_pair is None else {
                  "channel": maximum_pair[0], "node": maximum_pair[1]}}
    if name == "max_amp":
        result["max_abs_difference_exact"] = None if maximum is None else {
            "numerator": str(maximum.numerator), "denominator": str(maximum.denominator)}
        result["comparison_basis"] = "exact integer/scale versus decimal value published in reference JSON"
    return result


def reference_map_path(reference_summary: Path) -> Path:
    suffix = ".summary.json"
    if not reference_summary.name.endswith(suffix):
        raise ValueError("provide --reference-map when reference summary does not end in .summary.json")
    return reference_summary.with_name(reference_summary.name[:-len(suffix)] + ".responses.bin")


def compare_results(integer_patient: Path | str, reference_summary: Path | str,
                    reference_map: Path | str | None = None) -> dict:
    """Return a patient-anonymized report; reject incompatible or corrupt inputs."""
    directory, reference_path = Path(integer_patient), Path(reference_summary)
    map_path = Path(reference_map) if reference_map is not None else reference_map_path(reference_path)
    summary = _json(directory / "summary.json", "integer summary")
    reference = _json(reference_path, "reference summary")
    if summary.get("format") != "RINGS-INTEGER-RESULT" or summary.get("version") != 1:
        raise ValueError("unsupported integer result format")
    if summary.get("connectome", {}).get("node_kind") == "region":
        raise ValueError("FlyWire reference comparison does not support human regional results")
    identity = summary.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("integer result has no identity")
    patient = identity.get("patient_id")
    if not isinstance(patient, str) or not patient or patient != reference.get("patient_id"):
        raise ValueError("patient identity mismatch")
    input_sha = _sha(identity.get("input_sha256"), "integer input SHA-256")
    if input_sha != _sha(reference.get("drive_sha256"), "reference drive SHA-256"):
        raise ValueError("input/drive SHA-256 mismatch")
    graph_sha = _sha(identity.get("graph_sha256"), "integer graph SHA-256")
    profile_sha = _sha(identity.get("profile_sha256"), "integer profile SHA-256")
    graph_status = "graph_identity_not_provided"
    if "graph_sha256" in reference:
        if _sha(reference["graph_sha256"], "reference graph SHA-256") != graph_sha:
            raise ValueError("graph SHA-256 mismatch")
        graph_status = "matched"
    if not completed(directory, identity):
        raise ValueError("integer result is incomplete or fails file integrity checks")
    profile = summary.get("numeric_profile")
    profile_id = profile.get("id") if isinstance(profile, dict) else None
    if profile_id not in _SUPPORTED_PROFILES:
        raise ValueError("unsupported integer numeric profile")
    max_bits, max_amp_width = _SUPPORTED_PROFILES[profile_id]
    nodes = _integer(summary.get("nodes"), "integer node count", 1)
    channels = _integer(summary.get("channels"), "integer channel count", 1)
    steps = _integer(summary.get("total_steps"), "integer total steps")
    warmup = _integer(profile.get("warmup_ms"), "integer warmup")
    minimum = _integer(profile.get("minimum_duration_ms"), "integer minimum duration", 1)
    numerator = _integer(profile.get("threshold_numerator"), "integer threshold numerator")
    denominator = _integer(profile.get("threshold_denominator"), "integer threshold denominator", 1)
    threshold = Fraction(numerator, denominator)
    bits = _integer(profile.get("amplitude_fraction_bits"), "integer amplitude fractional bits")
    if bits > max_bits or profile.get("tick_ms") != 1:
        raise ValueError("unsupported integer amplitude scale or tick duration")
    scale = 1 << bits
    if summary.get("amplitude_unit") != {"numerator": 1, "denominator": scale}:
        raise ValueError("integer amplitude unit disagrees with numeric profile")
    for expected, key in ((steps, "steps"), (warmup, "warmup_ms"), (minimum, "min_duration_ms")):
        if _integer(reference.get(key), f"reference {key}") != expected:
            raise ValueError(f"{key} mismatch")
    if _rational(reference.get("threshold"), "reference threshold") != threshold:
        raise ValueError("threshold mismatch (no tolerance applied to published settings)")
    scored = max(0, steps - warmup)
    kwargs = dict(nodes=nodes, channels=channels, scored_steps=scored,
                  minimum=minimum, threshold=threshold)
    integer_flags = _map(directory / "responses.bin", "integer map", **kwargs)
    reference_flags = _map(map_path, "reference map", **kwargs)
    if (_integer(summary.get("qualified_pairs"), "integer qualified count") != int(integer_flags.sum())
            or summary.get("qualified_by_channel") != integer_flags.sum(axis=1).tolist()):
        raise ValueError("integer summary counts disagree with response map")
    node_ids: dict[int, int] = {}
    integer_records = _integer_metrics(directory / "metrics.npz", integer_flags, node_ids, scored,
                                       max_amp_width=max_amp_width)
    reference_records, collected = _reference_metrics(reference, reference_flags, node_ids, scored)
    common = sorted(integer_records.keys() & reference_records.keys())
    false_positive = integer_flags & ~reference_flags
    false_negative = reference_flags & ~integer_flags
    limitations = ["phase_trajectories_not_available_in_result_files",
                   "reference_max_amp_is_rounded_to_10_significant_decimal_digits",
                   "no_fp64_bitwise_equivalence_test",
                   "no_numeric_acceptance_tolerance_or_scientific_acceptance_decision"]
    if graph_status != "matched":
        limitations.append(graph_status)
    if not collected:
        limitations.append("reference_extended_metrics_not_collected")
    return {
        "format": "RINGS-INTEGER-FP64-COMPARISON", "version": 1,
        "patient_key": patient_key(patient), "status": "comparison_completed",
        "identity_checks": {"patient": "matched", "input": "matched", "steps": "matched",
                            "warmup": "matched", "threshold": "matched", "minimum_duration": "matched",
                            "map_headers_and_shape": "matched", "graph": graph_status,
                            "responding_node_ids": "matched_where_available"},
        "provenance": {"input_sha256": input_sha, "integer_graph_sha256": graph_sha,
                       "integer_profile_sha256": profile_sha,
                       "reference_summary_sha256": file_hash(reference_path),
                       "reference_map_sha256": file_hash(map_path),
                       "integer_summary_sha256": file_hash(directory / "summary.json"),
                       "integer_map_sha256": file_hash(directory / "responses.bin"),
                       "integer_metrics_sha256": file_hash(directory / "metrics.npz")},
        "settings": {"nodes": nodes, "channels": channels, "total_steps": steps,
                     "warmup_ms": warmup, "scored_steps": scored, "minimum_duration_ms": minimum,
                     "threshold": {"numerator": numerator, "denominator": denominator},
                     "amplitude_scale": scale, "numeric_profile_id": profile_id},
        "response_map": {"exact_match": bool(np.array_equal(integer_flags, reference_flags)),
                         "integer_qualified_pairs": len(integer_records),
                         "reference_qualified_pairs": len(reference_records),
                         "intersection_pairs": len(common),
                         "false_positive_pairs": int(false_positive.sum()),
                         "false_negative_pairs": int(false_negative.sum()),
                         "false_positive_by_channel": false_positive.sum(axis=1).tolist(),
                         "false_negative_by_channel": false_negative.sum(axis=1).tolist()},
        "metrics": {"status": "compared" if collected else "reference_metrics_not_collected",
                    "scope": "intersection of qualified (channel, node) pairs",
                    "reference_max_amp_significant_digits": 10,
                    "differences": {name: _metric_difference(integer_records, reference_records, common,
                                                            name, scale, channels) for name in _METRICS}
                    if collected else {}},
        "fp64_bitwise_equivalence": "not_tested",
        "acceptance_tolerance": None, "limitations": limitations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integer-patient", required=True, type=Path)
    parser.add_argument("--reference-summary", required=True, type=Path)
    parser.add_argument("--reference-map", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        reference_map = args.reference_map or reference_map_path(args.reference_summary)
        protected = [args.reference_summary, reference_map] + [args.integer_patient / name for name in (
            "identity.json", "summary.json", "responses.bin", "metrics.npz", "COMPLETE.json")]
        if args.report.resolve() in {path.resolve() for path in protected}:
            raise ValueError("comparison report cannot overwrite an input file")
        report = compare_results(args.integer_patient, args.reference_summary, reference_map)
        data = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print("Comparison rejected: " + (str(exc) if isinstance(exc, ValueError)
                                           else "invalid or unreadable result metadata"), file=sys.stderr)
        return 2
    try:
        atomic_write(args.report, data)
    except OSError:
        print("Cannot write comparison report", file=sys.stderr)
        return 2
    print(json.dumps({"status": "comparison_completed", "patient_key": report["patient_key"],
                      "exact_response_map_match": report["response_map"]["exact_match"],
                      "graph_identity": report["identity_checks"]["graph"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
