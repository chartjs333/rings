#!/usr/bin/env python3
"""Verify and optionally import completed RINGS patient results from another output directory.

Checks strict mathematical compatibility against a cohort manifest before transferring any file:
  - RINGSEGR binary header & payload size (nodes, 28 channels, scored steps, min duration, threshold)
  - Binary responder count == summary JSON responder count
  - Patient ID, group, exact window_start_ms..window_end_ms, steps, warmup, threshold, min_duration_ms
  - Cryptographic drive_sha256 recomputed directly from the raw EEGLAB recording in RAM
  - Extended metrics presence (collect_metrics: first_ms, episodes, duration_ms, max_amp)
  - Per-channel potential_candidate_flywire_ids presence

By default runs in read-only audit mode (--dry-run). Pass --apply to transfer FULL_MATCH patients,
or --apply --allow-missing-metrics to transfer verified RINGSEGR responder maps even when extended
timing/amplitude metrics were not collected in the source run.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_multi  # noqa: E402


def read_ringsegr_header(map_path: Path) -> dict:
    raw = map_path.read_bytes()
    if len(raw) < 32:
        raise ValueError(f"Truncated RINGSEGR file ({len(raw)} bytes)")
    magic, nodes, ch, scored, minimum, thresh = struct.unpack("<8sIIIId", raw[:32])
    if magic != b"RINGSEGR":
        raise ValueError(f"Invalid RINGSEGR magic: {magic!r}")
    expected_size = 32 + nodes * ch
    if len(raw) != expected_size:
        raise ValueError(f"RINGSEGR size mismatch: got {len(raw)}, expected {expected_size}")
    data = np.frombuffer(raw[32:], dtype=np.uint8)
    return {
        "nodes": int(nodes),
        "channels": int(ch),
        "scored_steps": int(scored),
        "min_duration_ms": int(minimum),
        "threshold": float(thresh),
        "responders_in_map": int(data.sum()),
        "bytes": len(raw),
    }


def read_graph_node_count(graph_path: Path | None) -> int | None:
    if graph_path is None or not graph_path.is_file():
        return None
    with graph_path.open("rb") as f:
        hdr = f.read(24)
    if len(hdr) < 24:
        return None
    magic, nodes, _edges = struct.unpack("<8sQQ", hdr)
    if magic != b"RINGSCSR":
        return None
    return int(nodes)


def audit_source_patient(
    src_dir: Path,
    dest_dir: Path,
    patient: dict,
    *,
    channels: list[str],
    scale_uv: float,
    expected_steps: int,
    expected_warmup: int,
    expected_threshold: float,
    expected_min_dur: int,
    expected_nodes: int | None,
    verify_drive_sha: bool,
    require_metrics: bool,
    require_candidate_ids: bool,
    overwrite: bool,
) -> dict:
    pid = patient["patient_id"]
    src_map = src_dir / f"{pid}.responses.bin"
    src_sum = src_dir / f"{pid}.summary.json"
    result: dict = {
        "patient_id": pid,
        "group": patient["group"],
        "status": "MISMATCH",
        "reasons": [],
        "missing_optional": [],
    }

    if not overwrite and run_multi.is_patient_completed(
        dest_dir,
        patient,
        expected_steps=expected_steps,
        expected_warmup=expected_warmup,
        expected_threshold=expected_threshold,
        expected_min_dur=expected_min_dur,
        require_metrics=False,
        require_candidate_ids=False,
    ):
        result["status"] = "ALREADY_IN_DEST"
        return result

    if not (src_map.is_file() and src_sum.is_file()):
        result["reasons"].append("missing .responses.bin or .summary.json in source")
        return result

    try:
        hdr = read_ringsegr_header(src_map)
    except Exception as exc:
        result["reasons"].append(f"bad RINGSEGR map: {exc}")
        return result

    try:
        summ = json.loads(src_sum.read_text(encoding="utf-8"))
    except Exception as exc:
        result["reasons"].append(f"bad summary JSON: {exc}")
        return result

    result["responders"] = hdr["responders_in_map"]
    result["map_bytes"] = hdr["bytes"]
    result["collect_metrics"] = bool(summ.get("collect_metrics"))

    # Strict parameter checks
    if summ.get("patient_id") != pid:
        result["reasons"].append(f"summary patient_id={summ.get('patient_id')} != {pid}")
    if summ.get("group") != patient["group"]:
        result["reasons"].append(f"group mismatch: {summ.get('group')} != {patient['group']}")
    if expected_nodes is not None and hdr["nodes"] != expected_nodes:
        result["reasons"].append(f"nodes mismatch: {hdr['nodes']} != {expected_nodes}")
    if hdr["channels"] != 28:
        result["reasons"].append(f"channels mismatch: {hdr['channels']} != 28")

    exp_start = int(patient["window_start_ms"])
    exp_end = exp_start + expected_steps
    if int(summ.get("window_start_ms", -1)) != exp_start or int(summ.get("window_end_ms", -1)) != exp_end:
        result["reasons"].append(
            f"window mismatch: {summ.get('window_start_ms')}..{summ.get('window_end_ms')} != {exp_start}..{exp_end}"
        )
    if int(summ.get("steps", -1)) != expected_steps:
        result["reasons"].append(f"steps mismatch: {summ.get('steps')} != {expected_steps}")
    if int(summ.get("warmup_ms", -1)) != expected_warmup:
        result["reasons"].append(f"warmup_ms mismatch: {summ.get('warmup_ms')} != {expected_warmup}")
    if hdr["scored_steps"] != expected_steps - expected_warmup:
        result["reasons"].append(f"RINGSEGR scored_steps={hdr['scored_steps']} != {expected_steps - expected_warmup}")
    if hdr["min_duration_ms"] != expected_min_dur or int(summ.get("min_duration_ms", -1)) != expected_min_dur:
        result["reasons"].append(f"min_duration_ms mismatch: {hdr['min_duration_ms']} != {expected_min_dur}")
    if not math.isclose(hdr["threshold"], expected_threshold, rel_tol=0.0, abs_tol=1e-15):
        result["reasons"].append(f"RINGSEGR threshold={hdr['threshold']} != {expected_threshold}")
    if not math.isclose(float(summ.get("threshold", -1.0)), expected_threshold, rel_tol=0.0, abs_tol=1e-15):
        result["reasons"].append(f"summary threshold={summ.get('threshold')} != {expected_threshold}")

    resp_list = summ.get("responders")
    if not isinstance(resp_list, list) or len(resp_list) != hdr["responders_in_map"]:
        result["reasons"].append(
            f"responder count mismatch: map={hdr['responders_in_map']} vs summary={len(resp_list) if isinstance(resp_list, list) else 'missing'}"
        )

    # Cryptographic drive SHA-256 verification against raw EEGLAB file (or synthetic RINGSEEG drive_bin)
    if verify_drive_sha:
        src_sha = str(summ.get("drive_sha256", "")).strip().lower()
        if not src_sha:
            result["reasons"].append("source summary missing drive_sha256")
        else:
            if patient.get("drive_bin"):
                _arr, expected_sha = run_multi.load_ringseeg_drive(Path(patient["drive_bin"]))
                result["drive_sha256_verified"] = (src_sha == expected_sha.lower())
                if not result["drive_sha256_verified"]:
                    result["reasons"].append(f"drive_sha256 mismatch: {src_sha[:16]} != {expected_sha[:16]}")
            else:
                rec_path = Path(patient["path"])
                if not rec_path.is_file():
                    result["reasons"].append(f"raw EEG recording not found for SHA-256 verification: {rec_path}")
                else:
                    _arr, expected_sha, _meta = run_multi.prepare_patient_drive_array(
                        rec_path,
                        channels=channels,
                        window_start_ms=exp_start,
                        window_ms=expected_steps,
                        scale_uv=scale_uv,
                    )
                    result["drive_sha256_verified"] = (src_sha == expected_sha.lower())
                    if not result["drive_sha256_verified"]:
                        result["reasons"].append(f"drive_sha256 mismatch: {src_sha[:16]} != {expected_sha[:16]}")

    if result["reasons"]:
        result["status"] = "MISMATCH"
        return result

    # Check optional metrics / candidate IDs
    ch_entries = summ.get("channels", [])
    has_cand_ids = (
        isinstance(ch_entries, list)
        and len(ch_entries) == 28
        and all("potential_candidate_flywire_ids" in ch for ch in ch_entries)
    )
    has_metrics = bool(summ.get("collect_metrics"))
    if has_metrics and resp_list:
        if any(int(r.get("first_ms", -1)) < 0 for r in resp_list):
            has_metrics = False

    result["has_candidate_ids"] = has_cand_ids
    result["has_collect_metrics"] = has_metrics
    if not has_metrics:
        result["missing_optional"].append("collect_metrics (first_ms, episodes, duration_ms, max_amp)")
    if not has_cand_ids:
        result["missing_optional"].append("potential_candidate_flywire_ids")

    needs_opt = (require_metrics and not has_metrics) or (require_candidate_ids and not has_cand_ids)
    result["status"] = "MAPS_ONLY_MISSING_METRICS" if needs_opt else "FULL_MATCH"
    return result


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def run_import(args: argparse.Namespace) -> dict:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    src_dir = args.src_dir.resolve()
    dest_dir = args.dest_dir.resolve()
    channels = manifest.get("canonical_28_channels", run_multi.CANONICAL_28_CHANNELS)
    scale_uv = float(manifest.get("scale_uv", 100.0))
    threshold = float(args.threshold if args.threshold is not None else manifest.get("threshold", 0.001))
    min_dur = int(args.min_duration_ms if args.min_duration_ms is not None else manifest.get("min_duration_ms", 5))
    expected_nodes = read_graph_node_count(args.graph)

    src_pids = {
        p.name[: -len(".responses.bin")]
        for p in src_dir.glob("*.responses.bin")
        if p.is_file()
    }
    matched_patients = [p for p in manifest["patients"] if p["patient_id"] in src_pids]

    records = []
    imported = []
    for p in matched_patients:
        exp_steps = int(args.window_ms if args.window_ms > 0 else p["window_ms"])
        rec = audit_source_patient(
            src_dir,
            dest_dir,
            p,
            channels=channels,
            scale_uv=scale_uv,
            expected_steps=exp_steps,
            expected_warmup=args.warmup_ms,
            expected_threshold=threshold,
            expected_min_dur=min_dur,
            expected_nodes=expected_nodes,
            verify_drive_sha=not args.skip_drive_sha,
            require_metrics=not args.no_require_metrics,
            require_candidate_ids=args.require_candidate_ids,
            overwrite=args.overwrite,
        )
        records.append(rec)

        can_copy = rec["status"] == "FULL_MATCH" or (
            args.allow_missing_metrics and rec["status"] == "MAPS_ONLY_MISSING_METRICS"
        )
        if args.apply and can_copy:
            pid = p["patient_id"]
            atomic_copy(src_dir / f"{pid}.responses.bin", dest_dir / f"{pid}.responses.bin")
            summ = json.loads((src_dir / f"{pid}.summary.json").read_text(encoding="utf-8"))
            summ["imported_from"] = {
                "source_dir": str(src_dir),
                "status": rec["status"],
                "drive_sha256_verified": rec.get("drive_sha256_verified", False),
                "missing_optional": rec["missing_optional"],
            }
            dst_sum = dest_dir / f"{pid}.summary.json"
            tmp_sum = dst_sum.with_name(dst_sum.name + ".tmp")
            dest_dir.mkdir(parents=True, exist_ok=True)
            tmp_sum.write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
            tmp_sum.replace(dst_sum)
            rec["copied"] = True
            imported.append(pid)
        else:
            rec["copied"] = False

    report = {
        "src_dir": str(src_dir),
        "dest_dir": str(dest_dir),
        "apply": bool(args.apply),
        "allow_missing_metrics": bool(args.allow_missing_metrics),
        "found_in_source": len(matched_patients),
        "imported_count": len(imported),
        "patients": records,
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & optionally import completed RINGS patient results")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--dest-dir", type=Path, required=True)
    ap.add_argument("--graph", type=Path, default=None)
    ap.add_argument("--window-ms", type=int, default=0)
    ap.add_argument("--warmup-ms", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--min-duration-ms", type=int, default=None)
    ap.add_argument("--skip-drive-sha", action="store_true", help="Skip recomputing EEG drive SHA-256 from raw .set")
    ap.add_argument("--no-require-metrics", action="store_true", help="Do not flag missing collect_metrics as MAPS_ONLY")
    ap.add_argument("--require-candidate-ids", action="store_true", help="Require potential_candidate_flywire_ids in channels[]")
    ap.add_argument("--allow-missing-metrics", action="store_true", help="Allow --apply to copy verified MAPS_ONLY_MISSING_METRICS files")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite patients already present in dest-dir")
    ap.add_argument("--apply", action="store_true", help="Actually copy verified files (default is read-only audit)")
    args = ap.parse_args()

    rep = run_import(args)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
