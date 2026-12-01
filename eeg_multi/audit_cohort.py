#!/usr/bin/env python3
"""Generic EEGLAB cohort audit and uniform-rule manifest builder.

Reads recordings in-place without copying or modifying source files,
cross-checks group assignments against reference tables without silently
altering group labels, checks signal integrity (srate, 28 canonical channels,
reference, units, NaN/Inf, VEOG/HEOG, boundaries, triggers), and writes a
local study manifest outside the repository.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "eeg"))
import eeg_input  # noqa: E402

CANONICAL_28_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
    "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8",
    "Fz", "Cz", "Pz", "FC1", "FC2", "CP1", "CP2", "FC5",
    "FC6", "CP5", "CP6", "Fcz",
]

STIMULUS_TRIGGER_CODES = {"10", "20", "30", "40", "50", "55", "60", "65", "70", "75", "80", "85"}


def parse_group_list(path: Path) -> tuple[list[dict], list[str]]:
    """Parse a section-header group_list.txt file preserving exact order."""
    entries: list[dict] = []
    notes: list[str] = []
    current_group: str | None = None
    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        lower = line.lower()
        if lower.startswith("wildtype"):
            current_group = "Wildtype"
            continue
        if lower.startswith("heterozygous"):
            current_group = "Heterozygous"
            continue
        cleaned = line.lstrip("'\" ").rstrip("'\" ")
        if cleaned != line:
            notes.append(f"group_list line {lineno}: trimmed punctuation from {line!r} -> {cleaned!r}")
        if current_group is None:
            raise ValueError(f"group_list line {lineno}: participant {cleaned!r} appears before any group header")
        entries.append({"patient_id": cleaned, "group": current_group, "source_line": lineno})
    return entries, notes


def parse_group_notes(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[0].strip()] = parts[1].strip()
    return out


def parse_xlsx_sheet1(path: Path) -> list[dict[str, str]]:
    """Stdlib-only reader for the first worksheet of an .xlsx workbook."""
    if not path.is_file():
        return []
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", ns):
                shared.append("".join(si.itertext()))
        root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows = root.findall(".//m:sheetData/m:row", ns)
        if not rows:
            return []

        def parse_row(row_el) -> dict[str, str]:
            vals: dict[str, str] = {}
            for cell in row_el.findall("m:c", ns):
                ref = cell.attrib.get("r", "")
                col = "".join(ch for ch in ref if ch.isalpha())
                ctype = cell.attrib.get("t", "")
                if ctype == "inlineStr":
                    is_el = cell.find("m:is", ns)
                    val = "".join(is_el.itertext()) if is_el is not None else ""
                elif ctype == "s":
                    v_el = cell.find("m:v", ns)
                    val = shared[int(v_el.text)] if (v_el is not None and v_el.text is not None) else ""
                else:
                    v_el = cell.find("m:v", ns)
                    val = v_el.text if (v_el is not None and v_el.text is not None) else ""
                vals[col] = val.strip()
            return vals

        header_map = parse_row(rows[0])
        records: list[dict[str, str]] = []
        for r in rows[1:]:
            raw = parse_row(r)
            rec = {header_map[c]: raw.get(c, "") for c in header_map if header_map[c]}
            records.append(rec)
        return records


def normalize_id_token(val: str) -> str:
    return re.sub(r"[\s\-_]+", "", val or "").upper()


def build_master_index(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    id_cols = ("L_Number", "alternative_L_Number", "alternative_L_Number2", "old_L_Number")
    index: dict[str, list[dict[str, str]]] = {}
    for idx, row in enumerate(rows, 2):
        summary = {
            "xlsx_row": idx,
            "L_Number": row.get("L_Number", ""),
            "alternative_L_Number": row.get("alternative_L_Number", ""),
            "alternative_L_Number2": row.get("alternative_L_Number2", ""),
            "old_L_Number": row.get("old_L_Number", ""),
            "XDP_No": row.get("XDP_No", ""),
            "Gender": row.get("Gender", ""),
            "Genotype": row.get("Genotype", ""),
            "Diagnosis_group": row.get("Diagnosis_group", ""),
            "Symptom_state": row.get("Symptom_state", ""),
            "Affection_status": row.get("Affection_status", ""),
            "AAE_y": row.get("AAE_y", ""),
        }
        seen_tokens = set()
        for col in id_cols:
            tok = normalize_id_token(row.get(col, ""))
            if tok and tok not in ("999", "#NULL!", "NA", "N/A") and tok not in seen_tokens:
                seen_tokens.add(tok)
                index.setdefault(tok, []).append(summary)
    return index


def boundary_free_segments_ms(duration_ms: float, boundary_ms: list[float], guard_ms: float = 10.0) -> list[tuple[float, float]]:
    """Return continuous [start_ms, end_ms] segments strictly avoiding boundary events."""
    cuts = sorted(b for b in boundary_ms if 0.0 < b < duration_ms)
    segs: list[tuple[float, float]] = []
    cur = 0.0
    for b in cuts:
        end = b - guard_ms
        if end > cur:
            segs.append((cur, end))
        cur = b + guard_ms
    if duration_ms > cur:
        segs.append((cur, duration_ms))
    return segs


def choose_window_ms(
    srate: float,
    segments: list[tuple[int, int, int]],
    stim_times_ms: list[float],
    window_ms: int,
    rule: str,
) -> tuple[int | None, int | None, str]:
    """Select a continuous window [start_ms, end_ms) using a single group-blind rule.

    Uses exact EEGLAB continuous segments from ``eeg_input.recording_segments``
    (zero-based sample indices, strictly free of interior boundaries).
    """
    # Convert sample-index segments [start_samp, stop_samp) into safe integer ms spans
    # where prepare_drive(window_start_ms=t0, window_ms=window_ms) will NEVER cross a boundary.
    segs_ms: list[tuple[float, float]] = []
    for _epoch, s0, s1 in segments:
        t_start = 1000.0 * s0 / srate
        t_stop = 1000.0 * s1 / srate
        if t_stop > t_start:
            segs_ms.append((t_start, t_stop))

    # Leave a small integer-ms safety margin (20 ms) from segment start/end for polyphase resampling
    margin_ms = 20.0
    if rule == "first_stim_continuous":
        if stim_times_ms:
            for t_stim in stim_times_ms:
                t0 = int(math.ceil(t_stim))
                for s0, s1 in segs_ms:
                    if t0 >= s0 + margin_ms and (t0 + window_ms) <= s1 - margin_ms:
                        return t0, t0 + window_ms, "first_stim_continuous"
        for s0, s1 in segs_ms:
            t0 = int(math.ceil(s0 + margin_ms))
            if (t0 + window_ms) <= s1 - margin_ms:
                return t0, t0 + window_ms, "fallback_first_boundary_free"
        return None, None, "no_continuous_window"
    if rule == "first_boundary_free":
        for s0, s1 in segs_ms:
            t0 = int(math.ceil(s0 + margin_ms))
            if (t0 + window_ms) <= s1 - margin_ms:
                return t0, t0 + window_ms, "first_boundary_free"
        return None, None, "no_continuous_window"
    raise ValueError(f"Unknown window selection rule: {rule}")


def inspect_recording_full(
    set_path: Path,
    canonical_channels: list[str],
    window_ms: int,
    rule: str,
) -> dict:
    """Inspect EEGLAB metadata, signal integrity, EOG amplitudes, and triggers."""
    samples_txc, meta, _paths = eeg_input._read_eeglab(set_path, epoch=0)
    srate = float(meta["source_sfreq_hz"])
    pnts = int(meta["pnts"])
    duration_ms = 1000.0 * pnts / srate
    ch_names = list(meta["source_channels"])
    ch_map = {name.casefold(): i for i, name in enumerate(ch_names)}

    missing_canonical = [c for c in canonical_channels if c.casefold() not in ch_map]
    canonical_indices = [ch_map[c.casefold()] for c in canonical_channels if c.casefold() in ch_map]
    exact_prefix_match = (
        len(ch_names) >= len(canonical_channels)
        and [c.casefold() for c in ch_names[:len(canonical_channels)]] == [c.casefold() for c in canonical_channels]
    )
    exact_case_prefix_match = (
        len(ch_names) >= len(canonical_channels)
        and ch_names[:len(canonical_channels)] == canonical_channels
    )

    eeg28 = samples_txc[:, canonical_indices] if len(canonical_indices) == 28 else None
    nan_count_28 = int(np.isnan(eeg28).sum()) if eeg28 is not None else -1
    inf_count_28 = int(np.isinf(eeg28).sum()) if eeg28 is not None else -1
    all_finite_28 = bool(eeg28 is not None and nan_count_28 == 0 and inf_count_28 == 0)

    full_rms_uv = float(np.sqrt(np.mean(eeg28 * eeg28))) if all_finite_28 else float("nan")
    full_max_abs_uv = float(np.max(np.abs(eeg28))) if all_finite_28 else float("nan")
    full_max_pos_uv = float(np.max(eeg28)) if all_finite_28 else float("nan")

    eog_stats: dict[str, dict] = {}
    for eog_name in ("VEOG", "HEOG"):
        idx = ch_map.get(eog_name.casefold())
        if idx is not None:
            arr = samples_txc[:, idx]
            finite = bool(np.all(np.isfinite(arr)))
            eog_stats[eog_name] = {
                "present": True,
                "index": idx,
                "all_finite": finite,
                "rms_uv": float(np.sqrt(np.mean(arr * arr))) if finite else None,
                "max_abs_uv": float(np.max(np.abs(arr))) if finite else None,
            }
        else:
            eog_stats[eog_name] = {"present": False}

    events = meta.get("events", [])
    code_counts = Counter(ev["code"] for ev in events)
    # EEGLAB event latency is 1-based sample index -> ms = 1000 * (latency - 1) / srate
    boundary_ms = [
        1000.0 * (float(ev["latency"]) - 1.0) / srate
        for ev in events if str(ev["code"]).casefold() == "boundary"
    ]
    stim_times_ms = sorted(
        1000.0 * (float(ev["latency"]) - 1.0) / srate
        for ev in events if str(ev["code"]) in STIMULUS_TRIGGER_CODES
    )
    segments = eeg_input.recording_segments(meta)

    win_start_ms, win_end_ms, win_status = choose_window_ms(
        srate, segments, stim_times_ms, window_ms, rule
    )

    win_stats = None
    if win_start_ms is not None and win_end_ms is not None and all_finite_28:
        i0 = max(0, int(math.floor(win_start_ms * srate / 1000.0)))
        i1 = min(pnts, int(math.ceil(win_end_ms * srate / 1000.0)))
        w28 = eeg28[i0:i1, :]
        win_stats = {
            "rms_uv": float(np.sqrt(np.mean(w28 * w28))),
            "max_abs_uv": float(np.max(np.abs(w28))),
            "max_pos_uv": float(np.max(w28)),
            "std_uv": float(np.std(w28)),
            "stim_triggers_in_window": sum(1 for t in stim_times_ms if win_start_ms <= t < win_end_ms),
            "boundaries_in_window": sum(1 for b in boundary_ms if win_start_ms <= b < win_end_ms),
        }
        for eog_name in ("VEOG", "HEOG"):
            idx = ch_map.get(eog_name.casefold())
            if idx is not None:
                w_eog = samples_txc[i0:i1, idx]
                win_stats[f"{eog_name.lower()}_rms_uv"] = float(np.sqrt(np.mean(w_eog * w_eog)))
                win_stats[f"{eog_name.lower()}_max_abs_uv"] = float(np.max(np.abs(w_eog)))

    return {
        "file_size_bytes": set_path.stat().st_size,
        "storage": meta.get("storage"),
        "srate": srate,
        "pnts": pnts,
        "trials": int(meta["trials"]),
        "duration_s": round(duration_ms / 1000.0, 3),
        "nbchan": int(meta["nbchan"]),
        "channel_names": ch_names,
        "missing_canonical_28": missing_canonical,
        "exact_prefix_match_28": exact_prefix_match,
        "exact_case_prefix_match_28": exact_case_prefix_match,
        "reference": str(meta.get("source_reference")),
        "data_unit": str(meta.get("source_unit")),
        "data_dtype": str(samples_txc.dtype),
        "nan_count_28": nan_count_28,
        "inf_count_28": inf_count_28,
        "all_finite_28": all_finite_28,
        "full_rms_uv": full_rms_uv,
        "full_max_abs_uv": full_max_abs_uv,
        "full_max_pos_uv": full_max_pos_uv,
        "eog": eog_stats,
        "total_events": len(events),
        "segment_count": len(segments),
        "boundary_count": len(boundary_ms),
        "boundary_ms": [round(b, 2) for b in boundary_ms],
        "stim_trigger_count": len(stim_times_ms),
        "first_stim_ms": round(stim_times_ms[0], 2) if stim_times_ms else None,
        "last_stim_ms": round(stim_times_ms[-1], 2) if stim_times_ms else None,
        "top_event_codes": code_counts.most_common(12),
        "window_start_ms": win_start_ms,
        "window_end_ms": win_end_ms,
        "window_ms": window_ms,
        "window_status": win_status,
        "window_stats": win_stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit EEGLAB cohort and build uniform-rule study manifest.")
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory with *_bp_01_40_dc.set files")
    ap.add_argument("--group-list", type=Path, required=True, help="Path to group_list.txt")
    ap.add_argument("--master-xlsx", type=Path, default=None, help="Optional master Excel table for cross-check")
    ap.add_argument("--group-notes", type=Path, default=None, help="Optional text file mapping IDs to group notes")
    ap.add_argument("--suffix", default="_bp_01_40_dc.set", help="Recording filename suffix")
    ap.add_argument("--window-ms", type=int, default=60000, help="Continuous window length in ms (default: 60000)")
    ap.add_argument("--window-rule", default="first_stim_continuous",
                    choices=["first_stim_continuous", "first_boundary_free"])
    ap.add_argument("--out-dir", type=Path, required=True, help="Local output directory (outside git!)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    entries, parse_notes = parse_group_list(args.group_list)
    group_notes = parse_group_notes(args.group_notes) if args.group_notes else {}
    master_rows = parse_xlsx_sheet1(args.master_xlsx) if args.master_xlsx else []
    master_idx = build_master_index(master_rows)

    all_set_files = sorted(args.data_dir.glob(f"*{args.suffix}"))
    disk_ids = {p.name[:-len(args.suffix)] for p in all_set_files}
    list_ids = [e["patient_id"] for e in entries]
    dup_ids = [pid for pid, c in Counter(list_ids).items() if c > 1]
    extra_on_disk = sorted(disk_ids - set(list_ids))
    missing_on_disk = sorted(set(list_ids) - disk_ids)

    # First pass: inspect how master_xlsx encodes Genotype / Diagnosis_group for our cohort
    genotype_by_group: dict[str, Counter] = {"Wildtype": Counter(), "Heterozygous": Counter()}
    diag_by_group: dict[str, Counter] = {"Wildtype": Counter(), "Heterozygous": Counter()}
    gender_by_group: dict[str, Counter] = {"Wildtype": Counter(), "Heterozygous": Counter()}
    affection_by_group: dict[str, Counter] = {"Wildtype": Counter(), "Heterozygous": Counter()}

    records = []
    discrepancies = []
    for entry in entries:
        pid = entry["patient_id"]
        grp = entry["group"]
        set_path = args.data_dir / f"{pid}{args.suffix}"
        matches = master_idx.get(normalize_id_token(pid), [])
        if not matches:
            discrepancies.append({
                "patient_id": pid,
                "group_list": grp,
                "issue": "absent_from_master_xlsx",
            })
        else:
            if len(matches) > 1:
                discrepancies.append({
                    "patient_id": pid,
                    "group_list": grp,
                    "issue": f"multiple_rows_in_master_xlsx ({len(matches)})",
                    "rows": [m["xlsx_row"] for m in matches],
                })
            for m in matches:
                genotype_by_group[grp][m["Genotype"]] += 1
                diag_by_group[grp][m["Diagnosis_group"]] += 1
                gender_by_group[grp][m["Gender"]] += 1
                affection_by_group[grp][m["Affection_status"]] += 1

        gn_note = group_notes.get(pid)
        if gn_note is not None:
            expected_sub = "wild type" if grp == "Wildtype" else "carrier"
            if expected_sub not in gn_note.lower():
                discrepancies.append({
                    "patient_id": pid,
                    "group_list": grp,
                    "issue": "group_notes_mismatch",
                    "group_note": gn_note,
                })

        if not set_path.is_file():
            discrepancies.append({
                "patient_id": pid,
                "group_list": grp,
                "issue": "missing_set_file",
                "expected_path": str(set_path),
            })
            rec = {
                "patient_id": pid,
                "group": grp,
                "path": str(set_path),
                "exists": False,
                "master_matches": matches,
                "group_note": gn_note,
            }
        else:
            info = inspect_recording_full(set_path, CANONICAL_28_CHANNELS, args.window_ms, args.window_rule)
            rec = {
                "patient_id": pid,
                "group": grp,
                "path": str(set_path),
                "exists": True,
                "master_matches": matches,
                "group_note": gn_note,
                **info,
            }
        records.append(rec)

    # Second pass: flag any patient whose master_xlsx Genotype/Diagnosis_group differs from their group's majority code
    maj_geno = {
        g: (cnt.most_common(1)[0][0] if cnt else None)
        for g, cnt in genotype_by_group.items()
    }
    maj_diag = {
        g: (cnt.most_common(1)[0][0] if cnt else None)
        for g, cnt in diag_by_group.items()
    }
    for rec in records:
        pid = rec["patient_id"]
        grp = rec["group"]
        for m in rec["master_matches"]:
            g_val = m["Genotype"]
            d_val = m["Diagnosis_group"]
            if maj_geno[grp] is not None and g_val != maj_geno[grp]:
                discrepancies.append({
                    "patient_id": pid,
                    "group_list": grp,
                    "issue": "master_xlsx_genotype_differs_from_group_mode",
                    "xlsx_row": m["xlsx_row"],
                    "Genotype": g_val,
                    "group_mode_Genotype": maj_geno[grp],
                    "Diagnosis_group": d_val,
                    "Gender": m["Gender"],
                    "Affection_status": m["Affection_status"],
                })
            elif maj_diag[grp] is not None and d_val != maj_diag[grp]:
                discrepancies.append({
                    "patient_id": pid,
                    "group_list": grp,
                    "issue": "master_xlsx_diagnosis_group_differs_from_group_mode",
                    "xlsx_row": m["xlsx_row"],
                    "Genotype": g_val,
                    "Diagnosis_group": d_val,
                    "group_mode_Diagnosis_group": maj_diag[grp],
                    "Gender": m["Gender"],
                    "Affection_status": m["Affection_status"],
                })

    # Aggregate summary
    srate_counts = Counter(r["srate"] for r in records if r["exists"])
    nbchan_counts = Counter(r["nbchan"] for r in records if r["exists"])
    ref_counts = Counter(r["reference"] for r in records if r["exists"])
    unit_counts = Counter(r["data_unit"] for r in records if r["exists"])
    dtype_counts = Counter(r["data_dtype"] for r in records if r["exists"])
    win_status_counts = Counter(r["window_status"] for r in records if r["exists"])
    order_exact_counts = Counter(r["exact_prefix_match_28"] for r in records if r["exists"])
    case_exact_counts = Counter(r["exact_case_prefix_match_28"] for r in records if r["exists"])
    finite_counts = Counter(r["all_finite_28"] for r in records if r["exists"])
    veog_counts = Counter(r["eog"]["VEOG"]["present"] for r in records if r["exists"])
    heog_counts = Counter(r["eog"]["HEOG"]["present"] for r in records if r["exists"])
    durations = [r["duration_s"] for r in records if r["exists"]]
    channel_orders = Counter(tuple(r["channel_names"]) for r in records if r["exists"])

    summary = {
        "total_in_group_list": len(entries),
        "group_counts": dict(Counter(e["group"] for e in entries)),
        "duplicate_ids_in_group_list": dup_ids,
        "missing_on_disk": missing_on_disk,
        "extra_on_disk": extra_on_disk,
        "parse_notes": parse_notes,
        "canonical_28_channels": CANONICAL_28_CHANNELS,
        "window_rule": args.window_rule,
        "window_ms": args.window_ms,
        "srate_counts": {str(k): v for k, v in srate_counts.items()},
        "nbchan_counts": {str(k): v for k, v in nbchan_counts.items()},
        "unique_channel_layouts": [{"count": c, "channels": list(ch)} for ch, c in channel_orders.items()],
        "exact_prefix_match_28_counts": {str(k): v for k, v in order_exact_counts.items()},
        "exact_case_prefix_match_28_counts": {str(k): v for k, v in case_exact_counts.items()},
        "reference_counts": dict(ref_counts),
        "data_unit_counts": dict(unit_counts),
        "data_dtype_counts": dict(dtype_counts),
        "all_finite_28_counts": {str(k): v for k, v in finite_counts.items()},
        "veog_present_counts": {str(k): v for k, v in veog_counts.items()},
        "heog_present_counts": {str(k): v for k, v in heog_counts.items()},
        "duration_s_min": min(durations) if durations else None,
        "duration_s_median": float(np.median(durations)) if durations else None,
        "duration_s_max": max(durations) if durations else None,
        "window_status_counts": dict(win_status_counts),
        "master_xlsx_genotype_by_group": {g: dict(c) for g, c in genotype_by_group.items()},
        "master_xlsx_diagnosis_group_by_group": {g: dict(c) for g, c in diag_by_group.items()},
        "master_xlsx_gender_by_group": {g: dict(c) for g, c in gender_by_group.items()},
        "master_xlsx_affection_by_group": {g: dict(c) for g, c in affection_by_group.items()},
        "discrepancy_count": len(discrepancies),
        "discrepancies": discrepancies,
    }

    audit_path = args.out_dir / "cohort_audit.json"
    audit_path.write_text(json.dumps({"summary": summary, "patients": records}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean study manifest (JSON + CSV)
    manifest = {
        "window_rule": args.window_rule,
        "window_ms": args.window_ms,
        "canonical_28_channels": CANONICAL_28_CHANNELS,
        "stimulus_flywire_id": "720575940624963786",
        "scale_uv": 100.0,
        "simulation_hz": 1000,
        "threshold": 0.001,
        "min_duration_ms": 5,
        "patients": [
            {
                "patient_id": r["patient_id"],
                "group": r["group"],
                "path": r["path"],
                "srate": r.get("srate"),
                "duration_s": r.get("duration_s"),
                "window_start_ms": r.get("window_start_ms"),
                "window_end_ms": r.get("window_end_ms"),
                "window_ms": r.get("window_ms"),
                "window_status": r.get("window_status"),
                "window_stats": r.get("window_stats"),
            }
            for r in records
        ],
    }
    manifest_json = args.out_dir / "manifest.json"
    manifest_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest_csv = args.out_dir / "manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "patient_id", "group", "path", "srate", "nbchan", "duration_s",
            "reference", "all_finite_28", "window_start_ms", "window_end_ms",
            "window_status", "win_rms_uv", "win_max_abs_uv", "win_max_pos_uv",
            "win_veog_rms_uv", "win_heog_rms_uv", "win_stim_triggers",
        ])
        for r in records:
            ws = r.get("window_stats") or {}
            w.writerow([
                r["patient_id"], r["group"], r["path"], r.get("srate"), r.get("nbchan"),
                r.get("duration_s"), r.get("reference"), r.get("all_finite_28"),
                r.get("window_start_ms"), r.get("window_end_ms"), r.get("window_status"),
                ws.get("rms_uv"), ws.get("max_abs_uv"), ws.get("max_pos_uv"),
                ws.get("veog_rms_uv"), ws.get("heog_rms_uv"), ws.get("stim_triggers_in_window"),
            ])

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved local audit & manifest to: {args.out_dir}")


if __name__ == "__main__":
    main()
