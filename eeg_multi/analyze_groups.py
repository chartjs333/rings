#!/usr/bin/env python3
"""Patient-level Wildtype vs Heterozygous statistical analysis & confounder audit.

Unit of statistical analysis is the patient (never individual neurons or milliseconds).
Accounts for unequal group sizes (e.g. 57 vs 36), computes per-(FlyWire ID, channel)
responder counts, proportions, 95% Wilson & Newcombe-Wilson confidence intervals,
two-sided Fisher's exact p-values, Benjamini-Hochberg FDR q-values, 3D FlyWire
coordinates, upper-bound summaries, and confounder checks (EEG amplitude, VEOG/HEOG
artifacts, and recording conditions).

Note: FlyWire neuron responses are an abstract nonlinear connectome projection of scalp
EEG and must NOT be interpreted as direct localization of human brain activity.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import struct

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

Z95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> tuple[float, float]:
    """95% Newcombe-Wilson CI for p1 - p2 (group1 - group2)."""
    l1, u1 = wilson_ci(k1, n1, z)
    l2, u2 = wilson_ci(k2, n2, z)
    p1 = k1 / n1 if n1 > 0 else 0.0
    p2 = k2 / n2 if n2 > 0 else 0.0
    diff = p1 - p2
    lo = diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return max(-1.0, lo), min(1.0, hi)


def bh_fdr(pvals: np.ndarray, total_tests: int | None = None) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    if m == 0:
        return np.array([], dtype=np.float64)
    M = int(total_tests) if total_tests is not None else m
    order = np.argsort(pvals, kind="mergesort")
    ranked = pvals[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * M / (i + 1)
        if val < prev:
            prev = val
        q[i] = min(1.0, prev)
    out = np.empty(m, dtype=np.float64)
    out[order] = q
    return out


def read_graph_ids(graph_path: Path) -> np.ndarray:
    with graph_path.open("rb") as f:
        magic, n, _ = struct.unpack("<8sQQ", f.read(24))
        if magic != b"RINGSCSR":
            raise ValueError("Invalid RINGSCSR graph")
        return np.fromfile(f, "<u8", n)


def load_coordinates(coords_path: Path | None) -> dict[int, tuple[float, float, float]]:
    if coords_path is None or not coords_path.is_file():
        return {}
    out: dict[int, tuple[float, float, float]] = {}
    with coords_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[int(row["root_id"])] = (float(row["x_um"]), float(row["y_um"]), float(row["z_um"]))
    return out


def read_ringsegr(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    magic, n, ch, _scored, _min_dur, _thresh = struct.unpack("<8sIIIId", raw[:32])
    if magic != b"RINGSEGR":
        raise ValueError(f"Bad RINGSEGR file: {path}")
    return np.frombuffer(raw[32:], dtype=np.uint8).reshape((ch, n)).copy()


def group_mw_summary(wt_vals: list[float], het_vals: list[float]) -> dict:
    a = np.asarray([v for v in wt_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    b = np.asarray([v for v in het_vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return {"n_wt": int(len(a)), "n_het": int(len(b)), "p_value": None}
    stat, p = mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_wt": int(len(a)),
        "n_het": int(len(b)),
        "wt_median": float(np.median(a)),
        "wt_iqr": [float(np.percentile(a, 25)), float(np.percentile(a, 75))],
        "wt_mean": float(np.mean(a)),
        "het_median": float(np.median(b)),
        "het_iqr": [float(np.percentile(b, 25)), float(np.percentile(b, 75))],
        "het_mean": float(np.mean(b)),
        "mann_whitney_u": float(stat),
        "p_value": float(p),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Patient-level Wildtype vs Heterozygous RINGS statistical analysis")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--coordinates", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--group-a", default="Wildtype")
    ap.add_argument("--group-b", default="Heterozygous")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    channels = manifest.get("canonical_28_channels", [f"Ch{i}" for i in range(28)])
    fw_ids = read_graph_ids(args.graph)
    n_nodes = len(fw_ids)
    coords = load_coordinates(args.coordinates)

    wt_counts = np.zeros((28, n_nodes), dtype=np.int32)
    het_counts = np.zeros((28, n_nodes), dtype=np.int32)
    wt_n = 0
    het_n = 0

    patient_rows = []
    missing_results = []
    ch_wt_resp_totals = [[] for _ in range(28)]
    ch_het_resp_totals = [[] for _ in range(28)]
    ch_wt_cand_totals = [[] for _ in range(28)]
    ch_het_cand_totals = [[] for _ in range(28)]
    ch_wt_maxdrv = [[] for _ in range(28)]
    ch_het_maxdrv = [[] for _ in range(28)]

    for p in manifest["patients"]:
        pid = p["patient_id"]
        grp = p["group"]
        map_f = args.results_dir / f"{pid}.responses.bin"
        sum_f = args.results_dir / f"{pid}.summary.json"
        if not (map_f.is_file() and sum_f.is_file()):
            missing_results.append(pid)
            continue
        rmap = read_ringsegr(map_f)
        summ = json.loads(sum_f.read_text(encoding="utf-8"))
        if grp == args.group_a:
            wt_counts += rmap
            wt_n += 1
        elif grp == args.group_b:
            het_counts += rmap
            het_n += 1
        else:
            continue

        ws = p.get("window_stats") or {}
        resps = summ.get("responders", [])
        first_vals = [r["first_ms"] for r in resps if r.get("first_ms", -1) >= 0]
        ep_vals = [r["episodes"] for r in resps if r.get("episodes", -1) >= 0]
        dur_vals = [r["duration_ms"] for r in resps if r.get("duration_ms", -1) >= 0]
        amp_vals = [r["max_amp"] for r in resps if r.get("max_amp", -1) >= 0]

        for c in range(28):
            ch_info = summ["channels"][c]
            if grp == args.group_a:
                ch_wt_resp_totals[c].append(int(ch_info["actual_responders"]))
                ch_wt_cand_totals[c].append(int(ch_info["potential_candidates"]))
                ch_wt_maxdrv[c].append(float(ch_info["max_pos_drive"]))
            else:
                ch_het_resp_totals[c].append(int(ch_info["actual_responders"]))
                ch_het_cand_totals[c].append(int(ch_info["potential_candidates"]))
                ch_het_maxdrv[c].append(float(ch_info["max_pos_drive"]))

        patient_rows.append({
            "patient_id": pid,
            "group": grp,
            "window_start_ms": p.get("window_start_ms"),
            "window_end_ms": p.get("window_end_ms"),
            "duration_s": p.get("duration_s"),
            "rms_uv": ws.get("rms_uv"),
            "max_abs_uv": ws.get("max_abs_uv"),
            "max_pos_uv": ws.get("max_pos_uv"),
            "veog_rms_uv": ws.get("veog_rms_uv"),
            "veog_max_abs_uv": ws.get("veog_max_abs_uv"),
            "heog_rms_uv": ws.get("heog_rms_uv"),
            "heog_max_abs_uv": ws.get("heog_max_abs_uv"),
            "stim_triggers_in_window": ws.get("stim_triggers_in_window"),
            "patient_max_pos_drive": summ.get("patient_max_pos_drive"),
            "all_channels_bound_verified": summ.get("all_channels_bound_verified"),
            "union_potential_candidates": summ.get("union_potential_candidates"),
            "total_responders_28ch": int(rmap.sum()),
            "unique_responder_neurons": int((rmap.sum(axis=0) > 0).sum()),
            "median_first_ms": float(np.median(first_vals)) if first_vals else None,
            "mean_episodes": float(np.mean(ep_vals)) if ep_vals else None,
            "mean_duration_ms": float(np.mean(dur_vals)) if dur_vals else None,
            "max_responder_amp": float(max(amp_vals)) if amp_vals else 0.0,
            "compute_seconds": summ.get("compute_seconds"),
        })

    if wt_n == 0 or het_n == 0:
        raise RuntimeError(f"Need patients in both groups; got {args.group_a}={wt_n}, {args.group_b}={het_n}")

    # Save comparative raw count arrays locally (28 x 138639) for reproducibility
    np.savez_compressed(
        args.out_dir / "group_response_counts.npz",
        wt_counts=wt_counts, het_counts=het_counts,
        wt_n=np.int32(wt_n), het_n=np.int32(het_n),
        flywire_ids=fw_ids,
    )

    # Identify every (channel, node) with at least 1 responder in either group
    active_ch, active_node = np.nonzero((wt_counts + het_counts) > 0)
    n_active_pairs = len(active_ch)
    total_possible_pairs = 28 * n_nodes

    # Cache Fisher exact p-values by (wt_k, het_k) pair! (Huge speedup: only <= 58*37 = 2146 unique 2x2 tables!)
    fisher_cache: dict[tuple[int, int], float] = {}
    pvals = np.empty(n_active_pairs, dtype=np.float64)
    for idx in range(n_active_pairs):
        c = int(active_ch[idx])
        n = int(active_node[idx])
        k1 = int(wt_counts[c, n])
        k2 = int(het_counts[c, n])
        key = (k1, k2)
        pv = fisher_cache.get(key)
        if pv is None:
            _, pv = fisher_exact([[k2, het_n - k2], [k1, wt_n - k1]], alternative="two-sided")
            fisher_cache[key] = float(pv)
        pvals[idx] = pv

    q_active = bh_fdr(pvals, total_tests=n_active_pairs)
    q_global = bh_fdr(pvals, total_tests=total_possible_pairs)

    # Build full active-pair table sorted by (p_value, -abs(diff_prop))
    records = []
    for idx in range(n_active_pairs):
        c = int(active_ch[idx])
        n = int(active_node[idx])
        k1 = int(wt_counts[c, n])
        k2 = int(het_counts[c, n])
        p1 = k1 / wt_n
        p2 = k2 / het_n
        diff = p2 - p1  # Heterozygous - Wildtype
        w_lo, w_hi = wilson_ci(k1, wt_n)
        h_lo, h_hi = wilson_ci(k2, het_n)
        d_lo, d_hi = newcombe_diff_ci(k2, het_n, k1, wt_n)
        fw = int(fw_ids[n])
        xyz = coords.get(fw)
        records.append({
            "channel_index": c,
            "channel": channels[c],
            "node_index": n,
            "flywire_id": fw,
            "wt_count": k1,
            "wt_n": wt_n,
            "wt_prop": p1,
            "wt_ci_lo": w_lo,
            "wt_ci_hi": w_hi,
            "het_count": k2,
            "het_n": het_n,
            "het_prop": p2,
            "het_ci_lo": h_lo,
            "het_ci_hi": h_hi,
            "diff_het_minus_wt": diff,
            "diff_ci_lo": d_lo,
            "diff_ci_hi": d_hi,
            "fisher_p": float(pvals[idx]),
            "fdr_q_active": float(q_active[idx]),
            "fdr_q_all_3881892": float(q_global[idx]),
            "x_um": xyz[0] if xyz else None,
            "y_um": xyz[1] if xyz else None,
            "z_um": xyz[2] if xyz else None,
        })

    records.sort(key=lambda r: (r["fisher_p"], -abs(r["diff_het_minus_wt"]), r["channel_index"], r["flywire_id"]))

    # Write full active-pair statistical table CSV
    full_csv = args.out_dir / "all_active_pairs_stats.csv"
    fieldnames = [
        "channel_index", "channel", "flywire_id",
        "wt_count", "wt_n", "wt_prop", "wt_ci_lo", "wt_ci_hi",
        "het_count", "het_n", "het_prop", "het_ci_lo", "het_ci_hi",
        "diff_het_minus_wt", "diff_ci_lo", "diff_ci_hi",
        "fisher_p", "fdr_q_active", "fdr_q_all_3881892",
        "x_um", "y_um", "z_um",
    ]
    with full_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)

    # Also write top 200 CSV for quick review
    top_csv = args.out_dir / "top200_group_differences.csv"
    with top_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(records[:200])

    # Per-channel comparative summary (patient-level Mann-Whitney U + BH FDR across 28 channels)
    ch_summaries = []
    ch_p_resp = []
    ch_p_drv = []
    for c in range(28):
        mw_r = group_mw_summary(ch_wt_resp_totals[c], ch_het_resp_totals[c])
        mw_c = group_mw_summary(ch_wt_cand_totals[c], ch_het_cand_totals[c])
        mw_d = group_mw_summary(ch_wt_maxdrv[c], ch_het_maxdrv[c])
        ch_p_resp.append(mw_r["p_value"] if mw_r["p_value"] is not None else 1.0)
        ch_p_drv.append(mw_d["p_value"] if mw_d["p_value"] is not None else 1.0)
        ch_active = int(((wt_counts[c] + het_counts[c]) > 0).sum())
        ch_summaries.append({
            "channel_index": c,
            "channel": channels[c],
            "active_neurons_any_patient": ch_active,
            "wt_median_responders": mw_r["wt_median"],
            "het_median_responders": mw_r["het_median"],
            "wt_mean_responders": mw_r["wt_mean"],
            "het_mean_responders": mw_r["het_mean"],
            "responders_mw_p": mw_r["p_value"],
            "wt_median_candidates": mw_c["wt_median"],
            "het_median_candidates": mw_c["het_median"],
            "wt_median_max_drive": mw_d["wt_median"],
            "het_median_max_drive": mw_d["het_median"],
            "max_drive_mw_p": mw_d["p_value"],
        })
    q_ch_resp = bh_fdr(np.asarray(ch_p_resp))
    q_ch_drv = bh_fdr(np.asarray(ch_p_drv))
    for c in range(28):
        ch_summaries[c]["responders_fdr_q"] = float(q_ch_resp[c])
        ch_summaries[c]["max_drive_fdr_q"] = float(q_ch_drv[c])

    ch_csv = args.out_dir / "channel_summary.csv"
    with ch_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ch_summaries[0].keys()))
        w.writeheader()
        w.writerows(ch_summaries)

    # Confounder analysis (patient-level Wildtype vs Heterozygous + Spearman correlation with responder counts)
    wt_rows = [r for r in patient_rows if r["group"] == args.group_a]
    het_rows = [r for r in patient_rows if r["group"] == args.group_b]
    confounder_keys = [
        "rms_uv", "max_abs_uv", "max_pos_uv", "patient_max_pos_drive",
        "veog_rms_uv", "veog_max_abs_uv", "heog_rms_uv", "heog_max_abs_uv",
        "window_start_ms", "duration_s", "stim_triggers_in_window",
        "union_potential_candidates", "total_responders_28ch", "unique_responder_neurons",
        "median_first_ms", "mean_episodes", "mean_duration_ms", "max_responder_amp",
    ]
    confounders = {}
    all_tot_resp = np.asarray([r["total_responders_28ch"] for r in patient_rows], dtype=np.float64)
    for k in confounder_keys:
        entry = group_mw_summary([r[k] for r in wt_rows], [r[k] for r in het_rows])
        vals = [r[k] for r in patient_rows]
        mask = [v is not None and math.isfinite(float(v)) for v in vals]
        if sum(mask) >= 5:
            x = np.asarray([float(vals[i]) for i in range(len(vals)) if mask[i]])
            y = all_tot_resp[mask]
            if np.std(x) > 0 and np.std(y) > 0:
                rho, sp_p = spearmanr(x, y)
                entry["spearman_rho_with_total_responders"] = float(rho)
                entry["spearman_p"] = float(sp_p)
        confounders[k] = entry

    # Save patient-level summary CSV (strictly local!)
    pat_csv = args.out_dir / "patient_level_summary.csv"
    with pat_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(patient_rows[0].keys()))
        w.writeheader()
        w.writerows(patient_rows)

    n_p05 = int((pvals < 0.05).sum())
    n_p01 = int((pvals < 0.01).sum())
    n_q_act_05 = int((q_active < 0.05).sum())
    n_q_act_10 = int((q_active < 0.10).sum())
    n_q_glob_05 = int((q_global < 0.05).sum())

    summary = {
        "group_a": args.group_a,
        "group_b": args.group_b,
        "n_wt": wt_n,
        "n_het": het_n,
        "missing_results": missing_results,
        "total_possible_pairs": total_possible_pairs,
        "active_pairs_tested": n_active_pairs,
        "pairs_fisher_p_lt_0_05": n_p05,
        "pairs_fisher_p_lt_0_01": n_p01,
        "pairs_fdr_active_q_lt_0_05": n_q_act_05,
        "pairs_fdr_active_q_lt_0_10": n_q_act_10,
        "pairs_fdr_global_q_lt_0_05": n_q_glob_05,
        "min_fisher_p": float(pvals.min()) if n_active_pairs > 0 else None,
        "min_fdr_q_active": float(q_active.min()) if n_active_pairs > 0 else None,
        "min_fdr_q_global": float(q_global.min()) if n_active_pairs > 0 else None,
        "top20_pairs": records[:20],
        "channel_summary": ch_summaries,
        "confounder_analysis": confounders,
        "scientific_caveat": (
            "FlyWire v783 responses are an abstract nonlinear connectome projection of human scalp EEG. "
            "Statistically significant differences (if any) must not be interpreted as direct spatial "
            "localization of human brain activity and must be evaluated alongside EEG amplitude and EOG confounders."
        ),
    }
    out_json = args.out_dir / "group_comparison_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "n_wt": wt_n, "n_het": het_n, "missing": len(missing_results),
        "active_pairs": n_active_pairs, "p<0.05": n_p05, "p<0.01": n_p01,
        "q_active<0.05": n_q_act_05, "q_active<0.10": n_q_act_10, "q_global<0.05": n_q_glob_05,
        "min_p": summary["min_fisher_p"], "min_q_active": summary["min_fdr_q_active"],
        "out_dir": str(args.out_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
