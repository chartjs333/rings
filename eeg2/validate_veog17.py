"""Check a frozen panel of FlyWire responders on new, amplitude-matched A/B recordings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from eog_control import OBSERVATION_MS, PAIRS, WARMUP_MS
from eog_window_engine import run_window
from eog_window_report import candidate_hits, candidate_set
from match_eog_pairs import match_records
from validation_inputs import validation_pairs
from validation_report import write_validation_reports

HERE = Path(__file__).resolve().parent
MAX_RATIO = 1.10
SEED = 1701
SOURCE_SECONDS = 900
PANEL_SHA256 = "036a8ce66fad46bdeb5098332f8c2bfef0ca0fdd2eab14543ce59a4d21161f6d"


def frozen_candidates(night, graph, plan):
    lines = (HERE / "veog17.txt").read_text(encoding="ascii").splitlines()
    digest = hashlib.sha256(("\n".join(lines) + "\n").encode("ascii")).hexdigest()
    if digest != PANEL_SHA256:
        raise ValueError("Frozen panel checksum mismatch")
    indices, roots = candidate_set(night, graph, plan)
    by_root = {str(int(root)): index for root, index in zip(roots, indices)}
    if any(root not in by_root for root in lines):
        raise ValueError("Frozen IDs do not belong to the specified discovery maps and graph")
    return np.array([by_root[root] for root in lines]), np.asarray(lines, dtype=np.uint64)


def choose_groups(data):
    path = data / "participant_groups.csv"
    if path.is_file():
        return path
    print("Select participant_groups.csv, or restart with --groups FILE", flush=True)
    try:
        from tkinter import Tk, filedialog
        app = Tk()
    except Exception as exc:
        raise ValueError("Specify --groups with the path to the participant group table") from exc
    try:
        app.withdraw()
        name = filedialog.askopenfilename(parent=app, initialdir=str(data),
                                          title="Select the participant group table",
                                          filetypes=[("Group table", "*.csv *.tsv"), ("All files", "*.*")])
    finally:
        app.destroy()
    if not name:
        raise ValueError("No group table selected")
    return Path(name)


def save_rows(path, rows, base):
    fields = list(dict.fromkeys([*base, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def execute(args):
    night = args.night.resolve(strict=True)
    graph = args.graph.resolve(strict=True)
    plan = json.loads((night / "plan.json").read_text(encoding="utf-8-sig"))
    if plan.get("backend") != "queue/maps-only":
        raise ValueError("Expected a completed maps-only discovery run")
    indices, roots = frozen_candidates(night, graph, plan)
    data, groups = None, None
    if args.manifest is None:
        data = args.data_dir
        if data is None:
            folders = {Path(r["path"]).parent for r in plan["records"]}
            if len(folders) != 1:
                raise ValueError("Specify --data-dir containing the validation SET files")
            data = folders.pop()
        data = data.resolve(strict=True)
        groups = args.groups if args.groups is not None else choose_groups(data)
    elif args.data_dir is not None:
        raise ValueError("--manifest resolves its own SET paths; use --data-dir with --groups")
    pairs = validation_pairs(plan, manifest=args.manifest, groups=groups, data_dir=data, pairs=args.pairs,
                             first_seconds=SOURCE_SECONDS, seed=SEED)
    cohorts = {r["group"]: r["source_group_label"] for r in pairs[0]}
    out = Path(tempfile.mkdtemp(prefix="veog17-validation-", dir=night))
    print(f"Output: {out}", flush=True)
    selections, selected, unmatched = [], [], []
    for i, (a, b) in enumerate(pairs, 1):
        print(f"Matching pair {i}: {a['participant_id']} (pilot A, CSV {cohorts['A']}), "
              f"{b['participant_id']} (pilot B, CSV {cohorts['B']})", flush=True)
        wa, wb, skipped = match_records(a, b, strata=PAIRS, seconds=2, max_ratio=MAX_RATIO)
        selections.append(((a, wa), (b, wb)))
        for r, windows in ((a, wa), (b, wb)):
            for w in windows:
                selected.append(dict(pair_id=i, participant_id=r["participant_id"], group=r["group"],
                                     source_group_label=r["source_group_label"],
                                     stratum=w["pair"], **{k:v for k,v in w.items() if k != "pair"}))
        unmatched.extend(dict(pair_id=i, participant_a=a["participant_id"], participant_b=b["participant_id"], **x)
                         for x in skipped)
        print(f"Matched strata: {len(wa)//2}/{PAIRS}", flush=True)
    table = args.manifest if args.manifest is not None else groups
    code_paths = [HERE / name for name in ("validate_veog17.py", "validation_inputs.py", "match_eog_pairs.py",
                  "validation_report.py", "eog_windows.py", "check_eog.py", "eog_control.py", "eog_window_engine.py",
                  "eog_window_report.py", "engine.py", "maps.cu", "matrix.cu")]
    code_paths.extend(HERE.parent / "eeg" / name for name in ("eeg_input.py", "overnight_plan.py"))
    protocol = dict(frozen_root_ids=[str(int(v)) for v in roots], panel_sha256=PANEL_SHA256, seed=SEED,
                    discovery_plan_sha256=hashlib.sha256((night/"plan.json").read_bytes()).hexdigest(),
                    code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
                    graph_sha256=plan["graph_sha256"], group_table_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
                    pilot_role_to_csv_cohort=cohorts, selected_participant_pairs=pairs,
                    planned_strata_per_pair=PAIRS, seconds_per_recording=SOURCE_SECONDS,
                    max_veog_amplitude_ratio=MAX_RATIO, warmup_ms=WARMUP_MS, scored_ms=OBSERVATION_MS,
                    stimulus=plan["stimulus"], threshold=plan["threshold"], minimum_ms=plan["minimum_ms"],
                    scale_uv=plan["scale_uv"], reference=plan["reference"], channels=plan["channels"])
    (out/"protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    save_rows(out/"selected_windows.csv", selected, ("pair_id","participant_id","group","stratum","condition"))
    save_rows(out/"unmatched.csv", unmatched, ("pair_id","stratum","reason"))
    if not selected:
        print("No amplitude-matched strata. See unmatched.csv. No GPU runs.")
        return
    observations = []
    for i, pair in enumerate(selections, 1):
        for r, windows in pair:
            if not windows:
                continue
            with tempfile.TemporaryDirectory(dir=out, prefix=".work-") as work:
                prepared = {}
                for w in windows:
                    print(f"{len(observations)+1}/{len(selected)} {r['participant_id']} {w['condition']}, "
                          f"stratum {w['pair']}", flush=True)
                    flags = run_window(r, w, plan["channels"], graph, Path(work), stimulus=plan["stimulus"],
                                       threshold=plan["threshold"], minimum_ms=plan["minimum_ms"], scale_uv=plan["scale_uv"],
                                       reference=plan["reference"], warmup_ms=WARMUP_MS,
                                       observation_ms=OBSERVATION_MS, prepared_drives=prepared)
                    observations.append((i, r["participant_id"], r["group"], w["pair"], w["condition"],
                                         *candidate_hits(flags, indices, plan["channels"])))
        # Leave readable results for every fully processed pair even if a later recording fails.
        write_validation_reports(out, roots, observations, cohort_labels=cohorts)
    print(f"Done: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--night", type=Path, required=True, help="Original paired night-15m output")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3, help="Number of new participants per group (default 3)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--groups", type=Path, help="Participant group table")
    group.add_argument("--manifest", type=Path, help="Participant group table with explicit SET paths")
    parser.add_argument("--data-dir", type=Path, help="Directory of SET files for --groups")
    try:
        execute(parser.parse_args())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")


if __name__ == "__main__":
    main()
