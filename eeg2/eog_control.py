"""Compare paired VEOG-peak and EOG-quiet windows from a completed night_maps run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from eog_window_engine import run_window
from eog_window_report import candidate_hits, candidate_set, write_reports
from eog_windows import select_windows


PAIRS = 5
WARMUP_MS = 500
OBSERVATION_MS = 1000


def execute(night, graph):
    plan_path = night / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    if plan.get("backend") != "queue/maps-only":
        raise ValueError("Expected the original maps-only night plan")
    records = sorted(plan["records"], key=lambda r: r["group"])
    if [r["group"] for r in records] != ["A", "B"]:
        raise ValueError("Expected one recording per group in the original night plan")

    print("Checking graph and candidate maps...", flush=True)
    indices, roots = candidate_set(night, graph, plan)
    if not len(roots):
        raise ValueError("No B-only responders in these reference maps")
    print(f"Original B-only candidate neurons: {len(roots)}", flush=True)

    selections = []
    for record in records:
        print(f"Selecting paired windows from EOG: {record['recording_id']}", flush=True)
        windows = select_windows(record, pairs=PAIRS, seconds=2.0)
        selections.append(windows)
    out = Path(tempfile.mkdtemp(prefix="eog-control-", dir=night))
    print(f"Output: {out}", flush=True)
    selected = [dict(recording=r["recording_id"], group=r["group"], **w)
                for r, windows in zip(records, selections) for w in windows]
    with (out / "selected_windows.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=selected[0].keys())
        writer.writeheader()
        writer.writerows(selected)
    here = Path(__file__).resolve().parent
    sources = [here / name for name in ("eog_control.py", "eog_windows.py", "check_eog.py", "eog_window_engine.py",
                                        "eog_window_report.py", "engine.py", "maps.cu", "matrix.cu")]
    sources.append(here.parent / "eeg/eeg_input.py")
    provenance = dict(code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                      original_plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                      graph_sha256=plan["graph_sha256"], original_candidates=len(roots),
                      pairs_per_recording=PAIRS, selection_window_ms=2000, warmup_ms=WARMUP_MS,
                      scored_ms=OBSERVATION_MS, initial_state="zero at start of each window",
                      scale_uv=plan["scale_uv"], reference=plan["reference"], threshold=plan["threshold"],
                      minimum_ms=plan["minimum_ms"], stimulus=plan["stimulus"])
    (out / "control.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    results = []
    for record, windows in zip(records, selections):
        with tempfile.TemporaryDirectory(dir=out, prefix=".work-") as directory:
            prepared = {}
            for w in windows:
                print(f"{len(results)+1}/{len(selected)} {record['recording_id']}: {w['condition']}, pair {w['pair']}",
                      flush=True)
                flags = run_window(record, w, plan["channels"], graph, Path(directory),
                                   stimulus=plan["stimulus"], threshold=plan["threshold"], minimum_ms=plan["minimum_ms"],
                                   scale_uv=plan["scale_uv"], reference=plan["reference"], warmup_ms=WARMUP_MS,
                                   observation_ms=OBSERVATION_MS, prepared_drives=prepared)
                all_channels, frontal = candidate_hits(flags, indices, plan["channels"])
                results.append((record["recording_id"], record["group"], w["condition"], w["pair"],
                                all_channels, frontal))
    write_reports(out, roots, results)
    print(f"Done: {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--night", type=Path, required=True, help="Completed night_maps output folder")
    p.add_argument("--graph", type=Path, required=True, help="Original RINGSCSR graph")
    args = p.parse_args()
    try:
        execute(args.night.resolve(), args.graph.resolve(strict=True))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        p.exit(1, f"EOG control failed: {error}\n")


if __name__ == "__main__":
    main()
