"""Check whether threshold-only reports admit a smaller exact dependency graph."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--graph", required=True, type=Path)
parser.add_argument("--results", required=True, type=Path)
args = parser.parse_args()
paths = sorted(args.results.glob("*/run.json"))
if not paths:
    parser.error("No recording run.json in the specified results")
with args.graph.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
stimuli, thresholds, maxima = set(), [], []
for path in paths:
    run = json.loads(path.read_text(encoding="utf-8"))
    if run["graph_sha256"] != digest:
        parser.error(f"Graph hash differs from {path}")
    stimuli.add(str(run["config"]["stimulus"]))
    thresholds.append(float(run["config"]["threshold"]))
    maxima.append(float(run["preprocessing"]["drive_max"]))
if len(stimuli) != 1:
    parser.error("Expected one shared stimulus")
bound = max(0.0, max(maxima))
threshold = min(thresholds)
print(f"recordings: {len(paths)}, drive bound: {bound}, threshold: {threshold}", flush=True)
subprocess.run(["java", str(Path(__file__).with_name("ResponseCore.java")),
                str(args.graph), stimuli.pop(), repr(bound), repr(threshold)], check=True)
