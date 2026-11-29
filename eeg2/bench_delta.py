"""Time a delta run, compare it with saved results, optionally profile both queue implementations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from compare_delta import compare, recordings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-results", type=Path, required=True)
    p.add_argument("--profile", action="store_true", help="Also measure GPU stages in queue and delta runs")
    p.add_argument("run_args", nargs=argparse.REMAINDER, help="Arguments for eeg2/run.py after --")
    args = p.parse_args()
    if not args.run_args or args.run_args[0] != "--":
        p.error("Pass the original EEG2 input and window arguments after --")
    options = args.run_args[1:]
    if any(arg.split("=", 1)[0] in ("--out", "--profile-queue", "--profile-silence") for arg in options):
        p.error("The benchmark manages output directories and profiling flags")
    reference = args.reference_results.resolve(strict=True)
    refs = recordings(reference)
    root = Path(tempfile.mkdtemp(prefix="delta-bench-", dir=reference.parent))
    print(f"output: {root}", flush=True)
    runs = [("delta", False)]
    if args.profile:
        runs.extend([("queue", True), ("delta", True)])
    for backend, profile in runs:
        folder = root / (backend + ("-profile" if profile else ""))
        command = [sys.executable, str(Path(__file__).with_name("run.py")), *options, "--out", str(folder)]
        if profile:
            command.append("--profile-queue")
        env = dict(os.environ, RINGS_EEG2_BACKEND=backend)
        start = time.perf_counter()
        subprocess.run(command, env=env, check=True)
        elapsed = time.perf_counter() - start
        print(f"{folder.name} wall seconds: {elapsed:.3f}", flush=True)
        actual = recordings(folder)
        if refs.keys() != actual.keys():
            raise ValueError("Reference and benchmark recording sets differ")
        for rid in sorted(refs):
            print(json.dumps(compare(refs[rid], actual[rid]), allow_nan=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Benchmark failed: {exc}")
