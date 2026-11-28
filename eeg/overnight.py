"""Plan or run a resumable queue of independent, single-participant EEGLAB recordings."""
import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from overnight_plan import discover, pilot_settings, plan_recording
from queue_engine import participant_responses, run_segment
from run_eeg import HERE, REPO, compile_java, file_hash, demo_source
from extract_montage import extract_montage
from scalp_audio import load_montage

FIELDS = ("participant_id", "status", "recordings", "selection", "source_duration_s",
          "observation_seconds", "simulation_ms", "estimated_hours", "completed_segments",
          "total_segments", "unique_roots", "channel_root_pairs", "segment_lengths_sha256",
          "source_reference_sha256", "detail", "updated_at")


def signature(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


@contextmanager
def atomic_text(path):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            yield handle
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, data):
    with atomic_text(path) as handle:
        json.dump(data, handle, indent=2, allow_nan=False, ensure_ascii=False)
        handle.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def queue_lock(out):
    """OS locks are released after a crash and do not need a stale-lock override."""
    path = out / ".queue.lock"
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Another queue is using {out}") from error
        yield


def new_row(person, n, selection):
    return dict(participant_id=person, status="planned", recordings=n, selection=selection,
                completed_segments=0, total_segments=0, detail="")


def write_status(out, rows):
    with atomic_text(out / "participants.csv") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def update(row, status, detail=""):
    row.update(status=status, detail=detail, updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def find_pilot(path):
    if path is not None:
        return path
    candidates = sorted((REPO / ".runtime").glob("pilot-*/result/recording/run.json"),
                        key=lambda item: item.stat().st_mtime_ns, reverse=True)
    for candidate in candidates:
        if (candidate.parent / "run.metrics.csv").is_file():
            return candidate.parent
    raise ValueError("No completed pilot found. Use --pilot PATH to its recording directory")


def fingerprint_matches(job):
    for item in job["stats"]:
        path, size, modified = item
        actual = Path(path).stat()
        if (actual.st_size, actual.st_mtime_ns) != (size, modified):
            raise ValueError(f"Source changed since planning: {Path(path).name}")


def plan_one(row, source, pilot, config):
    detail = plan_recording(source, config["first_seconds"])
    info = detail["info"]
    names = {name.casefold(): kind for name, kind in zip(info["source_channels"], info["channel_types"])}
    invalid = [n for n in config["channel_names"] if names.get(n.casefold()) not in ("", "eeg")]
    if invalid:
        raise ValueError("Missing or non-EEG channels: " + ", ".join(invalid))
    lengths = list(detail["segment_ms"])
    if not lengths or any(value < 1 for value in lengths):
        raise ValueError("Recording contains an interval without a simulation step")
    ms = sum(lengths)
    acquired = info.get("source_reference")
    row.update(source_duration_s=detail["source_duration_s"], observation_seconds=ms / 1000,
               simulation_ms=ms, estimated_hours=ms / 1000 * pilot["seconds_per_signal_second"] / 3600,
               total_segments=len(lengths), segment_lengths_sha256=signature(lengths),
               source_reference_sha256=signature(acquired) if acquired not in (None,"",[]) else "")
    path = Path(detail["path"])
    stats = [(item["path"], item["size"], item["mtime_ns"]) for item in detail["source_fingerprints"]]
    return dict(path=path, segments=detail["segments"], lengths=lengths, stats=stats,
                demo=demo_source(path))


def part_dir(folder, index):
    return folder / "segments" / f"{index+1:05d}"


def available_parts(folder, job, audio):
    complete = []
    for index, expected in enumerate(job["lengths"]):
        part = part_dir(folder, index)
        if not part.exists():
            continue
        files = ["run.json", "responders.csv", "run.metrics.csv", "run.responses.bin", "run.activity.bin"]
        if audio:
            files.append("scalp.wav")
        if any(not (part / name).is_file() for name in files) or read_json(part / "run.json").get("samples") != expected:
            raise ValueError(f"Incomplete or incompatible saved result at {part}; use a new --out for a fresh run")
        complete.append(index)
    return set(complete)


def check_saved(folder, job, config, row):
    job_key = signature([job["stats"], job["segments"], config])
    stamp = folder / "job.json"
    if stamp.exists() and read_json(stamp).get("key") != job_key:
        raise ValueError("Inputs or settings differ from saved work; choose a new --out")
    if folder.exists() and not stamp.exists() and any(folder.iterdir()):
        raise ValueError(f"Unrecognized participant output folder: {folder}")
    done = available_parts(folder, job, config["audio"])
    row["completed_segments"] = len(done)
    record = folder / "complete.json"
    if record.exists():
        result = read_json(record)
        if (result.get("key") != job_key or len(done) != row["total_segments"]
                or not (folder / "responders.csv").is_file()
                or file_hash(folder / "responders.csv") != result.get("responders_sha256")):
            raise ValueError("Participant result is incomplete or changed; choose a new --out")
        row.update(unique_roots=result["unique_root_count"], channel_root_pairs=result["pair_count"])
        update(row, "complete")
    return job_key, done


def process(folder, job, row, config, graph, java, publish):
    fingerprint_matches(job)
    key, done = check_saved(folder, job, config, row)
    if row["status"] == "complete":
        return
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "job.json", dict(key=key, recording=job["path"].name,
                                        demo=job["demo"], segments=job["segments"]))
    names = config["channel_names"]
    montage = None
    if config["audio"]:
        with tempfile.TemporaryDirectory(prefix="montage-", dir=folder) as tmp:
            csv_path = Path(tmp) / "montage.csv"
            extract_montage(job["path"], csv_path, channels=names, anchor=config["anchor"], relative=True)
            montage = load_montage(csv_path, config["anchor"])
            for artifact in (csv_path, csv_path.with_suffix(".json")):
                os.replace(artifact, folder / artifact.name)
    for i, (epoch, start, stop) in enumerate(job["segments"]):
        if i in done:
            continue
        update(row, "running", f"segment {i+1}/{row['total_segments']}")
        publish()
        print(f"{row['participant_id']} | {row['detail']}", flush=True)
        target = part_dir(folder, i)
        run_segment(java, graph, job["path"], montage, names, target, epoch, start, stop,
                    threads=config["threads"], threshold=config["threshold"], min_duration_ms=config["min_duration_ms"],
                    scale_uv=config["scale_uv"], stimulus=config["stimulus"], audio=config["audio"])
        if read_json(target / "run.json").get("samples") != job["lengths"][i]:
            raise ValueError("Executed step count differs from the plan")
        row["completed_segments"] += 1
        publish()
    fingerprint_matches(job)
    csv_out = folder / "responders.csv"
    result = participant_responses([part_dir(folder,i) for i in range(row["total_segments"])], names, csv_out)
    write_json(folder / "complete.json", {**result, "key": key, "demo": job["demo"],
                                         "responders_sha256": file_hash(csv_out)})
    row.update(unique_roots=result["unique_root_count"], channel_root_pairs=result["pair_count"])
    update(row, "complete")


def run(args):
    pilot = pilot_settings(find_pilot(args.pilot))
    graph = args.graph.resolve()
    graph_hash = file_hash(graph)
    if graph_hash != pilot["graph_sha256"]:
        raise ValueError("The graph differs from the pilot used for timing and simulation settings")
    settings = pilot["config"]
    if settings.get("reference") != "as_recorded":
        raise ValueError("Use an as_recorded pilot for this queue")
    data = args.data_dir.resolve()
    inventory = discover(data, top_level_only=args.top_level_only)
    wanted = args.participant.upper() if args.participant else None
    config = dict(first_seconds=args.first_seconds, channel_names=pilot["channel_names"],
                  graph_sha256=graph_hash, threads=args.threads, audio=args.audio,
                  anchor=pilot.get("anchor") or "Cz", reference="as_recorded", model="RINGS-default-float64",
                  model_sha256=file_hash(REPO / "java/RingsBenchmark.java"), engine_sha256=file_hash(HERE / "EegSimulation.java"),
                  preprocessing_sha256=file_hash(HERE / "eeg_input.py"), queue_engine_sha256=file_hash(HERE / "queue_engine.py"))
    for key in ("stimulus", "threshold", "min_duration_ms", "scale_uv"):
        config[key] = settings[key]
    if settings.get("model_sha256") != config["model_sha256"] or settings.get("engine_sha256") != config["engine_sha256"]:
        raise ValueError("The pilot and the current RINGS engine differ")
    out = args.out.resolve()
    selection = "full" if args.first_seconds is None else "first_seconds"
    out.mkdir(parents=True, exist_ok=True)
    with queue_lock(out):
        config_file = out / "queue.json"
        if config_file.exists():
            prior = read_json(config_file)
            if (prior["config"] != config or prior.get("data_dir") != str(data)
                    or prior.get("participant") != wanted
                    or prior.get("top_level_only", False) != args.top_level_only):
                raise ValueError("Existing queue has different inputs/settings; choose a new --out")
        elif any(p.name != ".queue.lock" for p in out.iterdir()):
            raise ValueError("Existing folder is not an EEG queue; choose a new --out")
        rows, jobs = [], {}
        for issue in inventory["issues"]:
            person = issue.get("participant_id") or ""
            if wanted and person != wanted:
                continue
            row = new_row(person, len(issue["paths"]), selection)
            update(row, "failed", issue["message"] + ": " + ", ".join(map(str, issue["paths"])))
            rows.append(row)
        for entry in inventory["records"]:
            person = entry["participant_id"]
            if wanted and person != wanted:
                continue
            row = new_row(person, 1, selection)
            rows.append(row)
            try:
                job = plan_one(row, entry["path"], pilot, config)
                _, job["completed"] = check_saved(out / "participants" / person, job, config, row)
                jobs[person] = job
            except (OSError, ValueError, RuntimeError) as error:
                update(row, "failed", str(error))
        if not rows:
            raise ValueError("No matching recordings in this folder")
        marks = {j["demo"] for j in jobs.values()}
        if len(marks) > 1:
            raise ValueError("This queue contains both synthetic-marked and unmarked recordings")
        rows.sort(key=lambda r: r["participant_id"])
        rate = pilot["seconds_per_signal_second"]
        remaining_ms = 0
        for row in rows:
            if row["status"] == "planned":
                job = jobs[row["participant_id"]]
                remaining_ms += sum(t for i, t in enumerate(job["lengths"]) if i not in job["completed"])
        hours = remaining_ms / 1000 * rate / 3600
        write_json(config_file, dict(schema_version=1, config=config, participant=wanted, data_dir=str(data),
                                     top_level_only=args.top_level_only,
                                     demo=next(iter(marks), False), estimated_remaining_compute_hours=hours,
                                     seconds_per_signal_second=rate, pilot=str(pilot["recording_dir"]),
                                     pilot_timings=pilot["baseline_fingerprints"], timing_notes=pilot["warnings"]))
        publish = lambda: write_status(out, rows)
        publish()
        print(f"Found {inventory['set_files']} SET files. Matched {len(jobs)} participants; unresolved/failed: {sum(r['status']=='failed' for r in rows)}. "
              f"Estimated remaining compute: {hours:.2f} h; 8 h capacity: {8*3600/rate:.1f} EEG s.\n{out/'participants.csv'}",flush=True)
        if not args.plan and any(r["status"] == "planned" for r in rows):
            with tempfile.TemporaryDirectory(prefix="rings-night-java-") as classes:
                java = compile_java(classes)
                for row in rows:
                    if row["status"] != "planned":
                        continue
                    try:
                        process(out/"participants"/row["participant_id"],jobs[row["participant_id"]],row,config,graph,java,publish)
                    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
                        update(row, "failed", str(error))
                        print(f"{row['participant_id']} failed: {error}",file=sys.stderr,flush=True)
                    publish()
        return int(any(r["status"] == "failed" for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--top-level-only", action="store_true",
                        help="Use only SET files directly in --data-dir, skipping all subdirectories")
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, help="Pilot recording/result directory; default is latest completed local pilot")
    parser.add_argument("--participant", help="Process only this participant prefix")
    parser.add_argument("--plan", action="store_true", help="Estimate time and save the participant inventory without simulation")
    parser.add_argument("--first-seconds", type=float, help="Use this many seconds from the start of each recording")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--audio", action="store_true", help="Render a separate WAV per continuous segment")
    args = parser.parse_args()
    if not 1 <= args.threads <= 1024 or args.first_seconds is not None and not (math.isfinite(args.first_seconds) and args.first_seconds > 0):
        parser.error("Invalid thread count or duration")
    try:
        sys.exit(run(args))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Queue: {error}\n")


if __name__ == "__main__":
    main()
