#!/usr/bin/env python3
"""Run independent 28-channel EEG stimulations through the Java RINGS network."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import subprocess
import tempfile

from eeg_input import normalize_event_code, prepare_drive
from group_response import analyze
from scalp_audio import load_montage, render_wav, write_mapping_csv

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESERVED = {"groups", "electrode_mapping.csv", "summary.json", "con", "prn", "aux", "nul",
            *(f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10))}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def describe_triggers(path, event_code):
    """Read the local sectioned trigger dictionary. Event times come from EEG.event."""
    if path is None:
        return None
    entries = {}
    section = None
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if not line.startswith("#") and "=" not in line:
            section = line.rstrip(":").strip()
            continue
        match = re.fullmatch(r"#?\s*([+-]?\d+)\s*=\s*(.+)", line)
        if match is None or not section:
            raise ValueError(f"Invalid trigger dictionary entry at line {number}")
        code = normalize_event_code(match[1])
        if code in entries:
            raise ValueError(f"Repeated code {code} in trigger dictionary")
        entries[code] = dict(code=code, section=section, description=match[2].strip())
    if not entries:
        raise ValueError("No trigger codes in the supplied dictionary")
    wanted = None if event_code is None else normalize_event_code(event_code)
    if wanted is not None and wanted not in entries:
        raise ValueError(f"Event code {wanted} is absent from the trigger dictionary")
    return dict(sha256=file_hash(path), codes=len(entries), selected=entries.get(wanted))


def demo_source(path):
    return any((directory / ".rings-eeg-synthetic").is_file() for directory in path.parents)


def identifier(text):
    return (isinstance(text, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", text)
            and not text.endswith(".") and text.casefold() not in RESERVED
            and text.split(".")[0].casefold() not in RESERVED)


def recordings(args):
    if args.recording:
        return [dict(participant_id="single", recording_id="recording", group="", split="discovery",
                     path=args.recording.resolve())]
    rows = []
    seen = set()
    people = {}
    used_paths = set()
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"participant_id", "recording_id", "group", "path"}
        if not required.issubset(reader.fieldnames or []) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Manifest needs unique columns participant_id,recording_id,group,path[,split]")
        for raw in reader:
            row = {k: (raw.get(k) or "").strip() for k in required}
            if not row["path"]:
                raise ValueError("A recording path is missing in manifest")
            row["path"] = (args.manifest.resolve().parent / row["path"]).resolve()
            row["split"] = (raw.get("split") or "discovery").strip()
            if row["group"] not in ("A", "B") or row["split"] not in ("discovery", "validation"):
                raise ValueError("Expected group A/B and split discovery/validation")
            if not all(identifier(row[k]) for k in ("participant_id", "recording_id")):
                raise ValueError("Use simple pseudonymous participant and recording IDs")
            rid, pid = row["recording_id"].casefold(), row["participant_id"].casefold()
            if rid in seen or row["path"] in used_paths:
                raise ValueError("Duplicate recording ID or reused recording file in manifest")
            key = (row["participant_id"], row["group"], row["split"])
            if people.setdefault(pid, key) != key:
                raise ValueError("A participant belongs to more than one group/split or has inconsistent casing")
            seen.add(rid); used_paths.add(row["path"]); rows.append(row)
    if not rows or {r["group"] for r in rows if r["split"] == "discovery"} != {"A","B"}:
        raise ValueError("Manifest needs a discovery participant in both groups; for one file use --recording")
    held = {row["group"] for row in rows if row["split"] == "validation"}
    if held and held != {"A","B"}:
        raise ValueError("Validation requires participants in both groups")
    return rows


def compile_java(where):
    java, javac = shutil.which("java"), shutil.which("javac")
    if not java:
        raise ValueError("JDK 21+ is required: put java and javac on PATH")
    compiler = [javac,"--release","21"] if javac else [java,"-m","jdk.compiler/com.sun.tools.javac.Main"]
    subprocess.run([*compiler,"-encoding","UTF-8","-d",str(where),
                    str(REPO / "java/RingsBenchmark.java"), str(HERE / "EegSimulation.java")], check=True)
    return [java,"-Xmx2g","-XX:-UseFMA","-cp",str(where),"EegSimulation"]


def prepare_montage(args, out):
    """Resolve the 28 channels and retain an extracted montage with the results."""
    if args.montage:
        if args.channels:
            raise ValueError("--channels selects electrodes during extraction; the supplied --montage already specifies them")
        montage = load_montage(args.montage, args.anchor)
        digest = file_hash(args.montage)
        out.mkdir(parents=True, exist_ok=False)
        return montage, digest

    if not args.recording or args.recording.suffix.lower() != ".set":
        raise ValueError("Supply --montage for manifests and recordings other than a single EEGLAB .set")

    from extract_montage import extract_montage
    with tempfile.TemporaryDirectory(prefix="rings-eeg-montage-") as tmp:
        source = Path(tmp) / "montage.csv"
        metadata = extract_montage(args.recording, source, channels=args.channels, anchor=args.anchor, relative=True)
        montage = load_montage(source, args.anchor)
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source, out / "montage.csv")
        shutil.copyfile(source.with_suffix(".json"), out / "montage.json")
        return montage, metadata["csv_sha256"]


def run(args, matrix_engine=None):
    maps_only = bool(matrix_engine and getattr(args, "maps_only", False))
    backend = os.environ.get("RINGS_EEG2_BACKEND", "queue" if maps_only else "ordered")
    if maps_only:
        if backend != "queue":
            raise ValueError("--maps-only requires RINGS_EEG2_BACKEND=queue or an unset backend")
        if (args.audio or args.trace_ids or args.responders_csv or args.record_amplitudes
                or args.profile_silence or args.profile_queue):
            raise ValueError("--maps-only produces response flags only; omit audio, trace, "
                             "responders CSV, amplitude and profiling options")
    if not math.isfinite(args.scale_uv) or args.scale_uv <= 0 or not math.isfinite(args.threshold) or args.threshold < 0:
        raise ValueError("Invalid input scale or response threshold")
    if not 1 <= args.threads <= 1024 or args.min_duration_ms < 1:
        raise ValueError("Invalid thread count or response duration")
    if not 0 < args.carrier_hz < 20000 or not 0 <= args.spread_cents <= 50:
        raise ValueError("Invalid carrier or detuning range")
    if args.event_occurrence < 1 or (args.window_ms is not None and args.window_ms < args.min_duration_ms):
        raise ValueError("Invalid event occurrence or window shorter than the response criterion")
    if matrix_engine and getattr(args, "profile_queue", False) and backend not in ("queue", "delta"):
        raise ValueError("--profile-queue requires queue or delta backend")
    rows = recordings(args)
    for r in rows:
        if not r["path"].is_file():
            raise FileNotFoundError(f'Recording file not found: {r["path"]}')
    graph = args.graph.resolve()
    graph_hash = file_hash(graph)
    marks = {demo_source(row["path"]) for row in rows}
    if len(marks) > 1 and not args.demo:
        raise ValueError("Recordings with synthetic and unmarked sources cannot be combined for a real-data analysis")
    demo = bool(args.demo or True in marks or (args.manifest and demo_source(args.manifest.resolve())))
    trigger_info = describe_triggers(args.trigger_codebook, args.event_code)
    out = args.out.resolve()
    montage, montage_hash = prepare_montage(args, out)
    channels = list(montage.channels)
    if not maps_only:
        write_mapping_csv(montage,out/"electrode_mapping.csv",carrier_hz=args.carrier_hz,spread_cents=args.spread_cents)
    base_config = dict(stimulus=args.stimulus, threshold=args.threshold, min_duration_ms=args.min_duration_ms,
                       scale_uv=args.scale_uv, reference=args.reference, csv_unit=args.csv_unit,
                       event_code=args.event_code, event_occurrence=args.event_occurrence,
                       window_start_ms=args.window_start_ms, window_ms=args.window_ms, epoch=args.epoch,
                       simulation_hz=1000, model="RINGS-default-float64", response="positive_output_strict_consecutive",
                       allow_extra_channels=args.allow_extra_channels,
                       model_sha256=file_hash(REPO/"java/RingsBenchmark.java"), engine_sha256=file_hash(HERE/"EegSimulation.java"),
                       preprocessing_sha256=file_hash(HERE/"eeg_input.py"))
    if trigger_info:
        base_config["trigger_codebook_sha256"] = trigger_info["sha256"]
    n_seen, ref_seen = None, None
    with tempfile.TemporaryDirectory(prefix="rings-eeg-java-") as classes:
        if matrix_engine:
            if getattr(args, "cuda_library", None):
                raise ValueError("--cuda-library selects the separate Java backend")
            java = [sys.executable, str(matrix_engine)]
            base_config.update(sparse_backend=backend, backend="eeg2-csr-28", group_only=args.group_only or maps_only, engine_sha256=file_hash(matrix_engine),
                               kernel_sha256=file_hash(matrix_engine.with_name("matrix.cu")))
            if maps_only:
                base_config.update(maps_only=True, maps_kernel_sha256=file_hash(matrix_engine.with_name("maps.cu")))
        else:
            java = compile_java(classes)
        if getattr(args, "cuda_library", None):
            library = args.cuda_library.resolve(strict=True)
            base_config["cuda_library_sha256"] = file_hash(library)
            java.insert(1, "-Drings.eeg.cuda=" + str(library))
        for k, row in enumerate(rows,1):
            rid = row["recording_id"]
            print(f"Recording {k}/{len(rows)}: {rid}", flush=True)
            with tempfile.TemporaryDirectory(prefix=".working-", dir=out) as tmp:
                work = Path(tmp)
                stage = work / "record"; stage.mkdir()
                drive = work / "drive.bin"
                info = prepare_drive(row["path"], channels, drive, scale_uv=args.scale_uv, reference=args.reference,
                                     csv_unit=args.csv_unit, allow_extra_channels=args.allow_extra_channels,
                                     epoch=args.epoch, event_code=args.event_code, event_occurrence=args.event_occurrence,
                                     window_start_ms=args.window_start_ms, window_ms=args.window_ms)
                samples = int(info["samples"])
                if samples < args.min_duration_ms:
                    raise ValueError("Recording is shorter than the response criterion")
                if n_seen is not None and samples != n_seen:
                    raise ValueError("Group comparisons need equal analysis durations; select a common --window-ms")
                n_seen = samples
                observed_ref = info.get("source_reference")
                if args.reference=="as_recorded" and k>1 and observed_ref != ref_seen:
                    raise ValueError("Acquisition reference differs between selected recordings")
                ref_seen=observed_ref
                cmd = [*java,"--graph",str(graph),"--drive",str(drive),"--stimulus",args.stimulus,
                       "--threads",str(args.threads),"--threshold",str(args.threshold),
                       "--min-duration-ms",str(args.min_duration_ms),"--output",str(stage/"run")]
                if matrix_engine and getattr(args, "profile_queue", False):
                    cmd.append("--profile-queue")
                if matrix_engine and args.profile_silence:
                    cmd.append("--profile-silence")
                if maps_only:
                    cmd.append("--maps-only")
                elif matrix_engine and args.group_only:
                    cmd.append("--group-only")
                if matrix_engine and getattr(args, "record_amplitudes", False):
                    cmd.append("--record-amplitudes")
                if args.responders_csv:
                    cmd.extend(["--responders-csv",str(stage/"responders.csv")])
                if args.trace_ids:
                    cmd.extend(["--trace",str(stage/"trace.csv"),"--trace-ids",str(args.trace_ids.resolve())])
                subprocess.run(cmd, check=True)
                config = dict(base_config)
                if args.reference == "as_recorded":
                    config["source_reference"] = observed_ref
                metadata = dict(participant_id=row["participant_id"], recording_id=rid,
                                group=row["group"], split=row["split"], demo=demo,
                                graph_sha256=graph_hash, channel_names=channels, config=config,
                                samples=samples, drive_sha256=file_hash(drive), preprocessing=info,
                                montage_sha256=montage_hash, electrical_reference=args.reference,
                                audio_anchor=montage.reference, source_file=row["path"].name,
                                trigger_dictionary=trigger_info)
                if args.audio:
                    audio=render_wav(stage/"run.activity.bin",montage,stage/"scalp.wav",
                                     carrier_hz=args.carrier_hz,spread_cents=args.spread_cents)
                    metadata["audio"] = {**audio.to_dict(), "output": "scalp.wav"}
                dump(stage/"run.json",metadata)
                stage.rename(out/rid)
    if args.manifest:
        analyze(rows,out,graph,channels,out/"groups",demo=demo)
    dump(out/"summary.json",dict(recordings=len(rows), samples_per_channel=n_seen, channels=len(channels),
                                 demo=demo, group_analysis=bool(args.manifest), graph_sha256=graph_hash))
    print(f"Completed: {out}",flush=True)


def main(matrix_engine=None):
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest",type=Path); mode.add_argument("--recording",type=Path)
    p.add_argument("--montage",type=Path,help="28-channel montage CSV (one .set can use its own relative XYZ positions)")
    p.add_argument("--channels",type=Path,help="28 EEG labels, one per line, for a montage taken from the recording")
    p.add_argument("--graph",type=Path,default=REPO/".runtime/java_graph/graph.bin")
    p.add_argument("--out",type=Path,required=True,help="New output directory")
    p.add_argument("--anchor",default="Cz",help="Geometric reference electrode (audio only)")
    p.add_argument("--reference",choices=("as_recorded","average"),default="as_recorded",help="Electrical rereferencing")
    p.add_argument("--csv-unit",choices=("uV","mV","V"),default="uV")
    p.add_argument("--allow-extra-channels",action="store_true")
    p.add_argument("--scale-uv",type=float,default=100.0)
    p.add_argument("--event-code"); p.add_argument("--event-occurrence",type=int,default=1)
    p.add_argument("--trigger-codebook",type=Path,help="Local sectioned trigger dictionary (# code = label)")
    p.add_argument("--window-start-ms",type=int,default=0); p.add_argument("--window-ms",type=int)
    p.add_argument("--epoch",type=int,help="Zero-based index for epoched EEGLAB files")
    p.add_argument("--stimulus",default="720575940624963786")
    if matrix_engine:
        modes = p.add_mutually_exclusive_group()
        p.add_argument("--profile-queue", action="store_true", help="Measure queue GPU stages with CUDA events")
        p.add_argument("--profile-silence", action="store_true", help="Count exactly silent source nodes and outgoing edges per step")
        p.add_argument("--maps-only", action="store_true", help="Compute just the threshold response flags needed for group reports on the queue backend")
        modes.add_argument("--group-only", action="store_true", help="Skip events.bin and topology.bin for group analysis")
        modes.add_argument("--record-amplitudes", action="store_true",
                       help="Save float64 amplitude changes during threshold-active intervals")
    p.add_argument("--cuda-library", type=Path, help="Use the RINGS CUDA JNI library for EEG updates")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--threshold",type=float,default=.001); p.add_argument("--min-duration-ms",type=int,default=5)
    p.add_argument("--audio",action="store_true"); p.add_argument("--spread-cents",type=float,default=50)
    p.add_argument("--carrier-hz",type=float,default=220)
    p.add_argument("--trace-ids",type=Path,help="One exact FlyWire root ID per line")
    p.add_argument("--responders-csv",action="store_true",help="Also export qualified neurons with peak/timing metrics")
    p.add_argument("--demo",action="store_true",help="Mark synthetic inputs as demonstration data")
    args=p.parse_args()
    try:
        run(args, matrix_engine)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        p.exit(1, f"EEG: {error}\n")


if __name__ == "__main__":
    main()
