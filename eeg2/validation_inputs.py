"""Resolve independent participants for a frozen replication without inferring group from EEG."""
import csv
import hashlib
from pathlib import Path, PureWindowsPath
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eeg"))
from overnight_plan import discover, plan_recording
from run_eeg import identifier


def _filename_id(path):
    stem = PureWindowsPath(str(path)).stem
    match = re.fullmatch(r"([A-Za-z]+[0-9]+)(?:[_\-.].*)?", stem)
    return match[1].casefold() if match else ""


def _assignments(path, manifest):
    path = Path(path).resolve(strict=True)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        # Separator comes from the header only; data path punctuation cannot override it.
        header = sample.splitlines()[0] if sample else ""
        separator = max((",", ";", "\t"), key=header.count)
        reader = csv.DictReader(stream, delimiter=separator)
        names = [v.strip().casefold() for v in (reader.fieldnames or [])]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate column names in {path.name}")
        reader.fieldnames = names
        def column(options):
            hits = [key for key in options if key in names]
            if len(hits) != 1:
                raise ValueError(f"{path.name}: expected one column of {options}; found {names}")
            return hits[0]
        id_key = column(("participant_id", "participant", "subject_id", "subject", "id"))
        group_key = column(("group", "cohort"))
        if manifest and "path" not in names:
            raise ValueError("A validation manifest needs a path column; for a group table use --groups and --data-dir")
        rows, people, recordings = [], set(), set()
        for line, raw in enumerate(reader, 2):
            if None in raw:
                raise ValueError(f"{path.name}:{line}: extra fields")
            raw = {k:(v or "").strip() for k,v in raw.items()}
            pid, label = raw[id_key], raw[group_key]
            rid = raw.get("recording_id") or pid
            if not identifier(pid) or not identifier(rid) or not label:
                raise ValueError(f"{path.name}:{line}: need a simple participant/recording ID and an explicit group")
            if pid.casefold() in people or rid.casefold() in recordings:
                raise ValueError(f"{path.name}:{line}: repeated participant/recording; select one SET per participant")
            people.add(pid.casefold())
            recordings.add(rid.casefold())
            split = raw.get("split", "").casefold()
            if split not in ("", "discovery", "validation"):
                raise ValueError(f"{path.name}:{line}: unknown split {split!r}")
            source = None
            if manifest:
                if not raw["path"]:
                    raise ValueError(f"{path.name}:{line}: recording path is empty")
                source = (path.parent / raw["path"]).resolve()
            rows.append(dict(participant_id=pid, recording_id=rid, label=label, split=split, path=source))
    if not rows or any(r["split"] for r in rows) and not all(r["split"] for r in rows):
        raise ValueError("Group assignments are empty or partially split")
    return rows


def _collect_rows(plan, manifest, groups, data_dir):
    if (manifest is None) == (groups is None) or (groups is None) != (data_dir is None):
        raise ValueError("Supply either --manifest or both --groups and --data-dir")
    original = {}
    for r in plan["records"]:
        for key in (r["participant_id"].casefold(), _filename_id(r["path"])):
            if key and original.setdefault(key, r["group"]) != r["group"]:
                raise ValueError("Contradictory participant identities in the night plan")

    rows = _assignments(manifest if manifest is not None else groups, manifest is not None)
    issues = {}
    if groups is not None:
        inventory = discover(data_dir)
        available = {r["participant_id"].casefold():Path(r["path"]) for r in inventory["records"]}
        issues = {r["participant_id"].casefold():r for r in inventory["issues"] if r["participant_id"]}
        print(f"SET inventory: {inventory['set_files']} files, {len(issues)} unresolved participant IDs", flush=True)
        for r in rows:
            r["path"] = available.get(r["participant_id"].casefold())

    # The pilot's A and B refer to the two recordings chosen at launch.
    # Cohort labels in the table can happen to use the same letters in reverse.
    labels = {r["label"].casefold(): r["label"] for r in rows}
    anchors = {}
    original_people = set()
    for r in rows:
        identities = {r["participant_id"].casefold(), _filename_id(r["path"]) if r["path"] else ""}
        found = {original[k] for k in identities if k in original}
        if len(found) > 1:
            raise ValueError(f"Conflicting original identity for {r['participant_id']}")
        if found:
            role = found.pop()
            label = r["label"].casefold()
            print(f"Pilot {role}: {r['participant_id']} -> CSV cohort {r['label']!r}", flush=True)
            if anchors.setdefault(role, label) != label:
                raise ValueError(f"Conflicting CSV cohorts for aliases of pilot {role}; verify the participant table")
            original_people.add(r["participant_id"].casefold())
    if set(anchors) == {"A", "B"}:
        if anchors["A"] == anchors["B"]:
            raise ValueError(f"Both pilot participants belong to the same CSV cohort {labels[anchors['A']]!r}. "
                             "Verify the two rows against the cohort assignments. If correct, the pilot "
                             "cannot define a between-cohort contrast.")
        mapping = {label: role for role, label in anchors.items()}
    elif set(labels) == {"a", "b"}:
        mapping = {"a": "A", "b": "B"}
        if any(mapping[label] != role for role, label in anchors.items()):
            raise ValueError("The available CSV assignment contradicts the literal pilot role. Include "
                             "both original participants so the direction can be established.")
    else:
        raise ValueError("Use explicit A/B labels, or include the two original participants with two distinct named groups")
    if set(mapping) != set(labels):
        raise ValueError("The validation table must contain exactly the two cohorts represented by the pilot pair")
    print("Group mapping: " + ", ".join(f"CSV {labels[k]!r} -> pilot {v}" for k,v in mapping.items()), flush=True)

    pools = {"A":[], "B":[]}
    removed = dict(original=0, nonvalidation=0, missing=0, ambiguous=0)
    ambiguous_ids = []
    paths, source_ids = {}, {}
    for r in rows:
        pid, path = r["participant_id"], r["path"]
        if pid.casefold() in original_people:
            removed["original"] += 1
            continue
        if r["split"] and r["split"] != "validation":
            removed["nonvalidation"] += 1
            continue
        if path is None:
            if pid.casefold() in issues:
                removed["ambiguous"] += 1
                ambiguous_ids.append(pid)
            else:
                removed["missing"] += 1
            continue
        if path.suffix.casefold() != ".set" or not path.is_file():
            raise ValueError(f"Missing or invalid SET path for {pid}: {path}")
        alias = _filename_id(path)
        if path in paths or (alias and alias in source_ids):
            raise ValueError(f"A recording or filename participant is used more than once: {path}")
        paths[path] = pid
        if alias:
            source_ids[alias] = pid
        group = mapping[r["label"].casefold()]
        pools[group].append(dict(**r, group=group))
    print("Eligible pools (before selected file checks): "
          + ", ".join(f"{k}={len(v)}" for k,v in pools.items()) + f"; excluded={removed}", flush=True)
    if ambiguous_ids:
        print("Excluded ambiguous IDs: " + ", ".join(sorted(ambiguous_ids)) +
              ". To resolve them, supply a one-SET-per-person manifest.", flush=True)
    return pools


def validation_pairs(plan, *, manifest=None, groups=None, data_dir=None, pairs=3, first_seconds=900, seed=1701):
    """Select without replacement, independent of the EEG amplitudes and matching outcomes."""
    if not isinstance(pairs, int) or pairs < 1:
        raise ValueError("--pairs must be positive")
    pools = _collect_rows(plan, manifest, groups, data_dir)
    selected = {}
    used_hashes = {v.lower() for r in plan["records"] for v in r["source_hashes"].values()}
    references = [r["source_reference"] for r in plan["records"]]
    if not references or any(ref != references[0] for ref in references):
        raise ValueError("Original recordings have inconsistent references")
    rng = random.Random(seed)
    for group in ("A", "B"):
        ordered = sorted(pools[group], key=lambda r:r["participant_id"].casefold())
        if len(ordered) < pairs:
            raise ValueError(f"Need {pairs} new people in {group}; found {len(ordered)}. "
                             "Check group assignments, validation split, and --pairs.")
        rng.shuffle(ordered)
        selected[group] = []
        for r in ordered[:pairs]:
            pid = r["participant_id"]
            print(f"Planning group {group}, participant {pid}...", flush=True)
            detail = plan_recording(r["path"], first_seconds=first_seconds)
            info = detail["info"]
            kinds = {n.casefold():t for n,t in zip(info["source_channels"], info["channel_types"])}
            if any(kinds.get(name.casefold()) not in ("", "eeg") for name in plan["channels"]):
                raise ValueError(f"{pid}: expected the original 28 EEG channels")
            if not {"veog", "heog"}.issubset(kinds):
                raise ValueError(f"{pid}: missing VEOG or HEOG")
            if info.get("source_reference") != references[0]:
                raise ValueError(f"{pid}: acquisition reference differs from original plan")
            hashes = {}
            for stat in detail["source_fingerprints"]:
                f = Path(stat["path"])
                with f.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                current = f.stat()
                if (current.st_size, current.st_mtime_ns) != (stat["size"], stat["mtime_ns"]):
                    raise ValueError(f"Source changed during planning: {f}")
                if digest in used_hashes:
                    raise ValueError(f"{pid}: SET/FDT content duplicates a discovery or another selected recording: {f.name}")
                hashes[str(f)] = digest
            used_hashes.update(hashes.values())
            selected[group].append(dict(recording_id=r["recording_id"], participant_id=pid,
                                        group=group, source_group_label=r["label"], path=str(r["path"]),
                                        source_hashes=hashes, segments=detail["segments"], segment_ms=detail["segment_ms"],
                                        rate=info["source_sfreq_hz"], source_reference=info.get("source_reference")))
    return list(zip(selected["A"], selected["B"]))
