"""Match local EEGLAB recordings to two explicitly labeled groups. No uploads."""
import argparse
import csv
import json
import os
from pathlib import Path
import re


def label(text):
    return " ".join(text.strip(" \t:'\"").casefold().replace("-", " ").split())


def groups_from_files(group_list, assignments=None):
    headers = {"wildtype": "A", "wild type": "A", "heterozygous": "B"}
    people = {}
    group = None
    for line in Path(group_list).read_text(encoding="utf-8-sig").splitlines():
        value = line.strip().strip("'\":").strip()
        if not value:
            continue
        if label(value) in headers:
            group = headers[label(value)]
            continue
        if not group or not re.fullmatch(r"[A-Za-z]+[0-9]+", value):
            raise ValueError("Unexpected group header or participant ID in group list")
        if value.casefold() in people:
            raise ValueError(f"Duplicate participant ID: {value}")
        people[value.casefold()] = (value, group)
    if {g for _, g in people.values()} != {"A", "B"}:
        raise ValueError("Both wildtype and heterozygous sections are required")
    checked = 0
    if assignments:
        seen = set()
        for line in Path(assignments).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            code, entry = line.strip().split(maxsplit=1)
            key = code.casefold()
            if key not in people or key in seen:
                raise ValueError(f"Unknown or repeated ID in assignments: {code}")
            # A broad carrier label serves only as a consistency check on an
            # explicit primary assignment; it never assigns zygosity on its own.
            acceptable = {"A": {"wildtype", "wild type"},
                          "B": {"heterozygous", "mutation carrier", "female mutation carrier", "male mutation carrier"}}
            if label(entry) not in acceptable[people[key][1]]:
                raise ValueError(f"Conflicting or unrecognized secondary assignment for {code}")
            checked += 1
            seen.add(key)
    return people, checked


def build(group_list, assignments, data_dir, output):
    people, checked = groups_from_files(group_list, assignments)
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise ValueError(f"Recording directory not found: {data_dir}")
    output = Path(output).resolve()
    rows, found, seen = [], set(), set()
    source_paths = set()
    for path in sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".set"):
        stem = path.stem
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", stem):
            raise ValueError(f"Use a simple recording stem or prepare a manifest manually: {path.name}")
        key = re.split(r"[_\-.]", stem, maxsplit=1)[0].casefold()
        if key not in people:
            raise ValueError(f"No explicit group for {path.name}. Select a directory containing the study recordings only.")
        source = path.resolve()
        if source in source_paths:
            raise ValueError(f"Duplicate recording path under different names: {path.name}")
        if stem.casefold() in seen:
            raise ValueError(f"Duplicate recording name: {stem}. Provide unique recording_id values in a manual manifest.")
        participant, group = people[key]
        try:
            location = os.path.relpath(source, output.parent)
        except ValueError:  # Windows source and manifest stored on different drives.
            location = str(source)
        rows.append((participant, stem, group, location, "discovery"))
        seen.add(stem.casefold())
        source_paths.add(source)
        found.add(key)
    if not rows:
        raise ValueError("No .set recordings in this directory; group lists alone contain no signal")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["participant_id", "recording_id", "group", "path", "split"])
        writer.writerows(rows)
    return {"participants_listed": len(people), "participants_matched": len(found),
            "recordings": len(rows), "listed_without_recordings": len(people) - len(found),
            "supplemental_assignments_checked": checked,
            "matched_A": sum(people[k][1] == "A" for k in found),
            "matched_B": sum(people[k][1] == "B" for k in found)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group-list", type=Path, required=True)
    p.add_argument("--assignments", type=Path)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    try:
        print(json.dumps(build(a.group_list, a.assignments, a.data_dir, a.out), indent=2))
    except (OSError, ValueError) as error:
        p.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
