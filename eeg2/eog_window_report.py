"""Count the overnight B-only candidates, once per neuron per independently scored window."""
import csv
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


FRONTAL = ("fp1", "fp2", "f7", "f8")


def _candidate_indices(night, plan):
    """Return node positions, independent of the CSR ID table."""
    progress = json.loads((night / "progress.json").read_text(encoding="utf-8"))
    if progress["finished"] is not True or progress["active"] is not None:
        raise ValueError("Night run must have completed both recordings")
    records = plan["records"]
    statuses = progress["recordings"]
    if len(records) != 2 or sorted(r["group"] for r in records) != ["A", "B"]:
        raise ValueError("Expected one overnight recording per group")
    if len(statuses) != 2 or sorted(r["group"] for r in statuses) != ["A", "B"]:
        raise ValueError("Invalid night progress record")
    nodes = plan["nodes"]
    if not isinstance(nodes, int) or nodes <= 0 or len(plan["channels"]) != 28:
        raise ValueError("Invalid night map dimensions")
    # Match eeg/overnight.py:signature without importing its MNE/Java planning dependencies.
    key = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
    by_group = {}
    for record in records:
        group = record["group"]
        status = next(row for row in statuses if row["group"] == group)
        count = len(record["segments"])
        duration = sum(record["segment_ms"]) / 1000
        if (count < 1 or len(record["segment_ms"]) != count or status["recording"] != record["recording_id"]
                or status["completed_segments"] != count or status["total_segments"] != count
                or status["completed_eeg_seconds"] != duration or status["planned_eeg_seconds"] != duration):
            raise ValueError(f"Incomplete or incompatible night record: {group}")
        with np.load(night / f"map-{group}.npz", allow_pickle=False) as state:
            bits = state["packed"]
            if (state["key"].item() != key or state["segments"].item() != count or bits.dtype != np.uint8
                    or bits.shape != (28, (nodes + 7)//8)):
                raise ValueError(f"Incompatible night map: {group}")
            union = np.unpackbits(np.bitwise_or.reduce(bits, axis=0), bitorder="little")
            if np.any(union[nodes:]):
                raise ValueError(f"Nonzero padding in night map: {group}")
            by_group[group] = union[:nodes].astype(bool)
    return np.flatnonzero(by_group["B"] & ~by_group["A"])


def candidate_set(night, graph, plan):
    """Return sorted CSR indices and exact uint64 FlyWire IDs of B-any and never-A nodes."""
    indices = _candidate_indices(Path(night), plan)
    with Path(graph).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != plan["graph_sha256"]:
            raise ValueError("Graph hash differs from night plan; node order must match")
        stream.seek(0)
        magic, n, edges = struct.unpack("<8sQQ", stream.read(24))
        if (magic != b"RINGSCSR" or n != plan["nodes"] or Path(graph).stat().st_size != 32 + 16*n + 12*edges):
            raise ValueError("Invalid CSR graph dimensions")
        ids = np.fromfile(stream, dtype="<u8", count=n)
    if len(np.unique(ids)) != n:
        raise ValueError("Duplicate root IDs in CSR graph")
    return indices, ids[indices]


def candidate_hits(flags, indices, channel_names):
    """Collapse 28 and four frontal channels separately; both results are binary per candidate."""
    flags = np.asarray(flags)
    if flags.ndim != 2 or flags.shape[0] != 28 or len(channel_names) != 28:
        raise ValueError("Expected a complete 28-channel response map")
    labels = [n.casefold() for n in channel_names]
    if len(set(labels)) != 28 or not set(FRONTAL).issubset(labels):
        raise ValueError("Frontal EEG labels missing or ambiguous in channel map")
    if np.any(indices < 0) or np.any(indices >= flags.shape[1]):
        raise ValueError("Invalid candidate node index")
    selected = flags[:, indices]
    if not np.all((selected == 1) | (selected == 0)):
        raise ValueError("Candidate map contains non-binary flags")
    return selected.any(axis=0), selected[[labels.index(name) for name in FRONTAL]].any(axis=0)


def write_reports(out, root_ids, results):
    """Write per-window, per-root and recording/condition denominators, including zero-hit cases."""
    out = Path(out)
    results = list(results)
    grouped = {}
    by_window = []
    seen = set()
    for recording, group, condition, window, hit, frontal in results:
        window_key = (recording, group, condition, window)
        if condition not in ("veog_peak", "quiet") or window_key in seen:
            raise ValueError("Duplicate window or unknown condition")
        seen.add(window_key)
        if (hit.dtype != bool or frontal.dtype != bool or hit.shape != (len(root_ids),)
                or hit.shape != frontal.shape or np.any(frontal & ~hit)):
            raise ValueError("Invalid candidate flags")
        grouped.setdefault(window_key[:3], []).append((hit, frontal))
        by_window.append((*window_key, len(root_ids), int(hit.sum()), int(frontal.sum())))
    if not grouped:
        raise ValueError("No scored windows")
    with (out/"windows.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("recording", "group", "condition", "window_id", "candidates", "any_channel_hits", "frontal_hits"))
        writer.writerows(by_window)
    with (out/"candidates.csv").open("w", encoding="utf-8", newline="") as f, (out/"summary.csv").open("w", encoding="utf-8", newline="") as g:
        roots = csv.writer(f)
        summary = csv.writer(g)
        roots.writerow(("recording", "group", "condition", "root_id", "windows", "windows_any_hit", "windows_frontal_hit"))
        summary.writerow(("recording", "group", "condition", "windows", "candidates", "unique_any_hits",
                          "unique_frontal_hits", "any_hits_every_window", "frontal_hits_every_window",
                          "mean_any_hits_per_window", "mean_frontal_hits_per_window"))
        for key, entries in sorted(grouped.items()):
            any_count, frontal_count = np.sum(entries, axis=0, dtype=np.int64)
            n = len(entries)
            summary.writerow((*key, n, len(root_ids), int((any_count > 0).sum()), int((frontal_count > 0).sum()),
                              int((any_count == n).sum()), int((frontal_count == n).sum()),
                              float(any_count.sum()/n), float(frontal_count.sum()/n)))
            roots.writerows((*key, str(int(root_id)), n, int(a), int(b))
                            for root_id, a, b in zip(root_ids, any_count, frontal_count))
