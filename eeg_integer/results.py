"""Atomic, local-only results compatible with the RINGSEGR map reader."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import uuid

import numpy as np

from .checkpoint import PatientSnapshot, snapshot_hash
from .graph import Graph, file_hash
from .profile import Profile, canonical_json


def patient_key(patient_id: str) -> str:
    # Patient identifiers never become paths or appear in console output.
    return hashlib.sha256(patient_id.encode("utf-8")).hexdigest()[:24]


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def completed(path: Path, identity: dict) -> bool:
    for name in ("identity.json", "summary.json"):
        candidate = path / name
        if candidate.exists():
            try:
                record = json.loads(candidate.read_text(encoding="utf-8"))
                known = record if name == "identity.json" else record["identity"]
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f"cannot verify existing {name}; use a new output directory") from exc
            if known != identity:
                raise ValueError("existing result belongs to a different run; select another output directory")
    marker = path / "COMPLETE.json"
    if not marker.exists():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if data["identity"] != identity:
            raise ValueError("completed result belongs to a different run; select another output directory")
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        return (summary["state_sha256"] == data["state_sha256"]
                and all(file_hash(path / name) == data["files"][name]
                        for name in ("responses.bin", "summary.json", "metrics.npz")))
    except (OSError, KeyError, json.JSONDecodeError):
        return False


def bind_identity(path: Path, identity: dict) -> None:
    completed(path, identity)
    marker = path / "identity.json"
    if not marker.exists():
        if path.exists() and any(p.name in ("responses.bin", "metrics.npz", "COMPLETE.json")
                                 for p in path.iterdir()) and not (path / "summary.json").exists():
            raise ValueError("existing patient files have no verifiable identity; use another output directory")
        atomic_write(marker, canonical_json(identity))


def write_result(path: Path, snapshot: PatientSnapshot, graph: Graph,
                 profile: Profile, total_steps: int, *, backend: str) -> dict:
    if np.any(snapshot.channel_tick != total_steps):
        raise ValueError("cannot mark an unfinished patient complete")
    identity = dict(snapshot.identity)
    fields = snapshot.fields
    qualified = fields["episodes"] > 0
    channels, nodes = qualified.shape
    header = struct.pack("<8sIIIId", b"RINGSEGR", nodes, channels,
                         max(0, total_steps - profile.warmup_ms), profile.minimum,
                         float(profile.threshold_fraction))
    atomic_write(path / "responses.bin", header + qualified.astype(np.uint8).tobytes())
    c, n = np.nonzero(qualified)
    max_amp_dtype = "<i8" if profile.is_v2 else "<i4"
    values = {name: np.asarray(fields[name][c, n], dtype="<i4")
              for name in ("first_ms", "episodes", "duration_ms")}
    values["max_amp"] = np.asarray(fields["max_amp"][c, n], dtype=max_amp_dtype)
    values.update(channel=c.astype("<i4"), node=n.astype("<i4"))
    if graph.human is None:
        values["flywire_id"] = graph.ids[n]
    else:
        values["region_id"] = np.asarray(graph.human["region_ids"])[n]
    tmp = path / (".metrics." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as stream:
            np.savez_compressed(stream, **values)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path / "metrics.npz")
    finally:
        tmp.unlink(missing_ok=True)
    state_digest = snapshot_hash(snapshot)
    summary = {"format": "RINGS-INTEGER-RESULT", "version": 1, "backend": backend,
               "identity": identity, "numeric_profile": profile.as_dict(),
               "nodes": nodes, "channels": channels, "total_steps": total_steps,
               "qualified_pairs": int(qualified.sum()),
               "qualified_by_channel": qualified.sum(axis=1).tolist(),
               "state_sha256": state_digest,
               "amplitude_unit": {"numerator": 1, "denominator": profile.amp_scale},
               "fp64_equivalence": "not_asserted"}
    if graph.human is not None:
        summary["connectome"] = graph.human
        summary["qualified_channels_by_region"] = dict(zip(
            graph.human["region_ids"], qualified.sum(axis=0).tolist()))
    atomic_write(path / "summary.json", canonical_json(summary))
    marker = {"identity": identity, "state_sha256": state_digest,
              "files": {name: file_hash(path / name)
                        for name in ("responses.bin", "summary.json", "metrics.npz")}}
    atomic_write(path / "COMPLETE.json", canonical_json(marker))
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return summary
