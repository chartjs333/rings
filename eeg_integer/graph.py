"""Read the existing RINGSCSR graph without altering the source graph or CPU code."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

import numpy as np

from .profile import I32_MAX, I64_MAX, Profile, quantize


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Graph:
    row: np.ndarray
    pre: np.ndarray
    weights: np.ndarray
    ids: np.ndarray
    stimulus: int
    source_sha256: str
    float_weights: np.ndarray | None = None

    @property
    def nodes(self) -> int:
        return len(self.row) - 1

    @property
    def edges(self) -> int:
        return len(self.pre)

    def validate(self) -> None:
        for name, dtype in (("row", "<i8"), ("pre", "<i4"), ("weights", "<i4"), ("ids", "<i8")):
            a = getattr(self, name)
            if a.ndim != 1 or a.dtype != np.dtype(dtype) or not a.flags.c_contiguous:
                raise ValueError(f"graph {name} has invalid dtype/layout")
        if not 1 <= self.nodes <= I32_MAX or self.edges > I32_MAX:
            raise ValueError("graph dimensions exceed this backend's supported range")
        if len(self.ids) != self.nodes or len(self.weights) != self.edges:
            raise ValueError("inconsistent graph dimensions")
        if (self.row[0] != 0 or self.row[-1] != self.edges
                or np.any(self.row < 0) or np.any(self.row > self.edges)
                or np.any(self.row[1:] < self.row[:-1])):
            raise ValueError("invalid CSR offsets")
        if not 0 <= self.stimulus < self.nodes:
            raise ValueError("stimulus absent from graph")
        if np.any(self.pre < 0) or np.any(self.pre >= self.nodes):
            raise ValueError("invalid presynaptic index")
        if np.any(self.weights == -(1 << 31)):
            raise ValueError("asymmetric int32 minimum is not in this profile")
        # E<=INT32_MAX makes the global sum fit int64 too. This proves safety of
        # EVERY partial dot product even when positive and negative terms cancel.
        absolute = np.abs(self.weights.astype(np.int64))
        prefix = np.empty(self.edges + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(absolute, out=prefix[1:])
        row_l1 = prefix[self.row[1:]] - prefix[self.row[:-1]]
        if np.any(row_l1 > I64_MAX // I32_MAX):
            raise OverflowError("CSR row cannot guarantee safe int64 accumulation; reduce weight bits")


def load_graph(path: Path, stimulus_id: int, profile: Profile, *, keep_float: bool = False) -> Graph:
    path = Path(path)
    with path.open("rb") as f:
        header = f.read(24)
        if len(header) != 24:
            raise ValueError("truncated RINGSCSR header")
        magic, nodes, edges = struct.unpack("<8sQQ", header)
        if magic != b"RINGSCSR" or not 1 <= nodes <= I32_MAX or edges > I32_MAX:
            raise ValueError("unsupported RINGSCSR graph")
        if path.stat().st_size != 32 + 16 * nodes + 12 * edges:
            raise ValueError("RINGSCSR byte length mismatch")
        ids = np.fromfile(f, dtype="<i8", count=nodes)
        row = np.fromfile(f, dtype="<i8", count=nodes + 1)
        pre = np.fromfile(f, dtype="<i4", count=edges)
        raw = np.fromfile(f, dtype="<f8", count=edges)
    found = np.flatnonzero(ids == stimulus_id)
    if len(found) != 1:
        raise ValueError("stimulus must occur exactly once in graph")
    graph = Graph(row, pre, quantize(raw, profile.weight_frac_bits), ids,
                  int(found[0]), file_hash(path), raw if keep_float else None)
    graph.validate()
    return graph
