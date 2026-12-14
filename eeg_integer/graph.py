"""Load FlyWire RINGSCSR files or human regional bundles into the same integer CSR."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

import numpy as np

from .profile import I32_MAX, I64_MAX, U64_MAX, Profile, quantize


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
    human: dict | None = None

    @property
    def nodes(self) -> int:
        return len(self.row) - 1

    @property
    def edges(self) -> int:
        return len(self.pre)

    @property
    def is_v2(self) -> bool:
        return self.weights.dtype == np.dtype("<i8")

    def validate(self) -> None:
        for name, dtype in (("row", "<i8"), ("pre", "<i4"), ("ids", "<i8")):
            a = getattr(self, name)
            if a.ndim != 1 or a.dtype != np.dtype(dtype) or not a.flags.c_contiguous:
                raise ValueError(f"graph {name} has invalid dtype/layout")
        if (self.weights.ndim != 1
                or self.weights.dtype not in (np.dtype("<i4"), np.dtype("<i8"))
                or not self.weights.flags.c_contiguous):
            raise ValueError("graph weights has invalid dtype/layout")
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
        if self.weights.dtype == np.dtype("<i4"):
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
        else:
            if np.any(self.weights == -(1 << 63)):
                raise ValueError("asymmetric int64 minimum is not in this profile")
            # Check exact per-row L1 <= UINT64_MAX < INT128_MAX // INT64_MAX without uint64 wrap.
            # Fast vectorized check via float64 upper bound first, then exact Python int on any near-limit rows.
            abs_u = np.abs(self.weights).astype(np.uint64)
            # Check global sum fits uint64 cleanly (for FlyWire, global sum ~1.38e5 * 2^54 ~2.5e21 > 2^64,
            # so check per-row via reduceat using float64 screening + exact check!).
            if self.edges > 0:
                abs_f = abs_u.astype(np.float64)
                pf = np.empty(self.edges + 1, dtype=np.float64)
                pf[0] = 0.0
                np.cumsum(abs_f, out=pf[1:])
                row_est = pf[self.row[1:]] - pf[self.row[:-1]]
                # Any row with estimate >= 2^63 (half of UINT64_MAX) gets exact arbitrary-precision check
                suspect = np.flatnonzero(row_est >= float(1 << 63))
                for n in suspect:
                    s, e = int(self.row[n]), int(self.row[n + 1])
                    exact = sum(abs(int(v)) for v in self.weights[s:e])
                    if exact > U64_MAX:
                        raise OverflowError("CSR row cannot guarantee safe int128 accumulation; reduce weight bits")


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
    graph = Graph(row, pre, quantize(raw, profile.weight_frac_bits, width=profile.bit_width), ids,
                  int(found[0]), file_hash(path), raw if keep_float else None)
    graph.validate()
    return graph


def graph_identity_file(path: Path, brain: str, stimulus_region: str | None) -> Path:
    """The human manifest binds the ordered labels and the sparse matrix by SHA-256."""
    if brain == "human":
        if not stimulus_region:
            raise ValueError("--brain human requires --stimulus-region")
        if not path.is_dir():
            raise ValueError("--brain human requires --graph pointing to an import-human directory")
        return path / "metadata.json"
    if stimulus_region is not None:
        raise ValueError("--stimulus-region requires --brain human")
    if path.is_dir():
        raise ValueError("FlyWire requires a RINGSCSR file. Use --brain human for a regional directory.")
    return path


def load_human_graph(path: Path, stimulus_region: str, profile: Profile) -> Graph:
    # eeg_integer runs from the checkout. Keep SciPy out of the RINGSCSR loader.
    from src.rings_fly.connectome import load_connectome
    from src.rings_fly.human import SCHEMA

    manifest = graph_identity_file(path, "human", stimulus_region)
    digest = file_hash(manifest)
    bundle = load_connectome(path)
    meta = bundle.metadata
    if file_hash(manifest) != digest:
        raise ValueError("Human graph manifest changed during loading")
    if (meta.get("schema") != SCHEMA or meta.get("species") != "Homo sapiens"
            or meta.get("node_kind") != "region" or meta.get("normalization") != "row_abs"):
        raise ValueError("Expected an import-human regional connectome")
    if stimulus_region not in bundle.index_by_id:
        raise ValueError(f"Unknown stimulus region: {stimulus_region}")
    matrix = bundle.weights
    nodes = len(bundle.node_ids)
    if nodes > I32_MAX or matrix.nnz > I32_MAX:
        raise ValueError("Human graph exceeds integer CSR range")
    if (np.any(matrix.data < 0) or np.any(matrix.diagonal() != 0)
            or np.any(matrix.sum(axis=1) > 1 + 1e-12)):
        raise ValueError("Invalid normalized regional weights")
    # Numeric indices are local to this bundle. Region names remain exact strings.
    graph = Graph(matrix.indptr.astype("<i8"), matrix.indices.astype("<i4"),
                  quantize(matrix.data, profile.weight_frac_bits, width=profile.bit_width),
                  np.arange(nodes, dtype="<i8"), bundle.index_by_id[stimulus_region], digest,
                  human={**meta, "region_ids": list(bundle.node_ids), "stimulus_region": stimulus_region})
    graph.validate()
    return graph
