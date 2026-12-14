"""Regional human structural connectivity for the existing RINGS dynamics."""
from __future__ import annotations

import csv
from hashlib import sha256
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy import sparse

from .connectome import Connectome

SCHEMA = "rings-human-regions-v1"
HCP_COMMIT = "b08974b55243060cbc1fad12c87048037446e8f7"
HCP_PATH = f"MICA-MNI/ENIGMA/{HCP_COMMIT}/enigmatoolbox/datasets/matrices/hcp_connectivity"
HCP_LABELS = "strucLabels_with_sctx.csv"
HCP_MATRIX = "strucMatrix_with_sctx.csv"
HCP_SHA256 = {
    HCP_LABELS: "331333840228ccb9489d7b63f6d12c08bef9ee12ec0fbe95e27b7d86759ce97a",
    HCP_MATRIX: "ee3825eed9d83786fbfa4804c13c78ef4b94267ad48b517e2a732f2c05300634",
}
# Only the nuclei represented in this parcellation. This is a readout
# selection, not an induced subgraph or a cell-type-to-weight mapping.
BASAL_GANGLIA = [side + region for side in ("L", "R")
                 for region in ("accumb", "caud", "pal", "put")]


def _regional_graph(labels: bytes, matrix: bytes, source: str) -> Connectome:
    if not source or not source.strip():
        raise ValueError("A source/version is required for regional connectivity")
    try:
        rows = list(csv.reader(io.StringIO(labels.decode("utf-8-sig")), strict=True))
    except csv.Error as exc:
        raise ValueError("Invalid region labels CSV") from exc
    if len(rows) != 1 or len(rows[0]) < 2:
        raise ValueError("Expected one CSV row of at least two region IDs")
    ids = tuple(rows[0])
    if len(set(ids)) != len(ids) or any(
            not label or label.strip() != label or not label.isprintable() for label in ids):
        raise ValueError("Region IDs must be unique nonempty strings without surrounding whitespace")
    raw = np.loadtxt(io.StringIO(matrix.decode("utf-8-sig")), delimiter=",", comments=None, ndmin=2)
    if raw.shape != (len(ids), len(ids)):
        raise ValueError("Expected a square structural matrix matching the region IDs")
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("Structural weights must be finite and nonnegative")
    if not np.array_equal(raw, raw.T) or np.any(np.diag(raw) != 0):
        raise ValueError("Expected symmetric structural weights with a zero diagonal")
    if not np.any(raw):
        raise ValueError("Structural matrix contains no connections")
    with np.errstate(over="raise"):
        incoming = raw.sum(axis=1, keepdims=True)
    weights = sparse.csr_matrix(raw / np.maximum(1, incoming))
    return Connectome(ids, weights, {
        "schema": SCHEMA, "species": "Homo sapiens", "node_kind": "region",
        "orientation": "post_by_pre", "node_count": len(ids),
        "undirected_pairs": weights.nnz // 2, "stored_edges": weights.nnz,
        "normalization": "row_abs", "normalization_rule": "max(1,row_l1)",
        "weight_interpretation": "Undirected structural strengths, modeled as reciprocal nonnegative inputs",
        "biological_validation": False, "source": source,
        "source_files": {"labels": {"sha256": sha256(labels).hexdigest()},
                         "matrix": {"sha256": sha256(matrix).hexdigest()}},
    })


def load_human_matrix(labels: Path, matrix: Path, *, source: str) -> Connectome:
    """Load a user-supplied regional matrix with labels in the order of both axes."""
    return _regional_graph(labels.read_bytes(), matrix.read_bytes(), source)


def _hcp_file(name: str, local_dir: Path | None) -> bytes:
    if local_dir is None:
        with urlopen(f"https://raw.githubusercontent.com/{HCP_PATH}/{name}", timeout=30) as response:
            data = response.read(64 * 1024)
    else:
        data = (local_dir / name).read_bytes()
    if sha256(data).hexdigest() != HCP_SHA256[name]:
        raise ValueError(f"ENIGMA/HCP SHA-256 mismatch: {name}")
    return data


def load_hcp82(local_dir: Path | None = None) -> Connectome:
    """Use the pinned group-average ENIGMA/HCP structural matrix and its own labels."""
    graph = _regional_graph(_hcp_file(HCP_LABELS, local_dir), _hcp_file(HCP_MATRIX, local_dir),
                            f"https://github.com/MICA-MNI/ENIGMA/tree/{HCP_COMMIT}/"
                            "enigmatoolbox/datasets/matrices/hcp_connectivity")
    if len(graph.node_ids) != 82 or not set(BASAL_GANGLIA).issubset(graph.node_ids):
        raise ValueError("Unexpected ENIGMA/HCP parcellation")
    graph.metadata.update({
        "dataset": "ENIGMA Toolbox / HCP group-average structural connectivity",
        "parcellation": "Desikan-Killiany (68 cortical + 14 subcortical regions)",
        "input_weights": "log-transformed diffusion MRI tractography strengths",
        "readout_groups": {"basal-ganglia": BASAL_GANGLIA.copy()},
    })
    graph.metadata["source_files"]["labels"]["filename"] = HCP_LABELS
    graph.metadata["source_files"]["matrix"]["filename"] = HCP_MATRIX
    return graph
