"""Decode one channel of an EEG2 topology report."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from engine import graph


def export(recording, graph_path, channel, out):
    metadata = json.loads((recording / "run.json").read_text(encoding="utf-8"))
    with graph_path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
        digest = h.hexdigest()
    if digest != metadata["graph_sha256"]:
        raise ValueError("Graph differs from recording")
    ids, row, pre, weights = graph(graph_path)
    with (recording / "topology.bin").open("rb") as stream:
        if stream.read(8) != b"EEG2EDGE":
            raise ValueError("Invalid topology header")
        writer = csv.writer(out)
        writer.writerow(("channel", "pre_root_id", "post_root_id", "model_weight"))
        name = metadata["channel_names"][channel]
        while data := stream.read(8 * 262144):
            pairs = np.frombuffer(data, "<u4").reshape(-1, 2)
            ix = pairs[pairs[:, 1] & (1 << channel) != 0, 0]
            post = np.searchsorted(row, ix, side="right") - 1
            writer.writerows((name, a, b, w) for a, b, w in zip(ids[pre[ix]], ids[post], weights[ix]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("recording", "graph", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--channel", required=True, type=int, choices=range(28))
    args = parser.parse_args()
    with args.out.open("x", newline="", encoding="utf-8") as out:
        export(args.recording, args.graph, args.channel, out)
