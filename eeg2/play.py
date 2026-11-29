"""Local WebGL replay of one EEG2 recording in FlyWire coordinate space."""
import argparse
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import struct
from urllib.parse import parse_qs, urlsplit
import webbrowser

import numpy as np
import events

ROOT = Path(__file__).resolve().parent
DEFAULT_GRAPH = ROOT.parent / ".runtime/java_graph/graph.bin"
DEFAULT_COORDS = ROOT.parent / ".runtime/chaconne-coordinates.csv"


def positions(graph, coordinates, expected_hash):
    with graph.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
        if digest.hexdigest() != expected_hash:
            raise ValueError("Graph does not match run.json")
        stream.seek(0)
        magic, n, _ = struct.unpack("<8sQQ", stream.read(24))
        if magic != b"RINGSCSR" or n == 0:
            raise ValueError("Invalid graph")
        ids = np.fromfile(stream, "<u8", n)
    index = {int(key): i for i, key in enumerate(ids)}
    xyz = np.full((n, 3), np.nan)
    with coordinates.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            i = index.get(int(row["root_id"]))
            if i is not None:
                if np.isfinite(xyz[i, 0]):
                    raise ValueError("Duplicate anatomical anchor")
                xyz[i] = [float(row[axis+"_um"]) for axis in "xyz"]
    if not np.isfinite(xyz).all():
        raise ValueError("Every graph neuron needs a finite FlyWire anchor")
    low, high = xyz.min(0), xyz.max(0)
    return ((xyz - (low+high)/2) / max((high-low).max()/2, 1)).astype("<f4")


class Replay:
    def __init__(self, recording, graph, coordinates):
        meta = json.loads((recording/"run.json").read_text(encoding="utf-8"))
        self.xyz = positions(graph, coordinates, meta["graph_sha256"])
        amplitude = (recording/"amplitudes.bin").is_file()
        self.path = recording / ("amplitudes.bin" if amplitude else "events.bin")
        with self.path.open("rb") as f:
            magic, n, channels, samples, threshold = events.HEADER.unpack(f.read(events.HEADER.size))
        if (magic != (events.AMP_MAGIC if amplitude else events.MAGIC) or n != len(self.xyz)
                or channels != 28 or len(meta["channel_names"]) != channels or samples != meta["samples"]):
            raise ValueError("Journal dimensions or format do not match recording")
        self.info = dict(channels=meta["channel_names"], samples=samples, amplitude=amplitude,
                         threshold=threshold, recording=recording.name)
        self.block = events.AMP_BLOCK if amplitude else events.BLOCK
        self.dtype = events.AMP_ENTRY if amplitude else events.ENTRY
        self.channel = None
        self.values = np.zeros(n)
        self.step = 0
        self.offset = events.HEADER.size

    def frame(self, channel, step):
        if not 0 <= channel < 28 or not 0 <= step <= self.info["samples"]:
            raise ValueError("Invalid channel or time")
        if channel != self.channel or step < self.step:
            self.values.fill(0)
            self.offset = events.HEADER.size
        self.channel, self.step = channel, step
        with self.path.open("rb") as f:
            f.seek(self.offset)
            while raw := f.read(self.block.size):
                t, count = self.block.unpack(raw)
                if t > step:
                    break
                entries = np.fromfile(f, self.dtype, count)
                if len(entries) != count:
                    raise ValueError("Truncated journal")
                if self.info["amplitude"]:
                    selected = entries[entries["slot"] % 28 == channel]
                    self.values[selected["slot"] // 28] = selected["value"]
                else:
                    base = entries["index"].astype("int64") * 8
                    bit = (channel-base) % 28
                    keep = (bit < 8) & ((entries["mask"] & (128 >> bit)) != 0)
                    nodes = (base[keep]+bit[keep]) // 28
                    self.values[nodes] = 1-self.values[nodes]
                self.offset = f.tell()
        active = self.values > (self.info["threshold"] if self.info["amplitude"] else 0)
        return np.column_stack((self.xyz[active], self.values[active])).astype("<f4").tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", required=True, type=Path)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--coordinates", type=Path, default=DEFAULT_COORDS)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    replay = Replay(args.recording, args.graph, args.coordinates)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path)
            try:
                if route.path == "/":
                    mime, body = "text/html; charset=utf-8", (ROOT/"player/index.html").read_bytes()
                elif route.path == "/player.js":
                    mime, body = "text/javascript", (ROOT/"player/player.js").read_bytes()
                elif route.path == "/info":
                    mime, body = "application/json", json.dumps(replay.info).encode()
                elif route.path == "/positions":
                    mime, body = "application/octet-stream", replay.xyz.tobytes()
                elif route.path == "/frame":
                    q = parse_qs(route.query)
                    mime, body = "application/octet-stream", replay.frame(int(q["c"][0]), int(q["t"][0]))
                else:
                    self.send_error(404)
                    return
            except (KeyError, ValueError, struct.error) as error:
                self.send_error(400, str(error))
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
