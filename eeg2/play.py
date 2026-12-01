"""Local WebGL replay & live multi-brain viewer of RINGS EEG activity in FlyWire 3D space."""
import argparse
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
from urllib.parse import parse_qs, urlsplit
import urllib.request
import webbrowser

import numpy as np
import events

ROOT = Path(__file__).resolve().parent
DEFAULT_GRAPH = ROOT.parent / ".runtime/java_graph/graph.bin"
DEFAULT_COORDS = ROOT.parent / ".runtime/chaconne-coordinates.csv"


def positions(graph, coordinates, expected_hash=None):
    with graph.open("rb") as stream:
        if expected_hash is not None:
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
                xyz[i] = [float(row[axis + "_um"]) for axis in "xyz"]
    if not np.isfinite(xyz).all():
        raise ValueError("Every graph neuron needs a finite FlyWire anchor")
    low, high = xyz.min(0), xyz.max(0)
    return ((xyz - (low + high) / 2) / max((high - low).max() / 2, 1)).astype("<f4")


class Replay:
    def __init__(self, recording, graph, coordinates):
        meta = json.loads((recording / "run.json").read_text(encoding="utf-8"))
        self.xyz = positions(graph, coordinates, meta["graph_sha256"])
        amplitude = (recording / "amplitudes.bin").is_file()
        self.path = recording / ("amplitudes.bin" if amplitude else "events.bin")
        with self.path.open("rb") as f:
            magic, n, channels, samples, threshold = events.HEADER.unpack(f.read(events.HEADER.size))
        if (magic != (events.AMP_MAGIC if amplitude else events.MAGIC) or n != len(self.xyz)
                or channels != 28 or len(meta["channel_names"]) != channels or samples != meta["samples"]):
            raise ValueError("Journal dimensions or format do not match recording")
        self.info = dict(live=False, channels=meta["channel_names"], samples=samples, amplitude=amplitude,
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
                    bit = (channel - base) % 28
                    keep = (bit < 8) & ((entries["mask"] & (128 >> bit)) != 0)
                    nodes = (base[keep] + bit[keep]) // 28
                    self.values[nodes] = 1 - self.values[nodes]
                self.offset = f.tell()
        active = self.values > (self.info["threshold"] if self.info["amplitude"] else 0)
        return np.column_stack((self.xyz[active], self.values[active])).astype("<f4").tobytes()


class LiveBridge:
    """Proxies asynchronous bounded snapshots from Java LiveVizHub into 3D FlyWire WebGL frames."""

    def __init__(self, live_url, graph, coordinates):
        self.live_url = live_url.rstrip("/")
        self.xyz = positions(graph, coordinates, expected_hash=None)
        self.n_nodes = len(self.xyz)

    def fetch_info(self):
        with urllib.request.urlopen(f"{self.live_url}/live/info", timeout=3.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def set_watch(self, slots_query):
        url = f"{self.live_url}/live/watch?slots={slots_query}"
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            return resp.read()

    def fetch_frame(self, patient_idx, channel_idx):
        url = f"{self.live_url}/live/frame?p={patient_idx}&c={channel_idx}"
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            raw = resp.read()
        if len(raw) < 16:
            raise ValueError("Truncated live frame header")
        step_ms, count, total_steps, max_amp = struct.unpack("<IIIf", raw[:16])
        header = struct.pack("<IIIf", step_ms, count, total_steps, max_amp)
        if count == 0:
            return header
        rec_dtype = np.dtype([("node", "<i4"), ("amp", "<f4")])
        entries = np.frombuffer(raw[16 : 16 + count * 8], dtype=rec_dtype)
        valid = (entries["node"] >= 0) & (entries["node"] < self.n_nodes)
        entries = entries[valid]
        actual = len(entries)
        header = struct.pack("<IIIf", step_ms, actual, total_steps, max_amp)
        if actual == 0:
            return header
        pts = np.column_stack((self.xyz[entries["node"]], entries["amp"])).astype("<f4")
        return header + pts.tobytes()


def create_server(port, *, replay=None, live=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path)
            try:
                if route.path == "/":
                    mime, body = "text/html; charset=utf-8", (ROOT / "player/index.html").read_bytes()
                elif route.path == "/player.js":
                    mime, body = "text/javascript; charset=utf-8", (ROOT / "player/player.js").read_bytes()
                elif route.path == "/positions":
                    xyz = replay.xyz if replay is not None else live.xyz
                    mime, body = "application/octet-stream", xyz.tobytes()
                elif route.path == "/info":
                    if replay is not None:
                        mime, body = "application/json", json.dumps(replay.info).encode()
                    else:
                        mime, body = "application/json", json.dumps(live.fetch_info()).encode()
                elif route.path == "/frame" and replay is not None:
                    q = parse_qs(route.query)
                    mime, body = "application/octet-stream", replay.frame(int(q["c"][0]), int(q["t"][0]))
                elif route.path == "/live/info" and live is not None:
                    mime, body = "application/json", json.dumps(live.fetch_info()).encode()
                elif route.path == "/live/watch" and live is not None:
                    q = parse_qs(route.query)
                    slots = q.get("slots", [""])[0]
                    mime, body = "application/json", live.set_watch(slots)
                elif route.path == "/live/frame" and live is not None:
                    q = parse_qs(route.query)
                    mime, body = "application/octet-stream", live.fetch_frame(int(q["p"][0]), int(q["c"][0]))
                else:
                    self.send_error(404)
                    return
            except (KeyError, ValueError, struct.error) as error:
                self.send_error(400, str(error))
                return
            except Exception as error:
                self.send_error(502, str(error))
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--recording", type=Path, help="Offline EEG2 recording directory")
    group.add_argument("--live", type=str, help="Live Java LiveVizHub base URL (e.g. http://127.0.0.1:8765)")
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--coordinates", type=Path, default=DEFAULT_COORDS)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    replay = Replay(args.recording, args.graph, args.coordinates) if args.recording else None
    live = LiveBridge(args.live, args.graph, args.coordinates) if args.live else None

    with create_server(args.port, replay=replay, live=live) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
