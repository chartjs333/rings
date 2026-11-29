"""Play the Chaconne mix and FlyWire activity on a shared audio clock."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
from urllib.parse import urlsplit, parse_qs
import webbrowser

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eeg2"))
from play import DEFAULT_COORDS, DEFAULT_GRAPH, positions
import events


class Voices:
    def __init__(self, path, nodes, samples, threshold, pitches):
        self.path = path
        self.pitches = pitches
        self.nodes = nodes
        self.threshold = threshold
        with path.open("rb") as stream:
            header = events.HEADER.unpack(stream.read(events.HEADER.size))
        if header != (events.AMP_MAGIC, nodes, 28, samples, threshold):
            raise ValueError("Mismatched MIDI amplitude journal")
        self.reset()

    def reset(self):
        self.offset = events.HEADER.size
        self.active = {}

    def advance(self, step):
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while block := stream.read(events.AMP_BLOCK.size):
                t, count = events.AMP_BLOCK.unpack(block)
                if t > step:
                    break
                if not 0 < count <= self.nodes*28:
                    raise ValueError("Invalid amplitude count")
                records = np.fromfile(stream, events.AMP_ENTRY, count)
                if len(records) != count:
                    raise ValueError("Truncated amplitude journal")
                for slot, value in records:
                    slot = int(slot)
                    if slot >= self.nodes*28 or slot%28 >= len(self.pitches):
                        raise ValueError("Invalid MIDI journal index")
                    if value > self.threshold:
                        self.active[slot] = value
                    else:
                        self.active.pop(slot, None)
                self.offset = stream.tell()


class Replay:
    def __init__(self, root, graph, coords):
        folders = sorted(root.glob("voices-*"))
        if not folders:
            raise ValueError("Missing voices-* folders")
        first = json.loads((folders[0]/"run.json").read_text(encoding="utf-8"))
        self.xyz = positions(graph, coords, first["graph_sha256"])
        self.batches = []
        self.pitches = []
        for folder in folders:
            meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
            if any(meta[key] != first[key] for key in ("samples","threshold","graph_sha256","midi")):
                raise ValueError("Inconsistent MIDI batch metadata")
            pitches = meta["pitches"]
            self.batches.append(Voices(folder/"amplitudes.bin",len(self.xyz),meta["samples"],meta["threshold"],pitches))
            self.pitches.extend(pitches)
        self.info = dict(channels=["Все ноты"]+[f"MIDI {p}" for p in self.pitches],
                         samples=first["samples"], amplitude=True, threshold=first["threshold"], recording=first["midi"])
        self.step = 0
        self.lock = threading.Lock()

    def frame(self, channel, step):
        if not 0 <= channel <= len(self.pitches) or not 0 <= step <= self.info["samples"]:
            raise ValueError("Invalid frame")
        selected = self.pitches[channel-1] if channel else None
        with self.lock:
            levels = {}
            for batch in self.batches:
                if step < self.step:
                    batch.reset()
                batch.advance(step)
                for slot, value in batch.active.items():
                    node, lane = divmod(slot, 28)
                    if selected is None or selected == batch.pitches[lane]:
                        levels[node] = max(levels.get(node, 0.), value)
            self.step = step
            indices = np.fromiter(levels, dtype=np.intp)
            return np.column_stack((self.xyz[indices],list(levels.values()))).astype("<f4").tobytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recording",required=True,type=Path)
    p.add_argument("--graph",type=Path,default=DEFAULT_GRAPH)
    p.add_argument("--coordinates",type=Path,default=DEFAULT_COORDS)
    p.add_argument("--no-browser",action="store_true")
    p.add_argument("--port",type=int,default=0)
    args = p.parse_args()
    root = args.recording
    if (root/"amplitudes.bin").is_file():
        root = root.parent
    wav = root/"music.wav"
    size = wav.stat().st_size
    replay = Replay(root,args.graph,args.coordinates)

    class Handler(BaseHTTPRequestHandler):
        def audio(self):
            start, end = 0, size-1
            value = self.headers.get("Range")
            if value:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)",value)
                if match and any(match.groups()):
                    a,b = match.groups()
                    start = int(a) if a else max(0,size-int(b))
                    end = min(int(b),size-1) if a and b else size-1
                else:
                    start = size
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range",f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if value else 200)
            self.send_header("Content-Type","audio/wav")
            self.send_header("Accept-Ranges","bytes")
            if value:
                self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
            remaining = end-start+1
            self.send_header("Content-Length",str(remaining))
            self.end_headers()
            with wav.open("rb") as stream:
                stream.seek(start)
                while remaining:
                    data = stream.read(min(remaining,65536))
                    if not data: break
                    self.wfile.write(data)
                    remaining -= len(data)

        def do_GET(self):
            route = urlsplit(self.path)
            try:
                if route.path == "/music.wav":
                    self.audio()
                    return
                if route.path in ("/","/player.js"):
                    html = route.path == "/"
                    mime = "text/html; charset=utf-8" if html else "text/javascript"
                    body = (HERE/"player"/("index.html" if html else "player.js")).read_bytes()
                elif route.path == "/info":
                    mime,body = "application/json",json.dumps(replay.info).encode()
                elif route.path == "/positions":
                    mime,body = "application/octet-stream",replay.xyz.tobytes()
                elif route.path == "/frame":
                    q = parse_qs(route.query)
                    mime,body = "application/octet-stream",replay.frame(int(q["c"][0]),int(q["t"][0]))
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type",mime)
                self.send_header("Content-Length",str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError,KeyError) as error:
                self.send_error(400,str(error))

        def log_message(self,*args):
            pass

    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(url,flush=True)
        if not args.no_browser: webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
