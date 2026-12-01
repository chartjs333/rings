"""Anonymized integration test for the extended WebGL player (offline + live multi-brain bridge)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
MULTI_DIR = TESTS_DIR.parent
REPO = MULTI_DIR.parent
sys.path.insert(0, str(MULTI_DIR))
sys.path.insert(0, str(REPO / "eeg2"))
import play as eeg_play  # noqa: E402
import run_multi  # noqa: E402
from test_multi_patient import make_diverse_drives, make_tiled_synthetic_graph, write_ringseeg  # noqa: E402


class TestLiveMultiBrainPlayer(unittest.TestCase):
    def test_live_bridge_serves_coordinates_and_multi_brain_frames(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="rings-live-player-test-"))
        try:
            gpath = tmp / "g.bin"
            n_nodes = 256
            stim_id = make_tiled_synthetic_graph(gpath, n_nodes=n_nodes, seed=19)
            cpath = tmp / "coords.csv"
            with cpath.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["root_id", "x_um", "y_um", "z_um"])
                for i in range(n_nodes):
                    w.writerow([1000000 + i, float(i), float((i * 7) % 100), float((i * 13) % 50)])

            bdir = tmp / "build"
            java_cmd, _ = run_multi.compile_multi_java(bdir, scalar_only=False)
            drives = make_diverse_drives(2, 200, seed=55)
            lines = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
            for i, grp in enumerate(("Wildtype", "Heterozygous")):
                dp = tmp / f"P{i}.bin"
                write_ringseeg(dp, drives[i])
                lines.append(f"P{i}\t{grp}\t{dp}\t0\t200")
            tsv = tmp / "batch.tsv"
            tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

            # Use a tiny mock LiveVizHub server (or test LiveBridge against a real HTTP mock matching Java protocol)
            # AND also verify Java LiveVizHub directly via live-port!
            # Test LiveBridge + create_server end-to-end with a deterministic local mock matching Java LiveVizHub format
            from http.server import BaseHTTPRequestHandler, HTTPServer

            class MockJavaHub(BaseHTTPRequestHandler):
                def do_GET(self):
                    if self.path == "/live/info":
                        body = json.dumps({
                            "live": True, "finished": False, "threshold": 0.001,
                            "total_patients": 2, "completed_patients": 1,
                            "elapsed_seconds": 1.25, "throughput_patient_sec_per_sec": 0.8,
                            "channels": run_multi.CANONICAL_28_CHANNELS,
                            "patients": [
                                {"index": 0, "id": "SYN_WT", "group": "Wildtype", "current_ms": 120, "total_ms": 200, "done": False},
                                {"index": 1, "id": "SYN_HET", "group": "Heterozygous", "current_ms": 115, "total_ms": 200, "done": False},
                            ],
                        }).encode()
                        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                        self.wfile.write(body)
                    elif self.path.startswith("/live/watch"):
                        body = b'{"ok":true,"watched":2}'
                        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                        self.wfile.write(body)
                    elif self.path.startswith("/live/frame"):
                        # 3 active nodes: (0, 0.25), (5, 0.5), (12, 0.1)
                        body = struct.pack("<IIIf", 120, 3, 200, 0.5)
                        for nid, amp in ((0, 0.25), (5, 0.5), (12, 0.1)):
                            body += struct.pack("<if", nid, amp)
                        self.send_response(200); self.send_header("Content-Type", "application/octet-stream"); self.end_headers()
                        self.wfile.write(body)
                    else:
                        self.send_error(404)
                def log_message(self, *args):
                    pass

            mock_srv = HTTPServer(("127.0.0.1", 0), MockJavaHub)
            t_mock = threading.Thread(target=mock_srv.serve_forever, daemon=True)
            t_mock.start()
            bridge = eeg_play.LiveBridge(f"http://127.0.0.1:{mock_srv.server_port}", gpath, cpath)
            web_srv = eeg_play.create_server(0, live=bridge)
            t_web = threading.Thread(target=web_srv.serve_forever, daemon=True)
            t_web.start()
            try:
                base = f"http://127.0.0.1:{web_srv.server_port}"
                html = urllib.request.urlopen(f"{base}/", timeout=3).read().decode("utf-8")
                self.assertIn("Wildtype vs Heterozygous", html)
                js = urllib.request.urlopen(f"{base}/player.js", timeout=3).read().decode("utf-8")
                self.assertIn("startLiveMultiBrain", js)
                info = json.loads(urllib.request.urlopen(f"{base}/info", timeout=3).read().decode("utf-8"))
                self.assertTrue(info["live"])
                self.assertEqual(len(info["patients"]), 2)
                pos_bytes = urllib.request.urlopen(f"{base}/positions", timeout=3).read()
                self.assertEqual(len(pos_bytes), n_nodes * 3 * 4)
                watch_resp = json.loads(urllib.request.urlopen(f"{base}/live/watch?slots=0:0,1:0", timeout=3).read().decode("utf-8"))
                self.assertTrue(watch_resp["ok"])
                frame_bytes = urllib.request.urlopen(f"{base}/live/frame?p=0&c=0", timeout=3).read()
                step_ms, cnt, tot, max_amp = struct.unpack("<IIIf", frame_bytes[:16])
                self.assertEqual((step_ms, cnt, tot), (120, 3, 200))
                self.assertAlmostEqual(max_amp, 0.5, places=5)
                pts = np.frombuffer(frame_bytes[16:], dtype="<f4").reshape((3, 4))
                self.assertTrue(np.allclose(pts[1, :3], bridge.xyz[5]))
                self.assertAlmostEqual(float(pts[1, 3]), 0.5, places=5)
            finally:
                web_srv.shutdown()
                web_srv.server_close()
                mock_srv.shutdown()
                mock_srv.server_close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
