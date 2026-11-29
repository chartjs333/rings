"""Compare event and ordered EEG engines on a recurrent graph when CUDA is available."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np


class QueueTest(unittest.TestCase):
    def test_queue_matches_ordered(self):
        try:
            import cupy
        except ImportError:
            self.skipTest("CuPy unavailable")
        if not cupy.cuda.runtime.getDeviceCount():
            self.skipTest("CUDA device unavailable")
        engine = Path(__file__).resolve().parents[1] / "engine.py"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            graph = root / "graph.bin"
            drive = root / "drive.bin"
            n = 5
            with graph.open("wb") as f:
                f.write(struct.pack("<8sQQ", b"RINGSCSR", n, 6))
                np.arange(n, dtype="<u8").tofile(f)
                np.array([0, 1, 2, 5, 6, 6], "<i8").tofile(f)
                np.array([2, 0, 0, 1, 2, 2], "<i4").tofile(f)
                np.array([-.2, .3, .2, .5, -.2, .1], "<f8").tofile(f)
            values = np.zeros((320, 28), dtype="<f8")
            values[:, 1::4] = 0.6
            values[::7, 2::4] = 1e-15
            values[:, 3::4] = np.sin(np.arange(320)[:, None]*.17)
            with drive.open("wb") as f:
                f.write(struct.pack("<8sII", b"RINGSEEG", *values.shape))
                values.tofile(f)
            ids = root / "ids.txt"
            ids.write_text("0\n1\n2\n3\n4\n")
            for backend in ("ordered", "queue"):
                out = root / backend
                out.mkdir()
                subprocess.run([sys.executable, str(engine), "--graph", str(graph), "--drive", str(drive),
                                "--output", str(out/"run"), "--threshold", ".001", "--stimulus", "0",
                                "--min-duration-ms", "5", "--trace-ids", str(ids), "--trace", str(out/"trace.csv"),
                                "--group-only"], env=dict(os.environ, RINGS_EEG2_BACKEND=backend), check=True)
            for name in ("run.responses.bin", "run.activity.bin", "trace.csv", "responders.csv"):
                self.assertEqual((root/"ordered"/name).read_bytes(), (root/"queue"/name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
