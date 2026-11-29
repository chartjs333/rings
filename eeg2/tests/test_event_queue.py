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
    def compare_with_ordered(self, candidate, profile=False):
        try:
            import cupy
        except ImportError:
            self.skipTest("CuPy unavailable")
        if not cupy.cuda.runtime.getDeviceCount():
            self.skipTest("CUDA device unavailable")
        if candidate == "delta" and int(cupy.cuda.Device().compute_capability) < 60:
            self.skipTest("Delta mode requires native float64 atomic adds")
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
            values[90:130, 1::4] = 0.0
            values[::7, 2::4] = 1e-15
            values[:, 3::4] = np.sin(np.arange(320)[:, None]*.17)
            with drive.open("wb") as f:
                f.write(struct.pack("<8sII", b"RINGSEEG", *values.shape))
                values.tofile(f)
            ids = root / "ids.txt"
            ids.write_text("0\n1\n2\n3\n4\n")
            for backend in ("ordered", candidate):
                out = root / backend
                out.mkdir()
                subprocess.run([sys.executable, str(engine), "--graph", str(graph), "--drive", str(drive),
                                "--output", str(out/"run"), "--threshold", ".001", "--stimulus", "0",
                                "--min-duration-ms", "5", "--trace-ids", str(ids), "--trace", str(out/"trace.csv"),
                                "--group-only", *(["--profile-queue"] if profile and backend == candidate else [])], env=dict(os.environ, RINGS_EEG2_BACKEND=backend), check=True)
            reference = root / "ordered"
            result = root / candidate
            if profile:
                import json
                times = json.loads((result / "queue_timing.json").read_text())["cuda_seconds"]
                stages = {"publish", "neuron_update"}
                stages.update(("scatter_delta", "rebase") if candidate == "delta" else ("deliver_notifications", "refresh_dirty_inputs"))
                self.assertEqual(set(times), stages)
                self.assertTrue(all(np.isfinite(x) and x >= 0 for x in times.values()))
            flags = (reference / "run.responses.bin").read_bytes()
            # This graph has responders and silent nodes, including a node with no inputs.
            payload = flags[struct.calcsize("<8sIIIId"):]
            self.assertEqual(set(payload), {0, 1})
            self.assertEqual(flags, (result / "run.responses.bin").read_bytes())
            if candidate == "queue":
                for name in ("run.activity.bin", "trace.csv", "responders.csv"):
                    self.assertEqual((reference/name).read_bytes(), (result/name).read_bytes(), name)
                return

            header = struct.pack("<8sII", b"RINGSEGA", *values.shape)
            activity = []
            traces = []
            for directory in (reference, result):
                with (directory/"run.activity.bin").open("rb") as stream:
                    self.assertEqual(stream.read(len(header)), header)
                    activity.append(np.fromfile(stream, dtype="<f8").reshape(values.shape))
                traces.append(np.loadtxt(directory/"trace.csv", delimiter=",", skiprows=1))
            # Delta additions can round differently even when qualifying nodes match.
            np.testing.assert_array_equal(traces[0][:, :3], traces[1][:, :3])
            for expected, actual in ((activity[0], activity[1]), (traces[0][:, 3], traces[1][:, 3])):
                self.assertTrue(np.isfinite(actual).all() and np.isfinite(expected).all())
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)

    def test_queue_matches_ordered(self):
        self.compare_with_ordered("queue")

    def test_profiled_queue_matches_ordered(self):
        self.compare_with_ordered("queue", profile=True)

    def test_profiled_delta_against_ordered(self):
        self.compare_with_ordered("delta", profile=True)

    def test_delta_against_ordered(self):
        self.compare_with_ordered("delta")


if __name__ == "__main__":
    unittest.main()
