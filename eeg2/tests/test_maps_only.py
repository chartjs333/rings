"""Exercise the compact flags backend through the same entry point as a real recording."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np


def write_inputs(root):
    # Relay pairs share an input. Several consecutive sources stay silent
    # inside the long rows while the surrounding sources turn on and off.
    relays = 1025
    cancel_hub = relays + 1
    live_hub = relays + 2
    nodes = live_hub + 1
    row = [0, 0]
    pre = []
    weights = []
    for relay in range(1, relays + 1):
        pre.append(0)
        weights.append(-1.0 if 33 <= relay <= 96 else 1.0)
        row.append(len(pre))
    for hub in (cancel_hub, live_hub):
        for source in range(1, relays):
            pre.append(source)
            weights.append((1 if source % 2 else -1) / 2048)
        if hub == live_hub:
            pre.append(relays)
            weights.append(0.5)
        row.append(len(pre))

    graph = root / "graph.bin"
    with graph.open("wb") as f:
        f.write(struct.pack("<8sQQ", b"RINGSCSR", nodes, len(pre)))
        np.arange(nodes, dtype="<u8").tofile(f)
        np.asarray(row, dtype="<i8").tofile(f)
        np.asarray(pre, dtype="<i4").tofile(f)
        np.asarray(weights, dtype="<f8").tofile(f)

    values = np.zeros((320, 28), dtype="<f8")
    values[:4, 1] = 1
    values[:5, 2] = 1
    values[:, 3] = 0.001   # equal to the strict response threshold at the stimulus
    values[:4, 4] = 1
    values[5:9, 4] = 1
    values[302:313, 5] = 1
    # A negative first input shifts the stimulus phase by half a turn without a
    # positive response. Now the gate is open during the pulse spanning step 256.
    values[0, 6] = -1000 * np.pi
    values[253:258, 6] = 1
    values[:, 8:] = np.sin(np.arange(320)[:, None] * 0.13 + np.arange(20))
    drive = root / "drive.bin"
    with drive.open("wb") as f:
        f.write(struct.pack("<8sII", b"RINGSEEG", *values.shape))
        values.tofile(f)
    return graph, drive, nodes, cancel_hub, live_hub


class MapsOnlyTest(unittest.TestCase):
    def test_flags_match_queue(self):
        try:
            import cupy
        except ImportError:
            self.skipTest("CuPy unavailable")
        try:
            devices = cupy.cuda.runtime.getDeviceCount()
        except cupy.cuda.runtime.CUDARuntimeError as exc:
            if exc.status not in (35, 100):  # insufficient driver / no device
                raise
            self.skipTest("CUDA device unavailable")
        if not devices:
            self.skipTest("CUDA device unavailable")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            graph, drive, nodes, cancel_hub, live_hub = write_inputs(root)
            engine = Path(__file__).resolve().parents[1] / "engine.py"
            for mode in ("group-only", "maps-only"):
                out = root / mode
                out.mkdir()
                subprocess.run([sys.executable, str(engine), "--graph", str(graph), "--drive", str(drive),
                                "--output", str(out / "run"), "--stimulus", "0", "--threshold", ".001",
                                "--min-duration-ms", "5", "--" + mode],
                               env=dict(os.environ, RINGS_EEG2_BACKEND="queue"), check=True)
            full = (root / "group-only" / "run.responses.bin").read_bytes()
            compact = root / "maps-only"
            self.assertEqual([p.name for p in compact.iterdir()], ["run.responses.bin"])
            self.assertEqual((compact / "run.responses.bin").read_bytes(), full)

            header = struct.Struct("<8sIIIId")
            self.assertEqual(header.unpack_from(full), (b"RINGSEGR", nodes, 28, 320, 5, .001))
            flags = np.frombuffer(full, np.uint8, offset=header.size).reshape(28, nodes)
            np.testing.assert_array_equal(flags[:8, 0], [0, 0, 1, 0, 0, 1, 1, 0])
            self.assertFalse(np.any(flags[:, 33:97]))
            self.assertFalse(np.any(flags[:, cancel_hub]))
            self.assertEqual(flags[5, live_hub], 1)


if __name__ == "__main__":
    unittest.main()
