"""Compare the Java event loop with a synchronous, dense 28-channel reference."""
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np


SOURCE = Path(__file__).resolve().parents[1]
HEADER = struct.Struct("<8sIIIId")
STIMULUS = 2**63 + 123
CHANNELS = 28


def reference_map(node_count, edges, drive, warmup, minimum, threshold):
    phase = np.zeros((node_count, CHANNELS))
    activity = np.zeros_like(phase)
    streak = np.zeros(activity.shape, dtype=np.int32)
    hit = np.zeros(activity.shape, dtype=bool)
    for tick, stimulus in enumerate(drive):
        synaptic = np.zeros_like(phase)
        # The edge list follows the stored row order. Each sum uses its own lane.
        for dest, src, weight in edges:
            synaptic[dest] += weight * activity[src]
        u = 0.4 * synaptic
        u[0] += stimulus
        raw = phase + (math.tau * 10.0 * .001) + u * .001
        phase = raw - math.tau * np.floor((raw + math.pi) * (1. / math.tau))
        for index in zip(*np.nonzero(np.abs(raw) > 1048576.)):
            phase[index] = math.remainder(raw[index], math.tau)
        phase[phase < -math.pi] += math.tau
        phase[phase >= math.pi] -= math.tau
        activity = np.where((np.abs(phase) <= math.pi/2.) & (u > 0.), u, 0.)
        if tick >= warmup:
            streak = np.where(activity > threshold, streak + 1, 0)
            hit |= streak >= minimum
    return hit.T.astype(np.uint8)


def write_graph(path, nodes, edges):
    by_row = np.bincount([dest for dest, _, _ in edges], minlength=nodes)
    with path.open("wb") as f:
        f.write(struct.pack("<8sQQ", b"RINGSCSR", nodes, len(edges)))
        (np.arange(nodes, dtype="<u8") + np.uint64(STIMULUS)).tofile(f)
        np.r_[0, by_row.cumsum()].astype("<u8").tofile(f)
        np.array([src for _, src, _ in edges], dtype="<u4").tofile(f)
        np.array([weight for _, _, weight in edges], dtype="<f8").tofile(f)


class ResponseMapsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.path = Path(cls.tmp.name)
        java = shutil.which("java")
        if not java:
            raise unittest.SkipTest("Java 21+ is required")
        cls.java = java
        # The compiler module is also available in some installations without a javac launcher.
        javac = shutil.which("javac")
        compiler = ([javac, "--release", "21"] if javac else
                    [java, "-m", "jdk.compiler/com.sun.tools.javac.Main", "-source", "21", "-target", "21"])
        subprocess.run([*compiler,
                        "-d", str(cls.path), str(SOURCE / "RingsCpu.java"),
                        str(SOURCE / "RingsCpuMain.java")], check=True)
        # Relays on distant ownership ranges converge with opposite signed weights.
        # Include a self-loop, a feedback cycle and many isolated nodes.
        cls.nodes = 1051
        cls.cancel = 524
        cls.edges = [(1, 0, 1.), (260, 0, 1.), (524, 1, .5), (524, 260, -.5),
                     (525, 0, .5), (525, 525, .25), (788, 0, -1.),
                     (789, 525, .8), (789, 1049, .2), (1049, 789, .5)]
        write_graph(cls.path / "graph.bin", cls.nodes, cls.edges)

    def run_case(self, drive, *, warmup=0, minimum=1):
        threshold = .001
        expected = reference_map(self.nodes, self.edges, drive, warmup, minimum, threshold)
        expected_file = (HEADER.pack(b"RINGSEGR", self.nodes, CHANNELS, len(drive)-warmup,
                                     minimum, threshold) + expected.tobytes())
        drive_file = self.path / "drive.bin"
        with drive_file.open("wb") as f:
            f.write(struct.pack("<8sII", b"RINGSEEG", *drive.shape))
            drive.astype("<f8").tofile(f)
        for workers, eager in ((1, False), (4, False), (4, True)):
            with self.subTest(workers=workers, eager=eager), tempfile.TemporaryDirectory(dir=self.path) as folder:
                prefix = Path(folder) / "run"
                subprocess.run([self.java, "-cp", str(self.path), "RingsCpuMain",
                                "--graph", str(self.path / "graph.bin"), "--drive", str(drive_file),
                                "--output", str(prefix), "--stimulus", str(STIMULUS),
                                "--threads", str(workers), "--threshold", str(threshold),
                                "--min-duration-ms", str(minimum), "--warmup-ms", str(warmup),
                                "--jit-warmup-steps", str(min(len(drive), 10)),
                                *(["--all-phases"] if eager else [])], check=True)
                self.assertEqual(prefix.with_suffix(".responses.bin").read_bytes(), expected_file)
                timing = json.loads(prefix.with_suffix(".timing.json").read_text())
                if eager:
                    self.assertEqual(timing["neuron_lane_updates"], self.nodes * CHANNELS * len(drive))
                else:
                    self.assertLess(timing["materialized_lanes"], self.nodes * CHANNELS // 8)
                    self.assertLess(timing["neuron_lane_updates"], self.nodes * CHANNELS * len(drive) // 8)
        return expected

    def test_changes_cascade_negative_touch_and_phase_edges(self):
        drive = np.zeros((128, CHANNELS))
        drive[23, 0] = 1.                   # Silent phase still inside the output gate.
        drive[24, 1] = 1.                   # One tick later the same pulse is gated out.
        drive[0, 2] = -math.pi * 1000.      # A negative input changes phase, with zero output.
        drive[48:53, 2:4] = 1.
        drive[:12, 4] = 2.
        drive[75:84, 5] = .001              # Exactly the strict threshold at the stimulus.
        drive[96:107, 6] = .004
        drive[100, 27] = 1.                  # Highest lane, after a whole silent cycle.
        drive[4, 26] = -1.e12                 # Large phase uses IEEE remainder.
        drive[16:99, 9:13] = np.sin(np.arange(83)[:, None] / 3. + np.arange(4))
        flags = self.run_case(drive)
        self.assertEqual(list(flags[:7, 0]), [1, 0, 1, 0, 1, 0, 1])
        self.assertEqual(flags[27, 0], 1)
        self.assertFalse(flags[:, self.cancel].any())
        self.assertTrue(flags[:, 1049].any())

    def test_scored_streak_resets_after_warmup_while_state_carries(self):
        drive = np.zeros((15, CHANNELS))
        drive[:7, 0] = 2.       # Already qualified before warmup ends, only two ticks after.
        drive[2:10, 1] = 2.     # Five scored ticks.
        drive[:5, 2] = -400.
        drive[5:10, 2:4] = 1.  # Only the lane without negative history qualifies.
        drive[4:9, 4] = 2.     # Last warmup tick ignored at source, arrives in relay after warmup.
        flags = self.run_case(drive, warmup=5, minimum=5)
        self.assertEqual(list(flags[:5, 0]), [0, 1, 0, 1, 0])
        self.assertEqual(flags[4, 260], 1)


if __name__ == "__main__":
    unittest.main()
