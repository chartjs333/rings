"""Verify the recursive-bisection tiled path (nodes >= 2048) with both scalar and Vector API kernels."""
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from test_response_maps import CHANNELS, HEADER, STIMULUS, reference_map, write_graph

SOURCE = Path(__file__).resolve().parents[1]


def reference_step_hashes(node_count, edges, drive):
    """Return per-step FNV-1a bitwise hashes of outputs and phases matching RingsCpuMain --step-hashes."""
    phase = np.zeros((node_count, CHANNELS), dtype=np.float64)
    activity = np.zeros_like(phase)
    rows = []
    for tick, stimulus in enumerate(drive):
        synaptic = np.zeros_like(phase)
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
        activity = np.where((np.abs(phase) <= math.pi / 2.) & (u > 0.), u, 0.)
        rows.append((tick, float(activity.sum()), float(activity.max()), int(np.count_nonzero(activity))))
    return rows


class TiledExactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.path = Path(cls.tmp.name)
        java = shutil.which("java")
        if not java:
            raise unittest.SkipTest("Java 21+ is required")
        cls.java = java
        javac = shutil.which("javac")
        cls.scalar_dir = cls.path / "scalar_cls"
        cls.vec_dir = cls.path / "vec_cls"
        cls.scalar_dir.mkdir()
        cls.vec_dir.mkdir()
        compiler = ([javac, "--release", "21"] if javac else
                    [java, "-m", "jdk.compiler/com.sun.tools.javac.Main", "-source", "21", "-target", "21"])
        subprocess.run([*compiler, "-encoding", "UTF-8", "-d", str(cls.scalar_dir),
                        str(SOURCE / "RingsCpu.java"), str(SOURCE / "RingsCpuMain.java")], check=True)
        vec_compiler = ([javac, "--add-modules", "jdk.incubator.vector"] if javac else
                        [java, "-m", "jdk.compiler/com.sun.tools.javac.Main",
                         "--add-modules", "jdk.incubator.vector"])
        res = subprocess.run([*vec_compiler, "-encoding", "UTF-8", "-d", str(cls.vec_dir),
                              str(SOURCE / "RingsCpu.java"), str(SOURCE / "RingsCpuMain.java"),
                              str(SOURCE / "RingsVectorKernels.java")], capture_output=True, text=True)
        cls.has_vector = (res.returncode == 0)

        # Build a 2560-node strictly-sorted CSR graph (>= 2048 -> exercises recursive bisection tiled path!)
        # Includes excitatory/inhibitory hubs, exact cancellation pairs, self-loops, feedback cycles, and clusters.
        cls.nodes = 2560
        rng = np.random.default_rng(783)
        edges = []
        # Deterministic stimulus fan-out and cancellation nodes
        adj = [dict() for _ in range(cls.nodes)]
        for dst in range(1, 32):
            adj[dst][0] = 1.0 if dst % 3 != 0 else -0.8
        # Exact cancellation node 100 receives +0.5 from 1 and -0.5 from 2
        adj[100][1] = 0.5
        adj[100][2] = -0.5
        # Self-loop and feedback cycles
        adj[50][0] = 0.7
        adj[50][50] = 0.25
        adj[2500][50] = 0.8
        adj[2500][2501] = 0.2
        adj[2501][2500] = 0.5
        # Clustered random edges across 16 communities
        for dst in range(cls.nodes):
            if dst == 100:
                continue
            comm = dst // 160
            k_in = int(rng.integers(2, 9))
            for _ in range(k_in):
                if rng.random() < 0.75:
                    src = int(comm * 160 + rng.integers(0, 160))
                else:
                    src = int(rng.integers(0, cls.nodes))
                sign = 1.0 if (src % 4 != 0) else -1.0
                adj[dst][src] = sign * float(rng.integers(1, 6))
        # Row-normalize by max(1, sum(abs(row))) and sort ascending by pre
        for dst in range(cls.nodes):
            items = sorted(adj[dst].items())
            norm = max(1.0, sum(abs(w) for _, w in items))
            for src, w in items:
                edges.append((dst, src, w / norm))
        cls.edges = edges
        write_graph(cls.path / "graph_tiled.bin", cls.nodes, cls.edges)

    def test_tiled_scalar_and_vector_match_reference_maps_and_step_hashes(self):
        rng = np.random.default_rng(12345)
        steps = 80
        drive = np.zeros((steps, CHANNELS), dtype=np.float64)
        # Mix of continuous EEG-like waves, silence->wakeup gaps, negative pulses, exact threshold & huge phase
        t = np.arange(steps)
        drive[:, :10] = 1.5 * np.sin(2 * np.pi * t[:, None] / 37.0 + np.arange(10) * 0.4)
        drive[15:30, 10:14] = 0.0          # explicit sleep gap after activity
        drive[:15, 10:14] = 2.0
        drive[30:55, 10:14] = 2.5          # wake-up after sleep!
        drive[0, 14] = -math.pi * 1000.0   # negative phase shift
        drive[40:60, 14] = 2.0
        drive[4, 15] = -1.0e12             # huge IEEEremainder phase
        drive[20:45, 16:22] = rng.normal(0.3, 1.2, (25, 6))
        drive[5:70, 22] = 0.001            # exact threshold boundary
        drive[10:65, 23:28] = 3.0          # sustained constant positive input (self-switching across +-pi/2!)

        drive_file = self.path / "drive_tiled.bin"
        with drive_file.open("wb") as f:
            f.write(struct.pack("<8sII", b"RINGSEEG", *drive.shape))
            drive.astype("<f8").tofile(f)

        warmup, minimum, threshold = 10, 5, 0.001
        expected = reference_map(self.nodes, self.edges, drive, warmup, minimum, threshold)
        expected_file = (HEADER.pack(b"RINGSEGR", self.nodes, CHANNELS, steps - warmup, minimum, threshold)
                         + expected.tobytes())
        ref_agg = reference_step_hashes(self.nodes, self.edges, drive)

        configs = [
            ("scalar", self.scalar_dir, [], 1, False),
            ("scalar", self.scalar_dir, [], 4, False),
            ("scalar", self.scalar_dir, [], 4, True),
        ]
        if self.has_vector:
            configs.extend([
                ("vector-256", self.vec_dir, ["--add-modules", "jdk.incubator.vector"], 1, False),
                ("vector-256", self.vec_dir, ["--add-modules", "jdk.incubator.vector"], 4, False),
                ("vector-256", self.vec_dir, ["--add-modules", "jdk.incubator.vector"], 4, True),
            ])

        baseline_hashes = None
        for expected_kernel, cls_dir, extra_jvm, workers, eager in configs:
            with self.subTest(kernel=expected_kernel, workers=workers, eager=eager), \
                    tempfile.TemporaryDirectory(dir=self.path) as folder:
                prefix = Path(folder) / "run"
                hash_file = Path(folder) / "steps.jsonl"
                cmd = [self.java, "-XX:-UseFMA", *extra_jvm, "-cp", str(cls_dir), "RingsCpuMain",
                       "--graph", str(self.path / "graph_tiled.bin"), "--drive", str(drive_file),
                       "--output", str(prefix), "--stimulus", str(STIMULUS),
                       "--threads", str(workers), "--threshold", str(threshold),
                       "--min-duration-ms", str(minimum), "--warmup-ms", str(warmup),
                       "--jit-warmup-steps", "10", "--step-hashes", str(hash_file),
                       *(["--all-phases"] if eager else [])]
                subprocess.run(cmd, check=True)
                self.assertEqual(prefix.with_suffix(".responses.bin").read_bytes(), expected_file)
                timing = json.loads(prefix.with_suffix(".timing.json").read_text())
                self.assertEqual(timing["simd_kernel"], expected_kernel)
                if eager:
                    self.assertEqual(timing["neuron_lane_updates"], self.nodes * CHANNELS * steps)
                step_rows = [json.loads(line) for line in hash_file.read_text().splitlines()]
                self.assertEqual(len(step_rows), steps)
                # Verify per-step aggregates match dense NumPy reference closely and hashes match across ALL modes!
                for row, (tick, rsum, rmax, rnnz) in zip(step_rows, ref_agg):
                    self.assertEqual(row["step"], tick)
                    self.assertEqual(row["nnz"], rnnz)
                    self.assertAlmostEqual(row["sum"], rsum, places=11)
                    self.assertAlmostEqual(row["max"], rmax, places=12)
                hashes = [(r["out_hash"], r["phase_hash"]) for r in step_rows]
                if baseline_hashes is None:
                    baseline_hashes = hashes
                else:
                    self.assertEqual(hashes, baseline_hashes, "Bitwise step hash mismatch across modes/threads")


if __name__ == "__main__":
    unittest.main()
