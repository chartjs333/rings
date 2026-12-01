"""Verify exactness of the ported EEG CPU optimizations (4-byte packed tiles, candidate upper-bound
pruning, dead-channel elimination, independent per-channel clocks with dynamic SIMD strides and
sparse outgoing bursts, O(1) zero-tick lockstep skip, and split AVX2 evalNibblesVec kernel).
"""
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

CHANNEL_HASH_DRIVER = r"""
import java.io.*;
import java.nio.*;
import java.nio.channels.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

public final class ChannelHashVerify {
    private static void readFully(FileChannel ch, ByteBuffer b) throws IOException {
        while (b.hasRemaining()) if (ch.read(b) < 0) throw new EOFException();
    }

    private static Object[] readGraph(Path path, long stimId) throws IOException {
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer hdr = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, hdr); hdr.flip();
            hdr.position(8);
            int n = (int) hdr.getLong();
            int m = (int) hdr.getLong();
            ByteBuffer ids = ByteBuffer.allocate(n * 8).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, ids); ids.flip();
            int stim = -1;
            for (int i = 0; i < n; i++) if (ids.getLong() == stimId) stim = i;
            ByteBuffer rb = ByteBuffer.allocate((n + 1) * 8).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, rb); rb.flip();
            int[] row = new int[n + 1];
            for (int i = 0; i <= n; i++) row[i] = (int) rb.getLong();
            ByteBuffer pb = ByteBuffer.allocate(m * 4).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, pb); pb.flip();
            int[] pre = new int[m];
            pb.asIntBuffer().get(pre);
            ByteBuffer wb = ByteBuffer.allocate(m * 8).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, wb); wb.flip();
            double[] w = new double[m];
            wb.asDoubleBuffer().get(w);
            return new Object[]{row, pre, w, stim, n};
        }
    }

    private static double[] readDrive(Path path) throws IOException {
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer hdr = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, hdr); hdr.flip();
            hdr.position(8);
            int steps = hdr.getInt();
            int chans = hdr.getInt();
            ByteBuffer body = ByteBuffer.allocate(steps * chans * 8).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, body); body.flip();
            double[] d = new double[steps * chans];
            body.asDoubleBuffer().get(d);
            return d;
        }
    }

    public static void main(String[] args) throws Exception {
        Path graphPath = Path.of(args[0]);
        Path drivePath = Path.of(args[1]);
        long stimId = Long.parseUnsignedLong(args[2]);
        int threads = Integer.parseInt(args[3]);
        int warmup = Integer.parseInt(args[4]);
        double threshold = Double.parseDouble(args[5]);
        int minimum = Integer.parseInt(args[6]);

        Object[] g = readGraph(graphPath, stimId);
        int[] row = (int[]) g[0], pre = (int[]) g[1];
        double[] w = (double[]) g[2];
        int stim = (int) g[3], n = (int) g[4];
        double[] drive = readDrive(drivePath);
        int steps = drive.length / RingsCpu.CHANNELS;

        RingsCpu engine = new RingsCpu(row, pre, w, stim, threads);

        // 1. Reference lockstep allPhases=true per-channel bitwise hashes
        long[][] refOut = new long[steps][RingsCpu.CHANNELS];
        long[][] refPh = new long[steps][RingsCpu.CHANNELS];
        RingsCpu.Result refRes = engine.run(drive, warmup, threshold, minimum, true, (step, outArr, phArr) -> {
            for (int c = 0; c < RingsCpu.CHANNELS; c++) {
                long oh = 0xcbf29ce484222325L, ph = 0xcbf29ce484222325L;
                for (int i = 0; i < n; i++) {
                    int idx = i * RingsCpu.CHANNELS + c;
                    oh = (oh ^ Double.doubleToRawLongBits(outArr[idx])) * 0x100000001b3L;
                    ph = (ph ^ Double.doubleToRawLongBits(phArr[idx])) * 0x100000001b3L;
                }
                refOut[step][c] = oh;
                refPh[step][c] = ph;
            }
        });

        // 2. Shared-phase lockstep per-channel bitwise hashes
        long[][] lkOut = new long[steps][RingsCpu.CHANNELS];
        long[][] lkPh = new long[steps][RingsCpu.CHANNELS];
        RingsCpu.Result lkRes = engine.run(drive, warmup, threshold, minimum, false, (step, outArr, phArr) -> {
            for (int c = 0; c < RingsCpu.CHANNELS; c++) {
                long oh = 0xcbf29ce484222325L, ph = 0xcbf29ce484222325L;
                for (int i = 0; i < n; i++) {
                    int idx = i * RingsCpu.CHANNELS + c;
                    oh = (oh ^ Double.doubleToRawLongBits(outArr[idx])) * 0x100000001b3L;
                    ph = (ph ^ Double.doubleToRawLongBits(phArr[idx])) * 0x100000001b3L;
                }
                lkOut[step][c] = oh;
                lkPh[step][c] = ph;
            }
        });

        // 3. Independent-clock engine per-channel bitwise hashes
        long[][] indOut = new long[steps][RingsCpu.CHANNELS];
        long[][] indPh = new long[steps][RingsCpu.CHANNELS];
        int[][] seen = new int[steps][RingsCpu.CHANNELS];
        RingsCpu.Result indRes = engine.runWithChannelStepHashes(drive, warmup, threshold, minimum,
            (step, origC, outHash, phaseHash, sum, max, nnz) -> {
                indOut[step][origC] = outHash;
                indPh[step][origC] = phaseHash;
                seen[step][origC]++;
            });

        // 4. Default auto run (without observer) for response map & lane counters
        RingsCpu.Result autoRes = engine.run(drive, warmup, threshold, minimum, false);

        int outMismatches = 0, phMismatches = 0, seenMismatches = 0;
        for (int t = 0; t < steps; t++) {
            for (int c = 0; c < RingsCpu.CHANNELS; c++) {
                if (seen[t][c] != 1) seenMismatches++;
                if (lkOut[t][c] != refOut[t][c] || indOut[t][c] != refOut[t][c]) outMismatches++;
                if (lkPh[t][c] != refPh[t][c] || indPh[t][c] != refPh[t][c]) phMismatches++;
            }
        }
        boolean mapEq = Arrays.equals(refRes.qualified(), lkRes.qualified())
            && Arrays.equals(refRes.qualified(), indRes.qualified())
            && Arrays.equals(refRes.qualified(), autoRes.qualified());
        boolean statsEq = (lkRes.materializedLanes() == indRes.materializedLanes())
            && (lkRes.materializedLanes() == autoRes.materializedLanes())
            && (lkRes.neuronLaneUpdates() == indRes.neuronLaneUpdates())
            && (lkRes.neuronLaneUpdates() == autoRes.neuronLaneUpdates());

        System.out.printf(Locale.ROOT,
            "{\"kernel\":\"%s\",\"out_mismatches\":%d,\"phase_mismatches\":%d,\"seen_mismatches\":%d,\"map_eq\":%s,\"stats_eq\":%s,\"mat\":%d,\"updates\":%d}%n",
            engine.kernelName(), outMismatches, phMismatches, seenMismatches, mapEq, statsEq,
            autoRes.materializedLanes(), autoRes.neuronLaneUpdates());
        if (outMismatches != 0 || phMismatches != 0 || seenMismatches != 0 || !mapEq || !statsEq) {
            System.exit(2);
        }
    }
}
"""


def write_drive(path: Path, drive: np.ndarray) -> None:
    with path.open("wb") as f:
        f.write(struct.pack("<8sII", b"RINGSEEG", *drive.shape))
        drive.astype("<f8").tofile(f)


class EegOptimizationsTest(unittest.TestCase):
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
        cls.driver_src = cls.path / "ChannelHashVerify.java"
        cls.driver_src.write_text(CHANNEL_HASH_DRIVER, encoding="utf-8")

        cls.scalar_dir = cls.path / "scalar_cls"
        cls.vec_dir = cls.path / "vec_cls"
        cls.scalar_dir.mkdir()
        cls.vec_dir.mkdir()
        compiler = ([javac, "--release", "21"] if javac else
                    [java, "-m", "jdk.compiler/com.sun.tools.javac.Main", "-source", "21", "-target", "21"])
        subprocess.run([*compiler, "-encoding", "UTF-8", "-d", str(cls.scalar_dir),
                        str(SOURCE / "RingsCpu.java"), str(SOURCE / "RingsCpuMain.java"),
                        str(cls.driver_src)], check=True)

        vec_compiler = ([javac, "--add-modules", "jdk.incubator.vector"] if javac else
                        [java, "-m", "jdk.compiler/com.sun.tools.javac.Main",
                         "--add-modules", "jdk.incubator.vector"])
        res = subprocess.run([*vec_compiler, "-encoding", "UTF-8", "-d", str(cls.vec_dir),
                              str(SOURCE / "RingsCpu.java"), str(SOURCE / "RingsCpuMain.java"),
                              str(SOURCE / "RingsVectorKernels.java"), str(cls.driver_src)],
                             capture_output=True, text=True)
        cls.has_vector = (res.returncode == 0)

        # Build a 2560-node strictly sorted normalized graph (>= 2048 -> tiled packed engine)
        cls.nodes = 2560
        rng = np.random.default_rng(2026)
        adj = [dict() for _ in range(cls.nodes)]
        for dst in range(1, 40):
            adj[dst][0] = 1.0 if dst % 3 != 0 else -0.75
        adj[100][1] = 0.5
        adj[100][2] = -0.5
        adj[50][0] = 0.8
        adj[50][50] = 0.2
        for dst in range(cls.nodes):
            if dst == 100:
                continue
            comm = dst // 160
            for _ in range(int(rng.integers(2, 7))):
                src = int(comm * 160 + rng.integers(0, 160)) if rng.random() < 0.7 else int(rng.integers(0, cls.nodes))
                adj[dst][src] = (1.0 if src % 4 != 0 else -1.0) * float(rng.integers(1, 5))
        edges = []
        for dst in range(cls.nodes):
            items = sorted(adj[dst].items())
            norm = max(1.0, sum(abs(w) for _, w in items))
            for src, w in items:
                edges.append((dst, src, w / norm))
        cls.edges = edges
        cls.graph_path = cls.path / "graph_norm.bin"
        write_graph(cls.graph_path, cls.nodes, cls.edges)

        # Unnormalized high-weight graph (forces computeUnitBound fallback when weights > 1)
        unnorm_edges = [(dst, src, w * 4.5) for (dst, src, w) in edges]
        cls.unnorm_edges = unnorm_edges
        cls.unnorm_graph_path = cls.path / "graph_unnorm.bin"
        write_graph(cls.unnorm_graph_path, cls.nodes, cls.unnorm_edges)

    def _run_verify(self, graph_path, drive_path, threads, warmup, threshold, minimum, mode="auto", use_vector=True):
        cls_dir = self.vec_dir if (use_vector and self.has_vector) else self.scalar_dir
        extra = ["--add-modules", "jdk.incubator.vector"] if (use_vector and self.has_vector) else []
        cmd = [self.java, "-XX:-UseFMA", *extra, f"-Drings.cpu.mode={mode}",
               "-cp", str(cls_dir), "ChannelHashVerify",
               str(graph_path), str(drive_path), str(STIMULUS),
               str(threads), str(warmup), str(threshold), str(minimum)]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_indep_bitwise_phases_amplitudes_dead_channels_and_compaction(self):
        """Exercises dead channels, closed-gate-only positive channels, staggered bursts, compaction across
        nibble boundaries (24->20->16->12->8->4), sleep/wake gaps, huge IEEEremainder phases, and warmup."""
        steps = 140
        drive = np.zeros((steps, CHANNELS), dtype=np.float64)
        # Ch 0..3: completely dead (zero or negative only)
        drive[:, 0] = 0.0
        drive[:, 1] = -0.5
        drive[10:40, 2] = -2.0
        # Ch 3: positive ONLY during closed 10Hz gate (t in 35..60 -> |phi| > pi/2 -> openCount == 0!)
        drive[35:60, 3] = 0.5
        # Ch 4..7: short early burst (triggers compaction after t=25)
        drive[0:20, 4:8] = 2.0
        # Ch 8..13: delayed mid burst (exercises leading silence skip + sleep/wake + compaction)
        drive[70:115, 8:14] = 1.8
        # Ch 14: negative phase shift + wake
        drive[0, 14] = -math.pi * 1000.0
        drive[80:120, 14] = 2.2
        # Ch 15: huge IEEEremainder phase
        drive[5, 15] = -1.0e12
        drive[90:130, 15] = 1.5
        # Ch 16..21: two bursts separated by long silent gap (tests bulk sleep + Case 0 jump + sparse burst)
        drive[0:18, 16:22] = 1.6
        drive[85:135, 16:22] = 2.1
        # Ch 22..25: exact threshold boundary & continuous oscillation across 10 Hz cycle
        t = np.arange(steps)
        drive[:, 22] = 0.001
        drive[:, 23:26] = 1.4 * np.sin(2.0 * np.pi * t[:, None] / 41.0 + np.arange(3) * 0.5)
        # Ch 26..27: late single burst right at end
        drive[110:138, 26:28] = 2.5

        drive_path = self.path / "drive_indep.bin"
        write_drive(drive_path, drive)

        for use_vec in ([False, True] if self.has_vector else [False]):
            for threads in (1, 4):
                with self.subTest(vector=use_vec, threads=threads):
                    res = self._run_verify(self.graph_path, drive_path, threads, 12, 0.001, 5,
                                           mode="indep", use_vector=use_vec)
                    self.assertEqual(res["out_mismatches"], 0)
                    self.assertEqual(res["phase_mismatches"], 0)
                    self.assertEqual(res["seen_mismatches"], 0)
                    self.assertTrue(res["map_eq"])
                    self.assertTrue(res["stats_eq"])
                    self.assertEqual(res["kernel"], "vector-256" if use_vec else "scalar")

        # Also verify exact response map bytes against dense NumPy float64 reference via CLI
        expected = reference_map(self.nodes, self.edges, drive, 12, 5, 0.001)
        expected_file = HEADER.pack(b"RINGSEGR", self.nodes, CHANNELS, steps - 12, 5, 0.001) + expected.tobytes()
        with tempfile.TemporaryDirectory(dir=self.path) as folder:
            prefix = Path(folder) / "cli_indep"
            cls_dir = self.vec_dir if self.has_vector else self.scalar_dir
            extra = ["--add-modules", "jdk.incubator.vector"] if self.has_vector else []
            subprocess.run([self.java, "-XX:-UseFMA", *extra, "-cp", str(cls_dir), "RingsCpuMain",
                            "--graph", str(self.graph_path), "--drive", str(drive_path),
                            "--stimulus", str(STIMULUS), "--output", str(prefix),
                            "--threads", "4", "--warmup-ms", "12", "--threshold", "0.001",
                            "--min-duration-ms", "5", "--jit-warmup-steps", "10"], check=True)
            self.assertEqual(prefix.with_suffix(".responses.bin").read_bytes(), expected_file)

    def test_dense_lockstep_zero_tick_skip_exactness(self):
        """All 28 channels active synchronously across two 10Hz cycles with a 45ms silent gap -> triggers
        lockstep O(1) zero-tick fast-forward and must match allPhases and NumPy reference bit-for-bit."""
        steps = 120
        drive = np.zeros((steps, CHANNELS), dtype=np.float64)
        # Cycle 0 open window (0..22) and Cycle 1 open window (76..115), silent gap in 23..75
        drive[0:22, :] = 1.5 + 0.05 * np.arange(CHANNELS)
        drive[76:115, :] = 2.0 + 0.03 * np.arange(CHANNELS)
        drive_path = self.path / "drive_dense_skip.bin"
        write_drive(drive_path, drive)

        expected = reference_map(self.nodes, self.edges, drive, 5, 4, 0.001)
        expected_file = HEADER.pack(b"RINGSEGR", self.nodes, CHANNELS, steps - 5, 4, 0.001) + expected.tobytes()

        for mode in ("auto", "lockstep", "indep"):
            for threads in (1, 4):
                with self.subTest(mode=mode, threads=threads), tempfile.TemporaryDirectory(dir=self.path) as folder:
                    res = self._run_verify(self.graph_path, drive_path, threads, 5, 0.001, 4,
                                           mode=mode, use_vector=self.has_vector)
                    self.assertEqual(res["out_mismatches"], 0)
                    self.assertEqual(res["phase_mismatches"], 0)
                    self.assertTrue(res["map_eq"])
                    self.assertTrue(res["stats_eq"])
                    prefix = Path(folder) / "run"
                    cls_dir = self.vec_dir if self.has_vector else self.scalar_dir
                    extra = ["--add-modules", "jdk.incubator.vector"] if self.has_vector else []
                    subprocess.run([self.java, "-XX:-UseFMA", *extra, f"-Drings.cpu.mode={mode}",
                                    "-cp", str(cls_dir), "RingsCpuMain",
                                    "--graph", str(self.graph_path), "--drive", str(drive_path),
                                    "--stimulus", str(STIMULUS), "--output", str(prefix),
                                    "--threads", str(threads), "--warmup-ms", "5", "--threshold", "0.001",
                                    "--min-duration-ms", "4", "--jit-warmup-steps", "5"], check=True)
                    self.assertEqual(prefix.with_suffix(".responses.bin").read_bytes(), expected_file)

    def test_edge_cases_zero_threshold_unnormalized_and_all_dead(self):
        """Verifies exact fallback for threshold=0.0, unnormalized large-weight graphs, and all-dead drives."""
        steps = 40
        drive = np.zeros((steps, CHANNELS), dtype=np.float64)
        drive[5:25, :12] = 0.4
        drive_path = self.path / "drive_edge.bin"
        write_drive(drive_path, drive)

        # 1. threshold == 0.0 (bypasses candidate pruning)
        res0 = self._run_verify(self.graph_path, drive_path, 4, 0, 0.0, 3, mode="auto", use_vector=self.has_vector)
        self.assertEqual(res0["out_mismatches"], 0)
        self.assertEqual(res0["phase_mismatches"], 0)
        self.assertTrue(res0["map_eq"])
        self.assertTrue(res0["stats_eq"])

        # 2. Unnormalized graph (computeUnitBound fallback)
        res_un = self._run_verify(self.unnorm_graph_path, drive_path, 4, 0, 0.001, 3,
                                  mode="auto", use_vector=self.has_vector)
        self.assertEqual(res_un["out_mismatches"], 0)
        self.assertEqual(res_un["phase_mismatches"], 0)
        self.assertTrue(res_un["map_eq"])
        self.assertTrue(res_un["stats_eq"])

        # 3. All-dead negative-only drive (liveCount == 0)
        dead_drive = np.full((steps, CHANNELS), -0.5, dtype=np.float64)
        dead_drive[10:20, 3] = 0.0
        dead_path = self.path / "drive_dead.bin"
        write_drive(dead_path, dead_drive)
        res_dead = self._run_verify(self.graph_path, dead_path, 4, 0, 0.001, 5,
                                    mode="auto", use_vector=self.has_vector)
        self.assertEqual(res_dead["out_mismatches"], 0)
        self.assertEqual(res_dead["phase_mismatches"], 0)
        self.assertTrue(res_dead["map_eq"])
        self.assertTrue(res_dead["stats_eq"])


if __name__ == "__main__":
    unittest.main()
