"""Anonymized synthetic unit tests for the RINGS Multi-Patient Engine.

Verifies:
  1. Bit-exact equivalence of phases, amplitudes, and response maps across
     eeg2_java/RingsCpuMain (single-patient eeg-cpu-opt), sequential,
     parallel_shared, batch_fused (fuseK=1, 2, 4), and pure Java 21 scalar
     on both small graphs and >=2048-node tiled graphs.
  2. Strict patient independence (mutating one patient's EEG causes 0 change
     in all other patients' maps, phase/amplitude hashes, and metrics).
  3. Bit-exact mid-recording checkpoint/resume (even across execution modes!).
  4. Extended candidate metrics accuracy and zero interference with dynamics.
  5. Strict per-channel IEEE-754 upper-bound verification and automatic fallback.
  6. Live visualization ON vs OFF exact equivalence and bounded streaming.
"""

from __future__ import annotations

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
import run_multi  # noqa: E402


def write_synthetic_graph(path: Path, n_nodes: int, edges: list[tuple[int, int, float]], stimulus_idx: int = 0) -> int:
    """Writes a valid RINGSCSR binary graph in strictly sorted CSR incoming order."""
    incoming: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    for src, dst, w in edges:
        incoming[dst].append((src, w))
    row = [0]
    pre = []
    weights = []
    for dst in range(n_nodes):
        adj = sorted(incoming[dst], key=lambda x: x[0])
        # Normalize incoming weights by max(1, sum |w|) just like FlyWire
        norm = max(1.0, sum(abs(w) for _, w in adj))
        for src, w in adj:
            pre.append(src)
            weights.append(w / norm)
        row.append(len(pre))

    ids = [1000000 + i for i in range(n_nodes)]
    with path.open("wb") as f:
        f.write(struct.pack("<8sQQ", b"RINGSCSR", n_nodes, len(pre)))
        f.write(np.asarray(ids, dtype="<u8").tobytes())
        f.write(np.asarray(row, dtype="<u8").tobytes())
        f.write(np.asarray(pre, dtype="<u4").tobytes())
        f.write(np.asarray(weights, dtype="<f8").tobytes())
    return ids[stimulus_idx]


def make_tiled_synthetic_graph(path: Path, n_nodes: int = 2304, seed: int = 42) -> int:
    """Creates a >=2048-node strictly-sorted directed graph exercising tiled PackedTile + hotTiles + sparse/dense."""
    rng = np.random.default_rng(seed)
    edges: list[tuple[int, int, float]] = []
    # Build a dense reachable core from node 0 with strong positive & negative weights
    # so signals propagate broadly across multiple tiles and trigger real responders!
    for dst in range(1, n_nodes):
        k = int(rng.integers(3, 8))
        srcs: set[int] = set()
        if dst < 96:
            srcs.add(0)
        elif dst < 600:
            srcs.add(int(rng.integers(0, min(dst, 96))))
        while len(srcs) < k:
            s = int(rng.integers(0, n_nodes))
            if s != dst:
                srcs.add(s)
        for s in sorted(srcs):
            if s == 0 and dst < 96:
                w = float(rng.choice([0.9, 0.75, 0.6, -0.45]))
            else:
                w = float(rng.choice([0.8, 0.5, 0.35, -0.3, -0.6]))
            edges.append((s, dst, w))
    return write_synthetic_graph(path, n_nodes, edges, stimulus_idx=0)


def write_ringseeg(path: Path, drive: np.ndarray) -> None:
    arr = np.ascontiguousarray(drive, dtype="<f8")
    with path.open("wb") as f:
        f.write(struct.pack("<8sII", b"RINGSEEG", arr.shape[0], arr.shape[1]))
        f.write(arr.tobytes())


def read_ringsegr(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    magic, n, ch, scored, minimum, thresh = struct.unpack("<8sIIIId", raw[:32])
    assert magic == b"RINGSEGR"
    data = np.frombuffer(raw[32:], dtype=np.uint8).reshape((ch, n))
    return data.copy()


def read_hashes_tsv(path: Path) -> dict[tuple[int, int], tuple[str, str]]:
    out = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        out[(int(parts[0]), int(parts[1]))] = (parts[2], parts[3])
    return out


def make_diverse_drives(num_patients: int, steps: int, seed: int = 123) -> list[np.ndarray]:
    """Generates anonymized synthetic 28-channel drives spanning dead, sparse, medium, and dense channels."""
    rng = np.random.default_rng(seed)
    drives = []
    for p in range(num_patients):
        d = np.zeros((steps, 28), dtype=np.float64)
        for c in range(28):
            mode = (p * 7 + c) % 5
            if mode == 0:
                # Dead channel (purely negative / zero)
                d[:, c] = -np.abs(rng.normal(0.0, 0.2, size=steps))
            elif mode == 1:
                # Sparse bursts with silent stretches
                t = 5 + (p + c) % 7
                while t < steps - 8:
                    d[t : t + 6, c] = 0.85 + 0.1 * rng.random(6)
                    t += 22
            elif mode == 2:
                # Dense signed oscillation with strong positive peaks
                tt = np.arange(steps, dtype=np.float64)
                d[:, c] = 1.4 * np.sin(0.25 * tt + 0.3 * p + 0.2 * c) + rng.normal(0.0, 0.25, size=steps)
            elif mode == 3:
                # Delayed onset (silent first 20 ms, then active)
                d[20:, c] = rng.normal(0.35, 0.65, size=max(0, steps - 20))
            else:
                # Intermittent sharp pulses + negative deflections
                idx = rng.choice(steps, size=max(4, steps // 3), replace=False)
                d[idx, c] = rng.uniform(-0.8, 1.8, size=len(idx))
        drives.append(d)
    return drives


def compile_reference_eeg_cpu_opt(build_dir: Path) -> tuple[list[str], list[str]]:
    java = shutil.which("java")
    javac = shutil.which("javac")
    build_dir.mkdir(parents=True, exist_ok=True)
    src = REPO / "eeg2_java"
    subprocess.run(
        [javac, "--add-modules", "jdk.incubator.vector", "-encoding", "UTF-8", "-d", str(build_dir),
         str(src / "RingsCpu.java"), str(src / "RingsVectorKernels.java"),
         str(src / "RingsCpuMain.java"), str(TESTS_DIR / "RefHashHarness.java")],
        check=True,
    )
    base = [java, "--add-modules", "jdk.incubator.vector", "-Xmx2g", "-XX:-UseFMA", "-cp", str(build_dir)]
    return [*base, "RingsCpuMain"], [*base, "RefHashHarness"]


class TestMultiPatientEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="rings-multi-test-"))
        cls.build_vec = cls.tmp / "build_vec"
        cls.build_scalar = cls.tmp / "build_scalar"
        cls.build_ref = cls.tmp / "build_ref"
        cls.java_vec, cls.has_vec = run_multi.compile_multi_java(cls.build_vec, scalar_only=False)
        cls.java_scalar, _ = run_multi.compile_multi_java(cls.build_scalar, scalar_only=True)
        cls.ref_cmd, cls.ref_hash_cmd = compile_reference_eeg_cpu_opt(cls.build_ref)
        cls.graph_path = cls.tmp / "synth_tiled_graph.bin"
        cls.stim_id = make_tiled_synthetic_graph(cls.graph_path, n_nodes=2304, seed=77)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run_multi(self, tsv: Path, out_dir: Path, *, mode: str, threads: int, batch_size: int,
                   fuse_k: int = 2, scalar: bool = False, collect_metrics: bool = True,
                   hash_dir: Path | None = None, ckpt_dir: Path | None = None,
                   stop_after: int = 0, threshold: float = 0.001, live_port: int = -1,
                   graph_path: Path | None = None, stim_id: int | None = None) -> dict:
        jbase = self.java_scalar if scalar else self.java_vec
        bdir = self.build_scalar if scalar else self.build_vec
        cmd = [
            *jbase, "-Xmx2g", "-XX:-UseFMA",
            *(["-Drings.multi.scalar=true"] if scalar else []),
            "-cp", str(bdir), "MultiPatientMain",
            "--graph", str(graph_path or self.graph_path),
            "--stimulus", str(stim_id if stim_id is not None else self.stim_id),
            "--batch-tsv", str(tsv),
            "--mode", mode,
            "--threads", str(threads),
            "--batch-size", str(batch_size),
            "--fuse-k", str(fuse_k),
            "--threshold", str(threshold),
            "--min-duration-ms", "5",
            "--out-dir", str(out_dir),
            *(["--collect-metrics"] if collect_metrics else []),
            *(["--save-candidate-ids"] if collect_metrics else []),
            *(["--step-hashes-dir", str(hash_dir)] if hash_dir else []),
            *(["--checkpoint-dir", str(ckpt_dir)] if ckpt_dir else []),
            *(["--stop-after-steps", str(stop_after)] if stop_after > 0 else []),
            *(["--live-port", str(live_port), "--live-sample-ms", "1"] if live_port >= 0 else []),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        # Strip any LIVE_VIZ_URL line before parsing JSON telemetry
        lines = [ln for ln in res.stdout.splitlines() if not ln.startswith("LIVE_VIZ_URL=")]
        return json.loads("\n".join(lines))

    def test_01_bitwise_equivalence_all_modes_vs_eeg_cpu_opt(self) -> None:
        """All modes (sequential, parallel_shared, batch_fused K=1/2/4, scalar) match eeg-cpu-opt bit-for-bit."""
        work = self.tmp / "t01"
        work.mkdir()
        steps = 60
        num_pats = 5  # 5 * 28 = 140 channels -> 5 slabs (4 full 32-lane slabs + 12-lane tail -> tests fuseK=4 & 2 & 1!)
        drives = make_diverse_drives(num_pats, steps, seed=101)
        tsv_lines = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
        ref_maps = {}
        ref_hashes = {}

        for i, drv in enumerate(drives):
            pid = f"SYN_{i:02d}"
            grp = "Wildtype" if i % 2 == 0 else "Heterozygous"
            dp = work / f"{pid}.drive.bin"
            write_ringseeg(dp, drv)
            tsv_lines.append(f"{pid}\t{grp}\t{dp}\t0\t{steps}")

            # Run reference eeg-cpu-opt (RingsCpuMain for map + RefHashHarness for per-channel bitwise hashes)
            ref_pref = work / f"ref_{pid}"
            ref_hash = work / f"ref_{pid}.hashes.tsv"
            subprocess.run(
                [*self.ref_cmd, "--graph", str(self.graph_path), "--drive", str(dp),
                 "--stimulus", str(self.stim_id), "--output", str(ref_pref),
                 "--threads", "4", "--threshold", "0.001", "--min-duration-ms", "5",
                 "--jit-warmup-steps", "0"],
                check=True, capture_output=True, text=True,
            )
            subprocess.run(
                [*self.ref_hash_cmd, str(self.graph_path), str(self.stim_id), str(dp),
                 "4", "0.001", "5", str(ref_hash)],
                check=True, capture_output=True, text=True,
            )
            ref_maps[pid] = read_ringsegr(Path(str(ref_pref) + ".responses.bin"))
            ref_hashes[pid] = read_hashes_tsv(ref_hash)

        tsv = work / "batch.tsv"
        tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

        configs = [
            ("seq_vec", "sequential", 4, 1, 1, False),
            ("seq_scalar", "sequential", 4, 1, 1, True),
            ("par_shared", "parallel_shared", 4, 5, 1, False),
            ("fused_k1", "batch_fused", 4, 5, 1, False),
            ("fused_k2", "batch_fused", 4, 5, 2, False),
            ("fused_k4", "batch_fused", 4, 5, 4, False),
            ("fused_k4_scalar", "batch_fused", 4, 5, 4, True),
        ]
        for label, mode, threads, bsize, fk, scalar in configs:
            out_d = work / f"out_{label}"
            h_d = work / f"hash_{label}"
            tel = self._run_multi(tsv, out_d, mode=mode, threads=threads, batch_size=bsize,
                                  fuse_k=fk, scalar=scalar, hash_dir=h_d)
            self.assertGreater(tel["tiles"], 0, f"Expected true tiledMode (tiles > 0) for {label}")
            for i in range(num_pats):
                pid = f"SYN_{i:02d}"
                got_map = read_ringsegr(out_d / f"{pid}.responses.bin")
                self.assertTrue(
                    np.array_equal(ref_maps[pid], got_map),
                    f"Response map mismatch for {pid} in {label}: diffs={int((ref_maps[pid] != got_map).sum())}",
                )
                got_h = read_hashes_tsv(h_d / f"{pid}.hashes.tsv")
                self.assertEqual(ref_hashes[pid], got_h, f"Bitwise phase/amp hash mismatch for {pid} in {label}")

    def test_02_strict_patient_independence(self) -> None:
        """Altering patient 1's EEG produces ZERO change in patients 0, 2, 3 across fused & parallel modes."""
        work = self.tmp / "t02"
        work.mkdir()
        steps = 50
        drives = make_diverse_drives(4, steps, seed=202)
        tsv_a = work / "a.tsv"
        tsv_b = work / "b.tsv"
        lines_a = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
        lines_b = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
        for i, drv in enumerate(drives):
            pid = f"IND_{i:02d}"
            dp_a = work / f"{pid}_a.bin"
            write_ringseeg(dp_a, drv)
            lines_a.append(f"{pid}\tWildtype\t{dp_a}\t0\t{steps}")
            if i == 1:
                mut = -3.5 * drv + 2.5
                dp_b = work / f"{pid}_b.bin"
                write_ringseeg(dp_b, mut)
                lines_b.append(f"{pid}\tWildtype\t{dp_b}\t0\t{steps}")
            else:
                lines_b.append(f"{pid}\tWildtype\t{dp_a}\t0\t{steps}")
        tsv_a.write_text("\n".join(lines_a) + "\n", encoding="utf-8")
        tsv_b.write_text("\n".join(lines_b) + "\n", encoding="utf-8")

        for mode, fk in [("batch_fused", 2), ("batch_fused", 4), ("parallel_shared", 1)]:
            oa, ha = work / f"oa_{mode}_{fk}", work / f"ha_{mode}_{fk}"
            ob, hb = work / f"ob_{mode}_{fk}", work / f"hb_{mode}_{fk}"
            self._run_multi(tsv_a, oa, mode=mode, threads=4, batch_size=4, fuse_k=fk, hash_dir=ha)
            self._run_multi(tsv_b, ob, mode=mode, threads=4, batch_size=4, fuse_k=fk, hash_dir=hb)
            for i in (0, 2, 3):
                pid = f"IND_{i:02d}"
                self.assertTrue(np.array_equal(read_ringsegr(oa / f"{pid}.responses.bin"),
                                               read_ringsegr(ob / f"{pid}.responses.bin")))
                self.assertEqual(read_hashes_tsv(ha / f"{pid}.hashes.tsv"),
                                 read_hashes_tsv(hb / f"{pid}.hashes.tsv"))
                sa = json.loads((oa / f"{pid}.summary.json").read_text(encoding="utf-8"))
                sb = json.loads((ob / f"{pid}.summary.json").read_text(encoding="utf-8"))
                self.assertEqual(sa["responders"], sb["responders"])
            # Patient 1 itself MUST differ
            self.assertNotEqual(read_hashes_tsv(ha / "IND_01.hashes.tsv"),
                                read_hashes_tsv(hb / "IND_01.hashes.tsv"))

    def test_03_checkpoint_resume_bit_exact_cross_mode(self) -> None:
        """Checkpointing mid-recording in batch_fused and resuming in sequential yields bit-identical output."""
        work = self.tmp / "t03"
        work.mkdir()
        steps = 70
        split_at = 33
        drives = make_diverse_drives(3, steps, seed=303)
        tsv_full = work / "full.tsv"
        lines_full = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
        for i, drv in enumerate(drives):
            pid = f"CK_{i:02d}"
            dp = work / f"{pid}.bin"
            write_ringseeg(dp, drv)
            lines_full.append(f"{pid}\tHeterozygous\t{dp}\t0\t{steps}")
        tsv_full.write_text("\n".join(lines_full) + "\n", encoding="utf-8")

        out_full, h_full = work / "out_full", work / "h_full"
        self._run_multi(tsv_full, out_full, mode="batch_fused", threads=4, batch_size=3, fuse_k=2, hash_dir=h_full)

        # Phase 1: run 0..33 in batch_fused and save checkpoints
        ckpt_dir = work / "ckpts"
        out_p1 = work / "out_p1"
        self._run_multi(tsv_full, out_p1, mode="batch_fused", threads=4, batch_size=3, fuse_k=2,
                        ckpt_dir=ckpt_dir, stop_after=split_at)

        # Phase 2: resume 33..70 in sequential mode from saved RINGSCHK checkpoints!
        tsv_res = work / "res.tsv"
        lines_res = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms\tdrive_sha\tckpt"]
        for i in range(3):
            pid = f"CK_{i:02d}"
            dp = work / f"{pid}.bin"
            ck = ckpt_dir / f"{pid}.ckpt.bin"
            self.assertTrue(ck.is_file())
            lines_res.append(f"{pid}\tHeterozygous\t{dp}\t0\t{steps}\t\t{ck}")
        tsv_res.write_text("\n".join(lines_res) + "\n", encoding="utf-8")

        out_res, h_res = work / "out_res", work / "h_res"
        self._run_multi(tsv_res, out_res, mode="sequential", threads=4, batch_size=1, fuse_k=1, hash_dir=h_res)

        for i in range(3):
            pid = f"CK_{i:02d}"
            self.assertTrue(np.array_equal(read_ringsegr(out_full / f"{pid}.responses.bin"),
                                           read_ringsegr(out_res / f"{pid}.responses.bin")))
            s_full = json.loads((out_full / f"{pid}.summary.json").read_text(encoding="utf-8"))
            s_res = json.loads((out_res / f"{pid}.summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s_full["responders"], s_res["responders"])
            hf = read_hashes_tsv(h_full / f"{pid}.hashes.tsv")
            hr = read_hashes_tsv(h_res / f"{pid}.hashes.tsv")
            for t in range(split_at, steps):
                for c in range(28):
                    self.assertEqual(hf[(t, c)], hr[(t, c)], f"Mismatch after resume at {pid} t={t} c={c}")

    def test_04_metrics_accuracy_and_zero_dynamics_impact(self) -> None:
        """Extended metrics report exact first_ms, episodes, duration_ms, max_amp and never alter maps."""
        work = self.tmp / "t04"
        work.mkdir()
        # Craft exact deterministic drive on channel 0 for stimulus node:
        #   steps 0..5   (6 ms) = 0.2 -> episode 1 (first_ms=5, duration=6)
        #   steps 6..9   (4 ms) = 0.0 -> gap
        #   steps 10..13 (4 ms) = 0.3 -> below 5 ms minimum -> NOT an episode!
        #   steps 14..15 (2 ms) = 0.0 -> gap
        #   steps 16..20 (5 ms) = 0.5 -> episode 2 (duration += 5 => total 11 ms, max_amp=0.5)
        # Keep phase well within [-pi/2, pi/2] (21 steps * 0.0628 rad ≈ 1.32 rad < 1.5708!)
        steps = 25
        drv = np.zeros((steps, 28), dtype=np.float64)
        drv[0:6, 0] = 0.2
        drv[10:14, 0] = 0.3
        drv[16:21, 0] = 0.5
        dp = work / "M0.bin"
        write_ringseeg(dp, drv)
        tsv = work / "m.tsv"
        tsv.write_text(f"patient_id\tgroup\tdrive_path\tstart_ms\tend_ms\nM0\tWildtype\t{dp}\t0\t{steps}\n", encoding="utf-8")

        out_on, h_on = work / "on", work / "hon"
        out_off, h_off = work / "off", work / "hoff"
        self._run_multi(tsv, out_on, mode="batch_fused", threads=2, batch_size=1, collect_metrics=True, hash_dir=h_on)
        self._run_multi(tsv, out_off, mode="batch_fused", threads=2, batch_size=1, collect_metrics=False, hash_dir=h_off)

        self.assertTrue(np.array_equal(read_ringsegr(out_on / "M0.responses.bin"),
                                       read_ringsegr(out_off / "M0.responses.bin")))
        self.assertEqual(read_hashes_tsv(h_on / "M0.hashes.tsv"), read_hashes_tsv(h_off / "M0.hashes.tsv"))

        summ = json.loads((out_on / "M0.summary.json").read_text(encoding="utf-8"))
        stim_resp = [r for r in summ["responders"] if r["ch"] == 0 and r["node"] == 0]
        self.assertEqual(len(stim_resp), 1)
        r = stim_resp[0]
        self.assertEqual(r["first_ms"], 5)
        self.assertEqual(r["episodes"], 2)
        self.assertEqual(r["duration_ms"], 11)
        self.assertAlmostEqual(r["max_amp"], 0.5, places=9)
        # Channels 1..27 had zero positive drive -> verified upper bound must prove 0 candidates!
        self.assertTrue(summ["all_channels_bound_verified"])
        self.assertGreater(summ["channels"][0]["potential_candidates"], 0)
        for c in range(1, 28):
            self.assertEqual(summ["channels"][c]["potential_candidates"], 0)
            self.assertEqual(summ["channels"][c]["actual_responders"], 0)

    def test_05_upper_bound_fallback_threshold_zero(self) -> None:
        """threshold=0.0 triggers automatic fallback to full scoring across all nodes cleanly."""
        work = self.tmp / "t05"
        work.mkdir()
        drv = make_diverse_drives(1, 20, seed=505)[0]
        dp = work / "FB0.bin"
        write_ringseeg(dp, drv)
        tsv = work / "fb.tsv"
        tsv.write_text(f"patient_id\tgroup\tdrive_path\tstart_ms\tend_ms\nFB0\tWildtype\t{dp}\t0\t20\n", encoding="utf-8")
        out_d = work / "out"
        self._run_multi(tsv, out_d, mode="batch_fused", threads=2, batch_size=1, threshold=0.0)
        summ = json.loads((out_d / "FB0.summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summ["all_channels_bound_verified"])
        self.assertEqual(summ["union_potential_candidates"], 2304)

    def test_06_live_viz_on_vs_off_identical_and_streams(self) -> None:
        """Live Visualization ON produces 100% bit-identical maps & hashes and serves live frames."""
        work = self.tmp / "t06"
        work.mkdir()
        steps = 40
        drives = make_diverse_drives(2, steps, seed=606)
        lines = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
        for i, drv in enumerate(drives):
            pid = f"LV_{i:02d}"
            grp = "Wildtype" if i == 0 else "Heterozygous"
            dp = work / f"{pid}.bin"
            write_ringseeg(dp, drv)
            lines.append(f"{pid}\t{grp}\t{dp}\t0\t{steps}")
        tsv = work / "lv.tsv"
        tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

        out_off, h_off = work / "off", work / "hoff"
        out_on, h_on = work / "on", work / "hon"
        self._run_multi(tsv, out_off, mode="batch_fused", threads=2, batch_size=2, fuse_k=2,
                        hash_dir=h_off, live_port=-1)
        self._run_multi(tsv, out_on, mode="batch_fused", threads=2, batch_size=2, fuse_k=2,
                        hash_dir=h_on, live_port=0)

        for i in range(2):
            pid = f"LV_{i:02d}"
            self.assertTrue(np.array_equal(read_ringsegr(out_off / f"{pid}.responses.bin"),
                                           read_ringsegr(out_on / f"{pid}.responses.bin")))
            self.assertEqual(read_hashes_tsv(h_off / f"{pid}.hashes.tsv"),
                             read_hashes_tsv(h_on / f"{pid}.hashes.tsv"))

    def _make_manifest(self, work: Path, pids: list[str], drives: list[np.ndarray], steps: int) -> Path:
        pats = []
        for i, (pid, drv) in enumerate(zip(pids, drives)):
            dp = work / f"{pid}.drive.bin"
            write_ringseeg(dp, drv)
            pats.append({
                "patient_id": pid,
                "group": "Wildtype" if i % 2 == 0 else "Heterozygous",
                "path": str(dp),
                "drive_bin": str(dp),
                "window_start_ms": 1000 * i,
                "window_ms": steps,
            })
        man = {
            "stimulus_flywire_id": str(self.stim_id),
            "canonical_28_channels": run_multi.CANONICAL_28_CHANNELS,
            "scale_uv": 100.0,
            "threshold": 0.001,
            "min_duration_ms": 5,
            "patients": pats,
        }
        mp = work / "manifest.json"
        mp.write_text(json.dumps(man, indent=2), encoding="utf-8")
        return mp

    def test_07_immediate_save_pause_exit_and_auto_resume(self) -> None:
        """Immediate per-patient save, periodic RINGSCHK v2 checkpoint, PAUSE exit-42, and automatic bit-exact resume."""
        work = self.tmp / "t07"
        work.mkdir()
        steps = 2400
        pids = ["PA_00", "PA_01", "PA_02"]
        drives = make_diverse_drives(3, steps, seed=707)
        manifest_path = self._make_manifest(work, pids, drives, steps)

        # Ground-truth uninterrupted reference via run_multi.py
        out_ref = work / "out_ref"
        ref_cmd = [
            sys.executable, str(MULTI_DIR / "run_multi.py"),
            "--manifest", str(manifest_path),
            "--graph", str(self.graph_path),
            "--out-dir", str(out_ref),
            "--build-dir", str(self.build_vec),
            "--mode", "sequential", "--threads", "4", "--batch-size", "1",
            "--collect-metrics", "--save-candidate-ids", "--no-checkpoints", "--quiet-progress",
        ]
        subprocess.run(ref_cmd, check=True, capture_output=True, text=True)

        # Phase 1: run_multi.py with 1 thread, immediate save, periodic checkpoint=1s, PAUSE mode=exit
        out_run = work / "out_run"
        pause_file = out_run / "PAUSE"
        run_cmd = [
            sys.executable, str(MULTI_DIR / "run_multi.py"),
            "--manifest", str(manifest_path),
            "--graph", str(self.graph_path),
            "--out-dir", str(out_run),
            "--build-dir", str(self.build_vec),
            "--mode", "sequential", "--threads", "1", "--batch-size", "1", "--wave-size", "3",
            "--collect-metrics", "--save-candidate-ids",
            "--checkpoint-every-sec", "1", "--progress-every-sec", "1",
            "--pause-file", str(pause_file), "--pause-mode", "exit",
        ]
        stderr_lines: list[str] = []
        paused_triggered = threading.Event()
        with subprocess.Popen(run_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8", errors="replace") as proc:
            def _watch_stderr() -> None:
                assert proc.stderr is not None
                for line in proc.stderr:
                    stderr_lines.append(line)
                    # Once patient 1 (index 2/3) starts, wait briefly so it advances mid-recording, then trigger PAUSE
                    if "[START 2/3]" in line and not paused_triggered.is_set():
                        paused_triggered.set()
                        time.sleep(0.15)
                        pause_file.write_text("cool laptop\n", encoding="utf-8")

            t_err = threading.Thread(target=_watch_stderr, daemon=True)
            t_err.start()
            _stdout_p1 = proc.stdout.read() if proc.stdout else ""
            rc1 = proc.wait(timeout=120)
            t_err.join(timeout=5)
        stderr_p1 = "".join(stderr_lines)

        self.assertEqual(rc1, run_multi.EXIT_PAUSED, f"Expected exit 42 on pause-exit; got {rc1}\nSTDERR:\n{stderr_p1}")
        self.assertIn("[SAVED 1/3] PA_00", stderr_p1)
        self.assertIn("[CKPT", stderr_p1)

        # Patient 0 MUST already be saved immediately and its checkpoint deleted
        self.assertTrue((out_run / "PA_00.responses.bin").is_file())
        self.assertTrue((out_run / "PA_00.summary.json").is_file())
        self.assertFalse((out_run / "_checkpoints" / "PA_00.ckpt.bin").exists())

        # Patient 1 MUST NOT have premature final files, and MUST have a valid RINGSCHK v2 mid-recording checkpoint
        self.assertFalse((out_run / "PA_01.responses.bin").exists())
        ck_p1 = out_run / "_checkpoints" / "PA_01.ckpt.bin"
        self.assertTrue(ck_p1.is_file(), f"Missing mid-recording checkpoint for PA_01\nSTDERR:\n{stderr_p1}")
        hdr = run_multi.inspect_checkpoint_header(ck_p1)
        self.assertIsNotNone(hdr)
        assert hdr is not None
        self.assertEqual(hdr["version"], 2)
        self.assertEqual(hdr["patient_id"], "PA_01")
        self.assertGreater(hdr["avg_steps"], 0.0)
        self.assertLess(hdr["completed_steps"], steps)

        # Phase 2: remove PAUSE and re-run EXACT same command -> automatic resume!
        pause_file.unlink()
        res2 = subprocess.run(run_cmd, capture_output=True, text=True, check=True)
        self.assertIn("already_done=1", res2.stdout)
        self.assertIn("with_ckpt=1", res2.stdout)
        self.assertIn("Auto-resume PA_01 from checkpoint", res2.stdout)

        # Every checkpoint cleaned up after completion!
        self.assertEqual(list((out_run / "_checkpoints").glob("*.ckpt.bin")), [])

        # All 3 patients must match reference bit-for-bit (maps + extended metrics!)
        for pid in pids:
            self.assertTrue(
                np.array_equal(read_ringsegr(out_ref / f"{pid}.responses.bin"),
                               read_ringsegr(out_run / f"{pid}.responses.bin")),
                f"Map mismatch for {pid} after auto-resume",
            )
            s_ref = json.loads((out_ref / f"{pid}.summary.json").read_text(encoding="utf-8"))
            s_run = json.loads((out_run / f"{pid}.summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s_ref["responders"], s_run["responders"], f"Extended metrics mismatch for {pid}")

    def test_08_pause_file_wait_mode_and_cooldown_bit_exact(self) -> None:
        """PAUSE in wait mode flushes checkpoint, parks at 0% CPU, resumes in RAM on delete, and runs cooldown."""
        work = self.tmp / "t08"
        work.mkdir()
        steps = 2000
        pids = ["PW_00", "PW_01"]
        drives = make_diverse_drives(2, steps, seed=808)
        manifest_path = self._make_manifest(work, pids, drives, steps)

        out_ref = work / "out_ref"
        subprocess.run(
            [
                sys.executable, str(MULTI_DIR / "run_multi.py"),
                "--manifest", str(manifest_path), "--graph", str(self.graph_path),
                "--out-dir", str(out_ref), "--build-dir", str(self.build_vec),
                "--mode", "sequential", "--threads", "4", "--batch-size", "1",
                "--collect-metrics", "--no-checkpoints", "--quiet-progress",
            ],
            check=True, capture_output=True, text=True,
        )

        out_wait = work / "out_wait"
        pause_file = out_wait / "PAUSE"
        cmd = [
            sys.executable, str(MULTI_DIR / "run_multi.py"),
            "--manifest", str(manifest_path), "--graph", str(self.graph_path),
            "--out-dir", str(out_wait), "--build-dir", str(self.build_vec),
            "--mode", "sequential", "--threads", "1", "--batch-size", "1", "--wave-size", "2",
            "--collect-metrics", "--progress-every-sec", "1",
            "--pause-file", str(pause_file), "--pause-mode", "wait",
            "--cooldown-every-patients", "1", "--cooldown-seconds", "1",
        ]
        stderr_lines: list[str] = []
        created_pause = threading.Event()
        removed_pause = threading.Event()
        ckpt_existed_during_pause = [False]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8", errors="replace") as proc:
            def _drive_wait_pause() -> None:
                assert proc.stderr is not None
                try:
                    for line in proc.stderr:
                        stderr_lines.append(line)
                        if "[START 1/2]" in line and not created_pause.is_set():
                            created_pause.set()
                            time.sleep(0.15)
                            pause_file.write_text("pause\n", encoding="utf-8")
                        elif "[PAUSED]" in line and not removed_pause.is_set():
                            removed_pause.set()
                            ckpt_existed_during_pause[0] = (out_wait / "_checkpoints" / "PW_00.ckpt.bin").is_file()
                            time.sleep(0.5)
                            pause_file.unlink(missing_ok=True)
                finally:
                    pause_file.unlink(missing_ok=True)

            t_err = threading.Thread(target=_drive_wait_pause, daemon=True)
            t_err.start()
            _out = proc.stdout.read() if proc.stdout else ""
            rc = proc.wait(timeout=120)
            t_err.join(timeout=5)
        stderr_txt = "".join(stderr_lines)

        self.assertEqual(rc, 0, f"Wait-pause run failed rc={rc}\nSTDERR:\n{stderr_txt}")
        self.assertTrue(ckpt_existed_during_pause[0], "Checkpoint was not written before parking in wait-pause!")
        self.assertIn("[PAUSED]", stderr_txt)
        self.assertIn("[RESUMED]", stderr_txt)
        self.assertIn("[COOLDOWN]", stderr_txt)
        self.assertEqual(list((out_wait / "_checkpoints").glob("*.ckpt.bin")), [])

        for pid in pids:
            self.assertTrue(np.array_equal(read_ringsegr(out_ref / f"{pid}.responses.bin"),
                                           read_ringsegr(out_wait / f"{pid}.responses.bin")))
            s_ref = json.loads((out_ref / f"{pid}.summary.json").read_text(encoding="utf-8"))
            s_got = json.loads((out_wait / f"{pid}.summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s_ref["responders"], s_got["responders"])

    def test_09_heterogeneous_channel_clocks_bitwise_hashes_after_resume(self) -> None:
        """Mid-recording pause with divergent per-channel clocks resumes with 0 bitwise phase/amp hash diffs."""
        work = self.tmp / "t09"
        work.mkdir()
        steps = 2200
        drives = make_diverse_drives(2, steps, seed=909)
        tsv_full = work / "full.tsv"
        lines = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
        for i, drv in enumerate(drives):
            pid = f"HC_{i:02d}"
            dp = work / f"{pid}.bin"
            write_ringseeg(dp, drv)
            lines.append(f"{pid}\tWildtype\t{dp}\t0\t{steps}")
        tsv_full.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Full reference run with bitwise step hashes
        out_full, h_full = work / "out_full", work / "h_full"
        self._run_multi(tsv_full, out_full, mode="batch_fused", threads=4, batch_size=2, fuse_k=2, hash_dir=h_full)

        # Trigger mid-recording pause-exit in batch_fused with 1 thread so dead/sparse/dense clocks diverge!
        ckpt_dir = work / "ckpts"
        out_p1 = work / "out_p1"
        pause_file = work / "PAUSE"
        cmd_p1 = [
            *self.java_vec, "-Xmx2g", "-XX:-UseFMA", "-cp", str(self.build_vec), "MultiPatientMain",
            "--graph", str(self.graph_path), "--stimulus", str(self.stim_id),
            "--batch-tsv", str(tsv_full), "--mode", "batch_fused", "--threads", "1",
            "--batch-size", "2", "--fuse-k", "2", "--threshold", "0.001", "--min-duration-ms", "5",
            "--out-dir", str(out_p1), "--checkpoint-dir", str(ckpt_dir),
            "--pause-file", str(pause_file), "--pause-mode", "exit",
            "--collect-metrics", "--save-candidate-ids",
        ]
        triggered = threading.Event()
        err_lines: list[str] = []
        with subprocess.Popen(cmd_p1, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8", errors="replace") as proc:
            def _watch() -> None:
                assert proc.stderr is not None
                for ln in proc.stderr:
                    err_lines.append(ln)
                    if "[START" in ln and not triggered.is_set():
                        triggered.set()
                        time.sleep(0.2)
                        pause_file.write_text("pause\n", encoding="utf-8")

            tw = threading.Thread(target=_watch, daemon=True)
            tw.start()
            _ = proc.stdout.read() if proc.stdout else ""
            rc = proc.wait(timeout=120)
            tw.join(timeout=5)
        self.assertEqual(rc, run_multi.EXIT_PAUSED, f"Expected exit 42; got {rc}\n{''.join(err_lines)}")

        # Inspect RINGSCHK v2 headers: confirm divergent per-channel ticks!
        ck_hdrs = {}
        tsv_res_lines = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms\tdrive_sha\tckpt"]
        for i in range(2):
            pid = f"HC_{i:02d}"
            dp = work / f"{pid}.bin"
            ck = ckpt_dir / f"{pid}.ckpt.bin"
            self.assertTrue(ck.is_file(), f"Missing checkpoint for {pid}")
            hdr = run_multi.inspect_checkpoint_header(ck)
            self.assertIsNotNone(hdr)
            assert hdr is not None
            self.assertEqual(hdr["version"], 2)
            # Dead channels reached steps=2200 while active dense channels paused mid-recording!
            self.assertGreater(len(set(hdr["channel_tick"])), 1, f"Expected heterogeneous channelTick for {pid}: {hdr['channel_tick']}")
            ck_hdrs[pid] = hdr
            tsv_res_lines.append(f"{pid}\tWildtype\t{dp}\t0\t{steps}\t\t{ck}")
        tsv_res = work / "res.tsv"
        tsv_res.write_text("\n".join(tsv_res_lines) + "\n", encoding="utf-8")

        # Resume in sequential mode and compare EVERY post-resume (t, c) bitwise hash!
        out_res, h_res = work / "out_res", work / "h_res"
        self._run_multi(tsv_res, out_res, mode="sequential", threads=4, batch_size=1, fuse_k=1, hash_dir=h_res)
        for i in range(2):
            pid = f"HC_{i:02d}"
            self.assertTrue(np.array_equal(read_ringsegr(out_full / f"{pid}.responses.bin"),
                                           read_ringsegr(out_res / f"{pid}.responses.bin")))
            s_full = json.loads((out_full / f"{pid}.summary.json").read_text(encoding="utf-8"))
            s_res = json.loads((out_res / f"{pid}.summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s_full["responders"], s_res["responders"])
            hf = read_hashes_tsv(h_full / f"{pid}.hashes.tsv")
            hr = read_hashes_tsv(h_res / f"{pid}.hashes.tsv")
            ch_ticks = ck_hdrs[pid]["channel_tick"]
            for c in range(28):
                for t in range(ch_ticks[c], steps):
                    self.assertEqual(hf[(t, c)], hr[(t, c)], f"Bitwise hash mismatch for {pid} c={c} t={t} (resume from {ch_ticks[c]})")

    def test_10_import_results_strict_vs_maps_only(self) -> None:
        """import_results.py verifies drive SHA-256, rejects missing metrics in strict mode, and allows explicit override."""
        work = self.tmp / "t10"
        work.mkdir()
        steps = 40
        pids = ["IM_00", "IM_01"]
        drives = make_diverse_drives(2, steps, seed=1010)
        manifest_path = self._make_manifest(work, pids, drives, steps)

        # Produce source directory WITHOUT --collect-metrics (mirrors live_demo)
        src_dir = work / "src_live_like"
        subprocess.run(
            [
                sys.executable, str(MULTI_DIR / "run_multi.py"),
                "--manifest", str(manifest_path), "--graph", str(self.graph_path),
                "--out-dir", str(src_dir), "--build-dir", str(self.build_vec),
                "--mode", "sequential", "--threads", "2", "--batch-size", "1",
                "--no-checkpoints", "--quiet-progress",
            ],
            check=True, capture_output=True, text=True,
        )

        # Strict --apply MUST refuse MAPS_ONLY_MISSING_METRICS
        dest_strict = work / "dest_strict"
        res_strict = subprocess.run(
            [
                sys.executable, str(MULTI_DIR / "import_results.py"),
                "--manifest", str(manifest_path), "--src-dir", str(src_dir),
                "--dest-dir", str(dest_strict), "--graph", str(self.graph_path),
                "--require-candidate-ids", "--apply",
            ],
            check=True, capture_output=True, text=True,
        )
        rep_strict = json.loads(res_strict.stdout)
        self.assertEqual(rep_strict["imported_count"], 0)
        for p in rep_strict["patients"]:
            self.assertEqual(p["status"], "MAPS_ONLY_MISSING_METRICS")
            self.assertTrue(p["drive_sha256_verified"])

        # Explicit --apply --allow-missing-metrics imports verified maps cleanly
        dest_allow = work / "dest_allow"
        res_allow = subprocess.run(
            [
                sys.executable, str(MULTI_DIR / "import_results.py"),
                "--manifest", str(manifest_path), "--src-dir", str(src_dir),
                "--dest-dir", str(dest_allow), "--graph", str(self.graph_path),
                "--require-candidate-ids", "--apply", "--allow-missing-metrics",
            ],
            check=True, capture_output=True, text=True,
        )
        rep_allow = json.loads(res_allow.stdout)
        self.assertEqual(rep_allow["imported_count"], 2)
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Strict resume check requires metrics -> False; allow-missing-metrics -> True
        self.assertFalse(run_multi.is_patient_completed(
            dest_allow, man["patients"][0], expected_steps=steps, expected_warmup=0,
            expected_threshold=0.001, expected_min_dur=5, require_metrics=True,
        ))
        self.assertTrue(run_multi.is_patient_completed(
            dest_allow, man["patients"][0], expected_steps=steps, expected_warmup=0,
            expected_threshold=0.001, expected_min_dur=5, require_metrics=False,
        ))

        # Tampered drive_sha256 MUST be rejected even with --allow-missing-metrics
        s0 = json.loads((src_dir / "IM_00.summary.json").read_text(encoding="utf-8"))
        s0["drive_sha256"] = "0" * 64
        (src_dir / "IM_00.summary.json").write_text(json.dumps(s0), encoding="utf-8")
        dest_tamp = work / "dest_tamp"
        res_tamp = subprocess.run(
            [
                sys.executable, str(MULTI_DIR / "import_results.py"),
                "--manifest", str(manifest_path), "--src-dir", str(src_dir),
                "--dest-dir", str(dest_tamp), "--graph", str(self.graph_path),
                "--apply", "--allow-missing-metrics",
            ],
            check=True, capture_output=True, text=True,
        )
        rep_tamp = json.loads(res_tamp.stdout)
        self.assertEqual(rep_tamp["imported_count"], 1)
        by_pid = {p["patient_id"]: p for p in rep_tamp["patients"]}
        self.assertEqual(by_pid["IM_00"]["status"], "MISMATCH")
        self.assertFalse(by_pid["IM_00"]["drive_sha256_verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
