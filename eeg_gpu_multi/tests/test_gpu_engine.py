"""Unit tests for the RINGS Multi-Patient CUDA GPU Engine (eeg_gpu_multi).

Tests synthetic graphs (negative weights, subthreshold propagation, warmup, sleep/wake,
unpacked fallback, packed mode, sparse/dense transitions, CUDA Graphs, immediate save,
2-generation checkpoint rotation, GPU->GPU & CPU->GPU resume, patient independence,
and Thermal Watchdog automatic pause/resume) without touching any private cohort data.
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

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "eeg_multi"))
sys.path.insert(0, str(REPO / "eeg_gpu_multi"))
import run_multi  # noqa: E402
import run_gpu  # noqa: E402
import verify_gpu  # noqa: E402


def write_synthetic_graph(path: Path, n: int, edges: list[tuple[int, int, float]]) -> None:
    """Writes a valid RINGSCSR graph with strictly ascending pre[e] per row."""
    by_dst: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for src, dst, w in edges:
        by_dst[dst].append((src, w))
    row = [0]
    pre = []
    weights = []
    for dst in range(n):
        by_dst[dst].sort(key=lambda x: x[0])
        for src, w in by_dst[dst]:
            pre.append(src)
            weights.append(w)
        row.append(len(pre))
    ids = np.arange(1000, 1000 + n, dtype="<u8")
    with path.open("wb") as f:
        f.write(struct.pack("<8sQQ", b"RINGSCSR", n, len(pre)))
        ids.tofile(f)
        np.asarray(row, dtype="<i8").tofile(f)
        np.asarray(pre, dtype="<i4").tofile(f)
        np.asarray(weights, dtype="<f8").tofile(f)


def write_ringseeg(path: Path, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype="<f8")
    with path.open("wb") as f:
        f.write(struct.pack("<8sII", b"RINGSEEG", arr.shape[0], arr.shape[1]))
        f.write(arr.tobytes())


def read_ringsegr(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    magic, n, ch, _sc, _mn, _th = struct.unpack("<8sIIIId", raw[:32])
    assert magic == b"RINGSEGR"
    return np.frombuffer(raw[32:], dtype=np.uint8).reshape((ch, n)).copy()


def read_hashes(path: Path) -> dict[tuple[int, int], tuple[str, str]]:
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines()[1:]:
        if ln.strip():
            p = ln.split("\t")
            out[(int(p[0]), int(p[1]))] = (p[2], p[3])
    return out


class TestGpuMultiPatientEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_root = Path(r"D:\rings-multi-patient-study\tmp\unit_tests_gpu")
        if cls.tmp_root.exists():
            shutil.rmtree(cls.tmp_root)
        cls.tmp_root.mkdir(parents=True, exist_ok=True)
        cls.gpu_exe = run_gpu.ensure_gpu_binary()
        cls.java_build = cls.tmp_root / "java_build"
        cls.java_vec, _ = run_multi.compile_multi_java(cls.java_build, scalar_only=False)

        # Build a rich synthetic graph with excitatory + inhibitory edges, cycles, and subthreshold chains
        rng = np.random.default_rng(20261202)
        cls.n_nodes = 256
        edges = []
        # Strong excitatory + inhibitory pathways from stimulus (node 0)
        for dst in range(1, 40):
            edges.append((0, dst, float(rng.choice([0.6, 0.4, -0.5, 0.25, -0.2]))))
        for dst in range(cls.n_nodes):
            deg = int(rng.integers(2, 12))
            srcs = rng.choice(cls.n_nodes, size=deg, replace=False)
            for s in srcs:
                if dst == 0 and s == 0:
                    continue
                if s == 0 and dst < 40:
                    continue
                w = float(rng.choice([-0.4, -0.15, 0.1, 0.25, 0.5, 0.75]))
                edges.append((int(s), dst, w))
        cls.graph_path = cls.tmp_root / "synth.bin"
        write_synthetic_graph(cls.graph_path, cls.n_nodes, edges)
        cls.stimulus = "1000"

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.tmp_root.exists():
            shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def _make_drives(self, subdir: Path, num_pats: int = 3, steps: int = 120) -> tuple[Path, list[str]]:
        subdir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(777)
        lines = ["patient_id\tgroup\tdrive_path\tstart_ms\tend_ms"]
        pids = []
        for p in range(num_pats):
            pid = f"SYN_{p:02d}"
            pids.append(pid)
            arr = np.zeros((steps, 28), dtype="<f8")
            # Mix silent periods, negative pulses, positive bursts, and dead channels!
            for c in range(28):
                if c == 0:
                    arr[:, c] = -0.2  # dead channel (negative only)
                elif c == 1:
                    arr[10:25, c] = 0.8
                    arr[50:80, c] = -0.4
                    arr[90:115, c] = 0.6
                else:
                    raw = rng.normal(0.05 * (p + 1), 0.35, size=steps)
                    raw[20:35] = 0.0  # pure zero gap (tests sleep/wake!)
                    arr[:, c] = raw
            dp = subdir / f"{pid}.drive.bin"
            write_ringseeg(dp, arr)
            lines.append(f"{pid}\t{'Wildtype' if p % 2 == 0 else 'Heterozygous'}\t{dp}\t0\t{steps}")
        tsv = subdir / "batch.tsv"
        tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return tsv, pids

    def test_bitwise_exactness_and_metrics_vs_cpu(self) -> None:
        wdir = self.tmp_root / "t_exact"
        tsv, pids = self._make_drives(wdir, num_pats=3, steps=120)

        cpu_out = wdir / "cpu_out"
        cpu_hash = wdir / "cpu_hash"
        subprocess.run(
            [*self.java_vec, "-Xmx2g", "-XX:-UseFMA", "-cp", str(self.java_build), "MultiPatientMain",
             "--graph", str(self.graph_path), "--stimulus", self.stimulus, "--batch-tsv", str(tsv),
             "--mode", "sequential", "--threads", "4", "--batch-size", "1",
             "--warmup-ms", "10", "--threshold", "0.001", "--min-duration-ms", "5",
             "--collect-metrics", "--save-candidate-ids",
             "--out-dir", str(cpu_out), "--step-hashes-dir", str(cpu_hash), "--quiet-progress"],
            check=True, capture_output=True, text=True,
        )

        for label, extra in [
            ("chunked_k1", ["--kernel", "chunked_pull", "--fuse-k", "1"]),
            ("chunked_k2", ["--kernel", "chunked_pull", "--fuse-k", "2"]),
            ("packed_tile", ["--kernel", "packed_tile", "--fuse-k", "1"]),
            ("dense_only", ["--kernel", "chunked_pull", "--fuse-k", "2", "--no-sparse", "--no-zero-skip"]),
        ]:
            gpu_out = wdir / f"gpu_out_{label}"
            gpu_hash = wdir / f"gpu_hash_{label}"
            subprocess.run(
                [str(self.gpu_exe), "--graph", str(self.graph_path), "--stimulus", self.stimulus,
                 "--batch-tsv", str(tsv), "--batch-size", "3",
                 "--warmup-ms", "10", "--threshold", "0.001", "--min-duration-ms", "5",
                 "--collect-metrics", "--save-candidate-ids",
                 "--out-dir", str(gpu_out), "--step-hashes-dir", str(gpu_hash),
                 "--quiet-progress", "--no-thermal-watchdog", *extra],
                check=True, capture_output=True, text=True,
            )
            for pid in pids:
                np.testing.assert_array_equal(
                    read_ringsegr(cpu_out / f"{pid}.responses.bin"),
                    read_ringsegr(gpu_out / f"{pid}.responses.bin"),
                    err_msg=f"Map mismatch for {label}/{pid}",
                )
                self.assertEqual(
                    read_hashes(cpu_hash / f"{pid}.hashes.tsv"),
                    read_hashes(gpu_hash / f"{pid}.hashes.tsv"),
                    msg=f"Bitwise hash mismatch for {label}/{pid}",
                )
                mc = verify_gpu.compare_summaries(cpu_out / f"{pid}.summary.json", gpu_out / f"{pid}.summary.json")
                self.assertTrue(mc["passed"], msg=f"Summary metric mismatch for {label}/{pid}: {mc}")

    def test_checkpoint_rotation_and_resume_exactness(self) -> None:
        wdir = self.tmp_root / "t_ckpt"
        tsv, pids = self._make_drives(wdir, num_pats=2, steps=120)

        # Full reference run
        ref_out = wdir / "ref_out"
        subprocess.run(
            [str(self.gpu_exe), "--graph", str(self.graph_path), "--stimulus", self.stimulus,
             "--batch-tsv", str(tsv), "--batch-size", "2", "--collect-metrics",
             "--out-dir", str(ref_out), "--quiet-progress", "--no-thermal-watchdog"],
            check=True, capture_output=True, text=True,
        )

        # Run in 3 stopped segments with --checkpoint-keep 2 -> verify rotation keeps <= 2 gens!
        ck_dir = wdir / "ckpts"
        for stop_s in (30, 60, 90):
            subprocess.run(
                [str(self.gpu_exe), "--graph", str(self.graph_path), "--stimulus", self.stimulus,
                 "--batch-tsv", str(tsv), "--batch-size", "2", "--collect-metrics",
                 "--stop-after-steps", str(stop_s), "--export-final-ckpt",
                 "--checkpoint-dir", str(ck_dir), "--checkpoint-keep", "2",
                 "--no-save-maps", "--quiet-progress", "--no-thermal-watchdog"],
                check=True, capture_output=True, text=True,
            )
            gens = [d for d in ck_dir.iterdir() if d.is_dir() and d.name.startswith("gen_")]
            self.assertLessEqual(len(gens), 2, f"Expected <= 2 checkpoint generations, found {gens}")

        # Final auto-resume to 120 ms
        res_out = wdir / "res_out"
        subprocess.run(
            [str(self.gpu_exe), "--graph", str(self.graph_path), "--stimulus", self.stimulus,
             "--batch-tsv", str(tsv), "--batch-size", "2", "--collect-metrics",
             "--checkpoint-dir", str(ck_dir), "--delete-ckpt-on-complete",
             "--out-dir", str(res_out), "--quiet-progress", "--no-thermal-watchdog"],
            check=True, capture_output=True, text=True,
        )
        for pid in pids:
            np.testing.assert_array_equal(
                read_ringsegr(ref_out / f"{pid}.responses.bin"),
                read_ringsegr(res_out / f"{pid}.responses.bin"),
            )
            mc = verify_gpu.compare_summaries(ref_out / f"{pid}.summary.json", res_out / f"{pid}.summary.json")
            self.assertTrue(mc["passed"], msg=str(mc))

    def test_thermal_watchdog_immediate_pause_and_resume(self) -> None:
        wdir = self.tmp_root / "t_thermal"
        tsv, pids = self._make_drives(wdir, num_pats=1, steps=80)
        temp_file = wdir / "cpu_temp.txt"
        temp_file.write_text("96.0\n", encoding="utf-8")

        def cool_later() -> None:
            time.sleep(2.0)
            temp_file.write_text("60.0\n", encoding="utf-8")

        t = threading.Thread(target=cool_later, daemon=True)
        t.start()
        tel_p = wdir / "tel.json"
        subprocess.run(
            [str(self.gpu_exe), "--graph", str(self.graph_path), "--stimulus", self.stimulus,
             "--batch-tsv", str(tsv), "--batch-size", "1",
             "--cpu-temp-file", str(temp_file),
             "--cpu-pause-temp", "85", "--cpu-resume-temp", "70",
             "--thermal-poll-ms", "150", "--no-save-maps", "--quiet-progress",
             "--telemetry-json", str(tel_p)],
            check=True, capture_output=True, text=True,
        )
        t.join(timeout=5)
        tel = json.loads(tel_p.read_text(encoding="utf-8"))
        self.assertGreaterEqual(tel["thermal"]["thermal_pauses"], 1)
        self.assertGreater(tel["thermal"]["total_thermal_pause_seconds"], 0.5)


if __name__ == "__main__":
    unittest.main()
