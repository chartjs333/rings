"""Benchmark-report integrity and a tiny synthetic CPU subprocess smoke test."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from eeg_integer import benchmark
from eeg_integer.build import DEFAULT_BUILD_DIR, build
from eeg_integer.tests.test_runner import _write_drive, _write_graph


class BenchmarkReportTests(unittest.TestCase):
    def test_aggregate_uses_total_work_over_total_wall_and_rejects_partial_data(self):
        batches = [
            {"patients": 2, "completed": 2, "wall_seconds": 2.0, "patient_seconds": 2.0,
             "checkpoint_count": 1, "periodic_checkpoint_count": 1, "thermal": {"cpu": 60}},
            {"patients": 1, "completed": 1, "wall_seconds": 10.0, "patient_seconds": 1.0,
             "checkpoint_count": 0, "periodic_checkpoint_count": 0, "thermal": {"cpu": 61}},
        ]
        report = {"already_completed": 0, "batches": batches, "numeric_profile": {"test": 1}}
        result = benchmark.aggregate_report(report, expected_count=3, window_ms=1000, batch_size=2)
        self.assertEqual(result["wall_seconds"], 12.0)
        self.assertEqual(result["patient_seconds"], 3.0)
        self.assertEqual(result["throughput_patient_seconds_per_second"], 0.25)
        self.assertEqual(result["periodic_checkpoint_count"], 1)
        self.assertEqual(len(result["thermal_end_samples"]), 2)
        batches[1]["completed"] = 0
        with self.assertRaisesRegex(benchmark.BenchmarkError, "partial"):
            benchmark.aggregate_report(report, expected_count=3, window_ms=1000, batch_size=2)
        batches[1]["completed"] = 1
        batches[1]["wall_seconds"] = float("nan")
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.aggregate_report(report, expected_count=3, window_ms=1000, batch_size=2)

    def test_no_checkpoint_cannot_be_reported_as_measured_overhead(self):
        off = {"run_id": "off", "repeat": 1, "workload_sha256": "synthetic-work",
               "actual_patient_count": 2, "window_ms": 1000, "patient_seconds": 2.0,
               "batch_size": 2, "wall_seconds": 10.0,
               "checkpoint_count": 0, "periodic_checkpoint_count": 0}
        on = {**off, "run_id": "on", "wall_seconds": 11.0}
        result = benchmark.compare_checkpoint_runs(off, on)
        self.assertEqual(result["status"], "not_measured")
        self.assertIsNone(result["observed_checkpoint_overhead_percent"])
        self.assertAlmostEqual(result["on_off_wall_ratio"], 1.1)
        on.update(checkpoint_count=1, periodic_checkpoint_count=1)
        result = benchmark.compare_checkpoint_runs(off, on)
        self.assertEqual(result["status"], "observed_matched_pair")
        self.assertAlmostEqual(result["observed_checkpoint_overhead_percent"], 10.0)
        self.assertFalse(result["guarantee"])
        on["workload_sha256"] = "different-input"
        with self.assertRaisesRegex(benchmark.BenchmarkError, "unequal"):
            benchmark.compare_checkpoint_runs(off, on)

    def test_default_32_never_silently_duplicates_a_smaller_cohort(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"patients": [{"patient_id": "synthetic-one"},
                                                          {"patient_id": "synthetic-two"}]}))
            graph = root / "graph.bin"
            _write_graph(graph)
            args = benchmark.parser().parse_args([
                "--manifest", str(manifest), "--graph", str(graph), "--out-dir", str(root / "out"),
                "--allow-missing-cpu-sensor",
            ])
            with self.assertRaisesRegex(benchmark.BenchmarkError, "never duplicated"):
                benchmark._validate(args)
            self.assertFalse((root / "out").exists())


class BenchmarkSubprocessTests(unittest.TestCase):
    def test_human_benchmark_passes_region_and_uses_manifest_hash(self):
        from src.rings_fly.connectome import save_connectome
        from src.rings_fly.human import load_human_matrix

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            labels, matrix = root / "labels.csv", root / "matrix.csv"
            labels.write_text("A,B")
            matrix.write_text("0,1\n1,0")
            bundle = root / "regions"
            save_connectome(load_human_matrix(labels, matrix, source="synthetic"), bundle)
            source = root / "drive.bin"
            _write_drive(source, np.full((8, 28), 0.1))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"patients": [
                {"patient_id": "synthetic", "drive_bin": str(source), "window_ms": 8}]}))
            output = root / "bench"
            with contextlib.redirect_stdout(io.StringIO()):
                result = benchmark.main([
                    "--manifest", str(manifest), "--brain", "human", "--graph", str(bundle),
                    "--stimulus-region", "B", "--out-dir", str(output), "--threads", "1",
                    "--batches", "1", "--limit", "1", "--window-ms", "8", "--allow-missing-cpu-sensor",
                ])
            self.assertEqual(result, 0)
            report = json.loads(next(output.glob("*/benchmark_results.json")).read_text())
            self.assertEqual(report["graph_sha256"], benchmark.file_hash(bundle / "metadata.json"))
            self.assertEqual(report["stimulus_region"], "B")
            summary = json.loads(next(output.glob("*/*/*/summary.json")).read_text())
            self.assertEqual(summary["connectome"]["stimulus_region"], "B")

    def test_synthetic_fixed_cohort_alternating_checkpoint_runs(self):
        build_dir = DEFAULT_BUILD_DIR
        build("cpu", build_dir)
        with tempfile.TemporaryDirectory(prefix="rings-integer-benchmark-") as temporary:
            root = Path(temporary)
            graph = root / "graph.bin"
            stimulus = _write_graph(graph)
            patients = []
            for index in range(2):
                source = root / f"drive-{index}.bin"
                _write_drive(source, np.full((8, 28), 0.03 * (index + 1), dtype=np.float64))
                patients.append({"patient_id": f"synthetic-benchmark-{index}",
                                 "drive_bin": str(source), "window_ms": 8})
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"stimulus_flywire_id": str(stimulus),
                                             "patients": patients, "min_duration_ms": 3}))
            output = root / "bench"
            with contextlib.redirect_stdout(io.StringIO()):
                result = benchmark.main([
                    "--manifest", str(manifest), "--graph", str(graph), "--out-dir", str(output),
                    "--backend", "cpu", "--build-dir", str(build_dir), "--threads", "1",
                    "--batches", "1,2", "--limit", "2", "--window-ms", "8",
                    "--checkpoint-interval", "0.000001", "--compare-checkpoint-overhead",
                    "--repeats", "1", "--allow-missing-cpu-sensor",
                ])
            self.assertEqual(result, 0)
            reports = list(output.glob("*/benchmark_results.json"))
            self.assertEqual(len(reports), 1)
            report = json.loads(reports[0].read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual([item["mode"] for item in report["runs"]], ["off", "on", "on", "off"])
            self.assertEqual([item["batch_size"] for item in report["runs"]], [1, 1, 2, 2])
            self.assertEqual(len({item["output_dir"] for item in report["runs"]}), 4)
            self.assertEqual(len({item["workload_sha256"] for item in report["runs"]}), 1)
            for item in report["runs"]:
                self.assertEqual(item["actual_patient_count"], 2)
                self.assertAlmostEqual(item["patient_seconds"], 0.016)
            self.assertEqual(len(report["checkpoint_comparisons"]), 2)
            for pair in report["checkpoint_comparisons"]:
                self.assertEqual(pair["status"], "observed_matched_pair")
                self.assertGreater(pair["on_periodic_checkpoint_count"], 0)


if __name__ == "__main__":
    unittest.main()
