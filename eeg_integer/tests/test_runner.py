"""Small synthetic end-to-end runner tests; no clinical files or GPU are used.

One cached native CPU library is shared across this module. Tests explicitly
permit an absent CPU sensor only for these eight-node synthetic fixtures.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from eeg_integer import run
from eeg_integer.build import DEFAULT_BUILD_DIR, build
from eeg_integer.checkpoint import PatientCheckpointStore
from eeg_integer.results import patient_key


def _write_graph(path: Path) -> int:
    nodes = 8
    edges = [(0, 1, 0.85), (3, 1, 0.125), (1, 2, 0.75), (2, 3, 0.6),
             (0, 4, -0.4), (4, 5, 0.9), (0, 6, 0.45),
             (2, 7, 0.2), (6, 7, -0.3)]
    incoming = [[] for _ in range(nodes)]
    for pre, post, weight in edges:
        incoming[post].append((pre, weight))
    row, pres, weights = [0], [], []
    for values in incoming:
        for pre, weight in sorted(values):
            pres.append(pre)
            weights.append(weight)
        row.append(len(pres))
    ids = np.arange(9000000, 9000000 + nodes, dtype="<i8")
    with path.open("wb") as stream:
        stream.write(struct.pack("<8sQQ", b"RINGSCSR", nodes, len(pres)))
        for values, dtype in ((ids, "<i8"), (row, "<i8"), (pres, "<i4"), (weights, "<f8")):
            stream.write(np.asarray(values, dtype=dtype).tobytes())
    return int(ids[0])


def _write_drive(path: Path, drive: np.ndarray) -> None:
    values = np.ascontiguousarray(drive, dtype="<f8")
    with path.open("wb") as stream:
        stream.write(struct.pack("<8sII", b"RINGSEEG", *values.shape))
        stream.write(values.tobytes())


class RunnerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build_dir = Path(os.environ.get("RINGS_INTEGER_TEST_BUILD_DIR", DEFAULT_BUILD_DIR))
        # build() verifies its source signature and reuses an existing binary.
        cls.library = build("cpu", cls.build_dir)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="rings-integer-runner-")
        self.root = Path(self.temporary.name)
        self.graph = self.root / "graph.bin"
        stimulus = _write_graph(self.graph)
        self.patient_ids = ["synthetic-alpha", "synthetic-beta"]
        patients = []
        for index, (patient_id, steps) in enumerate(zip(self.patient_ids, (40, 31))):
            wave = np.zeros(steps, dtype=np.float64)
            wave[:12] = 0.3 if index == 0 else 0.2
            wave[12:18] = -0.15
            wave[18:30] = 0.6 if index == 0 else 0.35
            drive = wave[:, None] * (1.0 + np.arange(28)[None, :] / 32.0)
            drive[:, ::7] = 0.0
            drive[:, 5::5] *= -1.0
            source = self.root / f"drive-{index}.bin"
            _write_drive(source, drive)
            patients.append({"patient_id": patient_id, "drive_bin": str(source),
                             "window_ms": steps, "window_start_ms": 0})
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({
            "stimulus_flywire_id": str(stimulus), "scale_uv": 100.0,
            "threshold": "0.001", "min_duration_ms": 3, "warmup_ms": 2,
            "patients": patients,
        }), encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def _args(self, out_name: str, *extra: str) -> list[str]:
        return ["--manifest", str(self.manifest), "--graph", str(self.graph),
                "--out-dir", str(self.root / out_name), "--backend", "cpu",
                "--build-dir", str(self.build_dir), "--threads", "1",
                "--batch-size", "2", "--limit", "0", "--checkpoint-every-sec", "0",
                "--allow-missing-cpu-sensor", "--progress-every-sec", "3600", *extra]

    def _main(self, out_name: str, *extra: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()):
            return run.main(self._args(out_name, *extra))

    def _result_dir(self, out_name: str, patient_id: str) -> Path:
        return self.root / out_name / patient_key(patient_id)

    def _assert_results_equal(self, left_name: str, right_name: str, ids=None) -> None:
        for patient_id in self.patient_ids if ids is None else ids:
            left = self._result_dir(left_name, patient_id)
            right = self._result_dir(right_name, patient_id)
            self.assertEqual((left / "responses.bin").read_bytes(), (right / "responses.bin").read_bytes())
            with np.load(left / "metrics.npz", allow_pickle=False) as expected, \
                    np.load(right / "metrics.npz", allow_pickle=False) as actual:
                self.assertEqual(set(expected.files), set(actual.files))
                self.assertEqual(set(expected.files), {"first_ms", "episodes", "duration_ms", "max_amp",
                                                       "channel", "node", "flywire_id"})
                for name in expected.files:
                    np.testing.assert_array_equal(expected[name], actual[name], err_msg=name)
                    self.assertEqual(expected[name].dtype, actual[name].dtype)
            left_summary = json.loads((left / "summary.json").read_text())
            right_summary = json.loads((right / "summary.json").read_text())
            # Revision/parent lineage legitimately differs after a resumed run.
            left_summary.pop("state_sha256")
            right_summary.pop("state_sha256")
            self.assertEqual(left_summary, right_summary)

    def test_stop_resume_matches_uninterrupted_maps_and_every_metric(self):
        self.assertEqual(self._main("baseline", "--fresh"), 0)
        self.assertEqual(self._main("resumed", "--stop-after-steps", "13"), run.EXIT_PAUSED)
        for patient_id in self.patient_ids:
            path = self.root / "resumed" / "_checkpoints" / patient_key(patient_id)
            snapshot = PatientCheckpointStore(path).load_latest()
            np.testing.assert_array_equal(snapshot.channel_tick, np.full(28, 13, dtype=np.int64))
            self.assertFalse((self._result_dir("resumed", patient_id) / "COMPLETE.json").exists())
        self.assertEqual(self._main("resumed"), 0)
        self._assert_results_equal("baseline", "resumed")
        summary = json.loads((self._result_dir("baseline", self.patient_ids[0]) / "summary.json").read_text())
        self.assertGreater(summary["qualified_pairs"], 0, "fixture must exercise nonempty metric results")

    def test_human_region_input_cpu_resume_identity_and_outputs(self):
        from src.rings_fly.connectome import save_connectome
        from src.rings_fly.human import load_human_matrix

        labels, matrix = self.root / "labels.csv", self.root / "matrix.csv"
        labels.write_text("001,Cortex,Lput,isolated")
        matrix.write_text("0,1,0,0\n1,0,2,0\n0,2,0,0\n0,0,0,0\n")
        self.graph = self.root / "regional"
        save_connectome(load_human_matrix(labels, matrix, source="synthetic"), self.graph)
        # Reuse the same manifest, including its legacy stimulus_flywire_id.
        options = ("--brain", "human", "--stimulus-region", "Cortex")
        with self.assertRaisesRegex(ValueError, "Unknown stimulus region"):
            self._main("unknown", "--brain", "human", "--stimulus-region", "cortex")
        with self.assertRaisesRegex(ValueError, "FlyWire requires"):
            self._main("legacy")
        self.assertEqual(self._main("regional-base", *options), 0)
        self.assertEqual(self._main("regional-resume", *options, "--stop-after-steps", "13"), run.EXIT_PAUSED)
        with self.assertRaisesRegex(ValueError, "different run"):
            self._main("regional-resume", "--brain", "human", "--stimulus-region", "Lput")
        self.assertEqual(self._main("regional-resume", *options), 0)
        for patient in self.patient_ids:
            path = self._result_dir("regional-resume", patient)
            base = self._result_dir("regional-base", patient)
            self.assertEqual((path / "responses.bin").read_bytes(), (base / "responses.bin").read_bytes())
            summary = json.loads((path / "summary.json").read_text())
            self.assertEqual(summary["connectome"]["stimulus_region"], "Cortex")
            self.assertEqual(summary["qualified_channels_by_region"]["isolated"], 0)
            self.assertGreater(summary["qualified_channels_by_region"]["Lput"], 0)
            with np.load(path / "metrics.npz", allow_pickle=False) as metrics, \
                    np.load(base / "metrics.npz", allow_pickle=False) as reference:
                self.assertNotIn("flywire_id", metrics.files)
                self.assertEqual(set(metrics["region_id"]), {"001", "Cortex", "Lput"})
                for name in metrics.files:
                    np.testing.assert_array_equal(metrics[name], reference[name])
        self.assertEqual(self._main("regional-32", *options, "--profile", "int32"), 0)
        # The weights and stimulus index stay unchanged, but labels are part of graph identity.
        labels.write_text("002,Cortex,Lput,isolated")
        save_connectome(load_human_matrix(labels, matrix, source="synthetic"), self.graph)
        with self.assertRaisesRegex(ValueError, "different run"):
            self._main("regional-base", *options)
        (self.graph / "nodes.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self._main("regional-tampered", *options)

    def test_brain_options_never_fall_back_to_flywire(self):
        with self.assertRaisesRegex(ValueError, "requires --stimulus-region"):
            self._main("missing", "--brain", "human")
        with self.assertRaisesRegex(ValueError, "requires --brain human"):
            self._main("wrong-mode", "--stimulus-region", "Lput")
        with self.assertRaisesRegex(ValueError, "import-human directory"):
            self._main("wrong-graph", "--brain", "human", "--stimulus-region", "Lput")
        for name in ("missing", "wrong-mode", "wrong-graph"):
            self.assertFalse((self.root / name).exists())

    def test_batch_one_and_two_have_identical_independent_patient_results(self):
        self.assertEqual(self._main("batch-one", "--batch-size", "1"), 0)
        self.assertEqual(self._main("batch-two", "--batch-size", "2"), 0)
        self._assert_results_equal("batch-one", "batch-two")
        # Mutating only the second input must leave the first patient's result
        # unchanged, including all extended metric values.
        manifest = json.loads(self.manifest.read_text())
        source = Path(manifest["patients"][1]["drive_bin"])
        raw = source.read_bytes()
        values = np.frombuffer(raw, dtype="<f8", offset=16).copy().reshape(31, 28)
        values[:] *= -0.75
        _write_drive(source, values)
        self.assertEqual(self._main("mutated-batch-two"), 0)
        self._assert_results_equal("batch-two", "mutated-batch-two", ids=self.patient_ids[:1])

    def test_periodic_writes_are_globally_bounded_and_resume_exactly(self):
        actual_save = PatientCheckpointStore.save
        lock = threading.Lock()
        counters = {"active": 0, "peak": 0, "writes": 0}

        def delayed_save(store, snapshot):
            with lock:
                counters["active"] += 1
                counters["writes"] += 1
                counters["peak"] = max(counters["peak"], counters["active"])
            try:
                # Delay only the disk worker. Neural ticks can continue while
                # the global admission gate prevents a second concurrent write.
                time.sleep(0.005)
                return actual_save(store, snapshot)
            finally:
                with lock:
                    counters["active"] -= 1

        with mock.patch.object(PatientCheckpointStore, "save", new=delayed_save):
            self.assertEqual(self._main("periodic", "--checkpoint-every-sec", "0.000001",
                                        "--stop-after-steps", "13"), run.EXIT_PAUSED)
        self.assertEqual(counters["active"], 0)
        self.assertEqual(counters["peak"], 1)
        self.assertGreaterEqual(counters["writes"], 3)
        for patient_id in self.patient_ids:
            path = self.root / "periodic" / "_checkpoints" / patient_key(patient_id)
            self.assertLessEqual(len(list(path.glob("gen-*"))), 2)
            snapshot = PatientCheckpointStore(path).load_latest()
            np.testing.assert_array_equal(snapshot.channel_tick, np.full(28, 13, dtype=np.int64))
        self.assertEqual(self._main("periodic"), 0)
        self.assertEqual(self._main("periodic-baseline"), 0)
        self._assert_results_equal("periodic-baseline", "periodic")

    def test_verified_completed_results_are_skipped_without_engine_or_file_rewrite(self):
        self.assertEqual(self._main("complete"), 0)
        before = {}
        for patient_id in self.patient_ids:
            path = self._result_dir("complete", patient_id)
            for name in ("responses.bin", "metrics.npz", "summary.json", "COMPLETE.json"):
                item = path / name
                before[item] = (item.read_bytes(), item.stat().st_mtime_ns)
        with mock.patch.object(run, "Engine", side_effect=AssertionError("completed patient was recomputed")):
            self.assertEqual(self._main("complete"), 0)
        for item, expected in before.items():
            self.assertEqual((item.read_bytes(), item.stat().st_mtime_ns), expected)
        with self.assertRaisesRegex(ValueError, "unused"):
            self._main("complete", "--fresh")

    def test_other_profile_or_changed_input_cannot_overwrite_a_completed_run(self):
        self.assertEqual(self._main("identity"), 0)
        marker = self._result_dir("identity", self.patient_ids[0]) / "COMPLETE.json"
        before = marker.read_bytes()
        with self.assertRaisesRegex(ValueError, "different run"):
            self._main("identity", "--amp-frac-bits", "23")
        self.assertEqual(marker.read_bytes(), before)
        manifest = json.loads(self.manifest.read_text())
        source = Path(manifest["patients"][0]["drive_bin"])
        raw = source.read_bytes()
        values = np.frombuffer(raw, dtype="<f8", offset=16).copy().reshape(40, 28)
        values[0, 1] += 0.001
        _write_drive(source, values)
        with self.assertRaisesRegex(ValueError, "different run"):
            self._main("identity")
        self.assertEqual(marker.read_bytes(), before)

    def test_missing_completion_marker_still_cannot_overwrite_another_run(self):
        self.assertEqual(self._main("incomplete-identity"), 0)
        path = self._result_dir("incomplete-identity", self.patient_ids[0])
        summary_before = (path / "summary.json").read_bytes()
        (path / "COMPLETE.json").unlink()
        with self.assertRaisesRegex(ValueError, "different run"):
            self._main("incomplete-identity", "--amp-frac-bits", "23")
        self.assertEqual((path / "summary.json").read_bytes(), summary_before)

    def test_hot_sensor_pauses_entire_batch_before_compute_then_resumes(self):
        sensor = self.root / "synthetic-temperature.txt"
        sensor.write_text("95\n")
        with mock.patch.object(run.Engine, "run", side_effect=AssertionError("neural tick while paused")):
            self.assertEqual(self._main("thermal", "--cpu-temp-file", str(sensor), "--pause-mode", "exit"),
                             run.EXIT_PAUSED)
        for patient_id in self.patient_ids:
            path = self.root / "thermal" / "_checkpoints" / patient_key(patient_id)
            snapshot = PatientCheckpointStore(path).load_latest()
            np.testing.assert_array_equal(snapshot.channel_tick, np.zeros(28, dtype=np.int64))
        sensor.write_text("60\n")
        self.assertEqual(self._main("thermal", "--cpu-temp-file", str(sensor), "--pause-mode", "exit"), 0)
        self.assertEqual(self._main("thermal-baseline"), 0)
        self._assert_results_equal("thermal-baseline", "thermal")

    def test_finished_patient_result_is_committed_at_a_thermal_pause_boundary(self):
        class BoundaryWatchdog:
            def __init__(self):
                self.ready_event = threading.Event()
                self.ready_event.set()
                self.paused = False
                self.reason = "synthetic completed-step thermal event"

            @property
            def status(self):
                return {"running": True, "error": None, "gpu": None, "cpu": None}

            def start(self):
                return self

            def close(self):
                pass

        watchdog = BoundaryWatchdog()
        actual_run = run.Engine.run
        counter = [0]

        def finish_then_pause(engine, drive, enabled=None):
            done = actual_run(engine, drive, enabled)
            counter[0] += done
            if counter[0] == 40:
                watchdog.paused = True
            return done

        with mock.patch.object(run, "ThermalWatchdog", return_value=watchdog), \
                mock.patch.object(run.Engine, "run", new=finish_then_pause):
            code = self._main("completion-boundary", "--limit", "1", "--pause-mode", "exit")
        self.assertIn(code, (0, run.EXIT_PAUSED))
        self.assertEqual(counter[0], 40)
        self.assertTrue((self._result_dir("completion-boundary", self.patient_ids[0]) / "COMPLETE.json").is_file(),
                        "a fully computed patient must be committed even when a pause gate closes")

    def test_ongoing_thermal_pause_services_periodic_and_manual_pause_checkpoints(self):
        class ControlledWatchdog:
            def __init__(self):
                self.ready_event = threading.Event()
                self.ready_event.set()
                self.paused = False
                self.reason = "synthetic thermal cooldown"

            @property
            def status(self):
                return {"running": True, "error": None, "gpu": None, "cpu": None}

            def start(self):
                return self

            def close(self):
                pass

        # Baseline for bit-exact result verification
        self.assertEqual(self._main("pause-baseline"), 0)

        # Scenario 1: periodic checkpoint timer expires DURING an ongoing thermal wait-pause.
        wd1 = ControlledWatchdog()
        entered_pause1 = threading.Event()
        actual_run = run.Engine.run
        ticks_ran1 = [0]

        def run_then_thermal_pause1(engine, drive, enabled=None):
            done = actual_run(engine, drive, enabled)
            ticks_ran1[0] += done
            if ticks_ran1[0] == 8:
                wd1.paused = True
                entered_pause1.set()
            return done

        observed1 = {"periodic_seen_while_paused": False, "saved_ticks": None}
        ckpt_dir1 = self.root / "pause-periodic" / "_checkpoints" / patient_key(self.patient_ids[0])

        def driver1():
            if not entered_pause1.wait(timeout=5.0):
                return
            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                if ckpt_dir1.exists():
                    try:
                        snap = PatientCheckpointStore(ckpt_dir1).load_latest()
                    except Exception:
                        snap = None
                    if snap is not None and int(snap.channel_tick[0]) == 8:
                        observed1["periodic_seen_while_paused"] = True
                        observed1["saved_ticks"] = snap.channel_tick.tolist()
                        break
                time.sleep(0.05)
            wd1.paused = False

        t1 = threading.Thread(target=driver1, daemon=True)
        t1.start()
        with mock.patch.object(run, "ThermalWatchdog", return_value=wd1), \
                mock.patch.object(run.Engine, "run", new=run_then_thermal_pause1):
            code1 = self._main("pause-periodic", "--chunk-steps", "8",
                               "--checkpoint-every-sec", "0.3", "--pause-mode", "wait")
        t1.join(timeout=5.0)
        self.assertEqual(code1, 0)
        self.assertTrue(observed1["periodic_seen_while_paused"],
                        "periodic checkpoint must fire while waiting inside an ongoing thermal pause")
        self._assert_results_equal("pause-baseline", "pause-periodic")

        # Scenario 2: manual PAUSE file appears DURING an already-active thermal wait-pause
        # (with periodic interval disabled / very large).
        wd2 = ControlledWatchdog()
        entered_pause2 = threading.Event()
        ticks_ran2 = [0]

        def run_then_thermal_pause2(engine, drive, enabled=None):
            done = actual_run(engine, drive, enabled)
            ticks_ran2[0] += done
            if ticks_ran2[0] == 8:
                wd2.paused = True
                entered_pause2.set()
            return done

        out2 = self.root / "pause-manual"
        pause_file2 = out2 / "PAUSE"
        ckpt_dir2 = out2 / "_checkpoints" / patient_key(self.patient_ids[0])
        observed2 = {"pre_manual_exists": None, "manual_forced_seen": False}

        def driver2():
            if not entered_pause2.wait(timeout=5.0):
                return
            time.sleep(0.25)
            observed2["pre_manual_exists"] = ckpt_dir2.exists() and bool(list(ckpt_dir2.glob("gen-*")))
            pause_file2.write_text("pause\n", encoding="utf-8")
            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                if ckpt_dir2.exists():
                    try:
                        snap = PatientCheckpointStore(ckpt_dir2).load_latest()
                    except Exception:
                        snap = None
                    if snap is not None and int(snap.channel_tick[0]) == 8:
                        observed2["manual_forced_seen"] = True
                        break
                time.sleep(0.05)
            if pause_file2.exists():
                pause_file2.unlink()
            wd2.paused = False

        t2 = threading.Thread(target=driver2, daemon=True)
        t2.start()
        with mock.patch.object(run, "ThermalWatchdog", return_value=wd2), \
                mock.patch.object(run.Engine, "run", new=run_then_thermal_pause2):
            code2 = self._main("pause-manual", "--chunk-steps", "8",
                               "--checkpoint-every-sec", "3600", "--pause-mode", "wait")
        t2.join(timeout=5.0)
        self.assertEqual(code2, 0)
        self.assertFalse(observed2["pre_manual_exists"],
                         "thermal wait-pause alone should not force a checkpoint before timer/manual PAUSE")
        self.assertTrue(observed2["manual_forced_seen"],
                        "manual PAUSE appearing mid-thermal-pause must trigger an immediate forced checkpoint")
        self._assert_results_equal("pause-baseline", "pause-manual")
        report = json.loads((out2 / "run_report.json").read_text(encoding="utf-8"))
        batch_rep = report["batches"][0]
        self.assertEqual(batch_rep["chunk_steps"], 8)
        self.assertGreater(batch_rep["engine_calls"], 0)
        self.assertGreaterEqual(batch_rep["max_engine_call_seconds"], batch_rep["avg_engine_call_seconds"])


if __name__ == "__main__":
    unittest.main()
