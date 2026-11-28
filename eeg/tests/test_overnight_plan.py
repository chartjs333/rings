"""Entirely synthetic fixtures for overnight inventory, planning and estimates."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eeg import overnight_plan as planner


class OvernightPlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def source(self, name, directory=None):
        path = (directory or self.root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"entirely synthetic metadata fixture")
        return path

    def pilot(self):
        directory = self.root / "pilot" / "recording"
        directory.mkdir(parents=True, exist_ok=True)
        names = [f"E{i}" for i in range(28)]
        metadata = dict(samples=100, channel_names=names, graph_sha256="a" * 64,
                        montage_sha256="b" * 64, demo=True,
                        config=dict(model="RINGS-default-float64", simulation_hz=1000,
                                    response="positive_output_strict_consecutive", reference="as_recorded",
                                    scale_uv=100, threshold=.001, min_duration_ms=5,
                                    model_sha256="c" * 64, engine_sha256="d" * 64,
                                    preprocessing_sha256="e" * 64),
                        preprocessing=dict(samples=100, sfreq_hz=1000, n_channels=28,
                                           channels=names, source_reference="Cz"))
        (directory / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
        rows = [dict(channel=i, samples=100, simulation_seconds=.2) for i in range(28)]
        self.write_metrics(directory, rows)
        return directory, metadata, rows

    def write_metrics(self, directory, rows):
        with (directory / "run.metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["channel", "samples", "simulation_seconds"])
            writer.writeheader(); writer.writerows(rows)

    def test_inventory_excludes_whole_duplicate_id_and_unknown_patterns(self):
        self.source("DEMO001_bp.set")
        self.source("demo001_other.SET", self.root / "nested")
        good = self.source("Demo002_bp.set")
        self.source("unassigned.set")
        self.source("DEMO003oops.set")
        result = planner.discover(self.root)
        self.assertEqual(result["records"], [dict(participant_id="DEMO002", path=str(good.resolve()))])
        duplicates = [row for row in result["issues"] if row["participant_id"] == "DEMO001"]
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(duplicates[0]["code"], "duplicate_participant")
        self.assertEqual(len(duplicates[0]["paths"]), 2)
        self.assertEqual(sum(row["participant_id"] is None for row in result["issues"]), 2)
        self.assertEqual(result["set_files"], 5)

    def test_hardlinked_different_ids_are_both_ambiguous(self):
        first = self.source("DEMO001_bp.set")
        try:
            os.link(first, self.root / "DEMO002_bp.set")
        except OSError as error:
            self.skipTest(str(error))
        result = planner.discover(self.root)
        self.assertFalse(result["records"])
        self.assertEqual({row["participant_id"] for row in result["issues"]}, {"DEMO001", "DEMO002"})
        self.assertTrue(all(row["code"] == "ambiguous_path" for row in result["issues"]))

    def test_top_level_inventory_ignores_nested_backups_and_metadata(self):
        originals = [self.source(f"DEMO00{i}_bp.set") for i in (1, 2)]
        backups = self.root / "EEG_AI"
        for original in originals:
            self.source(original.name, backups)
        self.source("._DEMO001_bp.set", backups)
        result = planner.discover(self.root, top_level_only=True)
        self.assertEqual(result["records"], [
            dict(participant_id=f"DEMO00{i}", path=str(path.resolve()))
            for i, path in enumerate(originals, 1)])
        self.assertEqual(result["set_files"], 2)
        self.assertEqual(result["issues"], [])
        recursive = planner.discover(self.root)
        self.assertEqual(recursive["records"], [])
        self.assertEqual(recursive["set_files"], 5)
        self.assertEqual(sorted(row["code"] for row in recursive["issues"]),
                         ["duplicate_participant", "duplicate_participant", "unknown_filename"])

    def test_symlink_filename_is_not_an_identity_override(self):
        source = self.source("DEMO001_bp.set")
        try:
            (self.root / "DEMO002_bp.set").symlink_to(source)
        except OSError as error:
            self.skipTest(str(error))
        result = planner.discover(self.root)
        self.assertFalse(result["records"])
        self.assertEqual(len(result["issues"]), 2)

    def test_pilot_sums_all_channels_once_and_accepts_three_locator_forms(self):
        directory, _, _ = self.pilot()
        for location in (directory, directory.parent, directory / "run.json"):
            result = planner.pilot_settings(location)
            self.assertAlmostEqual(result["simulation_seconds"], 5.6)
            self.assertAlmostEqual(result["seconds_per_signal_second"], 56)
            self.assertEqual(result["channel_names"], [f"E{i}" for i in range(28)])
            self.assertEqual(result["source_reference"], "Cz")
            self.assertTrue(result["demo"])
            self.assertTrue(result["warnings"])

    def test_pilot_rejects_missing_duplicate_nonfinite_and_mismatched_rows(self):
        directory, _, valid = self.pilot()
        cases = [valid[:-1], valid + valid[:1],
                 [dict(row, channel=0) if i == 1 else row for i, row in enumerate(valid)],
                 [dict(row, samples=101) if i == 1 else row for i, row in enumerate(valid)]]
        for invalid in ("NaN", "Infinity", -1, 0):
            cases.append([dict(row, simulation_seconds=invalid) if i == 1 else row
                          for i, row in enumerate(valid)])
        for rows in cases:
            with self.subTest(rows=rows[:2]):
                self.write_metrics(directory, rows)
                with self.assertRaises(ValueError):
                    planner.pilot_settings(directory)

    def test_pilot_rejects_model_channel_and_preprocessing_mismatch(self):
        directory, metadata, _ = self.pilot()
        candidates = []
        for key, value in (("model", "float32"), ("simulation_hz", 500),
                           ("response", "absolute_activity"), ("scale_uv", float("nan"))):
            candidates.append({**metadata, "config": {**metadata["config"], key: value}})
        candidates.append({**metadata, "channel_names": ["E1"] * 28})
        candidates.append({**metadata, "preprocessing": {**metadata["preprocessing"], "samples": 99}})
        candidates.append({**metadata, "preprocessing": {**metadata["preprocessing"], "scale_uv": 10}})
        candidates.append({**metadata, "preprocessing": {**metadata["preprocessing"], "preprocessing": {"rectification": True}}})
        for value in candidates:
            (directory / "run.json").write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(ValueError):
                planner.pilot_settings(directory)

    def info(self, *, rate=512, points=513, trials=1, sidecar=None):
        return dict(source_sfreq_hz=rate, pnts=points, trials=trials,
                    is_epoched=trials > 1, sidecar=sidecar, source_reference="Cz")

    def test_plan_matches_polyphase_ceil_per_segment_and_fingerprints(self):
        path = self.source("DEMO001_bp.set")
        sidecar = self.root / "DEMO001_bp.fdt"
        sidecar.write_bytes(b"abcd")
        info = self.info(sidecar=dict(filename=sidecar.name, expected_bytes=4,
                                      exists=True, actual_bytes=4, size_matches=True))
        segments = [(None, 0, 256), (None, 256, 513)]
        with patch.object(planner.eeg_input, "inspect_eeglab", return_value=info), \
                patch.object(planner.eeg_input, "recording_segments", return_value=segments, create=True):
            plan = planner.plan_recording(path)
        self.assertEqual(plan["segment_ms"], [500, 502])
        self.assertEqual(plan["simulation_ms"], 1002)
        self.assertEqual(plan["source_duration_s"], 513 / 512)
        self.assertEqual(len(plan["source_fingerprints"]), 2)
        self.assertEqual(plan["source_fingerprints"][1]["size"], 4)
        self.assertEqual(plan["info"]["source_reference"], "Cz")

    def test_plan_counts_epochs_once_and_first_seconds_is_global(self):
        path = self.source("DEMO001_bp.set")
        info = self.info(rate=1000, points=100, trials=3)
        with patch.object(planner.eeg_input, "inspect_eeglab", return_value=info), \
                patch.object(planner.eeg_input, "recording_segments", return_value=[(0, 0, 100), (1, 0, 50)], create=True) as segmenter:
            plan = planner.plan_recording(path, .15)
            self.assertEqual(plan["simulation_ms"], 150)
            self.assertEqual(plan["source_duration_s"], .3)
            segmenter.assert_called_once_with(info, first_seconds=.15)
            with self.assertRaisesRegex(ValueError, "too short"):
                planner.plan_recording(path, .4)

    def test_plan_rejects_overlap_missing_samples_and_truncated_sidecar(self):
        path = self.source("DEMO001_bp.set")
        info = self.info(rate=1000, points=100)
        for segments in [[(None, 0, 60), (None, 50, 100)], [(None, 0, 99)], [(None, 0, 0), (None, 0, 100)]]:
            with patch.object(planner.eeg_input, "inspect_eeglab", return_value=info), \
                    patch.object(planner.eeg_input, "recording_segments", return_value=segments, create=True):
                with self.assertRaises(ValueError):
                    planner.plan_recording(path)
        info["sidecar"] = dict(filename="DEMO001_bp.fdt", expected_bytes=5)
        (self.root / "DEMO001_bp.fdt").write_bytes(b"abcd")
        with self.assertRaisesRegex(ValueError, "size"):
            planner.fingerprint_sources(path, info)

    def test_real_segmenter_and_resampler_match_plan_including_one_sample_cut(self):
        import numpy as np
        from eeg.tests.test_input import NAMES, write_set
        path = self.root / "DEMO001_bp.set"
        write_set(path, np.zeros((28, 513, 2)), sfreq=512, external=True,
                  events=[{"type": "boundary", "latency": 1.5},
                          {"type": "boundary", "latency": 256.5}])
        plan = planner.plan_recording(path)
        self.assertEqual(plan["segments"], [(0, 0, 1), (0, 1, 256), (0, 256, 513), (1, 0, 513)])
        self.assertEqual(sum(stop-start for _, start, stop in plan["segments"]), 1026)
        for i, ((epoch, start, stop), ticks) in enumerate(zip(plan["segments"], plan["segment_ms"])):
            report = planner.eeg_input.prepare_drive(path, NAMES, self.root / f"drive{i}.bin",
                                                    epoch=epoch, sample_range=(start, stop))
            self.assertEqual(report["samples"], ticks)
        self.assertEqual(len(plan["source_fingerprints"]), 2)

    def test_decimal_first_seconds_does_not_drop_one_sample(self):
        import numpy as np
        from eeg.tests.test_input import write_set
        path = self.root / "DEMO001_bp.set"
        write_set(path, np.zeros((28, 100)), sfreq=100)
        plan = planner.plan_recording(path, .29)
        self.assertEqual(plan["segments"], [(0, 0, 29)])
        self.assertEqual(plan["simulation_ms"], 290)

    def test_one_sample_epochs_match_preprocessor(self):
        import numpy as np
        from eeg.tests.test_input import NAMES, write_set
        path = self.root / "DEMO001_bp.set"
        write_set(path, np.zeros((28, 1, 3)), sfreq=512, external=True)
        plan = planner.plan_recording(path)
        self.assertEqual(plan["segments"], [(0, 0, 1), (1, 0, 1), (2, 0, 1)])
        self.assertEqual(plan["segment_ms"], [2, 2, 2])
        for epoch in range(3):
            report = planner.eeg_input.prepare_drive(path, NAMES, self.root / f"one{epoch}.bin",
                                                    epoch=epoch, sample_range=(0, 1))
            self.assertEqual(report["samples"], plan["segment_ms"][epoch])

    def test_unsigned_java_drive_step_limit(self):
        path = self.source("DEMO001_bp.set")
        for points, accepted in ((2**32-1, True), (2**32, False)):
            info = self.info(rate=1000, points=points)
            with patch.object(planner.eeg_input, "inspect_eeglab", return_value=info), \
                    patch.object(planner.eeg_input, "recording_segments", return_value=[(0, 0, points)]):
                if accepted:
                    self.assertEqual(planner.plan_recording(path)["simulation_ms"], points)
                else:
                    with self.assertRaisesRegex(ValueError, "uint32"):
                        planner.plan_recording(path)


if __name__ == "__main__":
    unittest.main()
