"""Synthetic segment coverage, exact indices and sidecar-only preflight checks."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly

from eeg.eeg_input import inspect_eeglab, prepare_drive, recording_segments
from eeg.tests.test_input import NAMES, read_drive, write_set


def info(points=10, trials=1, rate=1000, boundaries=()):
    return {"pnts": points, "trials": trials, "source_sfreq_hz": rate,
            "events": [{"code": "boundary", "latency": value} for value in boundaries]}


class TestRecordingSegments(unittest.TestCase):
    def test_boundaries_unsorted_duplicate_integer_fractional_and_endpoints(self):
        metadata = info(boundaries=[10.5, 5.5, .5, 5.5, 6, 1.5, 0, 10])
        self.assertEqual(recording_segments(metadata),
                         [(0, 0, 1), (0, 1, 5), (0, 5, 6), (0, 6, 10)])

    def test_epochs_global_latencies_and_full_coverage(self):
        metadata = info(points=7, trials=3, boundaries=[14.5, 7.5, 21.5, 8.5, 3.5, .5])
        segments = recording_segments(metadata)
        self.assertEqual(segments, [(0, 0, 3), (0, 3, 7), (1, 0, 1), (1, 1, 7), (2, 0, 7)])
        coverage = np.zeros((3, 7), dtype=int)
        for epoch, start, stop in segments:
            coverage[epoch, start:stop] += 1
        np.testing.assert_array_equal(coverage, np.ones_like(coverage))

    def test_first_seconds_budget_spans_gaps_and_epochs_once(self):
        metadata = info(points=10, trials=3, rate=2000, boundaries=[3.5, 9.5, 13.5])
        self.assertEqual(recording_segments(metadata, .0065),
                         [(0, 0, 3), (0, 3, 9), (0, 9, 10), (1, 0, 3)])
        self.assertEqual(recording_segments(metadata, .0055)[-1], (1, 0, 1))
        self.assertEqual(recording_segments(metadata, .0015), [(0, 0, 3)])
        self.assertEqual(recording_segments(metadata, 10), recording_segments(metadata))
        # Decimal budgets must not lose one sample from binary float error.
        self.assertEqual(recording_segments(info(points=100, rate=100), .29), [(0, 0, 29)])

    def test_invalid_budget_and_boundary_are_explicit(self):
        for budget in (0, -.1, float("nan"), float("inf"), .0001):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                recording_segments(info(), budget)
        for boundary in (-.5, 11, float("nan"), float("inf")):
            with self.subTest(boundary=boundary), self.assertRaisesRegex(ValueError, "boundary"):
                recording_segments(info(boundaries=[boundary]))

    def test_event_iteration_is_not_repeated_for_each_epoch(self):
        class Once:
            def __init__(self):
                self.calls = 0
            def __iter__(self):
                self.calls += 1
                if self.calls > 1:
                    raise AssertionError("events were scanned again")
                yield {"code": "boundary", "latency": 500.5}
        metadata = info(points=10, trials=100)
        events = metadata["events"] = Once()
        self.assertEqual(len(recording_segments(metadata)), 100)
        self.assertEqual(events.calls, 1)


class TestSegmentDrive(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "SYN0001.set"
        self.out = self.root / "drive.bin"

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_nonmillisecond_range_high_rate_matches_source_slice(self):
        values = np.arange(28 * 13, dtype=np.float32).reshape(28, 13) - 100
        write_set(self.source, values, sfreq=2500, external=True)
        report = prepare_drive(self.source, NAMES, self.out, sample_range=(1, 8), scale_uv=1)
        expected = resample_poly(values[:, 1:8].T.astype(float), 2, 5, axis=0,
                                 window=("kaiser", 5.), padtype="line")
        np.testing.assert_array_equal(read_drive(self.out), expected)
        self.assertEqual(report["source_samples_selected"], 7)
        self.assertEqual(report["samples"], 3)
        self.assertEqual(report["window"]["sample_range"], [1, 8])
        self.assertEqual(report["window"]["source_start_time_s"], 1/2500)

    def test_boundary_split_preserves_each_source_sample_without_gap_filtering(self):
        values = np.tile(np.array([1, 2, 3, 1000, 1001, 1002, 1003]), (28, 1))
        write_set(self.source, values, events=[{"type": "boundary", "latency": 3.5}])
        outputs = []
        for epoch, start, stop in recording_segments(inspect_eeglab(self.source)):
            prepare_drive(self.source, NAMES, self.out, epoch=epoch,
                          sample_range=(start, stop), scale_uv=1)
            outputs.append(read_drive(self.out))
        np.testing.assert_array_equal(np.concatenate(outputs), values.T)
        with self.assertRaisesRegex(ValueError, "boundary/discontinuity"):
            prepare_drive(self.source, NAMES, self.out, sample_range=(2, 4))

    def test_integer_boundary_shared_by_time_window_and_sample_range(self):
        write_set(self.source, np.zeros((28, 10)), events=[{"type": "boundary", "latency": 5}])
        for kwargs in ({"sample_range": (4, 6)}, {"window_start_ms": 4, "window_ms": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "boundary/discontinuity"):
                prepare_drive(self.source, NAMES, self.out, **kwargs)
        for bounds in ((0, 5), (5, 10)):
            self.assertEqual(prepare_drive(self.source, NAMES, self.out,
                                          sample_range=bounds)["samples"], 5)

    def test_epochs_and_one_sample_segments_are_retained(self):
        values = np.arange(28*4*2, dtype=np.float32).reshape(28, 4, 2) - 60
        write_set(self.source, values, sfreq=2000, external=True,
                  events=[{"type": "boundary", "latency": 1.5},
                          {"type": "boundary", "latency": 5.5}])
        selected = 0
        for epoch, start, stop in recording_segments(inspect_eeglab(self.source)):
            report = prepare_drive(self.source, NAMES, self.out, epoch=epoch,
                                   sample_range=(start, stop), scale_uv=1)
            selected += report["source_samples_selected"]
            actual = read_drive(self.out)
            self.assertTrue(np.isfinite(actual).all())
            self.assertGreaterEqual(report["samples"], 1)
            if stop-start == 1:
                self.assertEqual(report["preprocessing"]["boundary_extension"], "edge")
                np.testing.assert_allclose(actual[0], values[:, start, epoch], rtol=1e-12, atol=1e-12)
        self.assertEqual(selected, 8)

    def test_one_sample_epochs_at_identity_and_upsampling_rates(self):
        values = np.arange(28*1*2, dtype=np.float32).reshape(28, 1, 2)
        for rate in (250, 1000):
            write_set(self.source, values, sfreq=rate)
            segments = recording_segments(inspect_eeglab(self.source))
            self.assertEqual(segments, [(0, 0, 1), (1, 0, 1)])
            for epoch, start, stop in segments:
                report = prepare_drive(self.source, NAMES, self.out, epoch=epoch,
                                       sample_range=(start, stop), scale_uv=1)
                self.assertEqual(report["samples"], 1000//rate)
                self.assertTrue(np.isfinite(read_drive(self.out)).all())

    def test_invalid_ranges_and_conflicting_windows(self):
        write_set(self.source, np.zeros((28, 10)))
        for bounds in ((0, 0), (-1, 2), (2, 11), (1.2, 3), (False, 2), (0,), "0,2"):
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, "sample_range"):
                prepare_drive(self.source, NAMES, self.out, sample_range=bounds)
        for kwargs in ({"event_code": "10"}, {"event_occurrence": 2}, {"window_ms": 2},
                       {"window_start_ms": 1}, {"max_seconds": .1}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "mutually exclusive"):
                prepare_drive(self.source, NAMES, self.out, sample_range=(0, 2), **kwargs)

    def test_unsliced_full_file_resampling_is_unchanged(self):
        values = np.arange(28*13, dtype=np.float32).reshape(28, 13) - 200
        write_set(self.source, values, sfreq=2500)
        report = prepare_drive(self.source, NAMES, self.out)
        expected = resample_poly(values.T.astype(float), 2, 5, axis=0,
                                 window=("kaiser", 5), padtype="line")/100
        np.testing.assert_array_equal(read_drive(self.out), expected)
        self.assertEqual(report["samples"], 6)

    def test_inspection_stats_sidecar_without_opening_or_hashing_contents(self):
        write_set(self.source, np.zeros((28, 5, 2)), external=True)
        original_open = Path.open
        def guarded_open(path, *args, **kwargs):
            if path.suffix == ".fdt":
                raise AssertionError("Preflight opened external sample content")
            return original_open(path, *args, **kwargs)
        with patch.object(Path, "open", guarded_open), \
                patch("eeg.eeg_input.np.memmap", side_effect=AssertionError("Preflight memmapped samples")), \
                patch("eeg.eeg_input._sha256", side_effect=AssertionError("Preflight hashed samples")):
            metadata = inspect_eeglab(self.source)
        self.assertEqual(metadata["sidecar"], {"filename": "SYN0001.fdt", "expected_bytes": 1120,
                         "exists": True, "actual_bytes": 1120, "size_matches": True})
        self.source.with_suffix(".fdt").write_bytes(b"short")
        self.assertFalse(inspect_eeglab(self.source)["sidecar"]["size_matches"])
        self.source.with_suffix(".fdt").unlink()
        sidecar = inspect_eeglab(self.source)["sidecar"]
        self.assertFalse(sidecar["exists"])
        self.assertIsNone(sidecar["actual_bytes"])
        self.assertFalse(sidecar["size_matches"])
        write_set(self.source, np.zeros((28, 5)))
        self.assertIsNone(inspect_eeglab(self.source)["sidecar"])
        json.dumps(metadata, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
