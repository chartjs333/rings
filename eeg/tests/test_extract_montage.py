"""Actual MNE/SciPy EEGLAB round trips using explicit synthetic fixtures only."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extract_montage import extract_montage


def make_set(path, *, units="mm", trials=1, bad=None, reference=False, external=False,
             frame=None, count=28, offset_mm=None):
    """Fixture coordinates are manufactured for tests, never user-data fallbacks."""
    labels = ["Cz", *[f"E{i:02d}" for i in range(1, count)]]
    if reference:
        labels[0] = "E00"
    # Distinct, non-collinear points on an explicitly synthetic 90 mm sphere.
    angles = np.arange(count) * 2*np.pi/count
    z = 25 + 30*np.sin(np.arange(count)*0.31)
    radius = np.sqrt(90**2-z**2)
    xyz_mm = np.column_stack((radius*np.cos(angles), radius*np.sin(angles), z))
    if offset_mm is not None:
        xyz_mm += offset_mm
    scales = {"m": .001, "dm": .01, "cm": .1, "mm": 1, None: 1}
    xyz = xyz_mm * scales[units]
    if bad == "nan":
        xyz[3, 0] = np.nan
    if bad == "zero":
        xyz[3] = 0
    if bad == "duplicate":
        xyz[3] = xyz[2]
    if bad == "scale":
        xyz *= .001
    if bad == "labels":
        labels[3] = labels[2].lower()
    fields = [(name, "O") for name in ("labels", "X", "Y", "Z", "type")]
    chanlocs = np.empty((1, count), dtype=fields)
    for i in range(count):
        chanlocs[0, i] = (labels[i], *xyz[i], "EEG")
    if bad == "no_positions":
        for i in range(count):
            chanlocs[0, i] = (labels[i], np.array([]), np.array([]), np.array([]), "EEG")
    pnts, srate = 12, 100.
    data = np.zeros((count, pnts, trials), dtype=np.float32)
    info = {"nosedir": "+X"}
    if units is not None:
        info["units"] = units
    if frame is not None:
        info["coord_frame"] = frame
    if reference:
        info["nodatchans"] = {"labels": "Cz", "X": 0., "Y": 0.,
                              "Z": 90.*scales[units], "type": "REF"}
    if external:
        stored_data = path.with_suffix(".fdt").name
        # EEGLAB single precision interleaves channels within samples/trials.
        path.with_suffix(".fdt").write_bytes(data.astype("<f4").tobytes(order="F"))
    else:
        stored_data = data[:, :, 0] if trials == 1 else data
    eeg = {"nbchan": count, "pnts": pnts, "trials": trials, "srate": srate,
           "xmin": 0., "xmax": (pnts-1)/srate, "data": stored_data,
           "chanlocs": chanlocs, "chaninfo": info, "event": [], "epoch": []}
    if trials > 1:
        events = np.empty((1, trials), dtype=[("type", "O"), ("latency", "O")])
        epochs = np.empty((1, trials), dtype=[("eventtype", "O"), ("eventlatency", "O")])
        for i in range(trials):
            events[0, i] = ("test", i*pnts+1.)
            epochs[0, i] = ("test", 0.)
        eeg["event"], eeg["epoch"] = events, epochs
    savemat(path, {"EEG": eeg}, do_compression=True)
    return labels, xyz_mm


class ExtractMontageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="eeg-montage-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "SYNTH001_bp_01_40_dc.set"
        self.output = self.root / "montage.csv"

    def read_rows(self):
        with self.output.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        return rows

    def test_continuous_mne_roundtrip_units_axes_order_and_provenance(self):
        labels, points = make_set(self.source, units="mm")
        metadata = extract_montage(self.source, self.output)
        rows = self.read_rows()
        self.assertEqual([row["channel"] for row in rows], labels)
        actual = np.array([[float(row[key]) for key in ("x_mm", "y_mm", "z_mm")] for row in rows])
        np.testing.assert_allclose(actual, points[:, [1, 0, 2]] * [-1, 1, 1], rtol=0, atol=1e-10)
        self.assertEqual({row["role"] for row in rows}, {"signal"})
        self.assertEqual(metadata["reader"], "mne.io.read_raw_eeglab")
        self.assertEqual(metadata["units_source"], "explicit_set_header")
        self.assertEqual(metadata["source_units"], "mm")
        self.assertFalse(metadata["individual_digitization_verified"])
        self.assertFalse(metadata["coordinate_frame"]["source_frame_declared"])
        self.assertFalse(metadata["coordinate_frame"]["source_frame_verified_independently"])
        self.assertFalse(metadata["mne_generated_fiducials_exported"])
        self.assertEqual(metadata["csv_sha256"], hashlib.sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(json.loads(self.output.with_suffix(".json").read_text())["channel_order"], labels)

    def test_epoched_set_is_read_with_actual_mne_epochs(self):
        make_set(self.source, units="cm", trials=2)
        metadata = extract_montage(self.source, self.output)
        self.assertEqual(metadata["reader"], "mne.read_epochs_eeglab")
        self.assertEqual(metadata["recording_kind"], "epoched")
        self.assertEqual(metadata["trials"], 2)
        self.assertEqual(metadata["source_units"], "cm")
        self.assertAlmostEqual(metadata["mean_signal_radius_mm"], 90)

    def test_external_fdt_and_explicit_channel_order(self):
        labels, _ = make_set(self.source, units="m", external=True)
        order = self.root / "order.txt"
        order.write_text("\n".join(reversed(labels))+"\n", encoding="utf-8")
        metadata = extract_montage(self.source, self.output, channels=order)
        self.assertEqual(metadata["channel_order"], list(reversed(labels)))
        self.assertEqual([row["channel"] for row in self.read_rows()], list(reversed(labels)))
        self.assertAlmostEqual(metadata["mean_signal_radius_mm"], 90)

    def test_missing_units_are_not_guessed(self):
        make_set(self.source, units=None)
        with self.assertRaisesRegex(ValueError, "does not declare recognized"):
            extract_montage(self.source, self.output)
        self.assertFalse(self.output.exists())
        metadata = extract_montage(self.source, self.output, montage_units="mm")
        self.assertEqual(metadata["units_source"], "explicit_cli")
        with self.assertRaisesRegex(ValueError, "automatic scale guessing"):
            extract_montage(self.source, self.root / "auto.csv", montage_units="auto")

    def test_declared_units_conflict_is_rejected(self):
        make_set(self.source, units="cm")
        with self.assertRaisesRegex(ValueError, "conflicts"):
            extract_montage(self.source, self.output, montage_units="mm")
        self.assertFalse(self.output.exists())

    def test_reference_only_Cz_comes_from_actual_nodatchans(self):
        make_set(self.source, reference=True)
        metadata = extract_montage(self.source, self.output)
        rows = self.read_rows()
        self.assertEqual(len(rows), 29)
        self.assertEqual(rows[-1], {"channel": "Cz", "x_mm": "-0", "y_mm": "0", "z_mm": "90", "role": "reference"})
        self.assertEqual(metadata["anchor_source"], "EEG.chaninfo.nodatchans")
        self.assertNotIn("Cz", metadata["channel_order"])

    def test_missing_anchor_is_not_fabricated(self):
        make_set(self.source)
        with self.assertRaisesRegex(ValueError, "No reference position will be invented"):
            extract_montage(self.source, self.output, anchor="Missing")
        self.assertFalse(self.output.exists())
        metadata = extract_montage(self.source, self.output, anchor="e01")
        self.assertEqual(metadata["anchor"], "E01")
        self.assertEqual(metadata["reference_rows"], 0)

    def test_bad_coordinates_and_channel_counts_fail_without_output(self):
        for bad in ("nan", "zero", "duplicate", "no_positions", "labels"):
            with self.subTest(bad=bad):
                make_set(self.source, bad=bad)
                with self.assertRaises(ValueError):
                    extract_montage(self.source, self.output)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.output.with_suffix(".json").exists())
        make_set(self.source, count=27)
        with self.assertRaisesRegex(ValueError, "Expected 28"):
            extract_montage(self.source, self.output)

    def test_unsupported_declared_frame_and_valid_head_frame(self):
        make_set(self.source, frame="mni")
        with self.assertRaisesRegex(ValueError, "explicit transform"):
            extract_montage(self.source, self.output)
        make_set(self.source, frame="head")
        metadata = extract_montage(self.source, self.output)
        self.assertTrue(metadata["coordinate_frame"]["source_frame_declared"])
        self.assertFalse(metadata["coordinate_frame"]["source_frame_verified_independently"])

    def test_documented_offset_origin_is_warned_not_rescaled_or_rejected(self):
        _, points = make_set(self.source, offset_mm=np.array([400., 200., -150.]))
        metadata = extract_montage(self.source, self.output)
        self.assertTrue(metadata["plausibility_warnings"])
        rows = self.read_rows()
        actual = np.array([[float(row[key]) for key in ("x_mm", "y_mm", "z_mm")] for row in rows])
        np.testing.assert_allclose(actual, points[:, [1, 0, 2]] * [-1, 1, 1], rtol=0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(actual-actual[0], axis=1),
                                   np.linalg.norm(points-points[0], axis=1), rtol=0, atol=1e-10)

    def test_output_extension_and_existing_files_are_protected(self):
        make_set(self.source)
        for name in ("recording.fdt", "recording.set", "recording.json", "recording"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "must end in .csv"):
                extract_montage(self.source, self.root / name)
        self.output.write_text("existing CSV", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already exists"):
            extract_montage(self.source, self.output)
        self.assertEqual(self.output.read_text(), "existing CSV")
        self.output.unlink()
        self.output.with_suffix(".json").write_text("existing JSON", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already exists"):
            extract_montage(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.output.with_suffix(".json").read_text(), "existing JSON")

    def test_windows_compatible_cli_with_paths_containing_spaces(self):
        source_dir = self.root / "input with spaces"
        source_dir.mkdir()
        source = source_dir / "SYNTH001_bp_01_40_dc.set"
        make_set(source)
        output = self.root / "out with spaces" / "montage.csv"
        script = Path(__file__).resolve().parents[1] / "extract_montage.py"
        result = subprocess.run([sys.executable, str(script), "--set", str(source), "--out", str(output)],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["signal_count"], 28)
        self.assertTrue(output.is_file())
        self.assertTrue(output.with_suffix(".json").is_file())


if __name__ == "__main__":
    unittest.main()
