"""Relative-only geometry round trips with invented EEGLAB recordings.

These tests exercise coordinate use in audio postprocessing only. They do not
run RINGS or treat invented coordinates as measured participant locations.
"""

import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np
from scipy.io import savemat

from eeg.extract_montage import extract_montage
from eeg.scalp_audio import load_montage, render_wav, write_mapping_csv


LABELS = [f"E{i:02d}" for i in range(28)]
NATIVE_FIELDS = ["channel", "x_native", "y_native", "z_native", "role"]


def synthetic_geometry():
    i = np.arange(28)
    points = np.column_stack(((i % 7 - 3) * 10,
                              (i // 7 - 1) * 12,
                              (i % 3) * 7 + 30)).astype(float)
    return points, np.array([0., 0., 90.])


def write_set(path, *, points=None, reference=None, include_reference=True,
              labels=None, units=None, missing_axis=False):
    """Write a real MAT-v5 SET, with no coordinate units unless requested."""
    base_points, base_reference = synthetic_geometry()
    points = base_points if points is None else np.asarray(points, dtype=float)
    reference = base_reference if reference is None else np.asarray(reference, dtype=float)
    labels = LABELS if labels is None else labels
    locations = np.empty((1, 28), dtype=[(key, object) for key in
                                         ("labels", "X", "Y", "Z", "type")])
    for index, (label, xyz) in enumerate(zip(labels, points)):
        locations[0, index] = (label, *xyz, "EEG")
    if missing_axis:
        locations["X"][0, 4] = np.empty((0, 0))
    info = {"nosedir": "+X"}
    if units is not None:
        info["units"] = units
    if include_reference:
        info["nodatchans"] = dict(zip(("labels", "X", "Y", "Z", "type"),
                                      ("Cz", *reference, "REF")))
    eeg = {"nbchan": 28, "pnts": 8, "trials": 1, "srate": 1000.,
           "xmin": 0., "xmax": .007, "data": np.zeros((28, 8), dtype=np.float32),
           "chanlocs": locations, "chaninfo": info, "event": [], "epoch": []}
    savemat(path, {"EEG": eeg}, do_compression=True)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


class RelativeMontageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="rings-relative-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "DEMO001.set"
        self.output = self.root / "native.csv"

    def activity(self):
        # Different channel envelopes, simultaneous activity and a silent gap.
        data = np.zeros((60, 28), dtype="<f8")
        data[2:21] = np.arange(1, 29) / 28
        data[35:55, ::3] = .27
        path = self.root / "synthetic.activity.bin"
        path.write_bytes(struct.pack("<8sII", b"RINGSEGA", *data.shape) + data.tobytes())
        return path

    def pcm(self, path):
        with wave.open(str(path), "rb") as handle:
            self.assertEqual(handle.getnchannels(), 1)
            self.assertEqual(handle.getsampwidth(), 2)
            self.assertEqual(handle.getframerate(), 44100)
            return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")

    def test_missing_units_roundtrip_preserves_native_values_and_truthful_metadata(self):
        points, reference = synthetic_geometry()
        write_set(self.source)
        metadata = extract_montage(self.source, self.output, relative=True)
        fields, rows = csv_rows(self.output)
        self.assertEqual(fields, NATIVE_FIELDS)
        self.assertEqual([row["channel"] for row in rows], [*LABELS, "Cz"])
        self.assertEqual([row["role"] for row in rows], [*(["signal"] * 28), "reference"])
        values = np.array([[float(row[key]) for key in NATIVE_FIELDS[1:4]] for row in rows])
        np.testing.assert_array_equal(values, np.vstack((points, reference)))
        self.assertEqual(metadata["geometry_mode"], "relative")
        self.assertEqual(metadata["output_units"], "native")
        self.assertFalse(metadata["mne_used"])
        self.assertFalse(metadata["individual_digitization_verified"])
        self.assertFalse(any(key.endswith("_mm") for key in metadata))
        self.assertEqual(metadata, json.loads(self.output.with_suffix(".json").read_text()))

        montage = load_montage(self.output, "Cz")
        self.assertEqual(montage.channels, LABELS)
        np.testing.assert_array_equal(montage.coordinates_native, points)
        np.testing.assert_array_equal(montage.reference_coordinates_native, reference)
        expected = np.linalg.norm(points - reference, axis=1)
        np.testing.assert_allclose(montage.distances_native, expected)
        np.testing.assert_allclose(montage.offsets_normalized, expected / expected.max())
        mapping_path = self.root / "mapping.csv"
        write_mapping_csv(montage, mapping_path)
        mapping_fields, mapped = csv_rows(mapping_path)
        self.assertEqual(len(mapped), 28)
        self.assertTrue({"x_native", "y_native", "z_native", "distance_native", "dmax_native"}
                        .issubset(mapping_fields))
        self.assertFalse(any(key.endswith("_mm") for key in mapping_fields))
        report = render_wav(self.activity(), montage, self.root / "native.wav").to_dict()
        self.assertEqual(report["coordinate_mode"], "relative")
        self.assertEqual(report["coordinate_units"], "unspecified")
        self.assertAlmostEqual(report["dmax_native"], expected.max())
        self.assertFalse(any(key.endswith("_mm") for key in report))
        self.assertGreater(report["pcm_peak"], 0)

    def test_relative_cli_accepts_missing_units_and_paths_with_spaces(self):
        source = self.root / "DEMO002 input.set"
        output = self.root / "output with spaces" / "native.csv"
        write_set(source)
        script = Path(__file__).resolve().parents[1] / "extract_montage.py"
        result = subprocess.run([sys.executable, str(script), "--set", str(source),
                                 "--out", str(output), "--relative"],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(csv_rows(output)[0], NATIVE_FIELDS)
        montage = load_montage(output, "Cz")
        report = render_wav(self.activity(), montage, self.root / "cli.wav").to_dict()
        self.assertEqual(report["coordinate_units"], "unspecified")
        self.assertNotIn("dmax_mm", report)

    def test_scale_translation_rotation_and_physical_geometry_give_same_sound(self):
        points, reference = synthetic_geometry()
        activity = self.activity()
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        translation = np.array([47., -28., 103.])
        variants = [(points, reference),
                    (points / 1000, reference / 1000),
                    (points + translation, reference + translation),
                    (points - points[0], reference - points[0]),
                    (points @ rotation.T, reference @ rotation.T)]
        offsets, audio, detuning = [], [], []
        for index, (xyz, anchor) in enumerate(variants):
            source, output = self.root / f"DEMO{index + 10:03d}.set", self.root / f"native-{index}.csv"
            write_set(source, points=xyz, reference=anchor)
            extract_montage(source, output, relative=True)
            montage = load_montage(output, "Cz")
            offsets.append(montage.offsets_normalized)
            detuning.append([row["detuning_cents"] for row in montage.mapping()])
            wav = self.root / f"native-{index}.wav"
            render_wav(activity, montage, wav, chunk_frames=7)
            audio.append(self.pcm(wav))
        physical_source, physical_output = self.root / "DEMO020.set", self.root / "physical.csv"
        write_set(physical_source, units="mm")
        extract_montage(physical_source, physical_output)
        physical = load_montage(physical_output, "Cz")
        offsets.append(physical.offsets_normalized)
        detuning.append([row["detuning_cents"] for row in physical.mapping()])
        wav = self.root / "physical.wav"
        report = render_wav(activity, physical, wav, chunk_frames=7).to_dict()
        self.assertIn("dmax_mm", report)
        self.assertNotIn("dmax_native", report)
        audio.append(self.pcm(wav))
        for value in offsets[1:]:
            np.testing.assert_allclose(value, offsets[0], rtol=2e-14, atol=2e-14)
        for value in detuning[1:]:
            np.testing.assert_allclose(value, detuning[0], rtol=2e-14, atol=2e-14)
        for value in audio[1:]:
            # Roundoff in normalized distances may affect a PCM rounding tie.
            np.testing.assert_allclose(value.astype(int), audio[0].astype(int), rtol=0, atol=1)

    def test_strict_mode_keeps_unknown_units_rejection_and_relative_has_no_unit_override(self):
        for units in (None, "unknown"):
            with self.subTest(units=units):
                write_set(self.source, units=units)
                with self.assertRaisesRegex(ValueError, "units"):
                    extract_montage(self.source, self.output)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.output.with_suffix(".json").exists())
        with self.assertRaises(ValueError):
            extract_montage(self.source, self.output, relative=True, montage_units="mm")

    def test_missing_labels_coordinates_and_degenerate_geometry_fail_without_output(self):
        points, _ = synthetic_geometry()
        duplicate = points.copy(); duplicate[1] = duplicate[0]
        nonfinite = points.copy(); nonfinite[4, 1] = np.nan
        collinear = np.column_stack((np.arange(28), np.ones(28), np.ones(28)))
        missing_label = LABELS.copy(); missing_label[4] = ""
        duplicate_label = LABELS.copy(); duplicate_label[4] = LABELS[3].lower()
        cases = [{"labels": missing_label}, {"labels": duplicate_label},
                 {"missing_axis": True}, {"points": duplicate},
                 {"points": nonfinite}, {"points": collinear}]
        for case in cases:
            with self.subTest(case=list(case)):
                write_set(self.source, **case)
                with self.assertRaises(ValueError):
                    extract_montage(self.source, self.output, relative=True)
                self.assertFalse(self.output.exists())
                self.assertFalse(self.output.with_suffix(".json").exists())

    def test_missing_Cz_is_never_invented_by_extractor_or_loader(self):
        write_set(self.source, include_reference=False)
        with self.assertRaisesRegex(ValueError, "[Aa]nchor|[Rr]eference"):
            extract_montage(self.source, self.output, relative=True)
        self.assertFalse(self.output.exists())
        write_set(self.source)
        extract_montage(self.source, self.output, relative=True)
        fields, rows = csv_rows(self.output)
        with self.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows[:-1])
        with self.assertRaisesRegex(ValueError, "[Rr]eference"):
            load_montage(self.output, "Cz")

    def test_native_csv_rejects_mixed_units_empty_labels_and_zero_extent(self):
        write_set(self.source)
        extract_montage(self.source, self.output, relative=True)
        fields, rows = csv_rows(self.output)
        cases = [(fields + ["x_mm"], [{**row, "x_mm": "1"} for row in rows]),
                 (fields, [{**row, "channel": "" if index == 4 else row["channel"]}
                           for index, row in enumerate(rows)]),
                 (fields, [{**row, "x_native": "1", "y_native": "2", "z_native": "3"}
                           for row in rows])]
        for index, (headers, values) in enumerate(cases):
            with self.subTest(case=index):
                target = self.root / f"invalid-{index}.csv"
                with target.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=headers)
                    writer.writeheader(); writer.writerows(values)
                with self.assertRaises(ValueError):
                    load_montage(target, "Cz")


if __name__ == "__main__":
    unittest.main()
