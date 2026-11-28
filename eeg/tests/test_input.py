"""Synthetic EEGLAB MAT/FDT fixtures; no participant recordings are committed."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

from eeg.eeg_input import _records, inspect_eeglab, normalize_event_code, prepare_drive


NAMES = [f"E{i + 1}" for i in range(28)]


def matlab_structs(rows):
    if not rows:
        return np.empty((0, 0))
    keys = list(rows[0])
    array = np.empty((1, len(rows)), dtype=[(key, object) for key in keys])
    for i, row in enumerate(rows):
        for key in keys:
            array[key][0, i] = row[key]
    return array


def write_set(path, values, *, sfreq=1000, names=None, external=False,
              top_level=False, events=(), reference="Cz"):
    """Real EEGLAB schema and MATLAB MAT-v5 bytes, matching pop_saveset layout."""
    names = names or NAMES
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 2:
        values = values[:, :, None]
    n, points, trials = values.shape
    locs = matlab_structs([{"labels": name, "X": float(i), "Y": 70.0,
                           "Z": 20.0, "type": "EEG"}
                          for i, name in enumerate(names)])
    eeg = {"setname": "synthetic test fixture", "nbchan": n, "pnts": points,
           "trials": trials, "srate": float(sfreq), "xmin": 0.,
           "xmax": (points-1)/sfreq, "times": np.arange(points)/sfreq*1000,
           "data": values, "chanlocs": locs, "ref": reference,
           "event": matlab_structs(list(events)),
           "chaninfo": {"nodatchans": matlab_structs([
               {"labels": "Cz", "X": 0., "Y": 0., "Z": 90.}])}}
    if external:
        fdt = path.with_suffix(".fdt")
        # Current EEGLAB floatwrite(data,'ieee-le') / MNE order='F'.
        fdt.write_bytes(values.astype("<f4").tobytes(order="F"))
        eeg["data"] = fdt.name
        eeg["datfile"] = fdt.name
    savemat(path, eeg if top_level else {"EEG": eeg}, appendmat=False, do_compression=True)
    return values


def read_drive(path):
    blob = path.read_bytes()
    assert blob[:8] == b"RINGSEEG"
    samples, channels = struct.unpack("<II", blob[8:16])
    assert len(blob) == 16 + samples * channels * 8
    return np.frombuffer(blob, dtype="<f8", offset=16).reshape(samples, channels)


class TestInput(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.out = self.root / "drive.bin"

    def tearDown(self):
        self.temp.cleanup()

    def write_csv(self, data, sfreq=1000, names=None, times=None):
        path = self.root / "source.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_s", *(names or NAMES)])
            for i, row in enumerate(data):
                writer.writerow([times[i] if times is not None else i/sfreq, *row])
        return path

    def test_embedded_and_external_and_top_level_set_preserve_signed_order(self):
        values = np.arange(28*13, dtype=np.float32).reshape(28, 13) - 200
        results = []
        for external, top_level in [(False, False), (False, True), (True, False), (True, True)]:
            with self.subTest(external=external, top_level=top_level):
                path = self.root / f"fixture_{external}_{top_level}.set"
                write_set(path, values, external=external, top_level=top_level)
                report = prepare_drive(path, list(reversed(NAMES)), self.out)
                actual = read_drive(self.out)
                np.testing.assert_array_equal(actual, values[::-1].T.astype(float)/100)
                self.assertEqual(report["source_reference"], "Cz")
                self.assertEqual(report["samples"], 13)
                self.assertEqual(report["reference"], "as_recorded")
                self.assertEqual(report["source_channels"], NAMES)
                self.assertEqual(report["channels"], list(reversed(NAMES)))
                self.assertIsNone(report["preprocessing"]["bandpass"])
                self.assertFalse(report["preprocessing"]["dc_removal"])
                json.dumps(report, allow_nan=False)
                results.append(actual.copy())
        for actual in results[1:]:
            np.testing.assert_array_equal(results[0], actual)

    def test_epochs_require_selection_and_do_not_concatenate(self):
        values = np.arange(28*11*3, dtype=np.float32).reshape(28, 11, 3)
        for external in (False, True):
            path = self.root / f"epochs_{external}.set"
            write_set(path, values, external=external)
            with self.assertRaisesRegex(ValueError, "select epoch"):
                prepare_drive(path, NAMES, self.out)
            report = prepare_drive(path, NAMES, self.out, epoch=1)
            np.testing.assert_array_equal(read_drive(self.out), values[:, :, 1].T.astype(float)/100.)
            self.assertEqual(report["samples"], 11)
            self.assertEqual(report["selected_epoch"], 1)
            with self.assertRaisesRegex(ValueError, "outside"):
                prepare_drive(path, NAMES, self.out, epoch=3)

    def test_missing_or_truncated_fdt_is_actionable(self):
        path = self.root / "external.set"
        write_set(path, np.zeros((28, 10)), external=True)
        fdt = path.with_suffix(".fdt")
        fdt.write_bytes(fdt.read_bytes()[:-4])
        with self.assertRaisesRegex(ValueError, "size does not match"):
            prepare_drive(path, NAMES, self.out)
        fdt.unlink()
        with self.assertRaisesRegex(ValueError, "place external.fdt beside"):
            prepare_drive(path, NAMES, self.out)

    def test_metadata_contains_real_source_fields_without_subject_history(self):
        path = self.root / "meta.set"
        write_set(path, np.zeros((28, 10)))
        info = inspect_eeglab(path)
        self.assertEqual(info["chanlocs"][0]["X"], 0.)
        self.assertEqual(info["chaninfo"]["nodatchans"]["labels"], "Cz")
        self.assertEqual(info["coordinate_units"], "not inferred")
        self.assertNotIn("subject", info)
        self.assertNotIn("history", info)

    def test_matlab_v73_missing_reader_is_actionable(self):
        path = self.root / "synthetic_v73.set"
        path.write_bytes(b"synthetic format-dispatch fixture")
        with patch("eeg.eeg_input.loadmat", side_effect=NotImplementedError("Use HDF reader")), \
                patch.dict("sys.modules", {"pymatreader": None}):
            with self.assertRaisesRegex(ValueError, "v7.3.*requires.*MATLAB v7"):
                prepare_drive(path, NAMES, self.out)
        self.assertFalse(self.out.exists())

    def test_pymatreader_column_struct_conversion_and_event_window(self):
        # Tests the actual fallback/conversion path against the documented
        # pymatreader output representation, not a real HDF5/v7.3 container.
        path = self.root / "synthetic_pymatreader.set"
        path.write_bytes(b"synthetic mocked-reader fixture")
        values = np.arange(28 * 10, dtype=float).reshape(28, 10) - 100
        eeg = {"nbchan": 28, "pnts": 10, "trials": 1, "srate": 1000.,
               "data": values, "chanlocs": {"labels": list(NAMES),
                   "X": list(range(28)), "Y": 1., "Z": [], "type": ["EEG"] * 28},
               "event": {"type": ["S 10", "S 20"], "latency": np.array([[3., 8.]])}}
        module = types.ModuleType("pymatreader")
        module.read_mat = lambda name: {"EEG": [eeg]}
        with patch("eeg.eeg_input.loadmat", side_effect=NotImplementedError("Use HDF reader")), \
                patch.dict("sys.modules", {"pymatreader": module}):
            report = prepare_drive(path, NAMES, self.out, event_code=10, window_ms=4, scale_uv=1)
        np.testing.assert_array_equal(read_drive(self.out), values[:, 2:6].T)
        self.assertEqual(report["mat_backend"], "pymatreader.read_mat")
        self.assertEqual(report["chanlocs"][27]["X"], 27)
        self.assertEqual(report["chanlocs"][0]["Z"], [])
        self.assertEqual(report["window"]["selected_event"]["latency"], 3.)

    def test_matlab_struct_scalars_arrays_and_ambiguous_columns(self):
        scalar = {"labels": "E1", "X": 1.}
        self.assertEqual(_records(scalar), [scalar])
        self.assertEqual(_records({}), [])
        self.assertEqual(_records({"labels": [], "X": []}), [])
        array = np.array([("E1", 1.), ("E2", 2.)], dtype=[("labels", "U2"), ("X", "f8")])
        self.assertEqual([row["labels"] for row in _records(array)], ["E1", "E2"])
        self.assertEqual(_records(array[0])[0]["labels"], "E1")
        with self.assertRaisesRegex(ValueError, "inconsistent length"):
            _records({"labels": ["E1", "E2"], "X": [1., 2., 3.]})
        with self.assertRaisesRegex(ValueError, "columnar struct shape"):
            _records({"labels": ["E1", "E2"], "X": np.ones((2, 2))})

    @unittest.skipUnless(importlib.util.find_spec("h5py") and importlib.util.find_spec("pymatreader"),
                         "optional real synthetic MATLAB v7.3/HDF5 regression")
    def test_real_v73_hdf5_container_with_object_references(self):
        import h5py
        from scipy.io.matlab import matfile_version
        from pymatreader import read_mat
        path = self.root / "synthetic_hdf5_v73.set"
        values = np.arange(28 * 10, dtype=float).reshape(28, 10) - 100
        with h5py.File(path, "w", userblock_size=512) as file:
            references = file.create_group("#refs#")
            eeg = file.create_group("EEG")
            eeg.attrs["MATLAB_class"] = np.bytes_("struct")
            def numeric(parent, name, value):
                dataset = parent.create_dataset(name, data=np.asarray(value, dtype="<f8"))
                dataset.attrs["MATLAB_class"] = np.bytes_("double")
                return dataset
            def text(name, value):
                dataset = references.create_dataset(name, data=np.array([ord(c) for c in value], dtype="<u2")[:, None])
                dataset.attrs["MATLAB_class"] = np.bytes_("char")
                return dataset
            def cell(parent, name, targets):
                dataset = parent.create_dataset(name, shape=(len(targets), 1), dtype=h5py.ref_dtype)
                dataset.attrs["MATLAB_class"] = np.bytes_("cell")
                for index, target in enumerate(targets):
                    dataset[index, 0] = target.ref
            for name, value in {"nbchan": 28, "pnts": 10, "trials": 1, "srate": 1000., "xmin": 0.}.items():
                numeric(eeg, name, [[value]])
            # MATLAB/HDF5 reverses dimensions relative to NumPy's displayed order.
            numeric(eeg, "data", values.T)
            locs = eeg.create_group("chanlocs")
            locs.attrs["MATLAB_class"] = np.bytes_("struct")
            cell(locs, "labels", [text("label" + str(i), name) for i, name in enumerate(NAMES)])
            cell(locs, "type", [text("type", "EEG")] * 28)
            cell(locs, "X", [numeric(references, "x" + str(i), [[i]]) for i in range(28)])
            events = eeg.create_group("event")
            events.attrs["MATLAB_class"] = np.bytes_("struct")
            cell(events, "type", [text("trigger0", "S 10"), text("trigger1", "S 20")])
            cell(events, "latency", [numeric(references, "latency0", [[3.]]), numeric(references, "latency1", [[8.]])])
        description = b"MATLAB 7.3 MAT-file, synthetic regression fixture, HDF5 schema 1.00 ."
        with path.open("r+b") as handle:
            handle.write(description.ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02IM")
        self.assertEqual(matfile_version(path)[0], 2)
        decoded = read_mat(path)
        self.assertIsInstance(decoded["EEG"]["chanlocs"], dict)
        self.assertEqual(decoded["EEG"]["chanlocs"]["labels"], NAMES)
        report = prepare_drive(path, NAMES, self.out, event_code=10, window_ms=4, scale_uv=1)
        np.testing.assert_array_equal(read_drive(self.out), values[:, 2:6].T)
        self.assertEqual(report["mat_backend"], "pymatreader.read_mat")
        self.assertEqual(report["channel_types"], ["eeg"] * 28)

    def test_eeglab_explicit_non_eeg_types_rejected_but_missing_empty_allowed(self):
        path = self.root / "synthetic_channel_types.set"
        def write_types(types):
            locs = []
            for name, kind in zip(NAMES, types):
                row = {"labels": name}
                if kind is not None:
                    row["type"] = kind
                locs.append(row)
            # MATLAB struct fields are shared; omit type entirely for absent case.
            savemat(path, {"EEG": {"nbchan": 28, "pnts": 4, "trials": 1,
                    "srate": 1000., "data": np.zeros((28, 4)),
                    "chanlocs": matlab_structs(locs)}}, appendmat=False)
        for kind in ("EOG", "EMG", "EMU"):
            with self.subTest(kind=kind):
                write_types(["EEG"] * 27 + [kind])
                with self.assertRaisesRegex(ValueError, "typed EEG"):
                    prepare_drive(path, NAMES, self.out)
        for types in ([None] * 28, [""] * 28, [np.empty((0, 0))] * 28,
                      [" eeg "] * 27 + [""]):
            write_types(types)
            report = prepare_drive(path, NAMES, self.out)
            self.assertEqual(report["samples"], 4)
            self.assertTrue(all(kind in {"eeg", ""} for kind in report["channel_types"]))

    def test_event_latency_one_based_and_exact_code_occurrence(self):
        path = self.root / "SYN0001_bp_01_40_dc.set"
        data = np.tile(np.arange(100, dtype=np.float32), (28, 1))
        events = [{"type": 1, "latency": 2.}, {"type": "S 10", "latency": 11.},
                  {"type": "10.0", "latency": 51.}, {"type": 20, "latency": 80.}]
        write_set(path, data, events=events)
        report = prepare_drive(path, NAMES, self.out, event_code="10", event_occurrence=2,
                               window_start_ms=-5, window_ms=10, scale_uv=1)
        np.testing.assert_array_equal(read_drive(self.out)[:, 0], np.arange(45., 55.))
        self.assertEqual(report["window"]["start_sample_zero_based"], 45)
        self.assertEqual(report["window"]["selected_event"]["latency"], 51)
        prepare_drive(path, NAMES, self.out, event_code="1", window_ms=2, scale_uv=1)
        np.testing.assert_array_equal(read_drive(self.out)[:, 0], [1., 2.])
        for code, occurrence in [("11", 1), ("10", 3), ("1", 2)]:
            with self.subTest(code=code, occurrence=occurrence), self.assertRaisesRegex(ValueError, "absent"):
                prepare_drive(path, NAMES, self.out, event_code=code, event_occurrence=occurrence)
        with self.assertRaisesRegex(ValueError, "outside"):
            prepare_drive(path, NAMES, self.out, event_code="10", window_start_ms=-20, window_ms=10)
        with self.assertRaisesRegex(ValueError, "outside"):
            prepare_drive(path, NAMES, self.out, event_code="20", window_ms=30)
        with self.assertRaisesRegex(ValueError, "plus epoch"):
            prepare_drive(path, NAMES, self.out, event_code="10", epoch=0, window_ms=10)

    def test_event_normalization_no_substring_matching(self):
        for value in [10, 10.0, "10", "10.0", "S 10", "S10", "s 0010"]:
            self.assertEqual(normalize_event_code(value), "10")
        self.assertNotEqual(normalize_event_code(1), normalize_event_code(10))
        self.assertEqual(normalize_event_code("stimulus10"), "stimulus10")

    def test_boundary_is_not_concatenated_or_filtered_across(self):
        path = self.root / "gap.set"
        write_set(path, np.zeros((28, 30)), events=[{"type": "boundary", "latency": 10.5}])
        with self.assertRaisesRegex(ValueError, "boundary/discontinuity"):
            prepare_drive(path, NAMES, self.out)
        report = prepare_drive(path, NAMES, self.out, window_start_ms=12, window_ms=10)
        self.assertEqual(report["samples"], 10)

    def test_csv_units_channel_reorder_and_explicit_average(self):
        values = np.arange(4*28, dtype=float).reshape(4, 28)/1000
        path = self.write_csv(values)
        prepare_drive(path, NAMES, self.out, csv_unit="V", scale_uv=100)
        np.testing.assert_allclose(read_drive(self.out), values*10000)
        prepare_drive(path, NAMES, self.out, csv_unit="V", reference="average", scale_uv=100)
        np.testing.assert_allclose(read_drive(self.out).sum(axis=1), 0, atol=1e-10)

    def test_channel_missing_duplicate_unknown_and_case(self):
        values = np.zeros((4, 28))
        path = self.write_csv(values, names=[n.lower() for n in NAMES])
        prepare_drive(path, NAMES, self.out)
        for names, message in [(NAMES[:-1]+["other"], "Missing"), (NAMES[:-1]+["e1"], "duplicate")]:
            path = self.write_csv(values, names=names)
            with self.assertRaisesRegex(ValueError, message):
                prepare_drive(path, NAMES, self.out)
        path = self.write_csv(np.zeros((4, 29)), names=NAMES+["EOG"])
        with self.assertRaisesRegex(ValueError, "extra channels"):
            prepare_drive(path, NAMES, self.out)
        report = prepare_drive(path, NAMES, self.out, allow_extra_channels=True)
        self.assertEqual(report["excluded_channels"], ["EOG"])

    def test_invalid_times_nonfinite_and_reference_rejected_before_write(self):
        for times in [[0, .001, .003, .004], [0, .001, .001, .002], [0, .001, np.nan, .003]]:
            path = self.write_csv(np.zeros((4, 28)), times=times)
            with self.assertRaises(ValueError):
                prepare_drive(path, NAMES, self.out)
        path = self.write_csv(np.zeros((4, 28)))
        for options in [{"reference": "linked_mastoids"}, {"scale_uv": 0}, {"scale_uv": np.nan}]:
            with self.assertRaises(ValueError):
                prepare_drive(path, NAMES, self.out, **options)
        self.assertFalse(self.out.exists())
        data = np.zeros((4, 28)); data[2, 3] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            prepare_drive(self.write_csv(data), NAMES, self.out)

    def test_resampling_duration_crop_and_antialias(self):
        fs = 2000
        time = np.arange(4000)/fs
        low = np.sin(2*np.pi*50*time)
        high = np.sin(2*np.pi*800*time)
        data = np.zeros((4000, 28));data[:, 0]=low;data[:, 1]=high
        path = self.write_csv(data, sfreq=fs)
        report = prepare_drive(path, NAMES, self.out, scale_uv=1)
        result = read_drive(self.out)
        self.assertEqual(report["samples"], 2000)
        self.assertEqual(report["duration_s"], 2)
        self.assertLess(np.sqrt(np.mean(result[100:-100, 1]**2)), .01)
        self.assertAlmostEqual(np.sqrt(np.mean(result[100:-100, 0]**2)), 1/np.sqrt(2), places=2)
        report = prepare_drive(path, NAMES, self.out, max_seconds=.1234)
        self.assertEqual(report["samples"], 123)

    @unittest.skipUnless(importlib.util.find_spec("mne"), "optional MNE cross-reader validation")
    def test_genuine_set_fdt_matches_independent_mne_reader(self):
        import mne
        values = (np.arange(28*17, dtype=np.float32).reshape(28, 17)-200)/7
        for external in (False, True):
            path = self.root / f"mne_reference_{external}.set"
            write_set(path, values, external=external)
            raw = mne.io.read_raw_eeglab(str(path), preload=True, montage_units="mm", verbose="ERROR")
            try:
                prepare_drive(path, NAMES, self.out, scale_uv=1)
                np.testing.assert_allclose(read_drive(self.out), raw.get_data().T*1e6, rtol=1e-14, atol=1e-14)
            finally:
                raw.close()

    @unittest.skipUnless(importlib.util.find_spec("mne"), "optional MNE cross-reader validation")
    def test_epoched_fdt_matches_independent_mne_reader(self):
        import mne
        values = np.arange(28*19*3, dtype=np.float32).reshape(28, 19, 3) / 7 - 100
        path = self.root / "synthetic_epochs.set"
        write_set(path, values, external=True)
        events = np.column_stack([np.arange(3)*19, np.zeros(3, dtype=int), np.ones(3, dtype=int)])
        epochs = mne.read_epochs_eeglab(str(path), events=events, event_id={"synthetic": 1},
                                      montage_units="mm", verbose="ERROR")
        prepare_drive(path, NAMES, self.out, scale_uv=1, epoch=2)
        np.testing.assert_allclose(read_drive(self.out), epochs.get_data()[2].T*1e6,
                                   rtol=1e-14, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
