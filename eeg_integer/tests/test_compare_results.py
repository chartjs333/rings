"""Synthetic cross-format comparisons; no EEG corpus or native build needed."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from eeg_integer.checkpoint import Identity, PatientSnapshot
from eeg_integer.compare_results import compare_results, main
from eeg_integer.graph import Graph
from eeg_integer.profile import FIELD_NAMES, Profile
from eeg_integer.results import patient_key, write_result


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.patient_id = "synthetic-private-comparison-subject"
        self.integer_dir = self.root / patient_key(self.patient_id)
        self.reference_summary = self.root / "reference.summary.json"
        self.reference_map = self.root / "reference.responses.bin"
        self.profile = Profile(amp_frac_bits=4, threshold="1/16", minimum=2, warmup_ms=2)
        self.graph = Graph(np.zeros(5, dtype="<i8"), np.empty(0, dtype="<i4"),
                           np.empty(0, dtype="<i4"), np.arange(1001, 1005, dtype="<i8"),
                           0, "1" * 64)
        self.identity = Identity(self.patient_id, "1" * 64, "2" * 64, "3" * 64)
        self.records = {(0, 0): (2, 1, 2, 8), (1, 1): (4, 1, 3, 12)}
        self._write_integer()
        self.reference = self._reference()
        self._write_reference()

    def _write_integer(self):
        fields = {name: np.zeros((2, 4), dtype="<i4") for name in FIELD_NAMES}
        fields["first_ms"].fill(-1)
        for pair, values in self.records.items():
            for name, value in zip(("first_ms", "episodes", "duration_ms", "max_amp"), values):
                fields[name][pair] = value
        snapshot = PatientSnapshot(self.identity, 1, np.array([10, 10], dtype="<i8"), fields)
        write_result(self.integer_dir, snapshot, self.graph, self.profile, 10, backend="synthetic-test")

    def _reference(self):
        responders = [{"ch": pair[0], "node": pair[1], "flywire_id": int(self.graph.ids[pair[1]]),
                       "first_ms": values[0], "episodes": values[1], "duration_ms": values[2],
                       "max_amp": float(format(values[3] / self.profile.amp_scale, ".10g"))}
                      for pair, values in self.records.items()]
        return {"patient_id": self.patient_id, "steps": 10, "warmup_ms": 2,
                "threshold": float(self.profile.threshold_fraction), "min_duration_ms": 2,
                "drive_sha256": "2" * 64, "collect_metrics": True,
                "total_responders_across_28ch": len(responders), "responders": responders,
                "channels": [{"channel_index": c, "actual_responders": sum(r["ch"] == c for r in responders)}
                             for c in range(2)]}

    def _write_reference(self):
        self.reference_summary.write_text(json.dumps(self.reference), encoding="utf-8")
        flags = np.zeros((2, 4), dtype=np.uint8)
        for record in self.reference["responders"]:
            flags[record["ch"], record["node"]] = 1
        header = struct.pack("<8sIIIId", b"RINGSEGR", 4, 2, 8, 2, float(self.profile.threshold_fraction))
        self.reference_map.write_bytes(header + flags.tobytes())

    def _compare(self):
        return compare_results(self.integer_dir, self.reference_summary)

    def test_human_region_indices_cannot_be_compared_as_flywire_ids(self):
        self.graph.human = {"node_kind": "region", "region_ids": ["one", "two", "three", "four"]}
        self._write_integer()
        with self.assertRaisesRegex(ValueError, "human regional results"):
            self._compare()

    def test_equal_maps_and_published_metrics_do_not_claim_bitwise_equivalence(self):
        result = self._compare()
        self.assertTrue(result["response_map"]["exact_match"])
        self.assertEqual(result["response_map"]["intersection_pairs"], 2)
        for record in result["metrics"]["differences"].values():
            self.assertEqual(record["different_pairs"], 0)
            self.assertEqual(record["max_abs_difference"], 0)
        self.assertEqual(result["identity_checks"]["graph"], "graph_identity_not_provided")
        self.assertEqual(result["fp64_bitwise_equivalence"], "not_tested")
        self.assertIsNone(result["acceptance_tolerance"])
        self.assertIn("graph_identity_not_provided", result["limitations"])
        encoded = json.dumps(result)
        self.assertNotIn(self.patient_id, encoded)
        self.assertNotIn(str(self.root), encoded)

    def test_false_positives_negatives_and_intersection_metric_differences(self):
        self.reference["responders"][0].update(first_ms=3, episodes=2, duration_ms=4, max_amp=0.625)
        self.reference["responders"][1].update(node=2, flywire_id=1003)
        self._write_reference()
        result = self._compare()
        response = result["response_map"]
        self.assertFalse(response["exact_match"])
        self.assertEqual(response["false_positive_pairs"], 1)
        self.assertEqual(response["false_negative_pairs"], 1)
        self.assertEqual(response["false_positive_by_channel"], [0, 1])
        self.assertEqual(response["false_negative_by_channel"], [0, 1])
        self.assertEqual(response["intersection_pairs"], 1)
        differences = result["metrics"]["differences"]
        for name, maximum in (("first_ms", 1), ("episodes", 1), ("duration_ms", 2), ("max_amp", 0.125)):
            self.assertEqual(differences[name]["different_pairs"], 1)
            self.assertEqual(differences[name]["max_abs_difference"], maximum)
        self.assertEqual(differences["max_amp"]["max_abs_difference_exact"],
                         {"numerator": "1", "denominator": "8"})

    def test_changed_drive_or_patient_identity_is_rejected(self):
        original = deepcopy(self.reference)
        for field, value in (("drive_sha256", "4" * 64), ("patient_id", "another-synthetic-subject")):
            with self.subTest(field=field):
                self.reference = deepcopy(original)
                self.reference[field] = value
                self._write_reference()
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    self._compare()

    def test_scoring_parameter_mismatches_are_rejected_without_tolerance(self):
        original = deepcopy(self.reference)
        for field, value in (("steps", 11), ("warmup_ms", 3), ("min_duration_ms", 3),
                             ("threshold", float(self.profile.threshold_fraction) + 1e-14)):
            with self.subTest(field=field):
                self.reference = deepcopy(original)
                self.reference[field] = value
                self._write_reference()
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    self._compare()

    def test_graph_identity_is_checked_when_present(self):
        self.reference["graph_sha256"] = "1" * 64
        self._write_reference()
        self.assertEqual(self._compare()["identity_checks"]["graph"], "matched")
        self.reference["graph_sha256"] = "4" * 64
        self._write_reference()
        with self.assertRaisesRegex(ValueError, "graph SHA-256 mismatch"):
            self._compare()

    def test_missing_completion_marker_or_corrupt_integer_file_is_rejected(self):
        marker = self.integer_dir / "COMPLETE.json"
        data = marker.read_bytes()
        marker.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self._compare()
        marker.write_bytes(data)
        result_map = self.integer_dir / "responses.bin"
        content = bytearray(result_map.read_bytes())
        content[-1] ^= 1
        result_map.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "integrity"):
            self._compare()

    def test_reference_map_header_shape_and_flags_are_checked(self):
        valid = self.reference_map.read_bytes()
        wrong_headers = [struct.pack("<8sIIIId", *values) + valid[32:] for values in (
            (b"OTHERMAP", 4, 2, 8, 2, .0625), (b"RINGSEGR", 2, 4, 8, 2, .0625),
            (b"RINGSEGR", 4, 2, 7, 2, .0625), (b"RINGSEGR", 4, 2, 8, 3, .0625),
            (b"RINGSEGR", 4, 2, 8, 2, .062500000001))]
        for number, content in enumerate(wrong_headers + [valid[:-1], valid + b"\x00", valid[:-1] + b"\x02"]):
            with self.subTest(case=number):
                self.reference_map.write_bytes(content)
                with self.assertRaises(ValueError):
                    self._compare()

    def test_reference_responder_coverage_duplicates_and_node_ids_are_checked(self):
        original = deepcopy(self.reference)
        for mutation in ("duplicate", "wrong_node_id", "missing", "channel_count", "total"):
            self.reference = deepcopy(original)
            if mutation == "duplicate":
                self.reference["responders"][1] = deepcopy(self.reference["responders"][0])
                self.reference["channels"][0]["actual_responders"] = 1
                self.reference["channels"][1]["actual_responders"] = 0
            elif mutation == "wrong_node_id":
                self.reference["responders"][0]["flywire_id"] = 9999
            elif mutation == "missing":
                self.reference["responders"].pop()
            elif mutation == "channel_count":
                self.reference["channels"][0]["actual_responders"] += 1
            else:
                self.reference["total_responders_across_28ch"] += 1
            self._write_reference()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self._compare()

    def test_nan_and_noninteger_reference_metrics_are_rejected(self):
        original = deepcopy(self.reference)
        for field, value in (("max_amp", float("nan")), ("max_amp", float("inf")),
                             ("first_ms", 2.5), ("episodes", True), ("duration_ms", -1)):
            self.reference = deepcopy(original)
            self.reference["responders"][0][field] = value
            self._write_reference()
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self._compare()

    def test_decimal_reporting_roundoff_is_not_silently_accepted(self):
        self.profile = Profile(amp_frac_bits=24, threshold="1/16", minimum=2, warmup_ms=2)
        self.records = {(0, 0): (2, 1, 2, self.profile.amp_scale // 2 + 1)}
        self._write_integer()
        self.reference = self._reference()
        self._write_reference()
        result = self._compare()
        difference = result["metrics"]["differences"]["max_amp"]
        self.assertEqual(difference["different_pairs"], 1)
        self.assertGreater(difference["max_abs_difference"], 0)
        self.assertLess(difference["max_abs_difference"], 1e-10)
        self.assertIn("reference_max_amp_is_rounded_to_10_significant_decimal_digits", result["limitations"])

    def test_reference_decimal_outside_fp64_range_is_rejected(self):
        content = self.reference_summary.read_text(encoding="utf-8")
        content = content.replace('"max_amp": 0.5', '"max_amp": 1e1000')
        self.reference_summary.write_text(content, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "finite FP64"):
            self._compare()

    def test_empty_maps_have_no_metric_samples(self):
        self.records = {}
        self._write_integer()
        self.reference = self._reference()
        self._write_reference()
        result = self._compare()
        self.assertTrue(result["response_map"]["exact_match"])
        for record in result["metrics"]["differences"].values():
            self.assertEqual(record["compared_pairs"], 0)
            self.assertIsNone(record["max_abs_difference"])

    def test_reference_without_extended_metrics_is_explicitly_reported(self):
        self.reference["collect_metrics"] = False
        for record in self.reference["responders"]:
            record.update(first_ms=-1, episodes=-1, duration_ms=-1, max_amp=-1)
        self._write_reference()
        result = self._compare()
        self.assertTrue(result["response_map"]["exact_match"])
        self.assertEqual(result["metrics"]["status"], "reference_metrics_not_collected")
        self.assertEqual(result["metrics"]["differences"], {})

    def test_cli_writes_anonymous_report_and_refuses_to_overwrite_inputs(self):
        report = self.root / "comparison.json"
        arguments = ["--integer-patient", str(self.integer_dir), "--reference-summary",
                     str(self.reference_summary), "--report", str(report)]
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(main(arguments), 0)
        self.assertTrue(report.is_file())
        self.assertNotIn(self.patient_id, report.read_text(encoding="utf-8") + stdout.getvalue())
        self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["patient_key"], patient_key(self.patient_id))
        before = self.reference_summary.read_bytes()
        arguments[-1] = str(self.reference_summary)
        with redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(main(arguments), 2)
        self.assertEqual(self.reference_summary.read_bytes(), before)

    def test_cli_rejected_identity_does_not_create_report(self):
        self.reference["drive_sha256"] = "f" * 64
        self._write_reference()
        report = self.root / "rejected.json"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = main(["--integer-patient", str(self.integer_dir), "--reference-summary",
                         str(self.reference_summary), "--report", str(report)])
        self.assertEqual(code, 2)
        self.assertFalse(report.exists())


if __name__ == "__main__":
    unittest.main()
