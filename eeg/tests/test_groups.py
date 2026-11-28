from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from eeg.group_response import analyze, RESPONSE_HEADER


class GroupResponseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="test-groups-", dir=Path.cwd())
        self.base = Path(self.temporary.name)
        self.results = self.base / "results"
        self.results.mkdir()
        self.graph = self.base / "graph.bin"
        self.roots = [720575940000000001, 720575940000000003, 720575940000000007]
        with self.graph.open("wb") as handle:
            handle.write(struct.pack("<8sQQ", b"RINGSCSR", len(self.roots), 0))
            handle.write(struct.pack("<3Q", *self.roots))
            handle.write(struct.pack("<4Q", 0, 0, 0, 0))
        self.graph_hash = hashlib.sha256(self.graph.read_bytes()).hexdigest()
        self.channels = [f"EEG{i + 1}" for i in range(28)]
        self.rows = []

    def tearDown(self):
        self.temporary.cleanup()

    def add(self, participant, recording, group, positives=(), split="", *, samples=20,
            k=2, threshold=.01, demo=False, config=None, metadata_changes=None):
        folder = self.results / recording
        folder.mkdir()
        flags = np.zeros((28, len(self.roots)), dtype=np.uint8)
        for channel, node in positives:
            flags[channel, node] = 1
        with (folder / "run.responses.bin").open("wb") as handle:
            handle.write(RESPONSE_HEADER.pack(b"RINGSEGR", len(self.roots), 28, samples, k, threshold))
            handle.write(flags.tobytes())
        metadata = {"graph_sha256": self.graph_hash, "channel_names": self.channels,
                    "config": config if config is not None else {"dt": .001, "mapping": "fixed", "geometry_in_dynamics": False},
                    "demo": demo, "participant_id": participant, "recording_id": recording}
        metadata.update(metadata_changes or {})
        (folder / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
        self.rows.append({"participant_id": participant, "recording_id": recording,
                          "group": group, "path": "never-opened/" + recording + ".edf", "split": split})

    def run_analysis(self, name="report", **kwargs):
        return analyze(self.rows, self.results, self.graph, self.channels, self.base / name, **kwargs)

    def candidates(self, report):
        with Path(report["files"]["candidates_csv"]).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_all_sessions_required_and_channels_are_separate(self):
        self.add("a1", "a1s1", "A", [(0, 0), (0, 1)])
        self.add("a1", "a1s2", "A", [(0, 1)])
        self.add("a2", "a2s1", "A", [(0, 0), (0, 1)])
        self.add("b1", "b1s1", "B", [(1, 2)])
        self.add("b1", "b1s2", "B", [(1, 2)])
        report = self.run_analysis(chunk_nodes=1)
        rows = self.candidates(report)
        self.assertEqual(report["candidate_counts"], {"A_only": 1, "B_only": 1})
        self.assertEqual(report["denominators"]["all"]["A"]["participants"], 2)
        self.assertEqual(report["denominators"]["all"]["A"]["recordings"], 3)
        self.assertEqual(report["denominators"]["all"]["B"]["participants"], 1)
        self.assertEqual([(r["channel"], r["root_id"], r["direction"]) for r in rows],
                         [("EEG1", str(self.roots[1]), "A_only"), ("EEG2", str(self.roots[2]), "B_only")])
        self.assertEqual(rows[0]["selection_A_all_sessions_respond_participants"], "2")
        self.assertEqual(rows[0]["selection_A_recordings"], "3")
        self.assertEqual(rows[0]["validation_pass"], "")
        self.assertIsNone(report["validation_confirmed_counts"])
        self.assertFalse(report["channels_pooled"])
        second = self.run_analysis("other-report", chunk_nodes=1000)
        self.assertEqual(rows, self.candidates(second))

    def test_holdout_only_evaluates_fixed_discovery_candidates(self):
        self.add("da", "da1", "A", [(0, 0), (0, 1)], "discovery")
        self.add("db", "db1", "B", [(1, 0)], "discovery")
        self.add("va", "va1", "A", [(0, 0), (0, 1), (0, 2)], "validation")
        self.add("va", "va2", "A", [(0, 0), (0, 1), (0, 2)], "validation")
        self.add("vb", "vb1", "B", [(0, 0), (1, 0)], "validation")
        report = self.run_analysis(threshold_source="discovery", threshold_fit_participant_ids=["da", "db"])
        rows = self.candidates(report)
        self.assertEqual(report["candidate_counts"], {"A_only": 2, "B_only": 1})
        self.assertEqual(report["validation_confirmed_counts"], {"A_only": 1, "B_only": 1})
        self.assertEqual([r["validation_pass"] for r in rows], ["false", "true", "true"])
        self.assertNotIn(str(self.roots[2]), [r["root_id"] for r in rows])
        self.assertEqual(rows[0]["validation_A_participants"], "1")
        self.assertEqual(rows[0]["validation_A_recordings"], "2")
        self.assertFalse(report["selection"]["validation_used_to_select_candidates"])

    def test_mixed_validation_sessions_fail_consistent_response(self):
        self.add("da", "da1", "A", [(0, 0)], "discovery")
        self.add("db", "db1", "B", [], "discovery")
        self.add("va", "va1", "A", [(0, 0)], "validation")
        self.add("va", "va2", "A", [], "validation")
        self.add("vb", "vb1", "B", [], "validation")
        report = self.run_analysis()
        row = self.candidates(report)[0]
        self.assertEqual(row["validation_pass"], "false")
        self.assertEqual(row["validation_A_responding_recordings"], "1")
        self.assertEqual(row["validation_A_all_sessions_respond_participants"], "0")
        self.assertEqual(row["validation_A_all_sessions_silent_participants"], "0")

    def test_participant_leakage_rejected(self):
        self.add("same", "d1", "A", [], "discovery")
        self.add("b", "d2", "B", [], "discovery")
        self.add("same", "v1", "A", [], "validation")
        self.add("vb", "v2", "B", [], "validation")
        with self.assertRaisesRegex(ValueError, "cannot cross"):
            self.run_analysis()

    def test_groups_splits_and_duplicate_sessions_rejected(self):
        self.add("a", "a1", "A")
        self.add("b", "b1", "B")
        for mutate, pattern in [
            (lambda rows: rows[1].update(participant_id="a"), "cannot cross"),
            (lambda rows: rows[1].update(recording_id="a1"), "Duplicate recording"),
            (lambda rows: rows[1].update(path=rows[0]["path"]), "Duplicate EEG"),
            (lambda rows: rows[1].update(split="validation"), "Every recording"),
            (lambda rows: rows[1].update(group="A"), "Both groups"),
            (lambda rows: rows[1].update(recording_id="../escape"), "traverse"),
        ]:
            with self.subTest(pattern=pattern):
                original = self.rows
                self.rows = [dict(row) for row in original]
                mutate(self.rows)
                try:
                    with self.assertRaisesRegex(ValueError, pattern):
                        self.run_analysis()
                finally:
                    self.rows = original

    def test_metadata_provenance_mismatches_rejected(self):
        self.add("a", "a1", "A")
        self.add("b", "b1", "B")
        path = self.results / "b1" / "run.json"
        original = json.loads(path.read_text())
        cases = [
            ({"graph_sha256": "0" * 64}, "Graph hash"),
            ({"channel_names": list(reversed(self.channels))}, "montage"),
            ({"config": {"dt": .002}}, "config mismatch"),
            ({"participant_id": "wrong"}, "participant_id"),
            ({"demo": True}, "Demo/real"),
        ]
        for changes, pattern in cases:
            with self.subTest(pattern=pattern):
                path.write_text(json.dumps(original | changes))
                with self.assertRaisesRegex(ValueError, pattern):
                    self.run_analysis()
        missing = dict(original)
        del missing["config"]
        path.write_text(json.dumps(missing))
        with self.assertRaisesRegex(ValueError, "lacks"):
            self.run_analysis()

    def test_header_parameters_and_corrupt_flags_rejected(self):
        self.add("a", "a1", "A")
        self.add("b", "b1", "B")
        path = self.results / "b1" / "run.responses.bin"
        original = path.read_bytes()
        cases = [
            (RESPONSE_HEADER.pack(b"RINGSEGR", 3, 28, 21, 2, .01) + original[32:], "lengths differ"),
            (RESPONSE_HEADER.pack(b"RINGSEGR", 3, 28, 20, 3, .01) + original[32:], "parameters"),
            (RESPONSE_HEADER.pack(b"RINGSEGR", 3, 28, 20, 2, .02) + original[32:], "parameters"),
            (RESPONSE_HEADER.pack(b"RINGSEGR", 3, 28, 20, 2, float("nan")) + original[32:], "Invalid response"),
            (RESPONSE_HEADER.pack(b"RINGSEGR", 3, 27, 20, 2, .01) + original[32:], "dimensions"),
            (original[:32] + b"\x02" + original[33:], "binary"),
            (original[:-1], "file size"),
        ]
        for data, pattern in cases:
            with self.subTest(pattern=pattern):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, pattern):
                    self.run_analysis()

    def test_optional_metadata_agrees_with_executed_header_and_manifest(self):
        self.add("da", "da1", "A", [(0, 0)], "discovery")
        self.add("db", "db1", "B", [], "discovery")
        originals = {}
        for row in self.rows:
            path = self.results / row["recording_id"] / "run.json"
            meta = json.loads(path.read_text())
            meta["config"].update(threshold=.01, min_duration_ms=2)
            meta.update(samples=20, group=row["group"], split="discovery")
            originals[path] = meta
            path.write_text(json.dumps(meta))
        self.assertEqual(self.run_analysis("matching")["candidate_count"], 1)
        for target, key, value, pattern in (
            ("config", "threshold", .02, "config.threshold"),
            ("config", "min_duration_ms", 3, "config.min_duration_ms"),
            ("root", "samples", 21, "samples"),
            ("root", "group", "B", "group does not match manifest"),
            ("root", "split", "validation", "split does not match manifest"),
        ):
            with self.subTest(key=key):
                # Both JSON configs remain mutually equal in threshold/duration
                # cases: rejection must come from the binary cross-check.
                for path, original in originals.items():
                    meta = json.loads(json.dumps(original))
                    (meta["config"] if target == "config" else meta)[key] = value
                    path.write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, pattern):
                    self.run_analysis("mismatch")
        for path, original in originals.items():
            meta = json.loads(json.dumps(original))
            del meta["split"]
            path.write_text(json.dumps(meta))
        self.assertEqual(self.run_analysis("legacy-no-metadata-split")["candidate_count"], 1)

    def test_threshold_selection_must_not_use_holdout(self):
        self.add("da", "da1", "A", [(0, 0)], "discovery")
        self.add("db", "db1", "B", [], "discovery")
        self.add("va", "va1", "A", [(0, 0)], "validation")
        self.add("vb", "vb1", "B", [], "validation")
        with self.assertRaisesRegex(ValueError, "validation selection"):
            self.run_analysis(threshold_source="validation")
        with self.assertRaisesRegex(ValueError, "exclusively"):
            self.run_analysis(threshold_source="discovery", threshold_fit_participant_ids=["da", "va"])
        with self.assertRaisesRegex(ValueError, "predeclared"):
            self.run_analysis(threshold_fit_participant_ids=["da"])

    def test_demo_label_and_existing_reports(self):
        self.add("a", "a1", "A", [(0, 0)], demo=True)
        self.add("b", "b1", "B", [], demo=True)
        report = self.run_analysis(demo=True)
        self.assertTrue(report["demo"])
        self.assertEqual(self.candidates(report)[0]["data_kind"], "synthetic_demo")
        self.assertEqual(json.loads(Path(report["files"]["report_json"]).read_text())["candidate_count"], 1)
        with self.assertRaises(FileExistsError):
            self.run_analysis(demo=True)
        self.assertEqual(self.run_analysis(demo=True, overwrite=True)["candidate_count"], 1)

    def test_symlink_escape_rejected(self):
        self.add("a", "a1", "A")
        self.add("b", "b1", "B")
        path = self.results / "b1" / "run.responses.bin"
        outside = self.base / "outside-results.bin"
        path.replace(outside)
        path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "inside result_dir"):
            self.run_analysis()


if __name__ == "__main__":
    unittest.main()
