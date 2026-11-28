"""Local queue comparison fixtures contain invented participant IDs only."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from eeg.compare_responders import compare


NAMES = [f"E{i:02d}" for i in range(28)]
ROOTS = [str(720575940600000001 + index) for index in range(8)]
FIELDS = ["participant_id", "status", "recordings", "selection", "observation_seconds",
          "simulation_ms", "segment_lengths_sha256", "source_reference_sha256",
          "completed_segments", "total_segments", "updated_at"]


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class CompareRespondersTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="queue-comparison-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.queue = self.root / "queue with spaces"
        self.queue.mkdir()
        self.groups = self.root / "synthetic groups.txt"
        self.groups.write_text("wildtype\nDEMO001\nDEMO002\nheterozygous\nDEMO003\nDEMO004\n")
        self.output = self.root / "comparison"
        self.config = dict(first_seconds=None, channel_names=NAMES, graph_sha256="a" * 64,
                           stimulus=ROOTS[0], threshold=.001, min_duration_ms=5,
                           scale_uv=100., reference="as_recorded")
        (self.queue / "queue.json").write_text(json.dumps(dict(schema_version=1, config=self.config)))
        self.rows = [dict(participant_id=f"DEMO{index:03d}", status="complete", recordings="1",
                          selection="full", observation_seconds="0.300", simulation_ms="300",
                          segment_lengths_sha256="b" * 64, source_reference_sha256="c" * 64,
                          completed_segments="3", total_segments="3", updated_at="synthetic")
                     for index in range(1, 5)]
        self.table()
        # Shared roots at different electrodes remain distinct response pairs.
        for participant in ("DEMO001", "DEMO002"):
            self.responders(participant, [("E00", ROOTS[0], 1), ("E02", ROOTS[2], 2),
                                          ("E03", ROOTS[4], 3)])
        for participant in ("DEMO003", "DEMO004"):
            self.responders(participant, [("E01", ROOTS[1], 3), ("E02", ROOTS[2], 1),
                                          ("E04", ROOTS[4], 2)])
        self.responders("DEMO001", [("E00", ROOTS[0], 1), ("E02", ROOTS[2], 2),
                                    ("E03", ROOTS[4], 3), ("E05", ROOTS[3], 1)])

    def table(self):
        write_csv(self.queue / "participants.csv", FIELDS, self.rows)

    def responders(self, participant, pairs):
        write_csv(self.queue / "participants" / participant / "responders.csv",
                  ["channel", "root_id", "responding_segments"],
                  [dict(channel=channel, root_id=root, responding_segments=count)
                   for channel, root, count in pairs])

    def run_compare(self, **kwargs):
        return compare(self.queue, self.groups, self.output, **kwargs)

    def test_strict_directions_count_people_and_keep_channels_and_exact_roots_separate(self):
        report = self.run_compare()
        self.assertEqual(report["scope"], "full_group_list")
        self.assertEqual(report["included_by_group"], {"A": 2, "B": 2})
        self.assertEqual(report["candidate_pairs_by_direction"], {"A_only": 2, "B_only": 2})
        with (self.output / "strict_candidates.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual({(row["channel"], row["root_id"], row["direction"]) for row in rows},
                         {("E00", ROOTS[0], "A_only"), ("E01", ROOTS[1], "B_only"),
                          ("E03", ROOTS[4], "A_only"), ("E04", ROOTS[4], "B_only")})
        for row in rows:
            self.assertEqual((row["total_A"], row["total_B"]), ("2", "2"))
            positive, negative = ("A", "B") if row["direction"] == "A_only" else ("B", "A")
            self.assertEqual(row[f"responding_{positive}"], "2")
            self.assertEqual(row[f"fraction_{positive}"], "1")
            self.assertEqual(row[f"responding_{negative}"], "0")
            self.assertEqual(row[f"fraction_{negative}"], "0")
        stored = json.loads((self.output / "comparison.json").read_text())
        self.assertEqual(stored, report)
        self.assertEqual(report["strict_candidates_csv_sha256"],
                         hashlib.sha256((self.output / "strict_candidates.csv").read_bytes()).hexdigest())
        self.assertEqual(len(report["participant_inputs"]), 4)

    def test_missing_and_unfinished_people_require_explicit_subset_and_are_not_silence(self):
        self.groups.write_text(self.groups.read_text() + "DEMO005\n")
        self.rows[3]["status"] = "running"
        self.rows[3]["completed_segments"] = "1"
        self.table()
        with self.assertRaisesRegex(ValueError, "allow-subset"):
            self.run_compare()
        self.assertFalse(self.output.exists())
        report = self.run_compare(allow_subset=True)
        self.assertEqual(report["scope"], "exploratory_completed_subset")
        self.assertEqual(report["listed_by_group"], {"A": 2, "B": 3})
        self.assertEqual(report["included_by_group"], {"A": 2, "B": 1})
        self.assertEqual(report["missing_participant_ids"], ["DEMO005"])
        self.assertEqual(report["incomplete_participants"], [{"participant_id": "DEMO004", "status": "running"}])

    def test_subset_still_requires_both_groups(self):
        for row in self.rows[2:]:
            row["status"] = "planned"
        self.table()
        with self.assertRaisesRegex(ValueError, "Both groups"):
            self.run_compare(allow_subset=True)

    def test_duplicate_participants_remain_errors_even_in_subset(self):
        self.rows.append({**self.rows[0], "participant_id": "demo001"})
        self.table()
        with self.assertRaisesRegex(ValueError, "Duplicate participant"):
            self.run_compare(allow_subset=True)
        self.assertFalse(self.output.exists())

    def test_unassigned_and_unresolved_queue_rows_need_explicit_exclusion(self):
        self.rows.extend([{**self.rows[0], "participant_id": "DEMO999"},
                          {**self.rows[0], "participant_id": "unresolved_recording.set", "status": "failed"}])
        self.table()
        with self.assertRaisesRegex(ValueError, "allow-subset"):
            self.run_compare()
        self.assertFalse(self.output.exists())
        # No responder files exist for these entries: exclusion never means
        # pretending they supplied completed observations without responses.
        report = self.run_compare(allow_subset=True)
        self.assertEqual(report["included_by_group"], {"A": 2, "B": 2})
        self.assertEqual(report["listed_participants"], 4)
        self.assertEqual(report["queue_rows"], 6)
        self.assertEqual(report["assigned_queue_participants"], 4)
        self.assertEqual(report["missing_participant_ids"], [])
        self.assertEqual(report["excluded_queue_participants"], [
            {"participant_id": "DEMO999", "status": "complete", "reason": "unassigned_participant"},
            {"participant_id": "unresolved_recording.set", "status": "failed", "reason": "unresolved_participant_id"}])
        self.assertEqual(report["candidate_pairs_by_direction"], {"A_only": 2, "B_only": 2})

    def test_complete_metadata_must_match_duration_reset_pattern_and_reference(self):
        original = dict(self.rows[3])
        cases = [{"simulation_ms": "301", "observation_seconds": ".301"},
                 {"observation_seconds": ".299"},
                 {"segment_lengths_sha256": "d" * 64},
                 {"source_reference_sha256": "e" * 64},
                 {"completed_segments": "2"}, {"recordings": "2"},
                 {"selection": "first_seconds"}, {"simulation_ms": "0", "observation_seconds": "0"}]
        for patch in cases:
            with self.subTest(patch=patch):
                self.rows[3] = {**original, **patch}
                self.table()
                with self.assertRaises(ValueError):
                    self.run_compare(allow_subset=True)
                self.assertFalse(self.output.exists())

    def test_missing_completed_csv_is_error_but_valid_empty_csv_means_no_qualifying_pairs(self):
        missing = self.queue / "participants" / "DEMO003" / "responders.csv"
        missing.unlink()
        with self.assertRaisesRegex(ValueError, "absence is not silence"):
            self.run_compare(allow_subset=True)
        self.responders("DEMO003", [])
        self.responders("DEMO004", [])
        report = self.run_compare()
        self.assertEqual(report["candidate_pairs_by_direction"], {"A_only": 3, "B_only": 0})
        self.assertEqual([item["responding_pairs"] for item in report["participant_inputs"][2:]], [0, 0])

    def test_malformed_responder_rows_are_rejected(self):
        cases = [[("Missing", ROOTS[0], 1)], [("E00", "7.205759406e17", 1)],
                 [("E00", "0" + ROOTS[0], 1)], [("E00", ROOTS[0], 0)],
                 [("E00", ROOTS[0], 4)], [("E00", str(1 << 64), 1)],
                 [("E00", ROOTS[0], 1), ("E00", ROOTS[0], 2)]]
        for pairs in cases:
            with self.subTest(pairs=pairs):
                self.responders("DEMO001", pairs)
                with self.assertRaises(ValueError):
                    self.run_compare()
                self.assertFalse(self.output.exists())

    def test_unknown_acquisition_reference_is_explicit_and_assignments_are_cross_checked(self):
        for row in self.rows:
            row["source_reference_sha256"] = ""
        self.table()
        assignments = self.root / "secondary.txt"
        assignments.write_text("DEMO001 wildtype\nDEMO003 mutation carrier\n")
        report = self.run_compare(assignments=assignments)
        self.assertFalse(report["source_reference_verified_nonempty"])
        self.assertIsNone(report["source_reference_sha256"])
        self.assertEqual(report["supplemental_assignments_checked"], 2)
        self.assertTrue(any("reference is unspecified" in warning for warning in report["warnings"]))

    def test_existing_outputs_and_external_queue_aliases_are_protected(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("preserve")
        with self.assertRaisesRegex(ValueError, "new output directory"):
            self.run_compare()
        self.assertEqual(sentinel.read_text(), "preserve")
        sentinel.unlink(); self.output.rmdir()
        source = self.queue / "participants" / "DEMO001" / "responders.csv"
        external = self.root / "external.csv"
        source.rename(external)
        try:
            source.symlink_to(external)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links are unavailable")
        with self.assertRaisesRegex(ValueError, "outside"):
            self.run_compare()

    def test_different_participant_ids_cannot_alias_one_responder_file(self):
        first = self.queue / "participants" / "DEMO001" / "responders.csv"
        second = self.queue / "participants" / "DEMO002" / "responders.csv"
        second.unlink()
        try:
            second.symlink_to(first)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links are unavailable")
        with self.assertRaisesRegex(ValueError, "same responder file"):
            self.run_compare()
        self.assertFalse(self.output.exists())

    def test_present_completion_marker_detects_edited_responders(self):
        directory = self.queue / "participants" / "DEMO001"
        original = (directory / "responders.csv").read_bytes()
        marker = {"responders_sha256": hashlib.sha256(original).hexdigest()}
        (directory / "complete.json").write_text(json.dumps(marker))
        self.responders("DEMO001", [])
        with self.assertRaisesRegex(ValueError, "complete.json"):
            self.run_compare()
        self.assertFalse(self.output.exists())
        (directory / "responders.csv").write_bytes(original)
        report = self.run_compare()
        self.assertIsNotNone(report["participant_inputs"][0]["complete_marker_sha256"])

    def test_cli_works_with_local_paths_containing_spaces(self):
        script = Path(__file__).resolve().parents[1] / "compare_responders.py"
        result = subprocess.run([sys.executable, str(script), "--queue", str(self.queue),
                                 "--group-list", str(self.groups), "--out", str(self.output)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)["included_by_group"], {"A": 2, "B": 2})
        self.assertTrue((self.output / "strict_candidates.csv").is_file())


if __name__ == "__main__":
    unittest.main()
