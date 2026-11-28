"""Manifest-builder regressions using invented participant IDs and stub files."""
import csv
import os
from pathlib import Path
import tempfile
import unittest

from eeg.build_manifest import build, groups_from_files


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="test-manifest-", dir=Path.cwd())
        self.base = Path(self.temporary.name)
        self.groups = self.base / "groups.txt"
        self.assignments = self.base / "assignments.txt"
        self.data = self.base / "recordings"
        self.data.mkdir()
        self.output = self.base / "reports" / "manifest.csv"
        self.write_groups("Wildtype:\nDEMO001\nDEMO002\nHeterozygous:\nDEMO003\nDEMO004\n")

    def tearDown(self):
        self.temporary.cleanup()

    def write_groups(self, text):
        self.groups.write_text(text, encoding="utf-8")

    def write_assignments(self, text):
        self.assignments.write_text(text, encoding="utf-8")

    def recording(self, name):
        path = self.data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic filename-only fixture; not an EEG recording")
        return path

    def read_output(self):
        with self.output.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_explicit_sections_bom_quotes_and_stray_quote(self):
        self.write_groups('\ufeff"Wild-type:"\nDEMO001\n\'\n\n\'Heterozygous:\nDEMO003\n"\n')
        people, checked = groups_from_files(self.groups)
        self.assertEqual(people, {"demo001": ("DEMO001", "A"), "demo003": ("DEMO003", "B")})
        self.assertEqual(checked, 0)

    def test_secondary_labels_check_primary_assignment_without_inferring_it(self):
        self.write_assignments('\ufeffdemo001 Wild-type\nDEMO003 "Female mutation-carrier"\nDEMO004 Male mutation carrier\n')
        people, checked = groups_from_files(self.groups, self.assignments)
        self.assertEqual(checked, 3)
        self.assertEqual(people["demo002"], ("DEMO002", "A"))
        self.assertEqual(people["demo003"], ("DEMO003", "B"))
        self.write_assignments("DEMO003 Mutation carrier\n")
        self.assertEqual(groups_from_files(self.groups, self.assignments)[1], 1)
        self.write_groups("Wildtype\nDEMO001\nMutation carrier\nDEMO003\n")
        with self.assertRaisesRegex(ValueError, "Unexpected group header"):
            groups_from_files(self.groups, self.assignments)

    def test_secondary_conflicting_unknown_and_repeated_assignments_rejected(self):
        for content, message in (
            ("DEMO001 Mutation carrier\n", "Conflicting or unrecognized"),
            ("DEMO003 Wildtype\n", "Conflicting or unrecognized"),
            ("DEMO003 Unknown status\n", "Conflicting or unrecognized"),
            ("DEMO999 Heterozygous\n", "Unknown or repeated ID"),
            ("DEMO003 Heterozygous\ndemo003 Mutation carrier\n", "Unknown or repeated ID"),
        ):
            with self.subTest(content=content):
                self.write_assignments(content)
                with self.assertRaisesRegex(ValueError, message):
                    groups_from_files(self.groups, self.assignments)

    def test_primary_duplicate_case_alias_and_invalid_sections_rejected(self):
        cases = (
            ("Wildtype\nDEMO001\ndemo001\nHeterozygous\nDEMO003\n", "Duplicate participant"),
            ("Wildtype\nDEMO001\nHeterozygous\nDEMO001\n", "Duplicate participant"),
            ("DEMO001\nWildtype\nDEMO002\nHeterozygous\nDEMO003\n", "Unexpected group"),
            ("Wildtype\nDEMO001\n", "Both wildtype and heterozygous"),
            ("Wildtype\nDEMO_001\nHeterozygous\nDEMO003\n", "Unexpected group"),
            ("Wildtype\nDEMO001\nUnrecognized section\nDEMO003\n", "Unexpected group"),
        )
        for content, message in cases:
            with self.subTest(content=content):
                self.write_groups(content)
                with self.assertRaisesRegex(ValueError, message):
                    groups_from_files(self.groups)

    def test_relative_paths_sessions_optional_assignments_and_missing_people(self):
        first = self.recording("visit1/demo001_rest.SET")
        second = self.recording("visit2/DEMO001_repeat.set")
        third = self.recording("DEMO003.set")
        self.recording("unrelated.fdt")  # Companion files are not separate recordings.
        summary = build(self.groups, None, self.data, self.output)
        self.assertEqual(summary, {"participants_listed": 4, "participants_matched": 2,
                                   "recordings": 3, "listed_without_recordings": 2,
                                   "supplemental_assignments_checked": 0,
                                   "matched_A": 1, "matched_B": 1})
        rows = self.read_output()
        self.assertEqual(set(rows[0]), {"participant_id", "recording_id", "group", "path", "split"})
        self.assertTrue(all(row["split"] == "discovery" for row in rows))
        self.assertEqual({row["participant_id"] for row in rows}, {"DEMO001", "DEMO003"})
        self.assertEqual({row["recording_id"] for row in rows}, {"demo001_rest", "DEMO001_repeat", "DEMO003"})
        self.assertTrue(all(not Path(row["path"]).is_absolute() for row in rows))
        self.assertEqual({(self.output.parent / row["path"]).resolve() for row in rows},
                         {first.resolve(), second.resolve(), third.resolve()})

    def test_unknown_recording_is_not_silently_dropped(self):
        self.recording("DEMO001.set")
        self.recording("DEMO999_rest.set")
        with self.assertRaisesRegex(ValueError, "No explicit group"):
            build(self.groups, None, self.data, self.output)
        self.assertFalse(self.output.exists())

    def test_duplicate_recording_name_case_alias_across_directories_rejected(self):
        self.recording("visit1/DEMO001_rest.set")
        self.recording("visit2/demo001_rest.SET")
        with self.assertRaisesRegex(ValueError, "Duplicate recording"):
            build(self.groups, None, self.data, self.output)
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
    def test_distinct_names_aliasing_same_recording_rejected(self):
        original = self.recording("DEMO001_first.set")
        alias = self.data / "DEMO001_second.set"
        try:
            alias.symlink_to(original.resolve())
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"Cannot create a symlink in this environment: {error}")
        with self.assertRaisesRegex(ValueError, "Duplicate|alias|same recording"):
            build(self.groups, None, self.data, self.output)
        self.assertFalse(self.output.exists())

    def test_group_lists_and_companion_files_without_set_are_not_signal_data(self):
        self.recording("DEMO001.fdt")
        with self.assertRaisesRegex(ValueError, "No .set recordings"):
            build(self.groups, None, self.data, self.output)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "Recording directory not found"):
            build(self.groups, None, self.base / "missing", self.output)

    def test_unsafe_recording_stem_rejected_and_existing_manifest_preserved(self):
        path = self.recording("DEMO001 bad name.set")
        with self.assertRaisesRegex(ValueError, "simple recording stem"):
            build(self.groups, None, self.data, self.output)
        path.unlink()
        self.recording("DEMO001.set")
        self.output.parent.mkdir(parents=True)
        self.output.write_text("existing manifest\n")
        with self.assertRaises(FileExistsError):
            build(self.groups, None, self.data, self.output)
        self.assertEqual(self.output.read_text(), "existing manifest\n")


if __name__ == "__main__":
    unittest.main()
