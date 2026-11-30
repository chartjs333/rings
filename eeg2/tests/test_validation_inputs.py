"""Regression tests for identity, labels and signal-independent replication selection."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation_inputs import validation_pairs


class ValidationInputsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.labels = ["Fp1", "Fp2", "F7", "F8"] + [f"c{i}" for i in range(24)]
        self.plan = dict(channels=self.labels, records=[])
        self.data = self.folder / "sets"
        self.data.mkdir()
        self.table = self.folder / "groups.csv"
        for i in range(1, 9):
            self.write_set(i)
        for i, group in [(1,"A"), (2,"B")]:
            path = self.path(i)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.plan["records"].append(dict(participant_id=f"person{group}", group=group,
                                             path=str(path), source_hashes={str(path):digest},
                                             source_reference="common"))
        self.table.write_text("participant_id;group\n" + "".join(
            f"L{i};{'label one' if i%2 else 'label two'}\n" for i in range(1, 9)), encoding="utf-8-sig")

    def path(self, i):
        return self.data / f"L{i}_bp.set"

    def write_set(self, i):
        labels = self.labels + ["VEOG", "HEOG"]
        chans = np.array([{"labels":ch, "type":"eeg" if ch in self.labels else "eog"} for ch in labels], dtype=object)
        sig = np.full((30, 200), float(i))
        savemat(self.path(i), {"EEG":dict(srate=100., nbchan=30, pnts=200, trials=1,
                                          chanlocs=chans, data=sig, ref="common")}, appendmat=False)

    def rig(self, **opts):
        if "manifest" not in opts:
            opts.update(groups=self.table, data_dir=self.data)
        with redirect_stdout(io.StringIO()):
            return validation_pairs(self.plan, **opts, first_seconds=1.)

    def test_seeded_holdout(self):
        one = self.rig(pairs=3)
        self.assertEqual(one, self.rig(pairs=3))
        self.assertEqual({a["participant_id"] for a,b in one}, {"L3","L5","L7"})
        self.assertEqual({b["participant_id"] for a,b in one}, {"L4","L6","L8"})
        for a, b in one:
            self.assertEqual([a["group"],b["group"]], ["A","B"])
            self.assertEqual(a["segment_ms"], [1000])
            self.assertEqual(a["source_group_label"], "label one")

    def test_excluded_ambiguous_and_missing(self):
        (self.data/"L3_again.set").write_bytes(self.path(3).read_bytes())
        self.path(5).unlink()
        a, b = self.rig(pairs=1)[0]
        self.assertEqual(a["participant_id"], "L7")

    def test_reversed_csv_labels_preserve_discovery_roles_and_exclude_originals(self):
        self.table.write_text("participant_id,group\nL1,B\nL2,A\nL3,A\nL4,B\n")
        a, b = self.rig(pairs=1)[0]
        self.assertEqual((a["group"], a["source_group_label"], a["participant_id"]), ("A", "B", "L4"))
        self.assertEqual((b["group"], b["source_group_label"], b["participant_id"]), ("B", "A", "L3"))

    def test_same_cohort_cannot_define_a_between_cohort_replication(self):
        self.table.write_text("participant_id,group\nL1,B\nL2,B\nL3,A\nL4,B\n")
        with self.assertRaises(ValueError):
            self.rig(pairs=1)

    def test_conflicting_only_anchor_cannot_reverse_mapping(self):
        self.table.write_text("participant_id,group\nL1,B\nL3,A\nL4,B\n")
        with self.assertRaises(ValueError):
            self.rig(pairs=1)

    def test_missing_named_anchors(self):
        for anchor in ("", "L1,label one\n"):
            with self.subTest(anchor=anchor):
                self.table.write_text("participant_id,group\n" + anchor + "L3,label one\nL4,label two\n")
                with self.assertRaises(ValueError):
                    self.rig(pairs=1)

    def test_consistent_single_anchor_can_use_literal_labels(self):
        self.table.write_text("participant_id,group\nL2,B\nL3,A\nL4,B\n")
        a, b = self.rig(pairs=1)[0]
        self.assertEqual((a["participant_id"], b["participant_id"]), ("L3", "L4"))

    def test_discovery_aliases_cannot_have_different_csv_groups(self):
        self.table.write_text("participant_id,group\nL1,B\npersonA,A\nL2,A\nL3,A\nL4,B\n")
        with self.assertRaises(ValueError):
            self.rig(pairs=1)

    def test_manifest_rejects_copy_even_under_new_id(self):
        self.path(3).write_bytes(self.path(1).read_bytes())
        self.table.write_text("participant_id,group,path\nL3,A,sets/L3_bp.set\nL4,B,sets/L4_bp.set\n")
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.rig(manifest=self.table,pairs=1)

    def test_manifest_honors_split(self):
        self.table.write_text("participant_id,group,path,split\nL3,A,sets/L3_bp.set,discovery\n"
                              "L4,B,sets/L4_bp.set,validation\nL5,A,sets/L5_bp.set,validation\n")
        a, b = self.rig(manifest=self.table,pairs=1)[0]
        self.assertEqual((a["participant_id"], b["participant_id"]), ("L5","L4"))


if __name__ == "__main__":
    unittest.main()
