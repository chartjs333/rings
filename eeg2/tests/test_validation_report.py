"""Check validation denominators and CSV round trips for FlyWire root IDs."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation_report import write_validation_reports


class ValidationReportTest(unittest.TestCase):
    def test_strict_five_windows_and_partial_pairs(self):
        ids = ["720575940607777628", "720575940612423922"]
        observations = []
        for pair, strata in [(1, 5), (2, 4)]:
            for group in ("A", "B"):
                for stratum in range(1, strata + 1):
                    for condition in ("quiet", "veog_peak"):
                        hit = group == "B" and condition == "veog_peak"
                        # In the full pair the second candidate also fires in one quiet window.
                        extra = pair == 1 and group == "B" and condition == "quiet" and stratum == 1
                        any_flags = np.array([hit, hit or extra])
                        observations.append((pair, f"{group}{pair}", group, stratum, condition,
                                             any_flags, np.zeros(2, dtype=bool)))

        with TemporaryDirectory() as out:
            write_validation_reports(out, np.array(ids, dtype=np.uint64), observations,
                                     cohort_labels={"A": "B", "B": "A"})
            with (Path(out) / "replication.csv").open(newline="") as report:
                rows = list(csv.DictReader(report))
            with (Path(out) / "participants.csv").open(newline="") as report:
                roles = {(r["group"], r["source_group_label"]) for r in csv.DictReader(report)}

        self.assertEqual(roles, {("A", "B"), ("B", "A")})
        self.assertEqual([(r["pilot_a_cohort"], r["pilot_b_cohort"]) for r in rows], [("B", "A")]*2)
        self.assertEqual([row["root_id"] for row in rows], ids)
        self.assertEqual([row["matched_pairs"] for row in rows], ["2", "2"])
        self.assertEqual([row["pairs_with_five_strata"] for row in rows], ["1", "1"])
        self.assertEqual([row["pairs_strict_pattern_any_matched_strata"] for row in rows], ["2", "1"])
        self.assertEqual([row["pairs_strict_pattern_all_five"] for row in rows], ["1", "0"])
