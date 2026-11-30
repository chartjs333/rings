"""Selection checks independent of participant data or CUDA."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eog_windows import select_windows
from match_eog_pairs import best_match, match_records


class MatchTest(unittest.TestCase):
    def test_amplitude_rule_and_ties(self):
        def option(v, t=0):
            return [dict(veog_peak_uv=v, start=t), dict(start=t+8)]
        a = [option(500), option(110, 1), option(111, 2), option(111, 3)]
        b = [option(120, 1), option(115, 2), option(115, 3)]
        left, right, a_uv, b_uv, ratio = best_match(a, b, 1.10)
        self.assertEqual((a_uv, b_uv, left[0]["start"], right[0]["start"]), (111, 115, 2, 2))
        self.assertAlmostEqual(ratio, 115/111)
        self.assertIsNone(best_match([option(45)], [option(80)], 1.1))
        self.assertIsNotNone(best_match([option(100)], [option(110)], 1.1))
        self.assertIsNone(best_match([option(100)], [option(110.01)], 1.1))

    def test_heldout_selection_quiet_and_missing_strata(self):
        rate=100
        width=200
        def data(amplitudes):
            # Two genuine segments; all EEG channels flat, EOG quiet except at peaks.
            part = np.zeros((6000, 6))
            quiet = np.tile([.3, -.3], 3000)
            part[:, 4] = quiet
            part[:, 5] = quiet
            for s, amplitudes_s in enumerate(amplitudes):
                for k, amp in enumerate(amplitudes_s):
                    part[500+s*1200+k*140, 4] = amp
                part[800+s*1200, 5] = 40
            return [part[:2400], part[2400:]]

        signals = {"A": data([[40, 100], [100], [100], [100], [100]]),
                   "B": data([[44, 250], [100], [130], [99], [101]])}
        records = [dict(recording_id=k, rate=rate,
                        segments=[[0, 0, 2400], [1, 0, 3600]]) for k in signals]
        with patch("eog_windows.read_segments", side_effect=lambda r: signals[r["recording_id"]]):
            a, b, missing = match_records(*records)
            discovery = select_windows(records[0])
        self.assertEqual([win["veog_peak_uv"] for win in discovery[::2]], [100]*5)
        self.assertEqual([x["stratum"] for x in missing], [3])
        self.assertEqual(missing[0]["reason"], "no_pair_within_amplitude_caliper")
        self.assertEqual([w["pair"] for w in a[::2]], [1, 2, 4, 5])
        self.assertEqual([w["veog_peak_uv"] for w in a[::2]], [40,100,100,100])
        self.assertEqual([w["veog_peak_uv"] for w in b[::2]], [44,100,99,101])
        for key, chosen in (("A", a), ("B", b)):
            for peak, quiet in zip(chosen[::2], chosen[1::2]):
                self.assertEqual(peak["epoch"], quiet["epoch"])
                self.assertGreaterEqual(abs(peak["start"] - quiet["start"]), width+25)
                self.assertLessEqual(peak["matched_ratio"], 1.10)
                data_q = signals[key][quiet["segment"]-1]
                guarded = np.abs(data_q[quiet["start"]-25:quiet["stop"]+25,4:])
                self.assertTrue(np.all(guarded < quiet["veog_threshold_uv"]))
                self.assertEqual(peak["fp1_max_abs_uv"], 0)


if __name__ == "__main__":
    unittest.main()
