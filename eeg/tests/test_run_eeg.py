"""Exercise the advertised CLI using a generated external EEGLAB recording."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

from eeg.make_demo import CHANNELS, generate
from eeg.tests.test_extract_montage import make_set
from eeg.tests.test_input import write_set


class EegCliTests(unittest.TestCase):
    def test_single_set_without_montage_uses_recorded_geometry_at_unknown_scale(self):
        script = Path(__file__).resolve().parents[1] / "run_eeg.py"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            demo = root / "demo"
            generate(demo)
            source = demo / "recordings" / "example.set"
            names, _ = make_set(source, units=None, external=True)
            result = root / "pilot"
            subprocess.run([sys.executable, str(script), "--recording", str(source),
                            "--graph", str(demo / "graph.bin"), "--out", str(result), "--epoch", "0",
                            "--window-ms", "100", "--allow-extra-channels", "--audio", "--responders-csv"],
                           capture_output=True, text=True, check=True)
            csv_bytes = (result / "montage.csv").read_bytes()
            self.assertIn(b"x_native,y_native,z_native", csv_bytes)
            metadata = json.loads((result / "montage.json").read_text(encoding="utf-8"))
            report = json.loads((result / "recording/run.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["csv_sha256"], hashlib.sha256(csv_bytes).hexdigest())
            self.assertEqual(report["montage_sha256"], metadata["csv_sha256"])
            self.assertEqual(report["samples"], 100)
            self.assertEqual(report["channel_names"], names)
            self.assertNotIn("dmax_mm", report["audio"])
            self.assertTrue((result / "recording/scalp.wav").is_file())
            self.assertTrue((result / "recording/responders.csv").is_file())

    def test_event_window_to_neural_response_and_scalp_wav(self):
        script = Path(__file__).resolve().parents[1] / "run_eeg.py"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            demo = root / "fixture with spaces"
            generate(demo)
            source = demo / "recordings" / "SYNTH001_session.set"
            drive = np.zeros((28, 24))
            drive[CHANNELS.index("F3"), 4:12] = 100
            write_set(source, drive, external=True, names=CHANNELS,
                      events=[{"type": 1, "latency": 1}, {"type": "S 10", "latency": 5}])
            dictionary = root / "codes.txt"
            dictionary.write_text("Category A\n# 10 = tone\nCategory B\n# 1 = button\n", encoding="utf-8")
            result = root / "result"
            command = [sys.executable, str(script), "--graph", str(demo / "graph.bin"),
                       "--recording", str(source), "--montage", str(demo / "montage.csv"),
                       "--trigger-codebook", str(dictionary), "--window-ms", "10",
                       "--min-duration-ms", "2", "--threads", "1", "--responders-csv", "--audio"]
            missing = subprocess.run([*command, "--event-code", "11", "--out", str(root / "invalid")],
                                     capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("absent from the trigger dictionary", missing.stderr)
            subprocess.run([*command, "--event-code", "10", "--out", str(result)],
                           capture_output=True, text=True, check=True)
            recording = result / "recording"
            report = json.loads((recording / "run.json").read_text(encoding="utf-8"))
            self.assertTrue(report["demo"])
            self.assertEqual(report["samples"], 10)
            self.assertEqual(report["channel_names"], list(CHANNELS))
            self.assertEqual(report["preprocessing"]["window"]["start_sample_zero_based"], 4)
            self.assertEqual(report["trigger_dictionary"]["selected"]["description"], "tone")
            with (recording / "run.metrics.csv").open(newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 28)
            with (recording / "responders.csv").open(newline="", encoding="utf-8") as handle:
                responses = list(csv.DictReader(handle))
            self.assertTrue(responses)
            self.assertEqual({int(row["channel"]) for row in responses}, {CHANNELS.index("F3")})
            with wave.open(str(recording / report["audio"]["output"])) as audio:
                frames = audio.readframes(audio.getnframes())
                self.assertTrue(any(frames))
