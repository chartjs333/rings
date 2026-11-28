"""Real CLI regression on tiny, explicitly synthetic EEGLAB/graph fixtures."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

from eeg.make_demo import STIMULUS_ID, write_graph
from eeg.tests.test_extract_montage import make_set


REPO = Path(__file__).resolve().parents[2]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def snapshot(folder):
    """Check contents and mtimes, so silently rewriting a completed run fails."""
    return {
        path.relative_to(folder).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in folder.rglob("*") if path.is_file()
    }


@unittest.skipUnless(shutil.which("java"), "Java 21 is required for the CLI integration test")
class OvernightCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="rings-overnight-test-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.sources = cls.root / "synthetic-sources"
        cls.sources.mkdir()
        (cls.sources / ".rings-eeg-synthetic").write_text(
            "Generated software-test inputs; no human recordings or anatomy.\n", encoding="utf-8")
        cls.graph = cls.root / "eight-nodes.bin"
        cls.root_ids = {str(value) for value in write_graph(cls.graph)}
        for participant, trials in (("DEMO001", 1), ("DEMO002", 2)):
            source = cls.sources / f"{participant}_bp_01_40_dc.set"
            cls.channels, _ = make_set(source, units=None, trials=trials, external=True)
            values = np.zeros((28, 12, trials), dtype="<f4")
            values[1, :8, :] = 100.0
            if trials == 2:
                values[3, :8, 1] = 50.0
            source.with_suffix(".fdt").write_bytes(values.tobytes(order="F"))

        # Use the public launcher to produce genuine model hashes, channel order,
        # and measured timings; fabricated pilot JSON would miss integration bugs.
        cls.pilot = cls.root / "pilot"
        result = subprocess.run([
            sys.executable, str(REPO / "eeg/run_eeg.py"),
            "--recording", str(cls.sources / "DEMO001_bp_01_40_dc.set"),
            "--graph", str(cls.graph), "--out", str(cls.pilot),
            "--window-ms", "100", "--min-duration-ms", "2", "--threads", "1",
            "--responders-csv",
        ], cwd=REPO, capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise AssertionError(f"Synthetic pilot failed:\n{result.stdout}\n{result.stderr}")
        pilot = json.loads((cls.pilot / "recording/run.json").read_text(encoding="utf-8"))
        if not pilot["demo"] or pilot["channel_names"] != cls.channels:
            raise AssertionError("Pilot must retain the explicit synthetic marker and channel order")

    def setUp(self):
        self.case = self.root / self._testMethodName
        self.case.mkdir()
        self.data = self.case / "data"
        shutil.copytree(self.sources, self.data)
        self.out = self.case / "result"

    def run_queue(self, *extra, returncode=0):
        result = subprocess.run([
            sys.executable, str(REPO / "eeg/overnight.py"),
            "--data-dir", str(self.data), "--pilot", str(self.pilot),
            "--graph", str(self.graph), "--out", str(self.out), "--threads", "1",
            *extra,
        ], cwd=REPO, capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, returncode,
                         f"Queue output:\n{result.stdout}\n{result.stderr}")
        return result

    def status(self):
        rows = read_csv(self.out / "participants.csv")
        self.assertEqual(len(rows), len({row["participant_id"] for row in rows}))
        return {row["participant_id"]: row for row in rows}

    def assert_responses(self, participant, repeated_segments):
        path = self.out / "participants" / participant / "responders.csv"
        rows = read_csv(path)
        self.assertTrue(rows, f"Expected driven responses in {path}")
        pairs = [(row["channel"], row["root_id"]) for row in rows]
        self.assertEqual(len(pairs), len(set(pairs)), "Each named channel/root pair appears once")
        self.assertTrue({row["channel"] for row in rows}.issubset(self.channels))
        self.assertTrue({row["root_id"] for row in rows}.issubset(self.root_ids))
        stimulus = next(row for row in rows if row["channel"] == "E01"
                        and row["root_id"] == str(STIMULUS_ID))
        self.assertEqual(int(stimulus["responding_segments"]), repeated_segments)
        status = self.status()[participant]
        self.assertEqual(int(status["channel_root_pairs"]), len(pairs))
        self.assertEqual(int(status["unique_roots"]), len({root for _, root in pairs}))

    def test_plan_execute_and_completed_resume_preserve_artifacts(self):
        result = self.run_queue("--plan")
        self.assertIn("Estimated remaining compute", result.stdout)
        rows = self.status()
        self.assertEqual(set(rows), {"DEMO001", "DEMO002"})
        self.assertEqual({row["status"] for row in rows.values()}, {"planned"})
        self.assertEqual([int(rows[p]["simulation_ms"]) for p in sorted(rows)], [120, 240])
        self.assertEqual([int(rows[p]["total_segments"]) for p in sorted(rows)], [1, 2])
        self.assertTrue(all(float(row["estimated_hours"]) > 0 for row in rows.values()))
        self.assertFalse((self.out / "participants").exists(), "Planning must not simulate")

        self.run_queue()
        rows = self.status()
        self.assertEqual({row["status"] for row in rows.values()}, {"complete"})
        self.assertEqual([int(rows[p]["completed_segments"]) for p in sorted(rows)], [1, 2])
        self.assert_responses("DEMO001", 1)
        self.assert_responses("DEMO002", 2)
        before = snapshot(self.out / "participants")
        self.assertTrue(before)
        self.run_queue()
        self.assertEqual(snapshot(self.out / "participants"), before)
        self.assertEqual({row["status"] for row in self.status().values()}, {"complete"})

    def test_top_level_queue_keeps_its_selected_scope_on_resume(self):
        backup = self.data / "backup"
        backup.mkdir()
        source = self.data / "DEMO001_bp_01_40_dc.set"
        shutil.copy2(source, backup / source.name)
        self.run_queue("--top-level-only", "--plan")
        self.assertEqual(self.status()["DEMO001"]["status"], "planned")
        self.assertIn("different inputs/settings", self.run_queue("--plan", returncode=1).stderr)
        self.run_queue("--top-level-only")
        self.assertTrue(all(row["status"] == "complete" for row in self.status().values()))

    def test_missing_sidecar_does_not_stop_queue_and_repair_resumes(self):
        self.run_queue("--plan")
        missing = self.data / "DEMO001_bp_01_40_dc.fdt"
        missing.unlink()
        self.run_queue(returncode=1)
        rows = self.status()
        self.assertEqual(rows["DEMO001"]["status"], "failed")
        self.assertIn("fdt", rows["DEMO001"]["detail"].lower())
        self.assertEqual(rows["DEMO002"]["status"], "complete")
        self.assert_responses("DEMO002", 2)
        completed = self.out / "participants/DEMO002"
        before = snapshot(completed)

        shutil.copy2(self.sources / missing.name, missing)
        self.run_queue()
        self.assertEqual({row["status"] for row in self.status().values()}, {"complete"})
        self.assertEqual(snapshot(completed), before)
        self.assert_responses("DEMO001", 1)

    def test_participant_cap_crosses_epochs_and_optional_audio(self):
        selection = ("--participant", "demo002", "--first-seconds", "0.15", "--audio")
        self.run_queue(*selection, "--plan")
        rows = self.status()
        self.assertEqual(set(rows), {"DEMO002"})
        self.assertEqual(rows["DEMO002"]["selection"], "first_seconds")
        self.assertAlmostEqual(float(rows["DEMO002"]["observation_seconds"]), 0.15)
        self.assertEqual(int(rows["DEMO002"]["simulation_ms"]), 150)
        self.run_queue(*selection)
        self.assertEqual(self.status()["DEMO002"]["status"], "complete")
        participant = self.out / "participants/DEMO002"
        segments = sorted((participant / "segments").iterdir())
        self.assertEqual(len(segments), 2)
        for segment, expected_ms in zip(segments, (120, 30)):
            metadata = json.loads((segment / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["samples"], expected_ms)
            with wave.open(str(segment / "scalp.wav"), "rb") as audio:
                self.assertEqual((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()),
                                 (1, 2, 44100))
                self.assertEqual(audio.getnframes(), ((expected_ms + 1) * 44100 + 999) // 1000)
                pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
            self.assertTrue(np.isfinite(pcm).all())
            self.assertGreater(np.max(np.abs(pcm.astype(np.int32))), 0)
        before = snapshot(participant)
        self.run_queue(*selection)
        self.assertEqual(snapshot(participant), before)


if __name__ == "__main__":
    unittest.main()
