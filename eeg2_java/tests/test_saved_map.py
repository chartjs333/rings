"""Exercise the Windows pilot runner through its normal CLI on two generated EEG sources."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import savemat

from test_response_maps import HEADER, SOURCE, STIMULUS, reference_map, write_graph

sys.path.insert(0, str(SOURCE.parent / "eeg"))
from eeg_input import prepare_drive


def make_pilot(root):
    nodes, edges = 4, [(1, 0, 1.), (2, 1, .8), (3, 0, -.5)]
    graph = root / "graph.bin"
    write_graph(graph, nodes, edges)
    digest = hashlib.sha256(graph.read_bytes()).hexdigest()
    refs = root / "saved"
    refs.mkdir()
    raw = root / "raw"
    raw.mkdir()
    labels = ["Cz"] + [f"c{i}" for i in range(27)]
    channels = np.array([{"labels": name, "type": "eeg"} for name in labels], dtype=object)
    derive = dict(scale_uv=100., reference="as_recorded", csv_unit="uV",
                  allow_extra_channels=True, epoch=0, event_code=None, event_occurrence=1,
                  window_start_ms=4, window_ms=32)
    config = dict(**derive, stimulus=str(STIMULUS), threshold=.001, min_duration_ms=3,
                  sparse_backend="queue", maps_only=True, backend="eeg2-csr-28", simulation_hz=1000,
                  model="RINGS-default-float64", response="positive_output_strict_consecutive")
    with (root / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["recording_id", "participant_id", "group", "path", "split"])
        for group, lane in (("A", 4), ("B", 27)):
            recording = raw / f"subject{group}.set"
            samples = np.zeros((28, 40))
            samples[lane, 5:20] = 150.
            savemat(recording, {"EEG": dict(srate=1000., nbchan=28, trials=1, pnts=40, data=samples,
                                            chanlocs=channels, ref="common")}, appendmat=False)
            rid = f"rec{group}"
            writer.writerow([rid, group, group, str(recording.relative_to(root)), "discovery"])
            saved = refs / rid
            saved.mkdir()
            drive = root / (rid + ".drive")
            info = prepare_drive(recording, labels, drive, **derive)
            with drive.open("rb") as stream:
                _, ticks, cols = struct.unpack("<8sII", stream.read(16))
                signal = np.fromfile(stream, dtype="<f8").reshape(ticks, cols)
            flags = reference_map(nodes, edges, signal, 0, 3, .001)
            assert flags[lane, :3].all() and flags.sum() == 3
            (saved / "run.responses.bin").write_bytes(HEADER.pack(b"RINGSEGR", nodes, 28, 32, 3, .001)
                                                        + flags.tobytes())
            metadata = dict(recording_id=rid, participant_id=group, group=group, split="discovery", demo=True,
                            graph_sha256=digest, channel_names=labels, config=config, samples=ticks,
                            source_file=recording.name, drive_sha256=info["output_sha256"], preprocessing=info)
            (saved / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
    (refs / "summary.json").write_text(json.dumps(dict(recordings=2, samples_per_channel=32, channels=28,
                                                       graph_sha256=digest)), encoding="utf-8")


class SavedMapTest(unittest.TestCase):
    def test_verify_both_saved_maps_and_reject_changed_drive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            make_pilot(root)
            cmd = [sys.executable, str(SOURCE / "run.py"), "--graph", str(root / "graph.bin"),
                   "--reference-results", str(root / "saved"), "--threads", "2", "--jit-warmup-steps", "0"]
            out = root / "result"
            subprocess.run([*cmd, "--data-dir", str(root / "raw"), "--out", str(out),
                            "--compare-all-phases", "--gpu-seconds", "reca=1", "recb=2"], check=True)
            report = json.loads((out / "benchmark.json").read_text())
            self.assertEqual([(r["recording_id"], r["flags_compared"], r["response_flags_different"])
                              for r in report["recordings"]], [("recA", 112, 0), ("recB", 112, 0)])
            self.assertEqual([r["all_phases_flags_different"] for r in report["recordings"]], [0, 0])
            self.assertEqual([r["gpu_simulation_seconds_from_log"] for r in report["recordings"]], [1., 2.])
            path = root / "saved" / "recA" / "run.json"
            meta = json.loads(path.read_text())
            meta["drive_sha256"] = "0"*64
            path.write_text(json.dumps(meta))
            attempt = subprocess.run([*cmd, "--manifest", str(root / "manifest.csv"), "--out", str(root / "bad")],
                                     text=True, capture_output=True)
            self.assertNotEqual(attempt.returncode, 0)
            self.assertIn("drive differ", attempt.stderr)


if __name__ == "__main__":
    unittest.main()
