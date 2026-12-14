"""Offline fixtures for the regional importer and matched experiments."""
import contextlib
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from rings_fly import human
from rings_fly.cli import main
from rings_fly.connectome import load_connectome


class HumanImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.labels = self.root / "labels.csv"
        self.matrix = self.root / "matrix.csv"
        self.bundle = self.root / "bundle"

    def cli(self, *args, status=0):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(list(map(str, args))), status, err.getvalue())
        return err.getvalue()

    def test_custom_regions_preserve_axis_order_and_normalize_each_target(self):
        self.labels.write_text('001,"left, cortex",Lput,isolated\n', encoding="utf-8")
        self.matrix.write_text("0,3,1,0\n3,0,0,0\n1,0,0,0\n0,0,0,0\n")
        self.cli("import-human", "--matrix", self.matrix, "--labels", self.labels,
                 "--source", "synthetic", "--out", self.bundle)
        graph = load_connectome(self.bundle)
        self.assertEqual(graph.node_ids, ("001", "left, cortex", "Lput", "isolated"))
        self.assertEqual(graph.metadata["undirected_pairs"], 2)
        self.assertEqual(graph.metadata["source_files"]["labels"]["sha256"],
                         sha256(self.labels.read_bytes()).hexdigest())
        np.testing.assert_array_equal(graph.weights.toarray(), [
            [0, .75, .25, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
        out = self.root / "unexpected"
        self.cli("run", "--connectome", self.bundle, "--stimulate", "001",
                 "--readout-group", "basal-ganglia", "--out", out, status=2)
        self.assertFalse(out.exists())

    def test_malformed_input_fails_without_output(self):
        for labels, matrix in [
            ("a,a", "0,1\n1,0"), ("a, b", "0,1\n1,0"), ("a,b", "0,1,2\n1,0,3"),
            ("a,b", "0,-1\n-1,0"), ("a,b", "0,nan\nnan,0"), ("a,b", "0,inf\ninf,0"),
            ("a,b", "0,1\n2,0"), ("a,b", "1,1\n1,0"), ("a,b", "0,0\n0,0"),
        ]:
            with self.subTest(labels=labels, matrix=matrix):
                self.labels.write_text(labels)
                self.matrix.write_text(matrix)
                self.cli("import-human", "--matrix", self.matrix, "--labels", self.labels,
                         "--source", "synthetic", "--out", self.bundle, status=2)
                self.assertFalse(self.bundle.exists())

    def test_hcp_offline_rejects_modified_file_without_network_fallback(self):
        (self.root / human.HCP_LABELS).write_bytes(b"corrupt")
        with mock.patch.object(human, "urlopen", side_effect=AssertionError("network used")):
            error = self.cli("import-human", "--hcp82", "--local-dir", self.root,
                             "--out", self.bundle, status=2)
        self.assertIn("SHA-256 mismatch", error)
        self.assertFalse(self.bundle.exists())

    def test_group_readout_on_synthetic_82_region_fixture(self):
        # Substitute both bytes and hashes. No HCP data are bundled in the tests.
        labels = ["L_precentral", *human.BASAL_GANGLIA, *map(str, range(73))]
        matrix = np.zeros((82, 82))
        matrix[0, 1:] = matrix[1:, 0] = 1
        stream = io.BytesIO()
        np.savetxt(stream, matrix, delimiter=",", fmt="%d")
        files = {human.HCP_LABELS: ",".join(labels).encode(), human.HCP_MATRIX: stream.getvalue()}
        hashes = {name: sha256(value).hexdigest() for name, value in files.items()}

        def fetch(url, timeout):
            self.assertIn(human.HCP_COMMIT, url)
            return io.BytesIO(files[url.split("/")[-1]])

        with mock.patch.object(human, "HCP_SHA256", hashes), mock.patch.object(human, "urlopen", fetch):
            self.cli("import-human", "--hcp82", "--out", self.bundle)
        out = self.root / "experiment"
        self.cli("run", "--connectome", self.bundle, "--stimulate", "L_precentral",
                 "--readout-group", "basal-ganglia", "--readout", "Lput",
                 "--silence", "L_precentral", "--onset", 0, "--steps", 10, "--out", out)
        report = json.loads((out / "summary.json").read_text())
        self.assertFalse(report["biological_validation"])
        self.assertEqual(report["n_nodes"], 82)
        self.assertCountEqual(report["readout_ids"], human.BASAL_GANGLIA)
        for condition in ("rings", "fixed_gate"):
            for label in human.BASAL_GANGLIA:
                self.assertGreater(report["conditions"][condition]["readouts"][label]["mean_activity"], 0)
                silenced = report["conditions"][condition + "_silenced"]["readouts"]
                self.assertEqual(silenced[label]["mean_activity"], 0)
        with (out / "rings_trace.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 80)
        self.assertEqual({row["region_id"] for row in rows}, set(human.BASAL_GANGLIA))
