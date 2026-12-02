"""Automated unit & end-to-end tests for the RINGS Local Web Control Panel (web_ui.py)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

TESTS_DIR = Path(__file__).resolve().parent
MULTI_DIR = TESTS_DIR.parent
sys.path.insert(0, str(MULTI_DIR))
sys.path.insert(0, str(TESTS_DIR))

import run_multi  # noqa: E402
import web_ui  # noqa: E402
from test_multi_patient import make_diverse_drives, make_tiled_synthetic_graph, read_ringsegr, write_ringseeg  # noqa: E402


class TestWebControlPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="rings-webui-test-"))
        cls.graph_path = cls.tmp / "synth_graph.bin"
        cls.stim_id = make_tiled_synthetic_graph(cls.graph_path, n_nodes=2304, seed=4242)
        cls.steps = 1800
        cls.drives = make_diverse_drives(2, cls.steps, seed=5151)

        pats = []
        for i, drv in enumerate(cls.drives):
            pid = f"WB_{i:02d}"
            dp = cls.tmp / f"{pid}.drive.bin"
            write_ringseeg(dp, drv)
            pats.append({
                "patient_id": pid,
                "group": "Wildtype" if i == 0 else "Heterozygous",
                "path": str(dp),
                "drive_bin": str(dp),
                "window_start_ms": 0,
                "window_ms": cls.steps,
            })
        cls.manifest_path = cls.tmp / "manifest.json"
        cls.manifest_path.write_text(
            json.dumps({
                "stimulus_flywire_id": str(cls.stim_id),
                "canonical_28_channels": run_multi.CANONICAL_28_CHANNELS,
                "scale_uv": 100.0,
                "threshold": 0.001,
                "min_duration_ms": 5,
                "patients": pats,
            }, indent=2),
            encoding="utf-8",
        )
        # Pre-compile Java once into out_dir/_java_classes to keep tests snappy
        cls.shared_build = cls.tmp / "java_classes"
        run_multi.compile_multi_java(cls.shared_build, scalar_only=False)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _start_server(self, out_dir: Path, **extra_cfg):
        cfg = {
            "manifest": str(self.manifest_path),
            "graph": str(self.graph_path),
            "out_dir": str(out_dir),
            "temp_dir": str(self.tmp / "tmp"),
            "mode": "sequential",
            "threads": 1,
            "batch_size": 1,
            "fuse_k": 1,
            "wave_size": 2,
            "xmx": "2g",
            "checkpoint_every_sec": 1,
            "progress_every_sec": 1,
            "cooldown_every_patients": 0,
            "cooldown_seconds": 0,
            "collect_metrics": True,
            "save_candidate_ids": True,
            **extra_cfg,
        }
        # Reuse precompiled classes inside out_dir/_java_classes so JVM launches fast
        shutil.copytree(self.shared_build, out_dir / "_java_classes", dirs_exist_ok=True)
        ctrl = web_ui.StudyController(cfg)
        srv = web_ui.create_web_server(ctrl, host="127.0.0.1", port=0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{srv.server_port}"
        return ctrl, srv, base

    def _get(self, url: str) -> dict:
        with urllib.request.urlopen(url, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(self, url: str, token: str | None, payload: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(payload or {}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if token is not None:
            headers["X-Rings-Token"] = token
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_01_static_assets_security_and_presets(self) -> None:
        out_dir = self.tmp / "out_01"
        ctrl, srv, base = self._start_server(out_dir)
        try:
            with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                html = r.read().decode("utf-8")
                self.assertIn(ctrl.token, html)
                self.assertIn("RINGS EEG", html)
            for asset in ("/static/style.css", "/static/app.js"):
                with urllib.request.urlopen(f"{base}{asset}", timeout=5) as r:
                    self.assertEqual(r.status, 200)

            # Missing / wrong CSRF token MUST be rejected with 403
            code, _ = self._post(f"{base}/api/config", None, {"threads": 4})
            self.assertEqual(code, 403)
            code, _ = self._post(f"{base}/api/config", "wrong-token", {"threads": 4})
            self.assertEqual(code, 403)

            # Valid token switches preset cleanly
            code, res = self._post(f"{base}/api/config", ctrl.token, {"preset": "gentle", "apply_preset": True})
            self.assertEqual(code, 200)
            self.assertEqual(res["config"]["mode"], "sequential")
            self.assertEqual(res["config"]["threads"], 8)
            self.assertIn("--mode sequential", res["powershell_preview"])

            st = self._get(f"{base}/api/status")
            self.assertTrue(st["paths_check"]["manifest"])
            self.assertTrue(st["paths_check"]["graph"])
            self.assertEqual(st["cohort"]["total"], 2)
            self.assertEqual(st["cohort"]["pending"], 2)
        finally:
            ctrl.shutdown()
            srv.shutdown()
            srv.server_close()

    def test_02_start_pause_resume_and_safe_stop_auto_resume(self) -> None:
        """Tests start -> pause (wait) -> resume -> finish, plus start -> safe stop -> auto-resume bit-exactness."""
        out_a = self.tmp / "out_a"
        ctrl_a, srv_a, base_a = self._start_server(out_a)
        try:
            code, res = self._post(f"{base_a}/api/start", ctrl_a.token, {})
            self.assertEqual(code, 200, res)

            # Wait until Java starts running
            deadline = time.time() + 45
            while time.time() < deadline:
                st = self._get(f"{base_a}/api/status")
                if st["run_state"] == "running":
                    break
                time.sleep(0.15)
            self.assertEqual(st["run_state"], "running", f"Did not enter running state: {st}")

            # Trigger safe PAUSE (wait mode) from browser API
            time.sleep(0.15)
            code, _ = self._post(f"{base_a}/api/pause", ctrl_a.token)
            self.assertEqual(code, 200)

            deadline = time.time() + 30
            while time.time() < deadline:
                st = self._get(f"{base_a}/api/status")
                if st["run_state"] == "paused":
                    break
                time.sleep(0.15)
            self.assertEqual(st["run_state"], "paused", f"Did not enter paused state: {st}")
            self.assertTrue((out_a / "_checkpoints" / "WB_00.ckpt.bin").is_file())

            # Resume from pause via browser API
            code, _ = self._post(f"{base_a}/api/resume", ctrl_a.token)
            self.assertEqual(code, 200)

            deadline = time.time() + 90
            while time.time() < deadline:
                st = self._get(f"{base_a}/api/status")
                if not st["running"]:
                    break
                time.sleep(0.25)
            self.assertEqual(st["run_state"], "finished", f"Run did not finish cleanly: {st}")
            self.assertEqual(st["cohort"]["done_full"], 2)
            self.assertEqual(list((out_a / "_checkpoints").glob("*.ckpt.bin")), [])
        finally:
            ctrl_a.shutdown()
            srv_a.shutdown()
            srv_a.server_close()

        # Now test SAFE STOP (.STOP) + AUTO-RESUME and verify bit-identical maps vs out_a!
        out_b = self.tmp / "out_b"
        ctrl_b, srv_b, base_b = self._start_server(out_b)
        try:
            code, _ = self._post(f"{base_b}/api/start", ctrl_b.token, {})
            self.assertEqual(code, 200)
            deadline = time.time() + 45
            while time.time() < deadline:
                st = self._get(f"{base_b}/api/status")
                if st["run_state"] == "running":
                    break
                time.sleep(0.15)
            time.sleep(0.15)

            code, _ = self._post(f"{base_b}/api/stop", ctrl_b.token)
            self.assertEqual(code, 200)
            deadline = time.time() + 30
            while time.time() < deadline:
                st = self._get(f"{base_b}/api/status")
                if not st["running"]:
                    break
                time.sleep(0.2)
            self.assertFalse(st["running"])
            self.assertIn(st["last_exit_code"], (run_multi.EXIT_PAUSED, 130, 0))
            if st["cohort"]["done_full"] < 2:
                self.assertGreaterEqual(len(list((out_b / "_checkpoints").glob("*.ckpt.bin"))), 1)

            # Re-start -> auto-resumes from checkpoint to completion!
            code, _ = self._post(f"{base_b}/api/start", ctrl_b.token, {})
            self.assertEqual(code, 200)
            deadline = time.time() + 90
            while time.time() < deadline:
                st = self._get(f"{base_b}/api/status")
                if not st["running"]:
                    break
                time.sleep(0.25)
            self.assertEqual(st["run_state"], "finished")
            self.assertEqual(st["cohort"]["done_full"], 2)

            for pid in ("WB_00", "WB_01"):
                m_a = read_ringsegr(out_a / f"{pid}.responses.bin")
                m_b = read_ringsegr(out_b / f"{pid}.responses.bin")
                self.assertTrue((m_a == m_b).all(), f"Map mismatch after web stop+resume for {pid}")

            # Test import audit & strict apply from out_a into a fresh destination out_c!
            out_c = self.tmp / "out_c"
            ctrl_c, srv_c, base_c = self._start_server(out_c, import_src_dir=str(out_a))
            try:
                code, rep_aud = self._post(f"{base_c}/api/import/audit", ctrl_c.token, {"src_dir": str(out_a)})
                self.assertEqual(code, 200)
                self.assertEqual(rep_aud["found_in_source"], 2)
                self.assertTrue(all(p["status"] == "FULL_MATCH" for p in rep_aud["patients"]))

                code, rep_app = self._post(f"{base_c}/api/import/apply", ctrl_c.token, {"src_dir": str(out_a), "allow_missing_metrics": False})
                self.assertEqual(code, 200)
                self.assertEqual(rep_app["imported_count"], 2)
                pats = self._get(f"{base_c}/api/patients")
                self.assertEqual(pats["cohort"]["done_full"], 2)
            finally:
                ctrl_c.shutdown()
                srv_c.shutdown()
                srv_c.server_close()
        finally:
            ctrl_b.shutdown()
            srv_b.shutdown()
            srv_b.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
