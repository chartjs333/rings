#!/usr/bin/env python3
"""Local Web Control Panel for the RINGS Multi-Patient EEG Engine.

Runs a localhost-only (127.0.0.1) HTTP server using Python's standard library (zero extra
dependencies) so researchers can start, monitor, safely pause for laptop cooling, resume,
audit/import existing results, launch the live 3D brain player, and run group statistics
directly from a web browser without typing PowerShell commands.

Security:
  - Binds strictly to 127.0.0.1.
  - Requires a random per-session X-Rings-Token header on every POST request.
  - Never runs arbitrary shell commands: only invokes known RINGS scripts via explicit
    argument lists (shell=False) and manages PAUSE/.STOP sentinel files inside out_dir.
"""

from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit
import webbrowser

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEB_DIR = HERE / "web"
sys.path.insert(0, str(HERE))
import run_multi  # noqa: E402

DEFAULT_GRAPH = REPO / ".runtime" / "java_graph" / "graph.bin"
DEFAULT_COORDS = REPO / ".runtime" / "chaconne-coordinates.csv"

RE_PROGRESS = re.compile(
    r"\[PROGRESS\s+(\d+)/(\d+)\]\s+(.+?)\s+\|\s+([\d.]+)/(\d+)\s+ms\s+"
    r"\(([\d.]+)%,\s*min=(\d+)\s+max=(\d+),\s*actCh=(\d+)/(\d+)\)\s+\|\s+"
    r"elapsed=([^\s|]+)\s+\|\s+speed=([\d.]+)\s+pat-s/s\s+\|\s+ETA=([^\s|]+)\s+\|\s+heap=([\d.]+)\s+MB"
)
RE_START = re.compile(r"\[START\s+([^\]]+)\]\s+(.+)")
RE_SAVED = re.compile(
    r"\[SAVED\s+(\d+)/(\d+)\]\s+(\S+)\s+\(([^)]+)\)\s+responders=(\d+)\s+candidates=(\d+)\s+compute=([^\s|]+)"
    r".*?cohort_ETA=([^\s]+)"
)
RE_CKPT = re.compile(r"\[CKPT\s+([^\]]+)\]\s+(.+)")
RE_LIVE_URL = re.compile(r"^LIVE_VIZ_URL=(http://127\.0\.0\.1:\d+)")

PRESETS: dict[str, dict] = {
    "balanced": {
        "label": "Рекомендуемый (быстрый + бережный для ноутбука)",
        "mode": "batch_fused",
        "threads": 16,
        "batch_size": 4,
        "fuse_k": 2,
        "wave_size": 8,
        "xmx": "6g",
        "checkpoint_every_sec": 120,
        "progress_every_sec": 5,
        "cooldown_every_patients": 4,
        "cooldown_every_minutes": 0,
        "cooldown_seconds": 180,
        "collect_metrics": True,
        "save_candidate_ids": True,
    },
    "gentle": {
        "label": "Щадящий (меньше нагрев и шум вентиляторов)",
        "mode": "sequential",
        "threads": 8,
        "batch_size": 1,
        "fuse_k": 1,
        "wave_size": 4,
        "xmx": "4g",
        "checkpoint_every_sec": 120,
        "progress_every_sec": 5,
        "cooldown_every_patients": 2,
        "cooldown_every_minutes": 0,
        "cooldown_seconds": 180,
        "collect_metrics": True,
        "save_candidate_ids": True,
    },
    "max_speed": {
        "label": "Максимальная скорость (без авто-охлаждения)",
        "mode": "batch_fused",
        "threads": 16,
        "batch_size": 4,
        "fuse_k": 2,
        "wave_size": 8,
        "xmx": "6g",
        "checkpoint_every_sec": 120,
        "progress_every_sec": 5,
        "cooldown_every_patients": 0,
        "cooldown_every_minutes": 0,
        "cooldown_seconds": 0,
        "collect_metrics": True,
        "save_candidate_ids": True,
    },
}


def _safe_disk_info(path_str: str) -> dict | None:
    if not path_str:
        return None
    p = Path(path_str)
    probe = p
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    if not probe.exists():
        return None
    try:
        du = shutil.disk_usage(probe)
        drive = probe.anchor or str(probe)
        return {
            "drive": drive,
            "free_gb": round(du.free / (1024**3), 2),
            "free_mb": round(du.free / (1024**2), 1),
            "total_gb": round(du.total / (1024**3), 1),
        }
    except Exception:
        return None


def _ps_quote(val: str) -> str:
    return "'" + str(val).replace("'", "''") + "'"


class StudyController:
    """Thread-safe manager for RINGS study execution, monitoring, safe pause, import, and analysis."""

    def __init__(self, initial_cfg: dict, *, config_file: Path | None = None) -> None:
        self.lock = threading.RLock()
        self.token = secrets.token_hex(24)
        self.config_file = config_file
        self.config: dict = {
            "manifest": "",
            "graph": str(DEFAULT_GRAPH),
            "coordinates": str(DEFAULT_COORDS),
            "out_dir": "",
            "temp_dir": "",
            "import_src_dir": "",
            "analysis_dir": "",
            "preset": "balanced",
            **{k: v for k, v in PRESETS["balanced"].items() if k != "label"},
            "allow_missing_metrics": False,
            "enable_live_viz": False,
            "live_port": 8765,
            "live_sample_ms": 5,
            "window_ms": 0,
            "limit": 0,
            "patient_ids": "",
            "no_resume": False,
        }
        self._apply_config_dict(initial_cfg, persist=False)

        # Active run_multi.py process state
        self.proc: subprocess.Popen | None = None
        self.run_state: str = "idle"  # idle | starting | running | pausing | paused | cooldown | stopping | finished | error
        self.last_exit_code: int | None = None
        self.last_error: str = ""
        self.run_started_at: float | None = None
        self.live_progress: dict | None = None
        self.active_label: str = ""
        self.last_checkpoint: str = ""
        self.last_saved: str = ""
        self.cohort_eta: str = ""
        self.cooldown_info: str = ""
        self.live_viz_url: str = ""

        # Live log ring buffer
        self._log_seq = 0
        self._logs: deque[tuple[int, str, str]] = deque(maxlen=2000)

        # Secondary tasks (import audit/apply, group analysis, 3D live player)
        self.import_busy = False
        self.import_report: dict | None = None
        self.import_error: str = ""

        self.analysis_busy = False
        self.analysis_summary: dict | None = None
        self.analysis_error: str = ""
        self.analysis_log: list[str] = []

        self.player_proc: subprocess.Popen | None = None
        self.player_url: str = ""
        self.player_error: str = ""

        # Caches for fast UI polling (keyed by path + mtime)
        self._manifest_cache: tuple[str, int, dict] | None = None
        self._summary_cache: dict[str, tuple[int, dict]] = {}
        self._ckpt_cache: dict[str, tuple[int, dict | None]] = {}

    def _append_log(self, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self.lock:
            self._log_seq += 1
            self._logs.append((self._log_seq, ts, text))

    def _apply_config_dict(self, updates: dict, *, persist: bool = True) -> dict:
        with self.lock:
            if updates.get("preset") in PRESETS and updates.get("apply_preset"):
                preset_vals = PRESETS[updates["preset"]]
                for k, v in preset_vals.items():
                    if k != "label":
                        self.config[k] = v
                self.config["preset"] = updates["preset"]

            str_keys = (
                "manifest", "graph", "coordinates", "out_dir", "temp_dir",
                "import_src_dir", "analysis_dir", "mode", "xmx", "preset", "patient_ids",
            )
            int_keys = (
                "threads", "batch_size", "fuse_k", "wave_size",
                "checkpoint_every_sec", "progress_every_sec",
                "cooldown_every_patients", "cooldown_every_minutes", "cooldown_seconds",
                "live_port", "live_sample_ms", "window_ms", "limit",
            )
            bool_keys = (
                "collect_metrics", "save_candidate_ids", "allow_missing_metrics",
                "enable_live_viz", "no_resume",
            )
            for k in str_keys:
                if k in updates and updates[k] is not None:
                    self.config[k] = str(updates[k]).strip()
            for k in int_keys:
                if k in updates and updates[k] not in (None, ""):
                    self.config[k] = int(updates[k])
            for k in bool_keys:
                if k in updates and updates[k] is not None:
                    self.config[k] = bool(updates[k])

            # Clamp numeric values to sane ranges
            if self.config["mode"] not in ("sequential", "parallel_shared", "batch_fused"):
                self.config["mode"] = "batch_fused"
            self.config["threads"] = max(1, min(64, self.config["threads"]))
            self.config["batch_size"] = max(1, min(32, self.config["batch_size"]))
            self.config["fuse_k"] = self.config["fuse_k"] if self.config["fuse_k"] in (1, 2, 4) else 2
            self.config["wave_size"] = max(0, min(200, self.config["wave_size"]))
            self.config["checkpoint_every_sec"] = max(0, min(3600, self.config["checkpoint_every_sec"]))
            self.config["progress_every_sec"] = max(1, min(300, self.config["progress_every_sec"]))
            self.config["cooldown_every_patients"] = max(0, min(100, self.config["cooldown_every_patients"]))
            self.config["cooldown_every_minutes"] = max(0, min(600, self.config["cooldown_every_minutes"]))
            self.config["cooldown_seconds"] = max(0, min(3600, self.config["cooldown_seconds"]))
            self.config["live_port"] = max(1024, min(65535, self.config["live_port"]))
            self.config["live_sample_ms"] = max(1, min(1000, self.config["live_sample_ms"]))
            self.config["window_ms"] = max(0, self.config["window_ms"])
            self.config["limit"] = max(0, self.config["limit"])
            if not re.fullmatch(r"\d+[mgMG]", self.config["xmx"]):
                self.config["xmx"] = "6g"

            # Derive sensible defaults for temp_dir and analysis_dir if empty
            if self.config["out_dir"]:
                out_p = Path(self.config["out_dir"])
                if not self.config["temp_dir"]:
                    self.config["temp_dir"] = str(out_p.parent / "tmp")
                if not self.config["analysis_dir"]:
                    self.config["analysis_dir"] = str(out_p.parent / "analysis")

            if persist and self.config_file is not None:
                try:
                    self.config_file.parent.mkdir(parents=True, exist_ok=True)
                    self.config_file.write_text(json.dumps(self.config, indent=2, ensure_ascii=False), encoding="utf-8")
                except Exception:
                    pass
            return dict(self.config)

    def _load_manifest_cached(self) -> dict | None:
        mpath = self.config.get("manifest", "")
        if not mpath:
            return None
        p = Path(mpath)
        if not p.is_file():
            return None
        mtime = p.stat().st_mtime_ns
        if self._manifest_cache and self._manifest_cache[0] == str(p) and self._manifest_cache[1] == mtime:
            return self._manifest_cache[2]
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            self._manifest_cache = (str(p), mtime, data)
            return data
        except Exception:
            return None

    def _read_summary_cached(self, sum_path: Path) -> dict | None:
        if not sum_path.is_file():
            return None
        key = str(sum_path)
        mtime = sum_path.stat().st_mtime_ns
        cached = self._summary_cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            data = json.loads(sum_path.read_text(encoding="utf-8"))
            chs = data.get("channels", [])
            has_cand_ids = len(chs) == 28 and all("potential_candidate_flywire_ids" in c for c in chs)
            compact = {
                "patient_id": data.get("patient_id"),
                "group": data.get("group"),
                "steps": int(data.get("steps", 0)),
                "window_start_ms": int(data.get("window_start_ms", -1)),
                "window_end_ms": int(data.get("window_end_ms", -1)),
                "warmup_ms": int(data.get("warmup_ms", 0)),
                "threshold": float(data.get("threshold", 0.001)),
                "min_duration_ms": int(data.get("min_duration_ms", 5)),
                "collect_metrics": bool(data.get("collect_metrics")),
                "has_candidate_ids": has_cand_ids,
                "responders": int(data.get("total_responders_across_28ch", len(data.get("responders", [])))),
                "candidates": int(data.get("union_potential_candidates", 0)),
                "compute_seconds": float(data.get("compute_seconds", 0.0)),
                "imported": "imported_from" in data,
            }
            self._summary_cache[key] = (mtime, compact)
            return compact
        except Exception:
            return None

    def _read_ckpt_cached(self, ck_path: Path) -> dict | None:
        if not ck_path.is_file():
            return None
        key = str(ck_path)
        mtime = ck_path.stat().st_mtime_ns
        cached = self._ckpt_cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        hdr = run_multi.inspect_checkpoint_header(ck_path)
        self._ckpt_cache[key] = (mtime, hdr)
        return hdr

    def scan_patients(self) -> tuple[list[dict], dict]:
        """Scans manifest + out_dir + _checkpoints quickly using mtime caches."""
        with self.lock:
            cfg = dict(self.config)
        manifest = self._load_manifest_cached()
        if not manifest or "patients" not in manifest:
            return [], {
                "total": 0, "done_full": 0, "done_maps_only": 0, "done_total": 0,
                "with_checkpoint": 0, "pending": 0, "groups": {},
            }

        out_dir = Path(cfg["out_dir"]) if cfg.get("out_dir") else None
        ckpt_dir = (out_dir / "_checkpoints") if out_dir else None
        exp_thresh = float(manifest.get("threshold", 0.001))
        exp_min_dur = int(manifest.get("min_duration_ms", 5))
        win_override = int(cfg.get("window_ms", 0))
        req_metrics = bool(cfg.get("collect_metrics") and not cfg.get("allow_missing_metrics"))
        req_cand_ids = bool(cfg.get("save_candidate_ids") and not cfg.get("allow_missing_metrics"))

        rows: list[dict] = []
        done_full = 0
        done_maps_only = 0
        with_ckpt = 0
        pending = 0
        groups: dict[str, dict[str, int]] = {}

        for idx, p in enumerate(manifest["patients"], 1):
            pid = p["patient_id"]
            grp = p.get("group", "Unknown")
            exp_steps = int(win_override if win_override > 0 else p.get("window_ms", 60000))
            g_stat = groups.setdefault(grp, {"total": 0, "done": 0})
            g_stat["total"] += 1

            status = "pending"
            responders = None
            candidates = None
            compute_sec = None
            ckpt_pct = None
            ckpt_avg_ms = None
            ckpt_min_ms = None
            ckpt_max_ms = None
            imported = False

            if out_dir is not None:
                map_f = out_dir / f"{pid}.responses.bin"
                sum_f = out_dir / f"{pid}.summary.json"
                if map_f.is_file() and sum_f.is_file() and map_f.stat().st_size >= 32:
                    s = self._read_summary_cached(sum_f)
                    if s and s["patient_id"] == pid and s["steps"] == exp_steps:
                        responders = s["responders"]
                        candidates = s["candidates"]
                        compute_sec = round(s["compute_seconds"], 1)
                        imported = s["imported"]
                        if s["collect_metrics"] and (s["has_candidate_ids"] or not cfg.get("save_candidate_ids")):
                            status = "done_full"
                            done_full += 1
                            g_stat["done"] += 1
                        else:
                            status = "done_maps_only"
                            done_maps_only += 1
                            if not req_metrics and not req_cand_ids:
                                g_stat["done"] += 1
                if status == "pending" and ckpt_dir is not None:
                    ck_f = ckpt_dir / f"{pid}.ckpt.bin"
                    if ck_f.is_file():
                        hdr = self._read_ckpt_cached(ck_f)
                        if hdr and hdr["patient_id"] == pid and hdr["total_steps"] == exp_steps:
                            status = "checkpoint"
                            with_ckpt += 1
                            ckpt_avg_ms = round(hdr["avg_steps"])
                            ckpt_min_ms = int(hdr["completed_steps"])
                            ckpt_max_ms = int(hdr["max_steps"])
                            ckpt_pct = round(100.0 * hdr["avg_steps"] / max(1, exp_steps), 1)
            if status == "pending":
                pending += 1

            rows.append({
                "index": idx,
                "patient_id": pid,
                "group": grp,
                "status": status,
                "steps": exp_steps,
                "responders": responders,
                "candidates": candidates,
                "compute_seconds": compute_sec,
                "ckpt_pct": ckpt_pct,
                "ckpt_avg_ms": ckpt_avg_ms,
                "ckpt_min_ms": ckpt_min_ms,
                "ckpt_max_ms": ckpt_max_ms,
                "imported": imported,
            })

        done_usable = done_full + (done_maps_only if (not req_metrics and not req_cand_ids) else 0)
        summary = {
            "total": len(rows),
            "done_full": done_full,
            "done_maps_only": done_maps_only,
            "done_total": done_usable,
            "with_checkpoint": with_ckpt,
            "pending": pending,
            "groups": groups,
            "threshold": exp_thresh,
            "min_duration_ms": exp_min_dur,
        }
        return rows, summary

    def build_run_command(self, cfg: dict | None = None) -> list[str]:
        c = cfg or self.config
        cmd = [
            sys.executable, "-u", str(HERE / "run_multi.py"),
            "--manifest", c["manifest"],
            "--graph", c["graph"],
            "--out-dir", c["out_dir"],
            "--mode", c["mode"],
            "--threads", str(c["threads"]),
            "--batch-size", str(c["batch_size"]),
            "--fuse-k", str(c["fuse_k"]),
            "--wave-size", str(c["wave_size"]),
            "--xmx", str(c["xmx"]),
            "--checkpoint-every-sec", str(c["checkpoint_every_sec"]),
            "--progress-every-sec", str(c["progress_every_sec"]),
            "--pause-mode", "wait",
        ]
        if c.get("collect_metrics"):
            cmd.append("--collect-metrics")
        if c.get("save_candidate_ids"):
            cmd.append("--save-candidate-ids")
        if c.get("allow_missing_metrics"):
            cmd.append("--allow-missing-metrics")
        if c.get("no_resume"):
            cmd.append("--no-resume")
        if int(c.get("cooldown_seconds", 0)) > 0:
            if int(c.get("cooldown_every_patients", 0)) > 0:
                cmd.extend(["--cooldown-every-patients", str(c["cooldown_every_patients"])])
            if int(c.get("cooldown_every_minutes", 0)) > 0:
                cmd.extend(["--cooldown-every-minutes", str(c["cooldown_every_minutes"])])
            if int(c.get("cooldown_every_patients", 0)) > 0 or int(c.get("cooldown_every_minutes", 0)) > 0:
                cmd.extend(["--cooldown-seconds", str(c["cooldown_seconds"])])
        if c.get("enable_live_viz"):
            cmd.extend(["--live-port", str(c["live_port"]), "--live-sample-ms", str(c["live_sample_ms"])])
        if int(c.get("window_ms", 0)) > 0:
            cmd.extend(["--window-ms", str(c["window_ms"])])
        if int(c.get("limit", 0)) > 0:
            cmd.extend(["--limit", str(c["limit"])])
        if c.get("patient_ids"):
            cmd.extend(["--patient-ids", str(c["patient_ids"])])
        return cmd

    def build_powershell_preview(self, cfg: dict | None = None) -> str:
        c = cfg or self.config
        lines = []
        if c.get("temp_dir"):
            lines.append(f"$env:TEMP = {_ps_quote(c['temp_dir'])}")
            lines.append(f"$env:TMP  = {_ps_quote(c['temp_dir'])}")
        cmd = self.build_run_command(c)
        # Format cleanly for readability
        head = f"& {_ps_quote(cmd[0])} -u {_ps_quote(cmd[2])}"
        rest = cmd[3:]
        parts = [head]
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok.startswith("--") and i + 1 < len(rest) and not rest[i + 1].startswith("--"):
                val = rest[i + 1]
                qval = _ps_quote(val) if (" " in val or "\\" in val or ":" in val) else val
                parts.append(f"  {tok} {qval}")
                i += 2
            else:
                parts.append(f"  {tok}")
                i += 1
        lines.append(" `\n".join(parts))
        return "\n".join(lines)

    def _is_running_unlocked(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start_run(self, updates: dict | None = None) -> dict:
        with self.lock:
            if self._is_running_unlocked():
                raise RuntimeError("Расчёт уже запущен")
            if updates:
                self._apply_config_dict(updates, persist=True)
            cfg = dict(self.config)
            if not cfg["manifest"] or not Path(cfg["manifest"]).is_file():
                raise ValueError(f"Файл manifest.json не найден: {cfg['manifest']}")
            if not cfg["graph"] or not Path(cfg["graph"]).is_file():
                raise ValueError(f"Файл графа graph.bin не найден: {cfg['graph']}")
            if not cfg["out_dir"]:
                raise ValueError("Не указана папка для сохранения результатов (out_dir)")

            out_dir = Path(cfg["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            # Clear stale PAUSE / .STOP sentinels before starting fresh!
            (out_dir / "PAUSE").unlink(missing_ok=True)
            (out_dir / "_checkpoints" / ".STOP").unlink(missing_ok=True)
            (out_dir / ".STOP").unlink(missing_ok=True)

            temp_dir = Path(cfg["temp_dir"]) if cfg.get("temp_dir") else (out_dir.parent / "tmp")
            temp_dir.mkdir(parents=True, exist_ok=True)

            cmd = self.build_run_command(cfg)
            env = os.environ.copy()
            env["TEMP"] = str(temp_dir)
            env["TMP"] = str(temp_dir)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            self.run_state = "starting"
            self.last_exit_code = None
            self.last_error = ""
            self.run_started_at = time.time()
            self.live_progress = None
            self.active_label = ""
            self.cooldown_info = ""
            self.live_viz_url = ""
            self._append_log(f"[WEB-UI] Запуск расчёта: {' '.join(cmd)}")

            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=str(REPO),
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            t = threading.Thread(target=self._monitor_process, args=(self.proc,), daemon=True)
            t.start()
            return {"ok": True, "pid": self.proc.pid}

    def _monitor_process(self, proc: subprocess.Popen) -> None:
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                self._append_log(line)
                self._parse_log_line(line)
            rc = proc.wait()
        except Exception as exc:
            rc = -1
            with self.lock:
                self.last_error = str(exc)
            self._append_log(f"[WEB-UI ERROR] {exc}")
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        with self.lock:
            if self.proc is proc:
                self.proc = None
                self.last_exit_code = rc
                if rc == 0:
                    self.run_state = "finished"
                    self.live_progress = None
                    self.cooldown_info = ""
                elif rc in (run_multi.EXIT_PAUSED, 130):
                    self.run_state = "idle"
                    self.cooldown_info = ""
                else:
                    self.run_state = "error"
                    if not self.last_error:
                        self.last_error = f"Процесс завершился с кодом {rc}"
                self.live_viz_url = ""
        self._append_log(f"[WEB-UI] Процесс завершён (код {rc}).")

    def _parse_log_line(self, line: str) -> None:
        with self.lock:
            m_url = RE_LIVE_URL.match(line)
            if m_url:
                self.live_viz_url = m_url.group(1)
                return

            m_prog = RE_PROGRESS.search(line)
            if m_prog:
                self.run_state = "running"
                self.cooldown_info = ""
                self.live_progress = {
                    "cohort_done": int(m_prog.group(1)),
                    "cohort_total": int(m_prog.group(2)),
                    "label": m_prog.group(3),
                    "avg_ms": float(m_prog.group(4)),
                    "total_ms": int(m_prog.group(5)),
                    "pct": float(m_prog.group(6)),
                    "min_ms": int(m_prog.group(7)),
                    "max_ms": int(m_prog.group(8)),
                    "active_ch": int(m_prog.group(9)),
                    "total_ch": int(m_prog.group(10)),
                    "elapsed": m_prog.group(11),
                    "speed": float(m_prog.group(12)),
                    "eta": m_prog.group(13),
                    "heap_mb": float(m_prog.group(14)),
                }
                self.active_label = m_prog.group(3)
                return

            m_start = RE_START.search(line)
            if m_start:
                self.run_state = "running"
                self.active_label = m_start.group(2).split("|")[0].strip()
                self.cooldown_info = ""
                return

            m_saved = RE_SAVED.search(line)
            if m_saved:
                self.last_saved = (
                    f"{m_saved.group(3)} ({m_saved.group(4)}): "
                    f"{m_saved.group(5)} откликов за {m_saved.group(7)}"
                )
                self.cohort_eta = m_saved.group(8)
                return

            m_ck = RE_CKPT.search(line)
            if m_ck:
                self.last_checkpoint = f"[{m_ck.group(1)}] {m_ck.group(2)}"
                return

            if "[PAUSED]" in line:
                self.run_state = "paused"
                self.cooldown_info = ""
                return
            if "[RESUMED]" in line:
                self.run_state = "running"
                self.cooldown_info = ""
                return
            if "[COOLDOWN]" in line:
                if "complete" in line.lower():
                    self.run_state = "running"
                    self.cooldown_info = ""
                else:
                    self.run_state = "cooldown"
                    self.cooldown_info = line.split("[COOLDOWN]", 1)[1].strip()
                return

    def pause_run(self) -> dict:
        with self.lock:
            if not self._is_running_unlocked():
                raise RuntimeError("Нет активного расчёта для паузы")
            out_dir = Path(self.config["out_dir"])
            pause_f = out_dir / "PAUSE"
            pause_f.write_text("paused via web ui\n", encoding="utf-8")
            if self.run_state != "paused":
                self.run_state = "pausing"
        self._append_log(f"[WEB-UI] Создан файл паузы: {pause_f} (ожидание сохранения чекпоинта и 0% CPU...)")
        return {"ok": True, "pause_file": str(pause_f)}

    def resume_run(self) -> dict:
        with self.lock:
            out_dir = Path(self.config["out_dir"])
            pause_f = out_dir / "PAUSE"
            pause_f.unlink(missing_ok=True)
            if self._is_running_unlocked():
                self.run_state = "running"
        self._append_log(f"[WEB-UI] Файл паузы удалён: {pause_f} — продолжение расчёта.")
        return {"ok": True}

    def stop_run(self) -> dict:
        with self.lock:
            if not self._is_running_unlocked():
                raise RuntimeError("Расчёт не запущен")
            out_dir = Path(self.config["out_dir"])
            ckpt_dir = out_dir / "_checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            stop_f = ckpt_dir / ".STOP"
            stop_f.write_text("stop via web ui\n", encoding="utf-8")
            # Remove PAUSE if waiting so Java sees .STOP and exits cleanly
            (out_dir / "PAUSE").unlink(missing_ok=True)
            self.run_state = "stopping"
        self._append_log(f"[WEB-UI] Запрошена безопасная остановка ({stop_f}) — запись чекпоинта и выход...")
        return {"ok": True}

    def run_import(self, *, src_dir: str, apply: bool, allow_missing_metrics: bool) -> dict:
        with self.lock:
            if self.import_busy:
                raise RuntimeError("Проверка/перенос уже выполняется")
            if apply and self._is_running_unlocked():
                raise RuntimeError("Сначала поставьте расчёт на паузу или остановите его перед переносом файлов")
            cfg = dict(self.config)
            if src_dir:
                self.config["import_src_dir"] = src_dir.strip()
                cfg["import_src_dir"] = src_dir.strip()
            if not cfg["manifest"] or not Path(cfg["manifest"]).is_file():
                raise ValueError("Файл manifest.json не найден")
            if not cfg["import_src_dir"] or not Path(cfg["import_src_dir"]).is_dir():
                raise ValueError(f"Исходная папка не найдена: {cfg['import_src_dir']}")
            if not cfg["out_dir"]:
                raise ValueError("Не указана целевая папка результатов (out_dir)")
            self.import_busy = True
            self.import_error = ""

        cmd = [
            sys.executable, str(HERE / "import_results.py"),
            "--manifest", cfg["manifest"],
            "--src-dir", cfg["import_src_dir"],
            "--dest-dir", cfg["out_dir"],
            "--require-candidate-ids",
        ]
        if cfg["graph"] and Path(cfg["graph"]).is_file():
            cmd.extend(["--graph", cfg["graph"]])
        if int(cfg.get("window_ms", 0)) > 0:
            cmd.extend(["--window-ms", str(cfg["window_ms"])])
        if apply:
            cmd.append("--apply")
            if allow_missing_metrics:
                cmd.append("--allow-missing-metrics")

        env = os.environ.copy()
        if cfg.get("temp_dir"):
            Path(cfg["temp_dir"]).mkdir(parents=True, exist_ok=True)
            env["TEMP"] = env["TMP"] = cfg["temp_dir"]

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
            if res.returncode != 0:
                err = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
                with self.lock:
                    self.import_error = err
                raise RuntimeError(err)
            report = json.loads(res.stdout)
            with self.lock:
                self.import_report = report
                self._summary_cache.clear()
            self._append_log(
                f"[WEB-UI] import_results ({'перенос' if apply else 'проверка'}): "
                f"найдено={report['found_in_source']}, перенесено={report['imported_count']}"
            )
            return report
        finally:
            with self.lock:
                self.import_busy = False

    def start_analysis(self) -> dict:
        with self.lock:
            if self.analysis_busy:
                raise RuntimeError("Групповой анализ уже выполняется")
            cfg = dict(self.config)
            if not cfg["manifest"] or not Path(cfg["manifest"]).is_file():
                raise ValueError("Файл manifest.json не найден")
            if not cfg["graph"] or not Path(cfg["graph"]).is_file():
                raise ValueError("Файл graph.bin не найден")
            if not cfg["out_dir"] or not Path(cfg["out_dir"]).is_dir():
                raise ValueError("Папка результатов ещё не создана")
            analysis_dir = Path(cfg["analysis_dir"] or (Path(cfg["out_dir"]).parent / "analysis"))
            analysis_dir.mkdir(parents=True, exist_ok=True)
            self.analysis_busy = True
            self.analysis_error = ""
            self.analysis_log = []

        cmd = [
            sys.executable, "-u", str(HERE / "analyze_groups.py"),
            "--manifest", cfg["manifest"],
            "--results-dir", cfg["out_dir"],
            "--graph", cfg["graph"],
            "--out-dir", str(analysis_dir),
        ]
        if cfg.get("coordinates") and Path(cfg["coordinates"]).is_file():
            cmd.extend(["--coordinates", cfg["coordinates"]])

        env = os.environ.copy()
        if cfg.get("temp_dir"):
            Path(cfg["temp_dir"]).mkdir(parents=True, exist_ok=True)
            env["TEMP"] = env["TMP"] = cfg["temp_dir"]

        def _worker() -> None:
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
                out_txt = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
                with self.lock:
                    self.analysis_log = [ln for ln in out_txt.splitlines() if ln.strip()][-100:]
                if res.returncode != 0:
                    with self.lock:
                        self.analysis_error = out_txt.strip() or f"Код выхода {res.returncode}"
                    return
                summary_f = analysis_dir / "group_comparison_summary.json"
                if summary_f.is_file():
                    summ = json.loads(summary_f.read_text(encoding="utf-8"))
                    with self.lock:
                        self.analysis_summary = {
                            "out_dir": str(analysis_dir),
                            "n_wt": summ.get("n_wt"),
                            "n_het": summ.get("n_het"),
                            "missing_count": len(summ.get("missing_results", [])),
                            "active_pairs_tested": summ.get("active_pairs_tested"),
                            "pairs_fisher_p_lt_0_05": summ.get("pairs_fisher_p_lt_0_05"),
                            "pairs_fisher_p_lt_0_01": summ.get("pairs_fisher_p_lt_0_01"),
                            "pairs_fdr_active_q_lt_0_05": summ.get("pairs_fdr_active_q_lt_0_05"),
                            "pairs_fdr_active_q_lt_0_10": summ.get("pairs_fdr_active_q_lt_0_10"),
                            "min_fisher_p": summ.get("min_fisher_p"),
                            "min_fdr_q_active": summ.get("min_fdr_q_active"),
                            "top10_pairs": (summ.get("top20_pairs") or [])[:10],
                        }
                self._append_log(f"[WEB-UI] Групповой анализ завершён -> {analysis_dir}")
            except Exception as exc:
                with self.lock:
                    self.analysis_error = str(exc)
            finally:
                with self.lock:
                    self.analysis_busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "analysis_dir": str(analysis_dir)}

    def start_player(self) -> dict:
        with self.lock:
            if self.player_proc is not None and self.player_proc.poll() is None and self.player_url:
                return {"ok": True, "url": self.player_url}
            if not self.live_viz_url:
                raise RuntimeError(
                    "Живая 3D-визуализация не активна. Включите галочку «Живой 3D-плеер» в настройках перед запуском расчёта."
                )
            cfg = dict(self.config)
            if not cfg["graph"] or not Path(cfg["graph"]).is_file():
                raise ValueError("Файл graph.bin не найден")
            if not cfg["coordinates"] or not Path(cfg["coordinates"]).is_file():
                raise ValueError("Файл координат chaconne-coordinates.csv не найден")
            live_url = self.live_viz_url
            self.player_error = ""

        cmd = [
            sys.executable, "-u", str(REPO / "eeg2" / "play.py"),
            "--live", live_url,
            "--graph", cfg["graph"],
            "--coordinates", cfg["coordinates"],
            "--port", "0",
            "--no-browser",
        ]
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        assert proc.stdout is not None
        first_line = proc.stdout.readline().strip()
        if not first_line.startswith("http://127.0.0.1:"):
            err = (proc.stderr.read() if proc.stderr else "") or first_line or "Не удалось запустить 3D-плеер"
            proc.terminate()
            with self.lock:
                self.player_error = err.strip()
            raise RuntimeError(err.strip())
        with self.lock:
            self.player_proc = proc
            self.player_url = first_line
        self._append_log(f"[WEB-UI] Запущен 3D-плеер: {first_line}")
        return {"ok": True, "url": first_line}

    def open_folder(self, which: str) -> dict:
        with self.lock:
            target = self.config.get("analysis_dir") if which == "analysis" else self.config.get("out_dir")
        if not target:
            raise ValueError("Папка не задана")
        p = Path(target)
        p.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(p))  # type: ignore[attr-defined]
        return {"ok": True, "path": str(p)}

    def get_status(self, since_log: int = 0) -> dict:
        _, cohort_summary = self.scan_patients()
        with self.lock:
            cfg = dict(self.config)
            running = self._is_running_unlocked()
            out_dir = Path(cfg["out_dir"]) if cfg.get("out_dir") else None
            pause_exists = bool(out_dir and (out_dir / "PAUSE").is_file())
            if self.player_proc is not None and self.player_proc.poll() is not None:
                self.player_proc = None
                self.player_url = ""

            new_logs = [
                {"seq": seq, "ts": ts, "line": ln}
                for seq, ts, ln in self._logs
                if seq > since_log
            ]
            latest_seq = self._log_seq
            paths_check = {
                "manifest": bool(cfg["manifest"] and Path(cfg["manifest"]).is_file()),
                "graph": bool(cfg["graph"] and Path(cfg["graph"]).is_file()),
                "coordinates": bool(cfg["coordinates"] and Path(cfg["coordinates"]).is_file()),
                "import_src_dir": bool(cfg["import_src_dir"] and Path(cfg["import_src_dir"]).is_dir()),
            }
            disks = {
                "out": _safe_disk_info(cfg["out_dir"]),
                "temp": _safe_disk_info(cfg["temp_dir"]),
                "system": _safe_disk_info("C:\\") if os.name == "nt" else _safe_disk_info("/"),
            }
            return {
                "running": running,
                "run_state": self.run_state,
                "pause_file_exists": pause_exists,
                "last_exit_code": self.last_exit_code,
                "last_error": self.last_error,
                "run_elapsed_sec": round(time.time() - self.run_started_at, 1) if (running and self.run_started_at) else None,
                "active_label": self.active_label,
                "live_progress": self.live_progress,
                "last_checkpoint": self.last_checkpoint,
                "last_saved": self.last_saved,
                "cohort_eta": self.cohort_eta,
                "cooldown_info": self.cooldown_info,
                "live_viz_url": self.live_viz_url,
                "player_url": self.player_url,
                "config": cfg,
                "presets": {k: v["label"] for k, v in PRESETS.items()},
                "paths_check": paths_check,
                "disks": disks,
                "cohort": cohort_summary,
                "powershell_preview": self.build_powershell_preview(cfg),
                "import_busy": self.import_busy,
                "import_report": self.import_report,
                "import_error": self.import_error,
                "analysis_busy": self.analysis_busy,
                "analysis_summary": self.analysis_summary,
                "analysis_error": self.analysis_error,
                "logs": new_logs,
                "log_seq": latest_seq,
            }

    def shutdown(self) -> None:
        with self.lock:
            if self.player_proc is not None and self.player_proc.poll() is None:
                self.player_proc.terminate()
            if self._is_running_unlocked():
                try:
                    self.stop_run()
                except Exception:
                    pass


def create_web_server(controller: StudyController, host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Web UI must bind strictly to 127.0.0.1 for local security")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code: int, mime: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            if length > 1_048_576:
                raise ValueError("Request body too large")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _check_token(self) -> bool:
            got = self.headers.get("X-Rings-Token", "")
            return secrets.compare_digest(got, controller.token)

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path in ("/", "/index.html"):
                    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
                    html = html.replace("__RINGS_SESSION_TOKEN__", controller.token)
                    self._send_bytes(200, "text/html; charset=utf-8", html.encode("utf-8"))
                    return
                if path == "/static/style.css":
                    self._send_bytes(200, "text/css; charset=utf-8", (WEB_DIR / "style.css").read_bytes())
                    return
                if path == "/static/app.js":
                    self._send_bytes(200, "application/javascript; charset=utf-8", (WEB_DIR / "app.js").read_bytes())
                    return
                if path == "/api/status":
                    since = int((qs.get("since_log") or ["0"])[0])
                    self._send_json(200, controller.get_status(since_log=since))
                    return
                if path == "/api/patients":
                    rows, summary = controller.scan_patients()
                    self._send_json(200, {"patients": rows, "cohort": summary})
                    return
                self._send_json(404, {"error": "Not found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            if not self._check_token():
                self._send_json(403, {"error": "Invalid or missing X-Rings-Token"})
                return
            path = urlsplit(self.path).path
            try:
                body = self._read_json_body()
                if path == "/api/config":
                    cfg = controller._apply_config_dict(body, persist=True)
                    self._send_json(200, {"ok": True, "config": cfg, "powershell_preview": controller.build_powershell_preview(cfg)})
                    return
                if path == "/api/start":
                    res = controller.start_run(body if body else None)
                    self._send_json(200, res)
                    return
                if path == "/api/pause":
                    self._send_json(200, controller.pause_run())
                    return
                if path == "/api/resume":
                    self._send_json(200, controller.resume_run())
                    return
                if path == "/api/stop":
                    self._send_json(200, controller.stop_run())
                    return
                if path == "/api/import/audit":
                    rep = controller.run_import(
                        src_dir=str(body.get("src_dir", "")),
                        apply=False,
                        allow_missing_metrics=False,
                    )
                    self._send_json(200, rep)
                    return
                if path == "/api/import/apply":
                    rep = controller.run_import(
                        src_dir=str(body.get("src_dir", "")),
                        apply=True,
                        allow_missing_metrics=bool(body.get("allow_missing_metrics")),
                    )
                    self._send_json(200, rep)
                    return
                if path == "/api/analyze":
                    self._send_json(200, controller.start_analysis())
                    return
                if path == "/api/player/start":
                    self._send_json(200, controller.start_player())
                    return
                if path == "/api/open-folder":
                    self._send_json(200, controller.open_folder(str(body.get("which", "out"))))
                    return
                self._send_json(404, {"error": "Unknown API endpoint"})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except RuntimeError as exc:
                self._send_json(409, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format, *args) -> None:  # noqa: A002
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="RINGS Multi-Patient Local Web Control Panel")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--graph", default=str(DEFAULT_GRAPH))
    ap.add_argument("--coordinates", default=str(DEFAULT_COORDS))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--temp-dir", default="")
    ap.add_argument("--import-src-dir", default="")
    ap.add_argument("--analysis-dir", default="")
    ap.add_argument("--config-file", type=Path, default=None, help="Optional local JSON file to persist UI settings")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    initial: dict = {}
    if args.config_file and args.config_file.is_file():
        try:
            initial.update(json.loads(args.config_file.read_text(encoding="utf-8")))
        except Exception:
            pass
    for k, v in (
        ("manifest", args.manifest),
        ("graph", args.graph),
        ("coordinates", args.coordinates),
        ("out_dir", args.out_dir),
        ("temp_dir", args.temp_dir),
        ("import_src_dir", args.import_src_dir),
        ("analysis_dir", args.analysis_dir),
    ):
        if v:
            initial[k] = v

    controller = StudyController(initial, config_file=args.config_file)
    server = create_web_server(controller, host="127.0.0.1", port=args.port)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"RINGS_WEB_UI_URL={url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
