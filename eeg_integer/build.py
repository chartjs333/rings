"""Build the CPU or CUDA library; all products stay outside tracked sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DEFAULT_BUILD_DIR = Path(os.environ.get(
    "RINGS_INTEGER_BUILD_DIR", r"D:\rings-multi-patient-study\integer_build"
    if os.name == "nt" else str(HERE.parent / ".runtime" / "integer_build")))

_MSVC_ENV_CACHE: dict[str, str] | None = None


def _get_path(env: dict[str, str]) -> str | None:
    for key, value in env.items():
        if key.upper() == "PATH":
            return value
    return None


def _windows_msvc_env(base_env: dict[str, str]) -> dict[str, str]:
    """Ensure x64 MSVC cl.exe and Windows SDK paths are available on Windows."""
    global _MSVC_ENV_CACHE
    if shutil.which("cl", path=_get_path(base_env)):
        return base_env
    if _MSVC_ENV_CACHE is not None:
        merged = dict(_MSVC_ENV_CACHE)
        for key in ("TEMP", "TMP", "TMPDIR"):
            if key in base_env:
                merged[key] = base_env[key]
        return merged
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\Common7\Tools\VsDevCmd.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\Common7\Tools\VsDevCmd.bat"),
    ]
    dev_cmd = next((p for p in candidates if p.is_file()), None)
    if dev_cmd is None:
        return base_env
    cmd_line = f'cmd.exe /d /s /c ""{dev_cmd}" -arch=x64 -host_arch=x64 >nul && set"'
    probe = subprocess.run(cmd_line, capture_output=True, text=True, check=False)
    if probe.returncode != 0:
        return base_env
    loaded: dict[str, str] = {}
    upper_to_key: dict[str, str] = {}
    for k, v in base_env.items():
        loaded[k] = v
        upper_to_key[k.upper()] = k
    for line in probe.stdout.splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            if not key:
                continue
            existing = upper_to_key.get(key.upper())
            if existing is not None and existing != key:
                del loaded[existing]
            loaded[key] = val
            upper_to_key[key.upper()] = key
    _MSVC_ENV_CACHE = dict(loaded)
    for key in ("TEMP", "TMP", "TMPDIR"):
        if key in base_env:
            loaded[key] = base_env[key]
    return loaded


def library_path(backend: str, build_dir: Path = DEFAULT_BUILD_DIR) -> Path:
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    return Path(build_dir).resolve() / (f"rings_integer_{backend}" + (".dll" if os.name == "nt" else ".so"))


def build(backend: str, build_dir: Path = DEFAULT_BUILD_DIR, *, arch: str = "sm_86",
          force: bool = False) -> Path:
    out = library_path(backend, build_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    sources = sorted((HERE / "src").glob("*"))
    signature = {"platform": sys.platform, "backend": backend, "arch": arch,
                 "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sources if p.is_file()}}
    stamp = out.with_suffix(out.suffix + ".json")
    if not force and out.is_file() and stamp.is_file():
        try:
            if json.loads(stamp.read_text()) == signature:
                return out
        except (ValueError, OSError):
            pass
    env = os.environ.copy()
    temp = out.parent / "tmp"
    temp.mkdir(exist_ok=True)
    env.update(TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp))
    if os.name == "nt":
        env = _windows_msvc_env(env)
    src = HERE / "src" / ("cpu.cpp" if backend == "cpu" else "cuda.cu")
    search_path = _get_path(env)
    if backend == "cuda":
        compiler = shutil.which("nvcc", path=search_path)
        if not compiler:
            raise RuntimeError("nvcc not found; install CUDA Toolkit or select --backend cpu")
        cmd = [compiler, "-O3", "-std=c++17", "--shared", f"-arch={arch}",
               "--fmad=false", str(src), "-o", str(out)]
        cmd += ["-Xcompiler", "/EHsc /O2"] if os.name == "nt" else ["-Xcompiler", "-fPIC,-pthread"]
    elif os.name == "nt":
        compiler = shutil.which("cl", path=search_path)
        if not compiler:
            raise RuntimeError("cl.exe not found; use eeg_integer/build.ps1 from PowerShell")
        cmd = [compiler, "/nologo", "/std:c++17", "/O2", "/EHsc", "/LD", "/openmp",
               str(src), f"/Fe:{out}", f"/Fo:{out.parent / 'cpu.obj'}"]
    else:
        compiler = shutil.which(os.environ.get("CXX", "g++"), path=search_path)
        if not compiler:
            raise RuntimeError("a C++17 compiler is required for the native CPU backend")
        cmd = [compiler, "-O3", "-std=c++17", "-fPIC", "-shared", "-pthread", "-fopenmp",
               "-Wall", "-Wextra", str(src), "-o", str(out)]
    result = subprocess.run(cmd, cwd=out.parent, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{backend} build failed ({result.returncode}):\n{result.stdout}\n{result.stderr}")
    stamp.write_text(json.dumps(signature, sort_keys=True), encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "cuda", "both"), default="cpu")
    p.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    p.add_argument("--arch", default="sm_86")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    for backend in (("cpu", "cuda") if a.backend == "both" else (a.backend,)):
        print(build(backend, a.build_dir, arch=a.arch, force=a.force), flush=True)


if __name__ == "__main__":
    main()
