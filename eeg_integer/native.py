"""Typed ctypes interface shared by the CPU and CUDA implementations (v1 int32 and v2 int64)."""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path

import numpy as np

from .build import DEFAULT_BUILD_DIR, build
from .graph import Graph
from .profile import FIELD_NAMES, FIELD32_NAMES_V2, FIELD64_NAMES_V2, Profile


class NativeError(RuntimeError):
    def __init__(self, status: int, message: str, completed_steps: int = 0):
        super().__init__(f"native status {status}: {message}")
        self.status = status
        self.completed_steps = completed_steps


class CProfile(ct.Structure):
    _fields_ = [(name, ct.c_int32) for name in (
        "version", "amp_frac_bits", "weight_frac_bits", "threshold_num", "threshold_den",
        "minimum", "warmup_ms")]


I32P = ct.POINTER(ct.c_int32)
I64P = ct.POINTER(ct.c_int64)
U8P = ct.POINTER(ct.c_uint8)


class Engine:
    def __init__(self, graph: Graph, profile: Profile = Profile(), *, patients: int = 1,
                 channels: int = 28, backend: str = "cpu", threads: int = 4,
                 build_dir: Path = DEFAULT_BUILD_DIR, library: Path | None = None):
        if backend == "gpu":
            backend = "cuda"
        if backend not in ("cpu", "cuda"):
            raise ValueError("backend must be cpu or cuda")
        if (any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
                for x in (patients, channels, threads))
                or not 1 <= patients <= 32 or not 1 <= channels <= 32):
            raise ValueError("patients and channels must be 1..32")
        if not 1 <= threads <= 1024:
            raise ValueError("threads must be 1..1024")
        graph.validate()
        expected_w_dtype = np.dtype("<i8") if profile.is_v2 else np.dtype("<i4")
        if graph.weights.dtype != expected_w_dtype:
            raise ValueError(f"graph weight dtype {graph.weights.dtype} disagrees with profile v{profile.version}")
        path = library or build(backend, build_dir)
        self._dll_dir = None
        if os.name == "nt" and backend == "cuda" and os.environ.get("CUDA_PATH"):
            cuda_bin = Path(os.environ["CUDA_PATH"]) / "bin"
            if cuda_bin.is_dir():
                self._dll_dir = os.add_dll_directory(str(cuda_bin))
        self.lib = lib = ct.CDLL(str(Path(path).resolve()))
        lib.ri_abi_version.restype = ct.c_int32
        lib.ri_backend.restype = ct.c_char_p
        lib.ri_last_error.restype = ct.c_char_p
        # v1 signatures
        lib.ri_create.argtypes = [ct.c_int32, ct.c_int64, I64P, I32P, I32P, ct.c_int32,
                                  ct.c_int32, ct.c_int32, ct.POINTER(CProfile), ct.POINTER(ct.c_void_p)]
        lib.ri_run.argtypes = [ct.c_void_p, ct.c_int32, I32P, U8P, ct.POINTER(ct.c_int32)]
        for name in ("ri_export_patient", "ri_export_patient_cf", "ri_import_patient"):
            getattr(lib, name).argtypes = [ct.c_void_p, ct.c_int32, I64P, I32P, ct.c_int64]
        # v2 signatures
        lib.ri_create_v2.argtypes = [ct.c_int32, ct.c_int64, I64P, I32P, I64P, ct.c_int32,
                                     ct.c_int32, ct.c_int32, ct.POINTER(CProfile), ct.POINTER(ct.c_void_p)]
        lib.ri_run_v2.argtypes = [ct.c_void_p, ct.c_int32, I64P, U8P, ct.POINTER(ct.c_int32)]
        for name in ("ri_export_patient_v2", "ri_export_patient_cf_v2", "ri_import_patient_v2"):
            getattr(lib, name).argtypes = [ct.c_void_p, ct.c_int32, I64P, I64P, ct.c_int64, I32P, ct.c_int64]
        lib.ri_destroy.argtypes = [ct.c_void_p]
        lib.ri_set_threads.argtypes = [ct.c_void_p, ct.c_int32]
        lib.ri_round_even.argtypes = [ct.c_int64, ct.c_int64, I64P]
        if lib.ri_abi_version() != 1 or lib.ri_backend().decode() != backend:
            raise RuntimeError("native ABI/backend mismatch")
        self.nodes, self.channels, self.patients = graph.nodes, channels, patients
        self.profile, self.backend = profile, backend
        f = profile.threshold_fraction
        c_profile = CProfile(profile.version, profile.amp_frac_bits, profile.weight_frac_bits,
                             f.numerator, f.denominator, profile.minimum, profile.warmup_ms)
        self.handle = ct.c_void_p()
        if profile.is_v2:
            self._check(lib.ri_create_v2(graph.nodes, graph.edges, graph.row.ctypes.data_as(I64P),
                        graph.pre.ctypes.data_as(I32P), graph.weights.ctypes.data_as(I64P),
                        graph.stimulus, patients, channels, ct.byref(c_profile), ct.byref(self.handle)))
        else:
            self._check(lib.ri_create(graph.nodes, graph.edges, graph.row.ctypes.data_as(I64P),
                        graph.pre.ctypes.data_as(I32P), graph.weights.ctypes.data_as(I32P),
                        graph.stimulus, patients, channels, ct.byref(c_profile), ct.byref(self.handle)))
        try:
            self._check(lib.ri_set_threads(self.handle, threads))
        except BaseException:
            self.close()
            raise

    def _check(self, code: int, completed: int = 0) -> None:
        if code:
            msg = self.lib.ri_last_error()
            raise NativeError(code, msg.decode("utf-8", errors="replace") if msg else "unknown", completed)

    def run(self, drive: np.ndarray, enabled: np.ndarray | None = None) -> int:
        self._open()
        arr = np.asarray(drive)
        expected_dtype = np.dtype("<i8") if self.profile.is_v2 else np.dtype("<i4")
        if arr.dtype != expected_dtype or arr.ndim != 3 or arr.shape[1:] != (self.patients, self.channels):
            label = "int64" if self.profile.is_v2 else "int32"
            raise ValueError(f"drive must be {label} [steps,patients,channels]")
        if not 1 <= len(arr) <= (1 << 31) - 1:
            raise ValueError("invalid chunk length")
        arr = np.ascontiguousarray(arr)
        if enabled is None:
            mask = np.ones((self.patients, self.channels), dtype=np.uint8)
        else:
            mask = np.asarray(enabled)
            if mask.shape != (self.patients, self.channels) or not np.isin(mask, [0, 1]).all():
                raise ValueError("enabled must be a binary [patients,channels] mask")
            mask = np.ascontiguousarray(mask, dtype=np.uint8)
        completed = ct.c_int32()
        if self.profile.is_v2:
            code = self.lib.ri_run_v2(self.handle, len(arr), arr.ctypes.data_as(I64P),
                                      mask.ctypes.data_as(U8P), ct.byref(completed))
        else:
            code = self.lib.ri_run(self.handle, len(arr), arr.ctypes.data_as(I32P),
                                   mask.ctypes.data_as(U8P), ct.byref(completed))
        self._check(code, completed.value)
        return completed.value

    def export_patient(self, patient: int):
        """Export [nodes, channels] native state: (ticks, state) for v1 or (ticks, state64, state32) for v2."""
        self._open()
        self._patient(patient)
        ticks = np.empty(self.channels, dtype="<i8")
        if self.profile.is_v2:
            state64 = np.empty((3, self.nodes, self.channels), dtype="<i8")
            state32 = np.empty((4, self.nodes, self.channels), dtype="<i4")
            self._check(self.lib.ri_export_patient_v2(
                self.handle, patient, ticks.ctypes.data_as(I64P),
                state64.ctypes.data_as(I64P), state64.size,
                state32.ctypes.data_as(I32P), state32.size))
            return ticks, state64, state32
        state = np.empty((7, self.nodes, self.channels), dtype="<i4")
        self._check(self.lib.ri_export_patient(self.handle, patient, ticks.ctypes.data_as(I64P),
                                               state.ctypes.data_as(I32P), state.size))
        return ticks, state

    def export_patient_fields(self, patient: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Fast channel-first export directly into owned [channels, nodes] field arrays (zero Python transpose)."""
        self._open()
        self._patient(patient)
        ticks = np.empty(self.channels, dtype="<i8")
        if self.profile.is_v2:
            state64 = np.empty((3, self.channels, self.nodes), dtype="<i8")
            state32 = np.empty((4, self.channels, self.nodes), dtype="<i4")
            self._check(self.lib.ri_export_patient_cf_v2(
                self.handle, patient, ticks.ctypes.data_as(I64P),
                state64.ctypes.data_as(I64P), state64.size,
                state32.ctypes.data_as(I32P), state32.size))
            fields = {name: state64[i] for i, name in enumerate(FIELD64_NAMES_V2)}
            for i, name in enumerate(FIELD32_NAMES_V2):
                fields[name] = state32[i]
            return ticks, fields
        state = np.empty((7, self.channels, self.nodes), dtype="<i4")
        self._check(self.lib.ri_export_patient_cf(self.handle, patient, ticks.ctypes.data_as(I64P),
                                                  state.ctypes.data_as(I32P), state.size))
        fields = {name: state[i] for i, name in enumerate(FIELD_NAMES)}
        return ticks, fields

    def import_patient(self, patient: int, ticks: np.ndarray, state: np.ndarray,
                       state32: np.ndarray | None = None) -> None:
        self._open()
        self._patient(patient)
        ticks = np.asarray(ticks)
        if ticks.dtype != np.dtype("<i8") or ticks.shape != (self.channels,):
            raise ValueError("ticks must be int64[channels]")
        ticks = np.ascontiguousarray(ticks)
        if self.profile.is_v2:
            if state32 is None:
                raise ValueError("v2 import_patient requires both state64 and state32")
            s64, s32 = np.asarray(state), np.asarray(state32)
            if s64.dtype != np.dtype("<i8") or s64.shape != (3, self.nodes, self.channels):
                raise ValueError("state64 must be int64[3,nodes,channels]")
            if s32.dtype != np.dtype("<i4") or s32.shape != (4, self.nodes, self.channels):
                raise ValueError("state32 must be int32[4,nodes,channels]")
            s64, s32 = np.ascontiguousarray(s64), np.ascontiguousarray(s32)
            self._check(self.lib.ri_import_patient_v2(
                self.handle, patient, ticks.ctypes.data_as(I64P),
                s64.ctypes.data_as(I64P), s64.size,
                s32.ctypes.data_as(I32P), s32.size))
            return
        state = np.asarray(state)
        if state.dtype != np.dtype("<i4") or state.shape != (7, self.nodes, self.channels):
            raise ValueError("state must be int32[7,nodes,channels]")
        state = np.ascontiguousarray(state)
        self._check(self.lib.ri_import_patient(self.handle, patient, ticks.ctypes.data_as(I64P),
                                               state.ctypes.data_as(I32P), state.size))

    def import_patient_fields(self, patient: int, ticks: np.ndarray, fields: dict[str, np.ndarray]) -> None:
        if self.profile.is_v2:
            s64 = np.ascontiguousarray(np.stack([fields[n].T for n in FIELD64_NAMES_V2]), dtype="<i8")
            s32 = np.ascontiguousarray(np.stack([fields[n].T for n in FIELD32_NAMES_V2]), dtype="<i4")
            self.import_patient(patient, ticks, s64, s32)
        else:
            state = np.ascontiguousarray(np.stack([fields[n].T for n in FIELD_NAMES]), dtype="<i4")
            self.import_patient(patient, ticks, state)

    def _open(self) -> None:
        if not self.handle.value:
            raise RuntimeError("engine is closed")

    def _patient(self, patient: int) -> None:
        if (isinstance(patient, (bool, np.bool_)) or not isinstance(patient, (int, np.integer))
                or not 0 <= patient < self.patients):
            raise ValueError("patient index out of range")

    def close(self) -> None:
        if getattr(self, "handle", None) and self.handle.value:
            self.lib.ri_destroy(self.handle)
            self.handle = ct.c_void_p()
        if getattr(self, "_dll_dir", None) is not None:
            self._dll_dir.close()
            self._dll_dir = None

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
