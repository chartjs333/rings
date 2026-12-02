"""Independent, fail-closed temperature monitoring for the integer engine.

No simulation state or checkpoint lock is touched here.  The caller must check
``paused`` before launching each bounded batch of work.  CPU temperature is a
real external sensor reading, never an estimate from CPU utilization.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import copy
import datetime as dt
import json
import math
import os
from pathlib import Path
import stat
import threading
import time
from typing import Any, Mapping


class ThermalError(RuntimeError):
    """A configured thermal safeguard could not be established."""


class SensorError(ThermalError):
    """Temperature is unavailable, invalid, or stale."""


class NVMLError(ThermalError):
    def __init__(self, operation: str, code: int, detail: str):
        super().__init__(f"NVML {operation}: {detail} (code {code})")
        self.code = code
        self.operation = operation


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SensorError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise SensorError(f"{label} must be a finite number")
    return result


def _temperature(value: Any, label: str) -> float:
    result = _number(value, label)
    if not -50.0 <= result <= 150.0:
        raise SensorError(f"{label} is outside the supported sensor range")
    return result


def _timestamp(value: Any) -> float:
    if isinstance(value, str):
        try:
            parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise SensorError("CPU sensor timestamp is not valid ISO 8601") from exc
        if parsed.tzinfo is None:
            raise SensorError("CPU sensor ISO timestamp must include its timezone")
        return parsed.timestamp()
    return _number(value, "CPU sensor timestamp")


def read_cpu_temperature(
    path: str | os.PathLike[str], *, max_age_s: float = 5.0, now: float | None = None
) -> dict[str, float]:
    """Read a bounded numeric Celsius file or JSON {degreesC, timestamp}.

    Numeric files use their modification time. JSON timestamps are Unix seconds
    or timezone-qualified ISO 8601 strings. A timestamp over one second in the
    future is rejected. Producers should replace the file atomically.
    """
    target = Path(path)
    try:
        if not stat.S_ISREG(target.stat().st_mode):
            raise SensorError("CPU sensor path must be a regular file")
        with target.open("rb") as source:
            before = os.fstat(source.fileno())
            raw = source.read(4097)
            after = os.fstat(source.fileno())
    except OSError as exc:
        raise SensorError(f"CPU sensor file is unavailable: {exc}") from exc
    if len(raw) > 4096:
        raise SensorError("CPU sensor file exceeds 4096 bytes")
    if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
        raise SensorError("CPU sensor file changed while being read")
    try:
        text = raw.decode("utf-8").strip()
        if text.startswith("{"):
            document = json.loads(text)
            degrees = _temperature(document["degreesC"], "CPU temperature")
            observed = _timestamp(document["timestamp"])
        else:
            degrees = _temperature(float(text), "CPU temperature")
            observed = after.st_mtime
    except (UnicodeError, ValueError, KeyError, TypeError) as exc:
        raise SensorError(f"CPU sensor file is invalid: {exc}") from exc
    wall_now = time.time() if now is None else now
    age = wall_now - observed
    if age < -1.0:
        raise SensorError("CPU sensor timestamp is in the future")
    if age > max_age_s:
        raise SensorError(f"CPU sensor reading is stale ({age:.1f} seconds old)")
    return {"temperature_c": degrees, "timestamp": observed, "age_s": max(0.0, age)}


class NVMLProvider:
    """Small stdlib-only NVML wrapper; unsupported controls are never bypassed."""

    def __init__(self, gpu_index: int = 0, *, library: Any = None):
        if not isinstance(gpu_index, int) or isinstance(gpu_index, bool) or gpu_index < 0:
            raise ValueError("gpu_index must be a nonnegative integer")
        self._lib = library if library is not None else self._load_library()
        self._initialized = False
        self._handle = ctypes.c_void_p()
        self._error_string = self._function("nvmlErrorString", [ctypes.c_int], ctypes.c_char_p)
        self._shutdown = self._function("nvmlShutdown", [])
        initializer = self._function(("nvmlInit_v2", "nvmlInit"), [])
        self._get_handle = self._function(
            ("nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex"),
            [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)],
        )
        self._get_temperature = self._function(
            "nvmlDeviceGetTemperature",
            [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)],
        )
        self._get_power = self._function(
            "nvmlDeviceGetPowerUsage", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)], optional=True
        )
        self._get_limit = self._function(
            "nvmlDeviceGetPowerManagementLimit",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)], optional=True,
        )
        self._get_constraints = self._function(
            "nvmlDeviceGetPowerManagementLimitConstraints",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)],
            optional=True,
        )
        self._set_limit = self._function(
            "nvmlDeviceSetPowerManagementLimit", [ctypes.c_void_p, ctypes.c_uint], optional=True
        )
        self._check(initializer(), "initialize")
        self._initialized = True
        try:
            self._check(self._get_handle(gpu_index, ctypes.byref(self._handle)), "select device")
        except BaseException:
            try:
                self.close()
            except NVMLError:
                pass
            raise

    @staticmethod
    def _load_library() -> Any:
        if os.name == "nt":
            candidates = [str(Path(os.environ.get("WINDIR", "C:\\Windows")) / "System32" / "nvml.dll")]
        else:
            candidates = [ctypes.util.find_library("nvidia-ml"), "libnvidia-ml.so.1"]
        failures = []
        for candidate in dict.fromkeys(c for c in candidates if c):
            try:
                return ctypes.CDLL(candidate)
            except OSError as exc:
                failures.append(str(exc))
        raise ThermalError("NVIDIA NVML is unavailable: " + "; ".join(failures))

    def _function(self, names: Any, arguments: list[Any], result: Any = ctypes.c_int, *, optional: bool = False) -> Any:
        if isinstance(names, str):
            names = (names,)
        for name in names:
            function = getattr(self._lib, name, None)
            if function is not None:
                function.argtypes = arguments
                function.restype = result
                return function
        if optional:
            return None
        raise ThermalError(f"NVML function is unavailable: {names[0]}")

    def _check(self, code: int, operation: str) -> None:
        if code:
            detail = self._error_string(code)
            text = detail.decode("utf-8", "replace") if detail else "unknown NVML error"
            raise NVMLError(operation, int(code), text)

    def _optional_power(self, function: Any, label: str, errors: dict[str, str]) -> float | None:
        if function is None:
            errors[label] = "not supported"
            return None
        value = ctypes.c_uint()
        try:
            self._check(function(self._handle, ctypes.byref(value)), label)
        except NVMLError as exc:
            errors[label] = str(exc)
            return None
        return value.value / 1000.0

    def read(self) -> dict[str, Any]:
        if not self._initialized:
            raise ThermalError("NVML provider is closed")
        temperature = ctypes.c_uint()
        self._check(self._get_temperature(self._handle, 0, ctypes.byref(temperature)), "read temperature")
        errors: dict[str, str] = {}
        return {
            "temperature_c": _temperature(temperature.value, "GPU temperature"),
            "power_w": self._optional_power(self._get_power, "read power", errors),
            "power_limit_w": self._optional_power(self._get_limit, "read power limit", errors),
            "power_query_errors": errors,
        }

    def set_power_limit(self, watts: float) -> None:
        if not self._initialized:
            raise ThermalError("NVML provider is closed")
        requested = _number(watts, "GPU power limit")
        if requested <= 0.0:
            raise ValueError("GPU power limit must be positive")
        milliwatts = round(requested * 1000.0)
        if not 0 < milliwatts <= 0xFFFFFFFF:
            raise ValueError("GPU power limit is outside NVML's range")
        if self._get_constraints is None or self._set_limit is None:
            raise ThermalError("GPU power limiting is not supported by this NVML driver")
        minimum, maximum = ctypes.c_uint(), ctypes.c_uint()
        self._check(
            self._get_constraints(self._handle, ctypes.byref(minimum), ctypes.byref(maximum)),
            "read supported power limits",
        )
        if not minimum.value <= milliwatts <= maximum.value:
            raise ThermalError(
                f"GPU power limit {requested:g} W is outside supported range "
                f"{minimum.value / 1000:g}–{maximum.value / 1000:g} W"
            )
        self._check(self._set_limit(self._handle, milliwatts), "set power limit")
        if self._get_limit is None:
            raise ThermalError("GPU power limit was set but its readback is unavailable")
        actual = ctypes.c_uint()
        self._check(self._get_limit(self._handle, ctypes.byref(actual)), "verify power limit")
        if actual.value != milliwatts:
            raise ThermalError("GPU power limit readback differs from the requested value")

    def close(self) -> None:
        if self._initialized:
            self._initialized = False
            self._check(self._shutdown(), "shutdown")


class ThermalWatchdog:
    """Poll temperature in a daemon and expose a fast, thread-safe pause gate.

    An injected GPU provider must implement ``read()``, ``set_power_limit(w)``
    (when requested), and ``close()``. ``read`` returns a mapping with Celsius
    ``temperature_c`` and optional power metadata. The watchdog owns its provider
    until close. Initialization/control errors remain visible in ``status`` and
    keep the pause gate closed; transient sensor errors are retried.
    """

    def __init__(
        self, gpu_index: int | None = 0, cpu_temp_file: str | os.PathLike[str] | None = None,
        require_cpu: bool = True, gpu_pause: float = 76.0, gpu_resume: float = 68.0,
        cpu_pause: float = 88.0, cpu_resume: float = 76.0,
        power_limit_w: float | None = None, *, poll_interval: float = 0.5,
        sensor_max_age_s: float = 5.0, provider: Any = None,
    ):
        for label, stop, resume in (("GPU", gpu_pause, gpu_resume), ("CPU", cpu_pause, cpu_resume)):
            if not -50 <= _number(resume, label + " resume") < _number(stop, label + " pause") <= 150:
                raise ValueError(f"{label} resume temperature must be below its pause temperature")
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be finite and positive")
        if not math.isfinite(sensor_max_age_s) or sensor_max_age_s <= 0:
            raise ValueError("sensor_max_age_s must be finite and positive")
        if gpu_index is not None and (isinstance(gpu_index, bool) or not isinstance(gpu_index, int) or gpu_index < 0):
            raise ValueError("gpu_index must be a nonnegative integer or None")
        if power_limit_w is not None:
            if gpu_index is None or _number(power_limit_w, "GPU power limit") <= 0:
                raise ValueError("a positive GPU power limit requires an enabled GPU sensor")
        self.gpu_index = gpu_index
        self.cpu_temp_file = Path(cpu_temp_file) if cpu_temp_file is not None else None
        self.require_cpu = require_cpu
        self.gpu_pause, self.gpu_resume = float(gpu_pause), float(gpu_resume)
        self.cpu_pause, self.cpu_resume = float(cpu_pause), float(cpu_resume)
        self.power_limit_w = power_limit_w
        self.poll_interval, self.sensor_max_age_s = poll_interval, sensor_max_age_s
        self.pause_event = threading.Event()
        self.pause_event.set()
        self.ready_event = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._provider = provider
        self._gpu_hot = self._cpu_hot = False
        self._last_sample_mono: float | None = None
        self._state: dict[str, Any] = {
            "running": False, "paused": True, "reason": "Temperature watchdog has not started",
            "error": None, "gpu": None, "cpu": None, "sample_time": None,
            "gpu_index": gpu_index, "require_cpu": require_cpu,
            "power_limit_requested_w": power_limit_w,
        }

    def start(self) -> ThermalWatchdog:
        with self._lock:
            if self._closed:
                raise ThermalError("Temperature watchdog is closed")
            if self._thread is not None:
                return self
            self._state.update(running=True, reason="Waiting for valid temperature readings")
            self._thread = threading.Thread(target=self._run, name="rings-thermal", daemon=True)
            self._thread.start()
        return self

    def _pause_now(self, message: str, *, error: bool = False) -> None:
        self.pause_event.set()
        with self._lock:
            self._state.update(paused=True, reason=message)
            if error:
                self._state["error"] = message

    def _fail(self, message: str) -> None:
        self._pause_now(message, error=True)

    @staticmethod
    def _hot(value: float, was_hot: bool, pause: float, resume: float) -> bool:
        return value > resume if was_hot else value >= pause

    def _poll(self) -> None:
        gpu: Mapping[str, Any] | None = None
        cpu: dict[str, float] | None = None
        errors: list[str] = []
        if self.gpu_index is not None:
            try:
                gpu = dict(self._provider.read())
                temperature = _temperature(gpu["temperature_c"], "GPU temperature")
                self._gpu_hot = self._hot(temperature, self._gpu_hot, self.gpu_pause, self.gpu_resume)
                if self._gpu_hot:
                    # Do not postpone the gate until a second sensor/file read.
                    self._pause_now(f"GPU cooling: wait for temperature <= {self.gpu_resume:g} C")
            except Exception as exc:
                message = f"GPU sensor unavailable: {exc}"
                errors.append(message)
                self._fail(message)
        if self.cpu_temp_file is not None:
            try:
                cpu = read_cpu_temperature(self.cpu_temp_file, max_age_s=self.sensor_max_age_s)
                self._cpu_hot = self._hot(cpu["temperature_c"], self._cpu_hot, self.cpu_pause, self.cpu_resume)
                if self._cpu_hot:
                    self._pause_now(f"CPU cooling: wait for temperature <= {self.cpu_resume:g} C")
            except Exception as exc:
                errors.append(str(exc))
                self._fail(str(exc))
        elif self.require_cpu:
            errors.append("CPU temperature sensor is required; supply --cpu-temp-file")
            self.pause_event.set()
        reasons = list(errors)
        if self._gpu_hot:
            reasons.append(f"GPU cooling: wait for temperature <= {self.gpu_resume:g} C")
        if self._cpu_hot:
            reasons.append(f"CPU cooling: wait for temperature <= {self.cpu_resume:g} C")
        with self._lock:
            self._last_sample_mono = time.monotonic()
            paused = bool(reasons) or self._stop.is_set()
            self._state.update(
                gpu=gpu, cpu=cpu, sample_time=time.time(), paused=paused,
                reason="; ".join(reasons) if reasons else ("Temperature watchdog is closed" if paused else "Temperatures permit computation"),
                error="; ".join(errors) if errors else None,
            )
            if paused:
                self.pause_event.set()
            else:
                self.pause_event.clear()

    def _run(self) -> None:
        try:
            if self.gpu_index is not None:
                if self._provider is None:
                    self._provider = NVMLProvider(self.gpu_index)
                if self.power_limit_w is not None:
                    self._provider.set_power_limit(self.power_limit_w)
            while not self._stop.is_set():
                self._poll()
                self.ready_event.set()
                self._stop.wait(self.poll_interval)
        except Exception as exc:
            self._fail(f"Temperature watchdog initialization failed: {exc}")
        finally:
            self.pause_event.set()
            # Publish termination before potentially slow provider cleanup, so
            # an initialization/control failure cannot masquerade as recoverable
            # sensor polling while the runner waits for cooling.
            with self._lock:
                self._state.update(running=False, paused=True)
            self.ready_event.set()
            if self.gpu_index is not None and self._provider is not None:
                try:
                    self._provider.close()
                except Exception as exc:
                    self._fail(f"Temperature watchdog shutdown failed: {exc}")
            with self._lock:
                self._state.update(running=False, paused=True)
                if self._state["error"] is None:
                    self._state["reason"] = "Temperature watchdog is closed"

    def _expire_cached_sample(self) -> None:
        with self._lock:
            if self._state["running"] and self._last_sample_mono is not None:
                if time.monotonic() - self._last_sample_mono > self.sensor_max_age_s:
                    message = "Temperature polling is stale; computation is paused"
                    self._state.update(paused=True, reason=message, error=message)
                    self.pause_event.set()

    @property
    def paused(self) -> bool:
        self._expire_cached_sample()
        return self.pause_event.is_set()

    @property
    def reason(self) -> str:
        self._expire_cached_sample()
        with self._lock:
            return str(self._state["reason"])

    @property
    def status(self) -> dict[str, Any]:
        self._expire_cached_sample()
        with self._lock:
            return copy.deepcopy(self._state)

    def close(self) -> None:
        self._stop.set()
        self.pause_event.set()
        with self._lock:
            self._closed = True
            worker = self._thread
            self._state["paused"] = True
            if self._state["error"] is None:
                self._state["reason"] = "Temperature watchdog is closed"
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2.0)
            if worker.is_alive():
                self._fail("Temperature provider did not stop; computation remains paused")

    def __enter__(self) -> ThermalWatchdog:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.close()
