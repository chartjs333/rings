"""Thermal safeguards exercised without loading NVML or reading real sensors."""

import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from eeg_integer import thermal
from eeg_integer.thermal import NVMLError, NVMLProvider, SensorError, ThermalWatchdog, read_cpu_temperature


class FakeProvider:
    def __init__(self, temperature=60.0):
        self.temperature = temperature
        self.error = None
        self.power_error = None
        self.limit = None
        self.closed = False
        self.block = None

    def read(self):
        if self.block is not None:
            self.block.wait(1.0)
        if self.error is not None:
            raise self.error
        return {"temperature_c": self.temperature, "power_limit_w": self.limit}

    def set_power_limit(self, watts):
        if self.power_error is not None:
            raise self.power_error
        self.limit = watts

    def close(self):
        self.closed = True


def await_condition(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("background watchdog did not reach expected state")


class ThermalTests(unittest.TestCase):
    def test_numeric_and_timestamped_cpu_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cpu.txt"
            path.write_text("71.25", encoding="utf-8")
            self.assertEqual(read_cpu_temperature(path)["temperature_c"], 71.25)
            stamp = time.time()
            path.write_text(json.dumps({"degreesC": 73, "timestamp": stamp}), encoding="utf-8")
            self.assertEqual(read_cpu_temperature(path, now=stamp + 1)["temperature_c"], 73.0)
            with self.assertRaisesRegex(SensorError, "stale"):
                read_cpu_temperature(path, now=stamp + 6)
            with self.assertRaisesRegex(SensorError, "future"):
                read_cpu_temperature(path, now=stamp - 10)

    def test_invalid_missing_and_stale_cpu_files_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cpu.txt"
            with self.assertRaises(SensorError):
                read_cpu_temperature(path)
            for payload in ("nan", "inf", "", "nonsense", '{"degreesC":true,"timestamp":0}', "0" * 4097):
                path.write_text(payload, encoding="utf-8")
                with self.subTest(payload=payload[:40]), self.assertRaises(SensorError):
                    read_cpu_temperature(path)
            path.write_text("55", encoding="utf-8")
            stamp = time.time() - 30
            os.utime(path, (stamp, stamp))
            with self.assertRaisesRegex(SensorError, "stale"):
                read_cpu_temperature(path)

    def test_gpu_hysteresis_and_shutdown(self):
        provider = FakeProvider()
        watchdog = ThermalWatchdog(provider=provider, require_cpu=False, poll_interval=0.01)
        self.assertTrue(watchdog.paused)
        watchdog.start()
        self.addCleanup(watchdog.close)
        self.assertTrue(watchdog.ready_event.wait(1))
        self.assertFalse(watchdog.paused)
        provider.temperature = 76
        await_condition(lambda: watchdog.paused)
        provider.temperature = 72
        await_condition(lambda: watchdog.status["gpu"]["temperature_c"] == 72)
        self.assertTrue(watchdog.paused)
        provider.temperature = 68
        await_condition(lambda: not watchdog.paused)
        watchdog.close()
        self.assertTrue(provider.closed)
        self.assertTrue(watchdog.paused)
        self.assertFalse(watchdog.status["running"])

    def test_gpu_error_cannot_release_an_existing_hot_latch(self):
        provider = FakeProvider(80)
        with ThermalWatchdog(provider=provider, require_cpu=False, poll_interval=0.01) as watchdog:
            self.assertTrue(watchdog.ready_event.wait(1))
            self.assertTrue(watchdog.paused)
            provider.error = RuntimeError("temperature sensor lost")
            await_condition(lambda: watchdog.status["error"] is not None)
            provider.temperature = 70
            provider.error = None
            await_condition(lambda: watchdog.status["error"] is None)
            self.assertTrue(watchdog.paused)
            provider.temperature = 67
            await_condition(lambda: not watchdog.paused)

    def test_both_sensors_must_be_valid_and_cool(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cpu.txt"
            path.write_text("90", encoding="utf-8")
            provider = FakeProvider(80)
            with ThermalWatchdog(provider=provider, cpu_temp_file=path, poll_interval=0.01) as watchdog:
                self.assertTrue(watchdog.ready_event.wait(1))
                self.assertTrue(watchdog.paused)
                provider.temperature = 60
                path.write_text("80", encoding="utf-8")
                await_condition(lambda: watchdog.status["cpu"] is not None and watchdog.status["cpu"]["temperature_c"] == 80)
                self.assertTrue(watchdog.paused)
                path.write_text("76", encoding="utf-8")
                await_condition(lambda: not watchdog.paused)
                path.unlink()
                await_condition(lambda: watchdog.paused)
                self.assertIn("CPU sensor", watchdog.reason)

    def test_missing_required_cpu_sensor_pauses(self):
        with ThermalWatchdog(gpu_index=None, require_cpu=True, poll_interval=0.01) as watchdog:
            self.assertTrue(watchdog.ready_event.wait(1))
            self.assertTrue(watchdog.paused)
            self.assertIn("--cpu-temp-file", watchdog.reason)

    def test_explicit_cpu_only_no_sensor_mode_is_available(self):
        with ThermalWatchdog(gpu_index=None, require_cpu=False, poll_interval=0.01) as watchdog:
            self.assertTrue(watchdog.ready_event.wait(1))
            self.assertFalse(watchdog.paused)

    def test_requested_power_limit_error_remains_paused(self):
        provider = FakeProvider()
        provider.power_error = NVMLError("set power limit", 4, "Insufficient Permissions")
        with ThermalWatchdog(provider=provider, require_cpu=False, power_limit_w=90) as watchdog:
            self.assertTrue(watchdog.ready_event.wait(1))
            self.assertTrue(watchdog.paused)
            self.assertIn("Insufficient Permissions", watchdog.status["error"])
        self.assertTrue(provider.closed)

    def test_successful_power_limit_is_set_before_computing(self):
        provider = FakeProvider()
        with ThermalWatchdog(provider=provider, require_cpu=False, power_limit_w=90) as watchdog:
            self.assertTrue(watchdog.ready_event.wait(1))
            self.assertFalse(watchdog.paused)
            self.assertEqual(provider.limit, 90)

    def test_setup_failure_is_visible_before_provider_shutdown_finishes(self):
        release = threading.Event()

        class ClosingProvider(FakeProvider):
            def close(self):
                release.wait(1.0)
                super().close()

        provider = ClosingProvider()
        provider.power_error = RuntimeError("power control unsupported")
        watchdog = ThermalWatchdog(provider=provider, require_cpu=False, power_limit_w=90).start()
        try:
            self.assertTrue(watchdog.ready_event.wait(0.5))
            self.assertFalse(watchdog.status["running"])
            self.assertIn("unsupported", watchdog.status["error"])
            self.assertTrue(watchdog.paused)
        finally:
            release.set()
            watchdog.close()

    def test_pause_read_does_not_wait_for_a_blocked_provider(self):
        provider = FakeProvider()
        watchdog = ThermalWatchdog(provider=provider, require_cpu=False, poll_interval=0.01, sensor_max_age_s=0.05)
        watchdog.start()
        self.addCleanup(watchdog.close)
        self.assertTrue(watchdog.ready_event.wait(1))
        provider.block = threading.Event()
        await_condition(lambda: watchdog.paused)
        self.assertIn("stale", watchdog.reason)
        began = time.monotonic()
        self.assertTrue(watchdog.paused)
        self.assertLess(time.monotonic() - began, 0.1)
        provider.block.set()

    def test_hot_gpu_pauses_before_a_second_sensor_finishes_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cpu.txt"
            path.write_text("60", encoding="utf-8")
            provider = FakeProvider()
            entered, release = threading.Event(), threading.Event()
            original_reader = read_cpu_temperature

            def blocked_reader(*args, **kwargs):
                entered.set()
                release.wait(1.0)
                return original_reader(*args, **kwargs)

            with ThermalWatchdog(provider=provider, cpu_temp_file=path, poll_interval=0.01) as watchdog:
                self.assertTrue(watchdog.ready_event.wait(1))
                self.assertFalse(watchdog.paused)
                provider.temperature = 80
                with patch.object(thermal, "read_cpu_temperature", side_effect=blocked_reader):
                    try:
                        self.assertTrue(entered.wait(1))
                        self.assertTrue(watchdog.paused)
                        self.assertIn("GPU cooling", watchdog.reason)
                    finally:
                        release.set()


class Function:
    def __init__(self, callback):
        self.callback = callback

    def __call__(self, *args):
        return self.callback(*args)


class FakeNVML:
    def __init__(self, set_error=0, temperature_error=0):
        self.set_error = set_error
        self.temperature_error = temperature_error
        self.limit = 100000
        self.shutdowns = 0
        self.nvmlErrorString = Function(lambda code: {3: b"Not Supported", 4: b"Insufficient Permissions"}.get(code, b"Unknown"))
        self.nvmlInit_v2 = Function(lambda: 0)
        self.nvmlShutdown = Function(self.shutdown)
        self.nvmlDeviceGetHandleByIndex_v2 = Function(lambda index, handle: self.write(handle, 42))
        self.nvmlDeviceGetTemperature = Function(lambda handle, sensor, out: self.temperature_error or self.write(out, 65))
        self.nvmlDeviceGetPowerUsage = Function(lambda handle, out: 3)
        self.nvmlDeviceGetPowerManagementLimit = Function(lambda handle, out: self.write(out, self.limit))
        self.nvmlDeviceGetPowerManagementLimitConstraints = Function(self.constraints)
        self.nvmlDeviceSetPowerManagementLimit = Function(self.set_limit)

    @staticmethod
    def write(pointer, value):
        pointer._obj.value = value
        return 0

    def shutdown(self):
        self.shutdowns += 1
        return 0

    def constraints(self, handle, minimum, maximum):
        self.write(minimum, 60000)
        self.write(maximum, 140000)
        return 0

    def set_limit(self, handle, value):
        if not self.set_error:
            self.limit = value
        return self.set_error


class NVMLTests(unittest.TestCase):
    def test_supported_power_limits_and_optional_power_query(self):
        library = FakeNVML()
        provider = NVMLProvider(library=library)
        self.addCleanup(provider.close)
        self.assertEqual(provider.read()["temperature_c"], 65)
        self.assertIsNone(provider.read()["power_w"])
        provider.set_power_limit(90)
        self.assertEqual(provider.read()["power_limit_w"], 90)
        with self.assertRaisesRegex(RuntimeError, "outside supported"):
            provider.set_power_limit(200)
        provider.close()
        provider.close()
        self.assertEqual(library.shutdowns, 1)

    def test_permissions_and_temperature_failures_propagate(self):
        library = FakeNVML(set_error=4)
        provider = NVMLProvider(library=library)
        self.addCleanup(provider.close)
        with self.assertRaises(NVMLError) as caught:
            provider.set_power_limit(90)
        self.assertEqual(caught.exception.code, 4)
        self.assertEqual(library.limit, 100000)
        library.temperature_error = 3
        with self.assertRaises(NVMLError) as caught:
            provider.read()
        self.assertEqual(caught.exception.code, 3)


if __name__ == "__main__":
    unittest.main()
