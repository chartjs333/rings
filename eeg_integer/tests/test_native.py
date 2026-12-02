"""CPU arithmetic against an independent Python-integer oracle.

CUDA tests are opt-in: RINGS_INTEGER_TEST_CUDA=1. They compile and execute the
CUDA backend on the user's actual device; a CPU-only run explicitly skips them.
All fixtures are synthetic and contain no patient data.
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from eeg_integer.build import DEFAULT_BUILD_DIR, build
from eeg_integer.graph import Graph
from eeg_integer.native import CProfile, Engine, I32P, I64P, NativeError
from eeg_integer.profile import I32_MAX, PHASE_MODULUS, PHASE_QUARTER, PHASE_STEP, Profile, round_even, wrap_phase
from eeg_integer.reference import initial_state, step


def graph_from_rows(rows: list[list[tuple[int, int]]], stimulus: int = 0) -> Graph:
    row, pre, weight = [0], [], []
    for entries in rows:
        for source, value in entries:
            pre.append(source)
            weight.append(value)
        row.append(len(pre))
    graph = Graph(np.asarray(row, dtype="<i8"), np.asarray(pre, dtype="<i4"),
                  np.asarray(weight, dtype="<i4"), np.arange(len(rows), dtype="<i8"),
                  stimulus, "synthetic-native-test")
    graph.validate()
    return graph


def random_graph(profile: Profile, nodes: int = 9, seed: int = 713) -> Graph:
    rng = np.random.default_rng(seed)
    scale = 1 << profile.weight_frac_bits
    rows = []
    for node in range(nodes):
        entries = []
        for src in sorted(rng.choice(nodes, size=min(4, nodes), replace=False).tolist()):
            w = int(rng.integers(-max(1, scale // 8), max(1, scale // 8) + 1))
            entries.append((src, w))
        if node:
            entries.append((node - 1, scale // 2))
        rows.append(sorted(entries))
    return graph_from_rows(rows)


class NativeCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        DEFAULT_BUILD_DIR.parent.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(prefix="integer-native-tests-", dir=DEFAULT_BUILD_DIR.parent,
                                               ignore_cleanup_errors=True)
        cls.library = build("cpu", Path(cls.temp.name))

    @classmethod
    def tearDownClass(cls) -> None:
        # Windows keeps a ctypes-loaded DLL mapped until process exit.
        if os.name != "nt":
            cls.temp.cleanup()

    def engine(self, graph: Graph, profile: Profile = Profile(), **kwargs: object) -> Engine:
        return Engine(graph, profile, library=self.library, **kwargs)

    def assert_snapshot_equal(self, actual: tuple[np.ndarray, np.ndarray],
                              ticks: np.ndarray, state: np.ndarray) -> None:
        np.testing.assert_array_equal(actual[0], ticks)
        np.testing.assert_array_equal(actual[1], state)

    def test_rounding_signed_ties_and_int64_extremes(self) -> None:
        rng = random.Random(1729)
        values = [-(1 << 63), -(1 << 63) + 1, -25, -15, -5, -3, -1, 0,
                  1, 3, 5, 15, 25, (1 << 63) - 2, (1 << 63) - 1]
        denominators = [1, 2, 3, 5, 10, 1 << 42, (1 << 63) - 1]
        cases = [(n, d) for n in values for d in denominators]
        cases += [(rng.randrange(-(1 << 63), 1 << 63), rng.randrange(1, 1 << 63)) for _ in range(500)]
        with self.engine(graph_from_rows([[]]), channels=1) as engine:
            for n, d in cases:
                result = ct.c_int64()
                self.assertEqual(engine.lib.ri_round_even(n, d, ct.byref(result)), 0)
                self.assertEqual(result.value, round_even(n, d), (n, d))
            result = ct.c_int64()
            self.assertNotEqual(engine.lib.ri_round_even(1, 0, ct.byref(result)), 0)

    def test_randomized_profiles_independent_lanes_against_python_oracle(self) -> None:
        profiles = [Profile(0, 1, "0", 2, 0), Profile(8, 10, "1/256", 3, 4),
                    Profile(24, 24, "0.001", 5, 2), Profile(30, 30, "1/1000", 2, 0)]
        rng = np.random.default_rng(9981)
        for profile in profiles:
            with self.subTest(profile=profile):
                graph = random_graph(profile)
                patients, channels = 3, 7
                states = [initial_state(graph.nodes, channels) for _ in range(patients)]
                ticks = [np.zeros(channels, dtype="<i8") for _ in range(patients)]
                amplitude = max(2, profile.amp_scale // 2)
                with self.engine(graph, profile, patients=patients, channels=channels, threads=2) as engine:
                    for chunk_index, count in enumerate([1, 5, 7, 3, 11]):
                        drive = rng.integers(-amplitude, amplitude + 1,
                                             size=(count, patients, channels), dtype=np.int32)
                        drive[::4] = 0
                        enabled = rng.integers(0, 2, size=(patients, channels), dtype=np.uint8)
                        if chunk_index == 0:
                            enabled.fill(1)
                        self.assertEqual(engine.run(drive, enabled), count)
                        for t in range(count):
                            for p in range(patients):
                                states[p], ticks[p] = step(graph, profile, states[p], ticks[p], drive[t, p], enabled[p])
                        for p in range(patients):
                            self.assert_snapshot_equal(engine.export_patient(p), ticks[p], states[p])

    def test_one_tick_delay_and_subthreshold_propagation(self) -> None:
        profile = Profile()
        graph = graph_from_rows([[], [(0, 1 << 24)], [(1, 1 << 24)]])
        with self.engine(graph, profile, channels=1) as engine:
            engine.run(np.array([[[4096]]], dtype="<i4"))
            tick, state = engine.export_patient(0)
            np.testing.assert_array_equal(state[1, :, 0], [4096, 0, 0])
            engine.run(np.zeros((1, 1, 1), dtype="<i4"))
            _, state = engine.export_patient(0)
            np.testing.assert_array_equal(state[1, :, 0], [0, 1638, 0])
            engine.run(np.zeros((1, 1, 1), dtype="<i4"))
            _, state = engine.export_patient(0)
            np.testing.assert_array_equal(state[1, :, 0], [0, 0, 655])
            self.assertFalse(state[4].any())
            self.assertGreater(state[6, 2, 0], 0)

    def test_negative_input_retains_phase_history_during_zero_input(self) -> None:
        profile = Profile()
        with self.engine(graph_from_rows([[]]), profile, channels=1) as engine:
            engine.run(np.array([[[-profile.amp_scale]]], dtype="<i4"))
            _, state = engine.export_patient(0)
            first_phase = int(state[0, 0, 0])
            self.assertEqual(state[1, 0, 0], 0)
            engine.run(np.zeros((17, 1, 1), dtype="<i4"))
            ticks, state = engine.export_patient(0)
            self.assertEqual(ticks[0], 18)
            self.assertEqual(state[0, 0, 0], wrap_phase(first_phase + 17 * PHASE_STEP))
            self.assertNotEqual(state[0, 0, 0], wrap_phase(18 * PHASE_STEP))

    def test_phase_boundaries_and_exact_hundred_tick_zero_period(self) -> None:
        profile = Profile(30, 24)
        targets = [-PHASE_QUARTER - 1, -PHASE_QUARTER, PHASE_QUARTER,
                   PHASE_QUARTER + 1, -PHASE_MODULUS // 2, PHASE_MODULUS // 2 - 1]
        state = initial_state(1, len(targets))
        state[0, 0] = [wrap_phase(x - PHASE_STEP) for x in targets]
        ticks = np.zeros(len(targets), dtype="<i8")
        with self.engine(graph_from_rows([[]]), profile, channels=len(targets)) as engine:
            engine.import_patient(0, ticks, state)
            # At 30 fraction bits an input quantum adds zero phase quanta.
            engine.run(np.ones((1, 1, len(targets)), dtype="<i4"))
            _, result = engine.export_patient(0)
            np.testing.assert_array_equal(result[0, 0], targets)
            np.testing.assert_array_equal(result[1, 0], [0, 1, 1, 0, 0, 0])
        with self.engine(graph_from_rows([[]]), channels=1) as engine:
            state = initial_state(1, 1)
            state[0, 0, 0] = 12345
            engine.import_patient(0, np.zeros(1, dtype="<i8"), state)
            engine.run(np.zeros((100, 1, 1), dtype="<i4"))
            _, result = engine.export_patient(0)
            self.assertEqual(result[0, 0, 0], 12345)

    def test_coupling_half_ties_have_one_even_rounding(self) -> None:
        profile = Profile(24, 2)
        for weight in [5, -5]:
            graph = graph_from_rows([[], [(0, weight)]])
            state = initial_state(2, 3)
            state[1, 0] = [1, 3, 5]
            ticks = np.zeros(3, dtype="<i8")
            expected, expected_ticks = step(graph, profile, state, ticks, np.zeros(3, dtype="<i4"))
            with self.engine(graph, profile, channels=3) as engine:
                engine.import_patient(0, ticks, state)
                engine.run(np.zeros((1, 1, 3), dtype="<i4"))
                self.assert_snapshot_equal(engine.export_patient(0), expected_ticks, expected)
                if weight > 0:
                    np.testing.assert_array_equal(expected[1, 1], [0, 2, 2])

    def test_large_safe_signed_dot_products_match_arbitrary_precision(self) -> None:
        profile = Profile(30, 30)
        for weight in [I32_MAX, -I32_MAX]:
            graph = graph_from_rows([[], [(0, weight), (0, weight)]])
            state = initial_state(2, 2)
            state[1, 0] = [1_000_000_000, 1_000_000_001]
            ticks = np.zeros(2, dtype="<i8")
            expected, expected_ticks = step(graph, profile, state, ticks, np.zeros(2, dtype="<i4"))
            with self.engine(graph, profile, channels=2) as engine:
                engine.import_patient(0, ticks, state)
                engine.run(np.zeros((1, 1, 2), dtype="<i4"))
                self.assert_snapshot_equal(engine.export_patient(0), expected_ticks, expected)

    def test_strict_threshold_and_five_tick_metrics(self) -> None:
        profile = Profile(10, 24, "1/4", 5, 0)
        graph = graph_from_rows([[]])
        values = [256] * 5 + [257] * 5 + [0] + [300] * 6
        drive = np.asarray(values, dtype="<i4").reshape(-1, 1, 1)
        with self.engine(graph, profile, channels=1) as engine:
            engine.run(drive)
            ticks, state = engine.export_patient(0)
            self.assertEqual(ticks[0], 17)
            self.assertEqual(int(state[2, 0, 0]), 6)
            self.assertEqual(int(state[3, 0, 0]), 10)
            self.assertEqual(int(state[4, 0, 0]), 2)
            self.assertEqual(int(state[5, 0, 0]), 11)
            self.assertEqual(int(state[6, 0, 0]), 300)

    def test_overflow_is_atomic_across_all_patients_and_lanes(self) -> None:
        profile = Profile(30, 24, "0", 2, 0)
        graph = graph_from_rows([[(0, 1 << 24)]])
        drive = np.full((3, 2, 2), 5, dtype="<i4")
        drive[:2, 0, 0] = I32_MAX
        expected = []
        for p in range(2):
            s, t = step(graph, profile, initial_state(1, 2), np.zeros(2, dtype="<i8"), drive[0, p])
            expected.append((t, s))
        with self.engine(graph, profile, patients=2, channels=2, threads=2) as engine:
            with self.assertRaises(NativeError) as caught:
                engine.run(drive)
            self.assertEqual(caught.exception.status, 3)
            self.assertEqual(caught.exception.completed_steps, 1)
            for p in range(2):
                self.assert_snapshot_equal(engine.export_patient(p), *expected[p])
            # Arithmetic failure does not poison the last valid committed state.
            engine.run(np.zeros((1, 2, 2), dtype="<i4"))
            self.assertEqual(engine.export_patient(0)[0].tolist(), [2, 2])

    def test_native_graph_preflight_rejects_unprovable_accumulator(self) -> None:
        with self.engine(graph_from_rows([[]]), channels=1) as engine:
            row = np.array([0, 3], dtype="<i8")
            pre = np.zeros(3, dtype="<i4")
            weights = np.full(3, I32_MAX, dtype="<i4")
            profile = CProfile(1, 24, 24, 1, 1000, 5, 0)
            handle = ct.c_void_p()
            status = engine.lib.ri_create(1, 3, row.ctypes.data_as(I64P), pre.ctypes.data_as(I32P),
                weights.ctypes.data_as(I32P), 0, 1, 1, ct.byref(profile), ct.byref(handle))
            self.assertEqual(status, 2)
            self.assertFalse(handle.value)
            self.assertIn(b"absolute-weight", engine.lib.ri_last_error())

    def test_invalid_import_cannot_modify_state_or_overflow_scorer(self) -> None:
        graph = graph_from_rows([[]])
        with self.engine(graph, channels=1) as engine:
            engine.run(np.full((6, 1, 1), 1 << 20, dtype="<i4"))
            original_ticks, original_state = engine.export_patient(0)
            bad_cases = []
            for field, value in [(0, PHASE_MODULUS // 2), (1, -1), (2, -1), (3, -2), (4, -1), (5, -1), (6, -1)]:
                bad = original_state.copy()
                bad[field, 0, 0] = value
                bad_cases.append((original_ticks, bad))
            forged = initial_state(1, 1)
            forged[:, 0, 0] = [0, 1 << 24, 4, 5, 1, I32_MAX - 1, 1 << 24]
            bad_cases.append((np.array([I32_MAX - 1], dtype="<i8"), forged))
            for ticks, state in bad_cases:
                with self.assertRaises(NativeError):
                    engine.import_patient(0, ticks, state)
                self.assert_snapshot_equal(engine.export_patient(0), original_ticks, original_state)

    def test_resume_preserves_independent_channel_clocks_and_thread_determinism(self) -> None:
        profile = Profile()
        graph = random_graph(profile)
        rng = np.random.default_rng(101)
        drive = rng.integers(-(1 << 21), 1 << 21, size=(18, 2, 5), dtype=np.int32)
        enabled = np.array([[1, 0, 1, 0, 1], [0, 1, 1, 1, 0]], dtype=np.uint8)
        with self.engine(graph, profile, patients=2, channels=5, threads=1) as original, \
             self.engine(graph, profile, patients=2, channels=5, threads=3) as resumed:
            original.run(drive[:7], enabled)
            for p in range(2):
                ticks, state = original.export_patient(p)
                self.assertEqual(ticks.tolist(), (enabled[p] * 7).tolist())
                resumed.import_patient(p, ticks, state)
            original.run(drive[7:])
            resumed.run(drive[7:])
            for p in range(2):
                self.assert_snapshot_equal(resumed.export_patient(p), *original.export_patient(p))


@unittest.skipUnless(os.environ.get("RINGS_INTEGER_TEST_CUDA") == "1",
                     "CUDA compilation/device validation not run; set RINGS_INTEGER_TEST_CUDA=1 on the target GPU")
class NativeCudaTests(unittest.TestCase):
    def test_cuda_matches_cpu_and_cross_backend_resume(self) -> None:
        profile = Profile()
        graph = random_graph(profile)
        rng = np.random.default_rng(44)
        drive = rng.integers(-(1 << 22), 1 << 22, size=(40, 2, 28), dtype=np.int32)
        enabled = rng.integers(0, 2, size=(2, 28), dtype=np.uint8)
        with Engine(graph, profile, patients=2, channels=28, backend="cpu") as cpu, \
             Engine(graph, profile, patients=2, channels=28, backend="cuda") as gpu:
            cpu.run(drive[:13], enabled)
            gpu.run(drive[:13], enabled)
            for p in range(2):
                c_ticks, c_state = cpu.export_patient(p)
                g_ticks, g_state = gpu.export_patient(p)
                np.testing.assert_array_equal(c_ticks, g_ticks)
                np.testing.assert_array_equal(c_state, g_state)
                # Exercise BOTH CPU->GPU and GPU->CPU snapshot imports.
                gpu.import_patient(p, c_ticks, c_state)
                cpu.import_patient(p, g_ticks, g_state)
            cpu.run(drive[13:])
            gpu.run(drive[13:])
            for p in range(2):
                for actual, expected in zip(gpu.export_patient(p), cpu.export_patient(p)):
                    np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
