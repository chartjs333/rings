"""CPU arithmetic against an independent Python-integer oracle (v1 int32 and v2 int64).

CUDA tests are opt-in: RINGS_INTEGER_TEST_CUDA=1. They compile and execute the
CUDA backend on the user's actual device; a CPU-only run explicitly skips them.
All fixtures are synthetic and contain no patient data.
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import random
import unittest

import numpy as np

from eeg_integer.build import DEFAULT_BUILD_DIR, build
from eeg_integer.graph import Graph
from eeg_integer.native import CProfile, Engine, I32P, I64P, NativeError
from eeg_integer.profile import (
    I32_MAX, I64_MAX, PHASE_MODULUS, PHASE_MODULUS_64, PHASE_QUARTER, PHASE_QUARTER_64,
    PHASE_STEP, PHASE_STEP_64, Profile, round_even, wrap_phase, wrap_phase_64,
)
from eeg_integer.reference import initial_state, initial_state_v2, step, step_v2


def graph_from_rows(rows: list[list[tuple[int, int]]], stimulus: int = 0, *, v2: bool = False) -> Graph:
    row, pre, weight = [0], [], []
    for entries in rows:
        for source, value in entries:
            pre.append(source)
            weight.append(value)
        row.append(len(pre))
    wdtype = "<i8" if v2 else "<i4"
    graph = Graph(np.asarray(row, dtype="<i8"), np.asarray(pre, dtype="<i4"),
                  np.asarray(weight, dtype=wdtype), np.arange(len(rows), dtype="<i8"),
                  stimulus, "synthetic-native-test")
    graph.validate()
    return graph


def random_graph(profile: Profile, nodes: int = 9, seed: int = 713) -> Graph:
    rng = np.random.default_rng(seed)
    scale = 1 << profile.weight_frac_bits
    bound = max(1, scale // 8)
    rows = []
    for node in range(nodes):
        entries = []
        for src in sorted(rng.choice(nodes, size=min(4, nodes), replace=False).tolist()):
            w = int(rng.integers(-bound, bound + 1, dtype=np.int64))
            entries.append((src, w))
        if node:
            entries.append((node - 1, scale // 2))
        rows.append(sorted(entries))
    return graph_from_rows(rows, v2=profile.is_v2)


class NativeCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.build_dir = Path(os.environ.get("RINGS_INTEGER_TEST_BUILD_DIR", DEFAULT_BUILD_DIR))
        cls.library = build("cpu", cls.build_dir)

    def engine(self, graph: Graph, profile: Profile = Profile(), **kwargs: object) -> Engine:
        return Engine(graph, profile, library=self.library, **kwargs)

    def assert_snapshot_equal(self, actual: tuple[np.ndarray, np.ndarray],
                              ticks: np.ndarray, state: np.ndarray) -> None:
        np.testing.assert_array_equal(actual[0], ticks)
        np.testing.assert_array_equal(actual[1], state)

    def assert_snapshot_v2_equal(self, actual: tuple[np.ndarray, np.ndarray, np.ndarray],
                                 ticks: np.ndarray, s64: np.ndarray, s32: np.ndarray) -> None:
        np.testing.assert_array_equal(actual[0], ticks)
        np.testing.assert_array_equal(actual[1], s64)
        np.testing.assert_array_equal(actual[2], s32)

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

    def test_v2_randomized_profiles_against_python_oracle(self) -> None:
        profiles = [
            Profile.v2(0, 1, "0", 2, 0),
            Profile.v2(12, 14, "1/256", 3, 4),
            Profile.v2(48, 54, "0.001", 5, 2),
            Profile.v2(56, 56, "1/1000", 2, 0),
        ]
        rng = np.random.default_rng(4242)
        for profile in profiles:
            with self.subTest(profile=profile):
                graph = random_graph(profile)
                patients, channels = 3, 7
                s64s, s32s = [], []
                for _ in range(patients):
                    a, b = initial_state_v2(graph.nodes, channels)
                    s64s.append(a)
                    s32s.append(b)
                ticks = [np.zeros(channels, dtype="<i8") for _ in range(patients)]
                amplitude = max(2, min(I64_MAX // 4, profile.amp_scale // 2))
                with self.engine(graph, profile, patients=patients, channels=channels, threads=2) as engine:
                    for chunk_index, count in enumerate([1, 5, 7, 3, 11]):
                        drive = rng.integers(-amplitude, amplitude + 1,
                                             size=(count, patients, channels), dtype=np.int64)
                        drive[::4] = 0
                        enabled = rng.integers(0, 2, size=(patients, channels), dtype=np.uint8)
                        if chunk_index == 0:
                            enabled.fill(1)
                        self.assertEqual(engine.run(drive, enabled), count)
                        for t in range(count):
                            for p in range(patients):
                                s64s[p], s32s[p], ticks[p] = step_v2(
                                    graph, profile, s64s[p], s32s[p], ticks[p], drive[t, p], enabled[p])
                        for p in range(patients):
                            self.assert_snapshot_v2_equal(engine.export_patient(p), ticks[p], s64s[p], s32s[p])

    def test_v2_phase_boundaries_100_tick_period_and_large_input_wrap(self) -> None:
        profile = Profile.v2(0, 1, "0", 2, 0)
        graph = graph_from_rows([[]], v2=True)
        # Extreme int64 drive at amp_frac_bits=0 exercises exact 128-bit phase modulo reduction.
        s64, s32 = initial_state_v2(1, 2)
        ticks = np.zeros(2, dtype="<i8")
        drive = np.array([[[I64_MAX, -I64_MAX]]], dtype="<i8")
        exp64, exp32, exp_t = step_v2(graph, profile, s64, s32, ticks, drive[0, 0])
        with self.engine(graph, profile, channels=2) as engine:
            engine.run(drive)
            self.assert_snapshot_v2_equal(engine.export_patient(0), exp_t, exp64, exp32)
        # Exact 100-tick zero-input period in 64-bit phase
        p48 = Profile.v2(48, 54)
        g48 = graph_from_rows([[]], v2=True)
        s64, s32 = initial_state_v2(1, 1)
        s64[0, 0, 0] = 123456789012345
        with self.engine(g48, p48, channels=1) as engine:
            engine.import_patient(0, np.zeros(1, dtype="<i8"), s64, s32)
            engine.run(np.zeros((100, 1, 1), dtype="<i8"))
            _, out64, _ = engine.export_patient(0)
            self.assertEqual(int(out64[0, 0, 0]), 123456789012345)

    def test_v2_overflow_is_atomic_across_all_patients_and_lanes(self) -> None:
        profile = Profile.v2(48, 54, "0", 2, 0)
        graph = graph_from_rows([[(0, 1 << 54)]], v2=True)
        drive = np.full((3, 2, 2), 5, dtype="<i8")
        drive[:2, 0, 0] = I64_MAX
        expected = []
        for p in range(2):
            s64, s32 = initial_state_v2(1, 2)
            e64, e32, et = step_v2(graph, profile, s64, s32, np.zeros(2, dtype="<i8"), drive[0, p])
            expected.append((et, e64, e32))
        with self.engine(graph, profile, patients=2, channels=2, threads=2) as engine:
            with self.assertRaises(NativeError) as caught:
                engine.run(drive)
            self.assertEqual(caught.exception.status, 3)
            self.assertEqual(caught.exception.completed_steps, 1)
            for p in range(2):
                self.assert_snapshot_v2_equal(engine.export_patient(p), *expected[p])
            engine.run(np.zeros((1, 2, 2), dtype="<i8"))
            self.assertEqual(engine.export_patient(0)[0].tolist(), [2, 2])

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
        graph = random_graph(profile, nodes=65)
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
                c_ft, c_fields = cpu.export_patient_fields(p)
                g_ft, g_fields = gpu.export_patient_fields(p)
                np.testing.assert_array_equal(c_ft, g_ft)
                for k in c_fields:
                    np.testing.assert_array_equal(c_fields[k], g_fields[k])
                gpu.import_patient(p, c_ticks, c_state)
                cpu.import_patient(p, g_ticks, g_state)
            cpu.run(drive[13:])
            gpu.run(drive[13:])
            for p in range(2):
                for actual, expected in zip(gpu.export_patient(p), cpu.export_patient(p)):
                    np.testing.assert_array_equal(actual, expected)

    def test_v2_cuda_matches_cpu_cross_resume_and_atomic_overflow(self) -> None:
        profile = Profile.v2(48, 54)
        graph = random_graph(profile, nodes=65, seed=888)
        rng = np.random.default_rng(77)
        amp = 1 << 46
        drive = rng.integers(-amp, amp + 1, size=(40, 2, 28), dtype=np.int64)
        enabled = rng.integers(0, 2, size=(2, 28), dtype=np.uint8)
        with Engine(graph, profile, patients=2, channels=28, backend="cpu") as cpu, \
             Engine(graph, profile, patients=2, channels=28, backend="cuda") as gpu:
            cpu.run(drive[:13], enabled)
            gpu.run(drive[:13], enabled)
            for p in range(2):
                ct_t, c64, c32 = cpu.export_patient(p)
                gt_t, g64, g32 = gpu.export_patient(p)
                np.testing.assert_array_equal(ct_t, gt_t)
                np.testing.assert_array_equal(c64, g64)
                np.testing.assert_array_equal(c32, g32)
                c_ft, c_fields = cpu.export_patient_fields(p)
                g_ft, g_fields = gpu.export_patient_fields(p)
                np.testing.assert_array_equal(c_ft, g_ft)
                for k in c_fields:
                    np.testing.assert_array_equal(c_fields[k], g_fields[k])
                gpu.import_patient(p, ct_t, c64, c32)
                cpu.import_patient(p, gt_t, g64, g32)
            cpu.run(drive[13:])
            gpu.run(drive[13:])
            for p in range(2):
                for actual, expected in zip(gpu.export_patient(p), cpu.export_patient(p)):
                    np.testing.assert_array_equal(actual, expected)
        # Verify CUDA v2 atomic rollback on overflow
        ov_profile = Profile.v2(48, 54, "0", 2, 0)
        ov_graph = graph_from_rows([[(0, 1 << 54)]], v2=True)
        ov_drive = np.full((3, 2, 2), 5, dtype="<i8")
        ov_drive[:2, 0, 0] = I64_MAX
        with Engine(ov_graph, ov_profile, patients=2, channels=2, backend="cpu") as cpu, \
             Engine(ov_graph, ov_profile, patients=2, channels=2, backend="cuda") as gpu:
            with self.assertRaises(NativeError) as c_err:
                cpu.run(ov_drive)
            with self.assertRaises(NativeError) as g_err:
                gpu.run(ov_drive)
            self.assertEqual(g_err.exception.status, c_err.exception.status)
            self.assertEqual(g_err.exception.completed_steps, 1)
            for p in range(2):
                for actual, expected in zip(gpu.export_patient(p), cpu.export_patient(p)):
                    np.testing.assert_array_equal(actual, expected)
            gpu.run(np.zeros((1, 2, 2), dtype="<i8"))
            self.assertEqual(gpu.export_patient(0)[0].tolist(), [2, 2])

    def test_cuda_overflow_continuation_matches_cpu_all_fields_v1_and_v2(self) -> None:
        # Multi-node graph with self-loop on stimulus (node 0) to trigger clean
        # overflow on a chosen tick plus downstream/recurrent edges to prove
        # slab_active and act_bits survive a multi-step overflow on BOTH odd and
        # even ticks across 2 slabs (56 lanes).
        for version in (1, 2):
            v2 = version == 2
            profile = Profile.v2(48, 54, "0.001", 3, 0) if v2 else Profile(24, 24, "0.001", 3, 0)
            w_one = 1 << profile.weight_frac_bits
            w_half = w_one // 2
            w_qtr = w_one // 4
            rows = [
                [(0, w_one)],                     # node 0 (stimulus): self-loop
                [(0, w_half), (5, w_qtr)],        # node 1: downstream + recurrent
                [(0, w_half), (1, w_half)],       # node 2
                [(1, w_half), (2, -w_qtr)],       # node 3
                [(2, w_half), (3, w_half)],       # node 4
                [(3, w_half), (4, w_half)],       # node 5
                [(0, w_qtr), (4, w_half)],        # node 6
                [(5, w_half), (6, w_half)],       # node 7
            ]
            graph = graph_from_rows(rows, v2=v2)
            dtype = np.int64 if v2 else np.int32
            max_val = I64_MAX if v2 else I32_MAX
            unit = 1 << (profile.amp_frac_bits - 4)  # 0.0625
            rng = np.random.default_rng(1234 + version)

            def assert_cpu_gpu_equal(cpu_eng: Engine, gpu_eng: Engine, n_patients: int) -> None:
                for p in range(n_patients):
                    ct, cf = cpu_eng.export_patient_fields(p)
                    gt, gf = gpu_eng.export_patient_fields(p)
                    np.testing.assert_array_equal(gt, ct)
                    for name in cf:
                        np.testing.assert_array_equal(gf[name], cf[name], err_msg=f"v{version} p={p} {name}")

            # Case A: overflow on odd tick (t=1) inside a 5-step call (t=2..4 follow error).
            drive_a = rng.integers(unit // 2, unit * 2, size=(5, 2, 28), dtype=dtype)
            drive_a[0, 0, 0] = max_val
            drive_a[1, 0, 0] = max_val
            follow_a = np.zeros((16, 2, 28), dtype=dtype)
            follow_a[3:] = rng.integers(-unit, unit * 2, size=(13, 2, 28), dtype=dtype)

            with Engine(graph, profile, patients=2, channels=28, backend="cpu") as cpu, \
                 Engine(graph, profile, patients=2, channels=28, backend="cuda") as gpu:
                with self.assertRaises(NativeError) as c_err:
                    cpu.run(drive_a)
                with self.assertRaises(NativeError) as g_err:
                    gpu.run(drive_a)
                self.assertEqual(g_err.exception.status, 3)
                self.assertEqual(c_err.exception.status, 3)
                self.assertEqual(g_err.exception.completed_steps, 1)
                self.assertEqual(c_err.exception.completed_steps, 1)
                assert_cpu_gpu_equal(cpu, gpu, 2)

                # Continue on the SAME handles; first 3 ticks have zero external drive
                # so downstream nodes only activate if slab_active survived the overflow.
                cpu.run(follow_a)
                gpu.run(follow_a)
                assert_cpu_gpu_equal(cpu, gpu, 2)
                for p in range(2):
                    gt, gf = gpu.export_patient_fields(p)
                    self.assertTrue(np.all(gt == 17))
                    self.assertGreater(int(gf["max_amp"][:, 1:].max()), 0,
                                       f"v{version} downstream nodes must receive propagated activity after overflow")

            # Case B: overflow on even tick (t=0) inside a 4-step call after 2 valid ticks
            # (so h.parity == 0 and t=1 would have clobbered slab_active[0] before the fix).
            warmup_b = rng.integers(unit // 2, unit * 2, size=(2, 2, 28), dtype=dtype)
            warmup_b[0, 1, 27] = 0        # keep tick 1 non-overflowing on lane (1, 27)
            warmup_b[1, 1, 27] = max_val  # slab 1 lane 55 finishes warmup at max_val
            drive_b = rng.integers(unit // 2, unit * 2, size=(4, 2, 28), dtype=dtype)
            drive_b[0, 1, 27] = max_val   # overflows on t=0!
            follow_b = np.zeros((12, 2, 28), dtype=dtype)
            follow_b[3:] = rng.integers(-unit, unit * 2, size=(9, 2, 28), dtype=dtype)

            with Engine(graph, profile, patients=2, channels=28, backend="cpu") as cpu, \
                 Engine(graph, profile, patients=2, channels=28, backend="cuda") as gpu:
                cpu.run(warmup_b)
                gpu.run(warmup_b)
                with self.assertRaises(NativeError) as c_err:
                    cpu.run(drive_b)
                with self.assertRaises(NativeError) as g_err:
                    gpu.run(drive_b)
                self.assertEqual(g_err.exception.status, 3)
                self.assertEqual(c_err.exception.status, 3)
                self.assertEqual(g_err.exception.completed_steps, 0)
                self.assertEqual(c_err.exception.completed_steps, 0)
                assert_cpu_gpu_equal(cpu, gpu, 2)

                cpu.run(follow_b)
                gpu.run(follow_b)
                assert_cpu_gpu_equal(cpu, gpu, 2)
                for p in range(2):
                    gt, gf = gpu.export_patient_fields(p)
                    self.assertTrue(np.all(gt == 14))
                    self.assertGreater(int(gf["max_amp"][:, 1:].max()), 0,
                                       f"v{version} downstream nodes must receive propagated activity after t=0 overflow")


if __name__ == "__main__":
    unittest.main()
