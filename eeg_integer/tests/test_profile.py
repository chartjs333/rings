"""Boundary cases of the numerical contract and adversarial graph inputs."""

from fractions import Fraction
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from eeg_integer.graph import Graph, load_graph
from eeg_integer.profile import (
    I32_MAX, I64_MAX, PHASE_GAIN, PHASE_MODULUS, PHASE_QUARTER, PHASE_STEP,
    Profile, object_hash, quantize, round_even, wrap_phase,
)
from eeg_integer.reference import initial_state, step


def graph(row, pre, weights, stimulus=0):
    n = len(row) - 1
    result = Graph(np.array(row, dtype="<i8"), np.array(pre, dtype="<i4"),
                   np.array(weights, dtype="<i4"), np.arange(n, dtype="<i8"),
                   stimulus, "0" * 64)
    result.validate()
    return result


class ProfileTests(unittest.TestCase):
    def test_signed_ties_and_int64_boundaries_match_exact_rationals(self):
        numerators = [-(1 << 63), -I64_MAX, -9, -7, -5, -3, -1, 0, 1, 3, 5, 7, 9, I64_MAX]
        denominators = [1, 2, 3, 5, 1 << 31, (1 << 62) + 1, I64_MAX]
        for numerator in numerators:
            for denominator in denominators:
                with self.subTest(n=numerator, d=denominator):
                    self.assertEqual(round_even(numerator, denominator), round(Fraction(numerator, denominator)))
        for denominator in (0, -1):
            with self.assertRaises(ValueError):
                round_even(1, denominator)

    def test_quantization_uses_symmetric_signed_ties_to_even(self):
        source = np.array([-3.5, -2.5, -1.5, -0.5, 0, 0.5, 1.5, 2.5, 3.5])
        expected = [-4, -2, -2, 0, 0, 0, 2, 2, 4]
        for bits in (0, 12, 24, 30):
            with self.subTest(bits=bits):
                actual = quantize(source / (1 << bits), bits)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual.dtype, np.dtype("<i4"))
                self.assertTrue(actual.flags.c_contiguous)

    def test_quantization_rejects_overflow_without_clipping(self):
        np.testing.assert_array_equal(quantize(np.array([I32_MAX + .25, -I32_MAX - .25]), 0),
                                      [I32_MAX, -I32_MAX])
        for value in (I32_MAX + .5, -I32_MAX - .5, 1e300, -1e300):
            with self.subTest(value=value), self.assertRaises(OverflowError):
                quantize(np.array([value]), 0)
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                quantize(np.array([value]), 24)

    def test_profile_identity_normalizes_rational_thresholds(self):
        decimal = Profile(threshold="0.001")
        rational = Profile(threshold="1/1000")
        self.assertEqual(object_hash(decimal.as_dict()), object_hash(rational.as_dict()))
        self.assertNotEqual(object_hash(decimal.as_dict()), object_hash(Profile(amp_frac_bits=23).as_dict()))
        self.assertEqual(type(Profile(amp_frac_bits=np.int64(24)).amp_frac_bits), int)

    def test_profile_integer_fields_are_not_silently_truncated(self):
        for field in ("amp_frac_bits", "weight_frac_bits", "minimum", "warmup_ms"):
            for value in (True, 1.5, "1", np.float64(1), np.bool_(False)):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    Profile(**{field: value})
        for kwargs in ({"amp_frac_bits": -1}, {"amp_frac_bits": 31}, {"weight_frac_bits": 0},
                       {"weight_frac_bits": 31}, {"minimum": 0}, {"warmup_ms": -1},
                       {"threshold": "-1/1000"}, {"threshold": f"1/{1 << 31}"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Profile(**kwargs)

    def test_threshold_comparison_is_strict_and_rational(self):
        profile = Profile()
        self.assertFalse(profile.above_threshold(16777))
        self.assertTrue(profile.above_threshold(16778))
        half = Profile(threshold="1/2")
        self.assertFalse(half.above_threshold(half.amp_scale // 2))
        self.assertTrue(half.above_threshold(half.amp_scale // 2 + 1))

    def test_zero_drive_returns_to_same_phase_after_exactly_100_ticks(self):
        profile = Profile()
        for start in (-PHASE_MODULUS // 2, -PHASE_QUARTER, -1, 0, PHASE_QUARTER, PHASE_MODULUS // 2 - 1):
            phase = start
            for _ in range(100):
                phase = profile.phase_advance(phase, 0)
            self.assertEqual(phase, start)
        self.assertEqual(wrap_phase(PHASE_MODULUS // 2), -PHASE_MODULUS // 2)
        self.assertEqual(wrap_phase(-PHASE_MODULUS // 2 - 1), PHASE_MODULUS // 2 - 1)

    def test_phase_gate_includes_exact_boundaries_and_excludes_next_units(self):
        profile = Profile(amp_frac_bits=0, weight_frac_bits=1)
        empty = graph([0, 0], [], [])
        increment = PHASE_STEP + round(Fraction(PHASE_GAIN, 1 << 12))
        for destination, expected_output in ((-PHASE_QUARTER - 1, 0), (-PHASE_QUARTER, 1),
                                             (PHASE_QUARTER, 1), (PHASE_QUARTER + 1, 0)):
            state = initial_state(1, 1)
            state[0, 0, 0] = wrap_phase(destination - increment)
            result, ticks = step(empty, profile, state, np.zeros(1, dtype="<i8"), np.ones(1, dtype="<i4"))
            with self.subTest(destination=destination):
                self.assertEqual(result[0, 0, 0], destination)
                self.assertEqual(result[1, 0, 0], expected_output)
                self.assertEqual(ticks[0], 1)

    def test_chain_propagates_one_edge_per_tick(self):
        profile = Profile(amp_frac_bits=0, weight_frac_bits=1)
        chain = graph([0, 0, 1, 2], [0, 1], [2, 2])
        state, ticks = initial_state(3, 1), np.zeros(1, dtype="<i8")
        for value, expected in ((10, [10, 0, 0]), (0, [0, 4, 0]), (0, [0, 0, 2])):
            state, ticks = step(chain, profile, state, ticks, np.array([value], dtype="<i4"))
            np.testing.assert_array_equal(state[1, :, 0], expected)

    def test_negative_drive_changes_phase_without_a_negative_output(self):
        profile = Profile(amp_frac_bits=0, weight_frac_bits=1)
        empty = graph([0, 0], [], [])
        state, _ = step(empty, profile, initial_state(1, 1), np.zeros(1, dtype="<i8"),
                        np.array([-10], dtype="<i4"))
        expected = wrap_phase(PHASE_STEP + round(Fraction(-10 * PHASE_GAIN, 1 << 12)))
        self.assertEqual(state[0, 0, 0], expected)
        self.assertNotEqual(state[0, 0, 0], PHASE_STEP)
        self.assertEqual(state[1, 0, 0], 0)

    def test_representable_subthreshold_signal_still_propagates(self):
        profile = Profile(weight_frac_bits=1)
        chain = graph([0, 0, 1], [0], [2])
        state, ticks = step(chain, profile, initial_state(2, 1), np.zeros(1, dtype="<i8"),
                            np.array([1000], dtype="<i4"))
        state, _ = step(chain, profile, state, ticks, np.zeros(1, dtype="<i4"))
        self.assertEqual(state[1, 1, 0], 400)
        self.assertFalse(profile.above_threshold(400))
        np.testing.assert_array_equal(state[2], 0)
        np.testing.assert_array_equal(state[4], 0)

    def test_oracle_overflow_does_not_mutate_input_snapshot(self):
        profile = Profile(amp_frac_bits=0, weight_frac_bits=1)
        loop = graph([0, 1], [0], [2])
        state = initial_state(1, 1)
        state[1, 0, 0] = I32_MAX
        before = state.copy()
        ticks = np.zeros(1, dtype="<i8")
        with self.assertRaises(OverflowError):
            step(loop, profile, state, ticks, np.array([I32_MAX], dtype="<i4"))
        np.testing.assert_array_equal(state, before)
        self.assertEqual(ticks[0], 0)


class GraphTests(unittest.TestCase):
    def test_accumulator_bound_uses_absolute_terms_even_when_they_cancel(self):
        graph([0, 3], [0, 0, 0], [I32_MAX, -I32_MAX, 4])
        with self.assertRaises(OverflowError):
            graph([0, 3], [0, 0, 0], [I32_MAX, -I32_MAX, 5])

    def test_wrapped_csr_differences_do_not_pass_validation(self):
        # All three np.diff results are nonnegative if computed in int64, even
        # though the offsets are invalid. Validate ranges before indexing.
        with self.assertRaises(ValueError):
            graph([0, I64_MAX, -I64_MAX, 0], [], [])

    def test_invalid_sources_and_asymmetric_weights_are_rejected(self):
        for pre, weights in (([-1], [1]), ([1], [1]), ([0], [-(1 << 31)])):
            with self.subTest(pre=pre, weights=weights), self.assertRaises(ValueError):
                graph([0, 1], pre, weights)

    def test_graph_loader_checks_size_and_preserves_input_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.bin"
            encoded = (struct.pack("<8sQQ", b"RINGSCSR", 2, 1)
                       + np.array([100, 200], dtype="<i8").tobytes()
                       + np.array([0, 0, 1], dtype="<i8").tobytes()
                       + np.array([0], dtype="<i4").tobytes()
                       + np.array([.5], dtype="<f8").tobytes())
            path.write_bytes(encoded)
            loaded = load_graph(path, 100, Profile(), keep_float=True)
            self.assertEqual(loaded.nodes, 2)
            self.assertEqual(loaded.stimulus, 0)
            self.assertEqual(loaded.weights[0], 1 << 23)
            self.assertEqual(loaded.float_weights[0], .5)
            self.assertEqual(len(loaded.source_sha256), 64)
            self.assertEqual(path.read_bytes(), encoded)
            path.write_bytes(encoded + b"unexpected")
            with self.assertRaisesRegex(ValueError, "length mismatch"):
                load_graph(path, 100, Profile())


if __name__ == "__main__":
    unittest.main()
