"""Canonical integer model. Floating point is used only at the input boundary."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json

import numpy as np

I32_MAX = (1 << 31) - 1
I64_MAX = (1 << 63) - 1
PHASE_MODULUS = 100 * (1 << 24)
PHASE_STEP = PHASE_MODULUS // 100
PHASE_QUARTER = PHASE_MODULUS // 4
PHASE_GAIN = 1093704441
FIELD_NAMES = ("phase", "output", "streak", "first_ms", "episodes", "duration_ms", "max_amp")


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def object_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def round_even(n: int, d: int) -> int:
    """Integer nearest, ties to even. Python ints deliberately form the oracle."""
    if d <= 0:
        raise ValueError("positive denominator required")
    q, r = divmod(abs(int(n)), int(d))
    if 2 * r > d or (2 * r == d and q % 2):
        q += 1
    return -q if n < 0 else q


def checked_i32(value: int) -> int:
    # Symmetric range keeps negation and absolute value defined on CPU and CUDA.
    if not -I32_MAX <= value <= I32_MAX:
        raise OverflowError("integer RINGS int32 range exceeded; choose a different profile")
    return int(value)


def wrap_phase(value: int) -> int:
    return (int(value) + PHASE_MODULUS // 2) % PHASE_MODULUS - PHASE_MODULUS // 2


@dataclass(frozen=True)
class Profile:
    amp_frac_bits: int = 24
    weight_frac_bits: int = 24
    threshold: str = "0.001"
    minimum: int = 5
    warmup_ms: int = 0

    def __post_init__(self) -> None:
        for name in ("amp_frac_bits", "weight_frac_bits", "minimum", "warmup_ms"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
            object.__setattr__(self, name, int(value))
        if not 0 <= self.amp_frac_bits <= 30 or not 1 <= self.weight_frac_bits <= 30:
            raise ValueError("amplitude bits must be 0..30; weight bits must be 1..30")
        f = Fraction(str(self.threshold))
        if f < 0 or f.numerator > I32_MAX or f.denominator > I32_MAX:
            raise ValueError("threshold must be a nonnegative rational with int32 numerator/denominator")
        if not 1 <= self.minimum <= I32_MAX or not 0 <= self.warmup_ms <= I32_MAX:
            raise ValueError("invalid minimum duration or warmup")
        object.__setattr__(self, "threshold", str(f))

    @property
    def amp_scale(self) -> int:
        return 1 << self.amp_frac_bits

    @property
    def threshold_fraction(self) -> Fraction:
        return Fraction(self.threshold)

    @property
    def coupling_denominator(self) -> int:
        return 5 * (1 << (self.weight_frac_bits - 1))

    def as_dict(self) -> dict:
        f = self.threshold_fraction
        return {"id": "rings-int32-phase-v1", "state_schema": 1,
                "amplitude_fraction_bits": self.amp_frac_bits,
                "weight_fraction_bits": self.weight_frac_bits,
                "rounding": "nearest-ties-to-even", "overflow": "reject",
                "phase_modulus": PHASE_MODULUS, "phase_baseline_step": PHASE_STEP,
                "phase_input_gain_numerator": PHASE_GAIN,
                "phase_input_gain_denominator": 1 << (self.amp_frac_bits + 12),
                "coupling_numerator": 2, "coupling_denominator": 5,
                "threshold_numerator": f.numerator, "threshold_denominator": f.denominator,
                "minimum_duration_ms": self.minimum, "warmup_ms": self.warmup_ms,
                "tick_ms": 1, "fields": list(FIELD_NAMES)}

    def phase_advance(self, phase: int, drive: int) -> int:
        checked_i32(drive)
        return wrap_phase(phase + PHASE_STEP +
                          round_even(drive * PHASE_GAIN, 1 << (self.amp_frac_bits + 12)))

    def above_threshold(self, amplitude: int) -> bool:
        f = self.threshold_fraction
        return amplitude * f.denominator > f.numerator * self.amp_scale


def quantize(values: np.ndarray, fractional_bits: int) -> np.ndarray:
    """Quantize finite binary64 input using exact power-of-two scaling and RNE.

    Reject before narrowing, rather than wrapping or clipping. Input preprocessing
    may still use float64; no floating operation occurs inside a simulation tick.
    """
    if not 0 <= fractional_bits <= 30:
        raise ValueError("fractional bits must be 0..30")
    source = np.asarray(values, dtype=np.float64)
    if not np.isfinite(source).all():
        raise ValueError("nonfinite model input")
    with np.errstate(over="ignore"):
        scaled = np.rint(np.ldexp(source, fractional_bits))
    if not np.isfinite(scaled).all() or np.any(np.abs(scaled) > I32_MAX):
        raise OverflowError("quantization exceeds symmetric int32 range; reduce fractional bits")
    return np.ascontiguousarray(scaled, dtype="<i4")
