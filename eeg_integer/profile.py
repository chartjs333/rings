"""Canonical integer models (v1 int32 and v2 int64). Floating point is used only at the input boundary."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json

import numpy as np

I32_MAX = (1 << 31) - 1
I64_MAX = (1 << 63) - 1
U64_MAX = (1 << 64) - 1
_F64_I64_LIMIT = float(1 << 63)

# Profile v1 (rings-int32-phase-v1) constants
PHASE_MODULUS = 100 * (1 << 24)
PHASE_STEP = PHASE_MODULUS // 100
PHASE_QUARTER = PHASE_MODULUS // 4
PHASE_GAIN = 1093704441

# Profile v2 (rings-int64-phase-v2) constants
PHASE_MODULUS_64 = 100 * (1 << 52)
PHASE_STEP_64 = PHASE_MODULUS_64 // 100
PHASE_QUARTER_64 = PHASE_MODULUS_64 // 4
PHASE_GAIN_64 = 4697424805251201962  # RNE(2^68 / (20 * pi)), rel err 8.39e-20

FIELD_NAMES = ("phase", "output", "streak", "first_ms", "episodes", "duration_ms", "max_amp")
FIELD64_NAMES_V2 = ("phase", "output", "max_amp")
FIELD32_NAMES_V2 = ("streak", "first_ms", "episodes", "duration_ms")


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


def checked_i64(value: int) -> int:
    if not -I64_MAX <= value <= I64_MAX:
        raise OverflowError("integer RINGS int64 range exceeded; choose a different profile")
    return int(value)


def wrap_phase(value: int) -> int:
    return (int(value) + PHASE_MODULUS // 2) % PHASE_MODULUS - PHASE_MODULUS // 2


def wrap_phase_64(value: int) -> int:
    return (int(value) + PHASE_MODULUS_64 // 2) % PHASE_MODULUS_64 - PHASE_MODULUS_64 // 2


@dataclass(frozen=True)
class Profile:
    amp_frac_bits: int = 24
    weight_frac_bits: int = 24
    threshold: str = "0.001"
    minimum: int = 5
    warmup_ms: int = 0
    version: int = 1

    def __post_init__(self) -> None:
        for name in ("amp_frac_bits", "weight_frac_bits", "minimum", "warmup_ms", "version"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
            object.__setattr__(self, name, int(value))
        if self.version == 1:
            if not 0 <= self.amp_frac_bits <= 30 or not 1 <= self.weight_frac_bits <= 30:
                raise ValueError("amplitude bits must be 0..30; weight bits must be 1..30")
        elif self.version == 2:
            if not 0 <= self.amp_frac_bits <= 56 or not 1 <= self.weight_frac_bits <= 56:
                raise ValueError("v2 amplitude bits must be 0..56; weight bits must be 1..56")
        else:
            raise ValueError("profile version must be 1 or 2")
        f = Fraction(str(self.threshold))
        if f < 0 or f.numerator > I32_MAX or f.denominator > I32_MAX:
            raise ValueError("threshold must be a nonnegative rational with int32 numerator/denominator")
        if not 1 <= self.minimum <= I32_MAX or not 0 <= self.warmup_ms <= I32_MAX:
            raise ValueError("invalid minimum duration or warmup")
        object.__setattr__(self, "threshold", str(f))

    @classmethod
    def v2(cls, amp_frac_bits: int = 48, weight_frac_bits: int = 54,
           threshold: str = "0.001", minimum: int = 5, warmup_ms: int = 0) -> "Profile":
        return cls(amp_frac_bits=amp_frac_bits, weight_frac_bits=weight_frac_bits,
                   threshold=threshold, minimum=minimum, warmup_ms=warmup_ms, version=2)

    @property
    def is_v2(self) -> bool:
        return self.version == 2

    @property
    def bit_width(self) -> int:
        return 64 if self.version == 2 else 32

    @property
    def amp_scale(self) -> int:
        return 1 << self.amp_frac_bits

    @property
    def threshold_fraction(self) -> Fraction:
        return Fraction(self.threshold)

    @property
    def coupling_denominator(self) -> int:
        return 5 * (1 << (self.weight_frac_bits - 1))

    @property
    def phase_modulus(self) -> int:
        return PHASE_MODULUS_64 if self.version == 2 else PHASE_MODULUS

    @property
    def phase_step(self) -> int:
        return PHASE_STEP_64 if self.version == 2 else PHASE_STEP

    @property
    def phase_quarter(self) -> int:
        return PHASE_QUARTER_64 if self.version == 2 else PHASE_QUARTER

    @property
    def phase_gain(self) -> int:
        return PHASE_GAIN_64 if self.version == 2 else PHASE_GAIN

    @property
    def phase_gain_shift(self) -> int:
        return (self.amp_frac_bits + 16) if self.version == 2 else (self.amp_frac_bits + 12)

    def as_dict(self) -> dict:
        f = self.threshold_fraction
        if self.version == 2:
            return {"id": "rings-int64-phase-v2", "state_schema": 2,
                    "amplitude_fraction_bits": self.amp_frac_bits,
                    "weight_fraction_bits": self.weight_frac_bits,
                    "rounding": "nearest-ties-to-even", "overflow": "reject",
                    "phase_modulus": PHASE_MODULUS_64, "phase_baseline_step": PHASE_STEP_64,
                    "phase_input_gain_numerator": PHASE_GAIN_64,
                    "phase_input_gain_denominator": 1 << (self.amp_frac_bits + 16),
                    "coupling_numerator": 2, "coupling_denominator": 5,
                    "threshold_numerator": f.numerator, "threshold_denominator": f.denominator,
                    "minimum_duration_ms": self.minimum, "warmup_ms": self.warmup_ms,
                    "tick_ms": 1, "fields": list(FIELD_NAMES)}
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
        if self.version == 2:
            checked_i64(drive)
            return wrap_phase_64(phase + PHASE_STEP_64 +
                                 round_even(drive * PHASE_GAIN_64, 1 << (self.amp_frac_bits + 16)))
        checked_i32(drive)
        return wrap_phase(phase + PHASE_STEP +
                          round_even(drive * PHASE_GAIN, 1 << (self.amp_frac_bits + 12)))

    def above_threshold(self, amplitude: int) -> bool:
        f = self.threshold_fraction
        return amplitude * f.denominator > f.numerator * self.amp_scale


def quantize(values: np.ndarray, fractional_bits: int, *, width: int = 32) -> np.ndarray:
    """Quantize finite binary64 input using exact power-of-two scaling and RNE.

    Reject before narrowing, rather than wrapping or clipping. Input preprocessing
    may still use float64; no floating operation occurs inside a simulation tick.
    """
    if width not in (32, 64):
        raise ValueError("width must be 32 or 64")
    max_bits = 30 if width == 32 else 56
    if not 0 <= fractional_bits <= max_bits:
        raise ValueError(f"fractional bits must be 0..{max_bits}")
    source = np.asarray(values, dtype=np.float64)
    if not np.isfinite(source).all():
        raise ValueError("nonfinite model input")
    with np.errstate(over="ignore"):
        scaled = np.rint(np.ldexp(source, fractional_bits))
    if width == 32:
        if not np.isfinite(scaled).all() or np.any(np.abs(scaled) > I32_MAX):
            raise OverflowError("quantization exceeds symmetric int32 range; reduce fractional bits")
        return np.ascontiguousarray(scaled, dtype="<i4")
    if not np.isfinite(scaled).all() or np.any(np.abs(scaled) >= _F64_I64_LIMIT):
        raise OverflowError("quantization exceeds symmetric int64 range; reduce fractional bits")
    out = np.ascontiguousarray(scaled, dtype="<i8")
    if np.any(out == -(1 << 63)):
        raise OverflowError("quantization exceeds symmetric int64 range; reduce fractional bits")
    return out
