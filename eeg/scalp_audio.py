"""Scalp-coordinate sonification of 28 independent RINGS activity channels.

Electrode geometry affects only sound frequencies. It does not alter network
physics, topology, coupling, stimulation, or activity generation. Every channel
uses the same configurable base carrier. Its activity controls amplitude; its
fixed normalized Euclidean distance from a named scalp reference controls an
equal-weight, symmetric detuned pair, up to +/-50 cents. Zero offset uses the
exact carrier, and phases follow absolute audio time, including silent periods.

Activity format: ASCII ``RINGSEGA``, little-endian uint32 samples, uint32 channels,
then little-endian float64 [sample, channel]. Rows follow montage signal order.
The fixed source rate is 1000 Hz: row 0 is the result at t=1 ms. Rendering starts
from a zero-amplitude endpoint at t=0, linearly interpolates amplitudes, and by
default adds one final millisecond of release to zero.

The complete mono mixture is spooled as float64 and normalized with one common
gain before PCM16 encoding. There is no channel/frame normalization, compressor,
or clipping. Memory is bounded by ``chunk_frames`` independently of duration.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any
import wave

import numpy as np

ACTIVITY_MAGIC = b"RINGSEGA"
ACTIVITY_RATE_HZ = 1000
CHANNEL_COUNT = 28
_HEADER = struct.Struct("<8sII")


@dataclass(frozen=True)
class Montage:
    """Signal rows retain their supplied CSV order; reference-only rows do not."""

    channels: list[str]
    coordinates_mm: np.ndarray
    distances_mm: np.ndarray
    offsets_normalized: np.ndarray
    reference: str
    reference_coordinates_mm: np.ndarray
    dmax_mm: float

    def mapping(self, *, carrier_hz: float = 220.0,
                spread_cents: float = 50.0) -> list[dict[str, Any]]:
        return _mapping(self, self.coordinates_mm, self.distances_mm, self.dmax_mm,
                        "mm", carrier_hz, spread_cents)


@dataclass(frozen=True)
class NativeMontage:
    """Relative geometry in one common, unspecified source coordinate scale.

    Native values are never identified as physical lengths. Only distance/Dmax
    determines the audio mapping; a common scale factor leaves it unchanged.
    """

    channels: list[str]
    coordinates_native: np.ndarray
    distances_native: np.ndarray
    offsets_normalized: np.ndarray
    reference: str
    reference_coordinates_native: np.ndarray
    dmax_native: float

    def mapping(self, *, carrier_hz: float = 220.0,
                spread_cents: float = 50.0) -> list[dict[str, Any]]:
        return _mapping(self, self.coordinates_native, self.distances_native,
                        self.dmax_native, "native", carrier_hz, spread_cents)


def _mapping(montage: Montage | NativeMontage, coordinates: np.ndarray,
             distances: np.ndarray, dmax: float, suffix: str,
             carrier_hz: float, spread_cents: float) -> list[dict[str, Any]]:
    low, high, cents = _frequencies(montage, carrier_hz, spread_cents)
    return [
        {"channel": name, "reference": montage.reference,
         f"x_{suffix}": float(coordinates[i, 0]),
         f"y_{suffix}": float(coordinates[i, 1]),
         f"z_{suffix}": float(coordinates[i, 2]),
         f"distance_{suffix}": float(distances[i]),
         f"dmax_{suffix}": dmax,
         "offset_normalized": float(montage.offsets_normalized[i]),
         "detuning_cents": float(cents[i]),
         "carrier_hz": float(carrier_hz),
         "lower_hz": float(low[i]), "upper_hz": float(high[i])}
        for i, name in enumerate(montage.channels)
    ]


@dataclass(frozen=True)
class _RenderResultBase:
    output: str
    sample_rate_hz: int
    samples: int
    duration_seconds: float
    activity_samples: int
    activity_rate_hz: int
    channels: int
    carrier_hz: float
    spread_cents: float
    release_ms: int
    peak_fraction: float
    raw_peak: float
    normalization_gain: float | None
    pcm_peak: int
    reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RenderResult(_RenderResultBase):
    dmax_mm: float


@dataclass(frozen=True)
class NativeRenderResult(_RenderResultBase):
    dmax_native: float
    coordinate_mode: str = "relative"
    coordinate_units: str = "unspecified"


def load_montage(path: str | Path, reference: str) -> Montage | NativeMontage:
    """Load exactly 28 signal rows and an optional reference-only coordinate row.

    CSV columns are either ``channel,x_mm,y_mm,z_mm`` for physical millimetres or
    ``channel,x_native,y_native,z_native`` for relative coordinates in one common
    unspecified scale, with optional ``role``. Mixed schemas are rejected.
    Relative geometry requires a positive finite Dmax. Missing or
    empty role means ``signal``; the only other allowed role is ``reference``.
    A reference-only row must name the requested reference and is excluded from
    signal count/order and Dmax. A reference may instead be one of the 28 signals.
    Labels are preserved, with case-insensitive duplicate/reference checking.
    Coordinates are supplied by the caller; no default/template positions are
    invented. Dmax is fixed from all signal coordinates, not activity-dependent.
    """
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("A named coordinate reference electrode is required")
    reference_key = reference.strip().casefold()
    rows: list[tuple[str, np.ndarray, str]] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if fields is None or len(set(fields)) != len(fields):
            raise ValueError("Missing or duplicate montage CSV headers")
        mm_axes = ("x_mm", "y_mm", "z_mm")
        native_axes = ("x_native", "y_native", "z_native")
        if set(fields).intersection(mm_axes) and set(fields).intersection(native_axes):
            raise ValueError("Mixed physical and native montage coordinate schemas")
        native = bool(set(fields).intersection(native_axes))
        axes = native_axes if native else mm_axes
        required = {"channel", *axes}
        if not required.issubset(fields) or set(fields) - required - {"role"}:
            raise ValueError("Montage requires channel,x_mm,y_mm,z_mm or channel,x_native,y_native,z_native and optional role")
        for line, row in enumerate(reader, 2):
            if None in row or any(row.get(field) is None for field in required):
                raise ValueError(f"Malformed montage row {line}")
            name = row["channel"].strip()
            if not name or name.casefold() in seen:
                raise ValueError(f"Empty or duplicate channel at row {line}")
            seen.add(name.casefold())
            role = (row.get("role") or "signal").strip().lower() or "signal"
            if role not in {"signal", "reference"}:
                raise ValueError(f"Unknown montage role at row {line}")
            if role == "reference" and name.casefold() != reference_key:
                raise ValueError("A reference-only row must name the requested reference")
            try:
                xyz = np.asarray([float(row[axis]) for axis in axes], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Nonnumeric montage coordinate at row {line}") from exc
            if not np.all(np.isfinite(xyz)):
                raise ValueError(f"Nonfinite montage coordinate at row {line}")
            rows.append((name, xyz, role))
    signals = [row for row in rows if row[2] == "signal"]
    if len(signals) != CHANNEL_COUNT:
        raise ValueError(f"Expected exactly {CHANNEL_COUNT} signal electrodes, found {len(signals)}")
    refs = [row for row in rows if row[0].casefold() == reference_key]
    if len(refs) != 1:
        raise ValueError(f"Reference electrode {reference!r} has no unique coordinate row")
    canonical_reference, ref_xyz, _ = refs[0]
    coordinates = np.stack([row[1] for row in signals])
    with np.errstate(over="ignore", invalid="ignore"):
        difference = coordinates - ref_xyz
        # Hypot avoids spurious square overflow/underflow at arbitrary native
        # scales. Keep the existing physical path and its outputs unchanged.
        distances = (np.hypot.reduce(difference, axis=1) if native
                     else np.linalg.norm(difference, axis=1))
    if not np.all(np.isfinite(distances)):
        raise ValueError("Electrode coordinates overflow Euclidean distance calculation")
    dmax = float(distances.max())
    if native and dmax <= 0:
        raise ValueError("Degenerate relative montage: Dmax must be positive")
    offsets = distances / dmax if dmax > 0 else np.zeros(CHANNEL_COUNT, dtype=np.float64)
    for array in (coordinates, distances, offsets, ref_xyz):
        array.setflags(write=False)
    montage_type = NativeMontage if native else Montage
    return montage_type([row[0] for row in signals], coordinates, distances, offsets,
                        canonical_reference, ref_xyz, dmax)


def _frequencies(montage: Montage | NativeMontage, carrier_hz: float,
                 spread_cents: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not math.isfinite(carrier_hz) or carrier_hz <= 0:
        raise ValueError("carrier_hz must be finite and positive")
    if not math.isfinite(spread_cents) or not 0 <= spread_cents <= 50:
        raise ValueError("spread_cents must be between 0 and 50")
    offsets = np.asarray(montage.offsets_normalized, dtype=np.float64)
    if offsets.shape != (CHANNEL_COUNT,) or len(montage.channels) != CHANNEL_COUNT:
        raise ValueError("Expected a 28-channel montage")
    if not np.all(np.isfinite(offsets)) or np.any(offsets < 0) or np.any(offsets > 1):
        raise ValueError("Montage offsets must be finite and in [0,1]")
    cents = offsets * spread_cents
    ratio = np.exp2(cents / 1200.0)
    return carrier_hz / ratio, carrier_hz * ratio, cents


def write_mapping_csv(montage: Montage | NativeMontage, output: str | Path, *,
                      carrier_hz: float = 220.0, spread_cents: float = 50.0) -> None:
    """Export the exact audio mapping, including fixed Dmax and shared carrier."""
    rows = montage.mapping(carrier_hz=carrier_hz, spread_cents=spread_cents)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _boundary(milliseconds: int, sample_rate_hz: int) -> int:
    return (milliseconds * sample_rate_hz + 999) // 1000


def _mix_interval(knots: np.ndarray, first_ms: int, sample_rate_hz: int,
                  low: np.ndarray, high: np.ndarray, cents: np.ndarray) -> np.ndarray:
    """Render a contiguous block of endpoint pairs using absolute sample time."""
    intervals = len(knots) - 1
    start = _boundary(first_ms, sample_rate_hz)
    end = _boundary(first_ms + intervals, sample_rate_hz)
    indexes = np.arange(start, end, dtype=np.int64)
    local = (indexes * 1000 - first_ms * sample_rate_hz) / float(sample_rate_hz)
    left = np.floor(local).astype(np.int64)
    fraction = local - left
    mix = np.zeros(end - start, dtype=np.float64)
    seconds = indexes.astype(np.float64) / sample_rate_hz
    with np.errstate(over="raise", invalid="raise"):
        for channel in range(CHANNEL_COUNT):
            if not np.any(knots[:, channel]):
                continue
            amplitude = ((1.0 - fraction) * knots[left, channel]
                         + fraction * knots[left + 1, channel])
            if cents[channel] == 0:
                tone = np.sin((2.0 * np.pi * low[channel]) * seconds)
            else:
                tone = 0.5 * (np.sin((2.0 * np.pi * low[channel]) * seconds)
                              + np.sin((2.0 * np.pi * high[channel]) * seconds))
            mix += amplitude * tone
    if not np.all(np.isfinite(mix)):
        raise ValueError("Audio mixture is nonfinite")
    return mix


def render_wav(activity_file: str | Path, montage: Montage | NativeMontage, output: str | Path, *,
               carrier_hz: float = 220.0, spread_cents: float = 50.0,
               sample_rate_hz: int = 44100, release_ms: int = 1,
               peak_fraction: float = 0.95, chunk_frames: int = 1000) -> RenderResult | NativeRenderResult:
    """Stream RINGSEGA activity into a globally normalized mono PCM16 WAV.

    ``sample_rate_hz`` is 44100 or 48000. ``release_ms`` is 0 or 1. The temporary
    float64 spool avoids source-amplitude overflow/underflow from premature
    float32 conversion; PCM scaling uses division by the measured peak before
    multiplication. ``normalization_gain`` is None only if the equivalent gain
    cannot be represented as a finite float64; audio remains correctly scaled.
    Frequencies reaching Nyquist are rejected, not silently dropped.
    """
    if type(sample_rate_hz) is not int or sample_rate_hz not in (44100, 48000):
        raise ValueError("sample_rate_hz must be 44100 or 48000")
    if type(release_ms) is not int or release_ms not in (0, 1):
        raise ValueError("release_ms must be 0 or 1")
    if type(chunk_frames) is not int or not 1 <= chunk_frames <= 10000:
        raise ValueError("chunk_frames must be an integer in [1,10000]")
    if not math.isfinite(peak_fraction) or not 0 < peak_fraction <= 1:
        raise ValueError("peak_fraction must be finite and in (0,1]")
    low, high, cents = _frequencies(montage, carrier_hz, spread_cents)
    if np.any(high >= sample_rate_hz / 2.0) or np.any(low <= 0):
        raise ValueError("Carrier/detuning reaches Nyquist or zero frequency")
    source = Path(activity_file)
    target = Path(output)
    if source.resolve() == target.resolve():
        raise ValueError("WAV output must not replace its activity input")
    with source.open("rb") as stream:
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError("Truncated RINGSEGA header")
        magic, activity_samples, channels = _HEADER.unpack(header)
        if magic != ACTIVITY_MAGIC or channels != CHANNEL_COUNT:
            raise ValueError("Expected RINGSEGA activity with 28 channels")
        expected_size = _HEADER.size + activity_samples * channels * 8
        if os.fstat(stream.fileno()).st_size != expected_size:
            raise ValueError("Activity file size does not match its header")
        audio_samples = _boundary(activity_samples + release_ms, sample_rate_hz)
        if audio_samples * 2 + 36 > 0xffffffff:
            raise ValueError("Audio exceeds classic RIFF/WAV size limit")
        target.parent.mkdir(parents=True, exist_ok=True)
        spool_path: Path | None = None
        wav_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix=".scalp-audio-", suffix=".f64",
                                             dir=target.parent, delete=False) as spool:
                spool_path = Path(spool.name)
                previous = np.zeros(channels, dtype=np.float64)
                done = 0
                raw_peak = 0.0
                while done < activity_samples:
                    count = min(chunk_frames, activity_samples - done)
                    block = np.fromfile(stream, dtype="<f8", count=count * channels).reshape(count, channels)
                    if not np.all(np.isfinite(block)) or np.any(block < 0):
                        raise ValueError("Activity amplitudes must be finite and nonnegative")
                    knots = np.vstack((previous, block))
                    try:
                        mix = _mix_interval(knots, done, sample_rate_hz, low, high, cents)
                    except FloatingPointError as exc:
                        raise ValueError("Audio amplitude overflow") from exc
                    raw_peak = max(raw_peak, float(np.max(np.abs(mix), initial=0)))
                    spool.write(mix.astype("<f8", copy=False).tobytes())
                    previous = block[-1].copy()
                    done += count
                if release_ms:
                    mix = _mix_interval(np.vstack((previous, np.zeros(channels))), done,
                                        sample_rate_hz, low, high, cents)
                    raw_peak = max(raw_peak, float(np.max(np.abs(mix), initial=0)))
                    spool.write(mix.astype("<f8", copy=False).tobytes())
            if spool_path.stat().st_size != audio_samples * 8:
                raise RuntimeError("Audio spool sample count mismatch")
            with tempfile.NamedTemporaryFile(prefix=".scalp-audio-", suffix=".wav",
                                             dir=target.parent, delete=False) as tmp:
                wav_path = Path(tmp.name)
            pcm_peak = 0
            with spool_path.open("rb") as spool, wave.open(str(wav_path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate_hz)
                wav.setnframes(audio_samples)
                remaining = audio_samples
                while remaining:
                    count = min(65536, remaining)
                    samples = np.fromfile(spool, dtype="<f8", count=count)
                    if len(samples) != count:
                        raise RuntimeError("Truncated audio spool")
                    scaled = (samples / raw_peak) * (32767.0 * peak_fraction) if raw_peak else np.zeros(count)
                    integers = np.rint(scaled)
                    if not np.all(np.isfinite(integers)) or np.any(np.abs(integers) > 32767):
                        raise RuntimeError("Unexpected PCM clipping")
                    pcm_peak = max(pcm_peak, int(np.max(np.abs(integers), initial=0)))
                    wav.writeframesraw(integers.astype("<i2").tobytes())
                    remaining -= count
            os.replace(wav_path, target)
            normalization_gain = 0.0 if raw_peak == 0 else peak_fraction / raw_peak
            if not math.isfinite(normalization_gain):
                normalization_gain = None
            result_type = NativeRenderResult if isinstance(montage, NativeMontage) else RenderResult
            dmax = montage.dmax_native if isinstance(montage, NativeMontage) else montage.dmax_mm
            return result_type(str(target), sample_rate_hz, audio_samples,
                                audio_samples / sample_rate_hz, activity_samples,
                                ACTIVITY_RATE_HZ, channels, float(carrier_hz), float(spread_cents),
                                release_ms, float(peak_fraction), raw_peak, normalization_gain,
                                pcm_peak, montage.reference, dmax)
        finally:
            for path in (spool_path, wav_path):
                if path is not None:
                    path.unlink(missing_ok=True)
