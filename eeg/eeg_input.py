"""Read EEG and write signed 1 ms RINGSEEG drives; Python 3.10+.

CSV: time_s followed by named channels, default amplitude unit microvolts.
EEGLAB: standard MATLAB .set (EEG struct or top-level fields), embedded data or
modern little-endian float32 .fdt, with data shaped channels x points x epochs
in MATLAB column order. MATLAB v7.3 requires optional pymatreader/h5py; known
dict-of-columns structs are supported and ambiguous structures fail explicitly. Other file
formats need MNE. EEGLAB data are microvolts; MNE data are volts.

No bandpass, notch, DC removal, baseline subtraction, rectification, clipping,
or filename-derived processing is applied. Only polyphase FIR resampling to
1000 Hz, optional explicit average reference, and uV / scale_uv are performed.
The acquisition reference is reported, never guessed. The caller must enforce
comparable references/montages across recordings. Coordinates are returned as
source metadata, without inferring units or replacing a missing montage.

Sources: eeglab.org/tutorials/ConceptsGuide/Data_Structures.html;
sccn/eeglab functions/popfunc/pop_saveset.m and adminfunc/eeg_getdatact.m;
mne-tools/mne-python mne/io/eeglab/eeglab.py (modern .fdt layout);
docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html.
Some older EEGLAB wiki text describes the transposed legacy .dat layout: this
reader follows current EEGLAB and MNE code and explicitly rejects .dat files.
"""
from __future__ import annotations

import csv
from fractions import Fraction
import hashlib
import importlib
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import warnings

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

TARGET_HZ = 1000
CHANNELS = 28


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value, label: str, *, positive=False) -> float:
    a = np.asarray(value)
    if a.size != 1 or np.iscomplexobj(a):
        raise ValueError(label + " must be a finite scalar")
    try:
        n = float(a.reshape(-1)[0])
    except (TypeError, ValueError) as exc:
        raise ValueError(label + " must be a finite scalar") from exc
    if not math.isfinite(n) or (positive and n <= 0):
        raise ValueError(label + " must be finite" + (" and positive" if positive else ""))
    return n


def _integer(value, label: str, minimum=0) -> int:
    n = _number(value, label)
    if isinstance(value, (bool, np.bool_)) or n != int(n) or n < minimum:
        raise ValueError(label + " must be an integer >= " + str(minimum))
    return int(n)


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, float, int, bool)):
        return value
    return str(value)


def _records(value) -> list[dict]:
    if value is None:
        return []
    if isinstance(value, dict):
        if not value:
            return []
        # pymatreader represents some struct arrays as dictionaries of columns.
        # Use an unambiguous scalar-per-record field, not arbitrary field lengths
        # (an epoch's event list, for example, may itself be vector-valued).
        anchor = "labels" if "labels" in value else "latency" if "latency" in value else None
        if anchor is None or not isinstance(value[anchor], (list, tuple, np.ndarray)):
            return [value]
        def column(item):
            if isinstance(item, np.ndarray):
                if item.ndim == 0:
                    return None
                if item.size == 0:
                    return []
                if item.ndim > 1 and not (item.ndim == 2 and 1 in item.shape):
                    raise ValueError("Unsupported MATLAB columnar struct shape; re-save as MATLAB v7 .set")
                return list(item.reshape(-1))
            return list(item) if isinstance(item, (list, tuple)) else None
        anchors = column(value[anchor])
        if anchors is None:
            return [value]
        count = len(anchors)
        columns = {key: column(item) for key, item in value.items()}
        for key, items in columns.items():
            if items is not None and len(items) not in {0, count}:
                raise ValueError(f"MATLAB columnar struct field {key} has inconsistent length")
        return [{key: columns[key][index] if columns[key] else item for key, item in value.items()}
                for index in range(count)]
    if isinstance(value, np.void) and value.dtype.names:
        return [{key: value[key] for key in value.dtype.names}]
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            return [{key: item[key] for key in value.dtype.names} for item in value.reshape(-1)]
        value = value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        if not all(isinstance(row, dict) for row in value):
            raise ValueError("Expected a MATLAB struct array")
        return list(value)
    raise ValueError("Expected a MATLAB struct array")


def _labels(names, label: str) -> list[str]:
    result = []
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(label + " contains an empty/non-string channel name")
        result.append(name.strip())
    folded = [name.casefold() for name in result]
    if len(folded) != len(set(folded)):
        raise ValueError(label + " has duplicate channel names (case-insensitive)")
    return result


def normalize_event_code(value) -> str:
    """Exact normalization: 10, 10.0 and 'S 10' match; 1 never matches 10."""
    a = np.asarray(value)
    if a.size != 1:
        raise ValueError("Event code must be one numeric value or label")
    value = a.reshape(-1)[0]
    text = str(value).strip()
    if not text:
        raise ValueError("Empty event code")
    match = re.fullmatch(r"(?:S\s*)?([+-]?\d+)(?:\.0+)?", text, re.IGNORECASE)
    if match:
        return str(int(match.group(1)))
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        raise ValueError("Nonfinite event code")
    return text  # Non-numeric labels are case-sensitive exact strings.


def _load_set(path: Path) -> dict:
    backend = "scipy.io.loadmat"
    try:
        document = loadmat(path, simplify_cells=True)
    except NotImplementedError as exc:
        try:
            from pymatreader import read_mat
        except ImportError as missing:
            raise ValueError("MATLAB v7.3 .set requires pymatreader and h5py; install them or re-save as MATLAB v7 .set") from missing
        document = read_mat(str(path))
        backend = "pymatreader.read_mat"
    if not isinstance(document, dict):
        raise ValueError("Unsupported MATLAB document; expected a dictionary of fields")
    eeg = document.get("EEG", document)
    if not isinstance(eeg, dict):
        structures = _records(eeg)
        if len(structures) != 1:
            raise ValueError("Expected one EEGLAB EEG structure")
        eeg = structures[0]
    required = {"nbchan", "pnts", "trials", "srate", "chanlocs", "data"}
    if not required.issubset(eeg):
        raise ValueError("Missing EEGLAB fields: " + ", ".join(sorted(required - eeg.keys())))
    return {**eeg, "_rings_mat_backend": backend}


def _set_info(eeg: dict) -> dict:
    n = _integer(eeg["nbchan"], "EEG.nbchan", 1)
    p = _integer(eeg["pnts"], "EEG.pnts", 1)
    trials = _integer(eeg["trials"], "EEG.trials", 1)
    rate = _number(eeg["srate"], "EEG.srate", positive=True)
    locs = _records(eeg["chanlocs"])
    if len(locs) != n:
        raise ValueError("EEG.chanlocs count differs from nbchan")
    names = _labels([c.get("labels") for c in locs], "EEG.chanlocs")
    channel_types = []
    for item in locs:
        value = item.get("type")
        array = np.asarray(value)
        if value is None or array.size == 0:
            channel_types.append("")
        elif array.size == 1 and isinstance(array.reshape(-1)[0], (str, np.str_)):
            channel_types.append(str(array.reshape(-1)[0]).strip().casefold())
        else:
            raise ValueError("EEG.chanlocs type must be a text label or empty")
    events = []
    for item in _records(eeg.get("event")):
        if "type" not in item or "latency" not in item:
            raise ValueError("EEGLAB event needs type and 1-based latency")
        events.append({"code": normalize_event_code(item["type"]),
                       "type": _json_value(item["type"]),
                       "latency": _number(item["latency"], "event latency")})
    geometry = [{key: _json_value(value) for key, value in item.items()
                 if key in {"labels", "X", "Y", "Z", "theta", "radius", "sph_theta",
                            "sph_phi", "sph_radius", "type", "ref", "urchan"}}
                for item in locs]
    return {"reader": "scipy-eeglab", "source_channels": names, "nbchan": n,
            "channel_types": channel_types,
            "mat_backend": eeg.get("_rings_mat_backend", "scipy.io.loadmat"),
            "pnts": p, "trials": trials, "source_sfreq_hz": rate,
            "is_epoched": trials > 1 or bool(_records(eeg.get("epoch"))),
            "source_reference": _json_value(eeg.get("ref")), "chanlocs": geometry,
            "chaninfo": _json_value(eeg.get("chaninfo", {})), "events": events,
            "xmin_s": _number(eeg.get("xmin", 0), "EEG.xmin"),
            "source_unit": "uV", "coordinate_units": "not inferred"}


def inspect_eeglab(recording: Path) -> dict:
    """Metadata preflight, without reading external .fdt samples.

    ``storage`` identifies embedded arrays or modern float32-LE FDT storage.
    ``sidecar`` is None for embedded arrays; otherwise it has filename,
    expected_bytes, exists, actual_bytes (None if missing), and size_matches.
    Missing/truncated sidecars are reported here and rejected when reading data.
    The SET itself is decoded; this does not claim to avoid embedded data reads.
    No subject/history fields or physical coordinate units are inferred.
    """
    recording = Path(recording)
    eeg = _load_set(recording)
    info = _set_info(eeg)
    info.update(_storage_info(eeg["data"], recording, info))
    return info


def _storage_info(data, path: Path, info: dict) -> dict:
    if not isinstance(data, str):
        return {"storage": "embedded_matlab_array", "sidecar": None}
    # Resolve the basename beside the SET, never an old acquisition-machine path.
    name = data.replace("\\", "/").split("/")[-1]
    if Path(name).suffix.lower() != ".fdt":
        raise ValueError("Only modern little-endian float32 .fdt sidecars are supported; re-save legacy .dat in EEGLAB")
    sidecar = path.parent / name
    exists = sidecar.is_file()
    actual = sidecar.stat().st_size if exists else None
    expected = info["nbchan"] * info["pnts"] * info["trials"] * 4
    return {"storage": "external_float32_le_fdt_matlab_column_order",
            "sidecar": {"filename": name, "expected_bytes": expected,
                        "exists": exists, "actual_bytes": actual,
                        "size_matches": actual == expected}}


def _boundary_cuts(info: dict) -> dict[int, list[int]]:
    """Index cuts in O(events + cuts log cuts), without scanning per epoch."""
    points = _integer(info["pnts"], "pnts", 1)
    trials = _integer(info.get("trials", 1), "trials", 1)
    total = points * trials
    cuts: dict[int, set[int]] = {}
    for event in info.get("events", []):
        if str(event["code"]).casefold() != "boundary":
            continue
        latency = _number(event["latency"], "boundary latency")
        # Standard EEGLAB endpoint boundaries are 0.5 and total+0.5.
        # Integer zero is also an unambiguous before-first-sample endpoint.
        if not 0 <= latency <= total + 0.5:
            raise ValueError("EEGLAB boundary latency is outside the stored recording")
        cut = math.floor(latency)
        epoch, local = divmod(cut, points)
        if local:  # Epoch endpoints are already independent reset boundaries.
            cuts.setdefault(epoch, set()).add(local)
    return {epoch: sorted(local) for epoch, local in cuts.items()}


def recording_segments(info: dict, first_seconds: float | None = None) -> list[tuple[int, int, int]]:
    """Return every continuous stored segment as (epoch, start, exclusive stop).

    Indices are zero-based and local to each epoch, in stored chronological order;
    epochs are never joined. EEGLAB boundary latency L is on the concatenated
    1-based sample timeline and cuts after floor(L): 100.5 and integer 100 both
    split [0,100) from [100,...). Endpoint events create no empty segments.
    Boundary durations describe removed data, not further samples to discard.

    ``first_seconds`` limits the total retained *stored* samples to
    floor(seconds * source_sfreq_hz), across all gaps and epochs. Missing time is
    neither synthesized nor charged against this budget. No limit retains every
    source sample exactly once, including segments shorter than one millisecond.
    """
    points = _integer(info["pnts"], "pnts", 1)
    trials = _integer(info.get("trials", 1), "trials", 1)
    rate = _number(info["source_sfreq_hz"], "source sampling rate", positive=True)
    remaining = points * trials
    if first_seconds is not None:
        seconds = _number(first_seconds, "first_seconds", positive=True)
        budget = math.floor(Fraction(str(seconds)) * Fraction(str(rate)))
        if budget < 1:
            raise ValueError("first_seconds retains no complete source samples")
        remaining = min(remaining, budget)
    cuts = _boundary_cuts(info)
    result = []
    for epoch in range(trials):
        start = 0
        for stop in [*cuts.get(epoch, ()), points]:
            selected_stop = min(stop, start + remaining)
            if selected_stop > start:
                result.append((epoch, start, selected_stop))
                remaining -= selected_stop - start
            if remaining == 0:
                return result
            start = stop
    return result


def _read_eeglab(path: Path, epoch: int | None) -> tuple[np.ndarray, dict, list[Path]]:
    eeg = _load_set(path)
    info = _set_info(eeg)
    n, p, trials = info["nbchan"], info["pnts"], info["trials"]
    if info["is_epoched"] and epoch is None:
        raise ValueError(f"EEGLAB file contains {trials} epochs: select epoch=0..{trials-1}; epochs are never concatenated")
    selected = 0 if epoch is None else _integer(epoch, "epoch", 0)
    if selected >= trials:
        raise ValueError("epoch is outside this EEGLAB recording")
    data = eeg["data"]
    paths = [path]
    info.update(_storage_info(data, path, info))
    if isinstance(data, str):
        sidecar_name = info["sidecar"]["filename"]
        sidecar = path.parent / sidecar_name
        if not info["sidecar"]["exists"]:
            raise ValueError("Missing EEGLAB sidecar: place " + sidecar_name + " beside the .set file")
        if not info["sidecar"]["size_matches"]:
            raise ValueError("EEGLAB .fdt size does not match nbchan*pnts*trials float32 values")
        data = np.memmap(sidecar, mode="r", dtype="<f4", shape=(n, p, trials), order="F")
        paths.append(sidecar)
        info["storage"] = "external_float32_le_fdt_matlab_column_order"
    else:
        data = np.asarray(data)
        expected = tuple(d for d in (n, p, trials) if d != 1)
        if np.iscomplexobj(data) or data.dtype.kind not in "fiu" or data.shape != expected:
            raise ValueError("Embedded EEG.data shape must be channels x points x epochs")
        data = data.reshape((n, p, trials), order="F")
        info["storage"] = "embedded_matlab_array"
    result = np.array(data[:, :, selected].T, dtype=np.float64, copy=True)
    info["selected_epoch"] = selected if trials > 1 or epoch is not None else None
    return result, info, paths


def _read_csv(path: Path, unit: str) -> tuple[np.ndarray, dict, list[Path]]:
    unit_scale = {"uV": 1.0, "µV": 1.0, "μV": 1.0, "mV": 1000.0, "V": 1e6}
    if unit not in unit_scale:
        raise ValueError("csv_unit must be uV, mV, or V")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        if not header or header[0] != "time_s":
            raise ValueError("CSV requires time_s as its first column, followed by channel labels")
        names = _labels(header[1:], "CSV header")
        rows = []
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"CSV row {line} has the wrong number of fields")
            try:
                rows.append([float(value) for value in row])
            except ValueError as exc:
                raise ValueError(f"CSV row {line} contains a nonnumeric value") from exc
    if len(rows) < 2:
        raise ValueError("Recording needs at least two samples")
    array = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("CSV timestamps/data must all be finite")
    times = array[:, 0]
    if np.any(np.diff(times) <= 0):
        raise ValueError("CSV time_s must be strictly increasing; sorting is not performed")
    dt = (times[-1] - times[0]) / (len(times) - 1)
    ideal = times[0] + np.arange(len(times)) * dt
    if not np.allclose(times, ideal, rtol=0, atol=max(1e-9, dt * 1e-5)):
        raise ValueError("CSV sampling must be uniform; resample irregular timestamps explicitly first")
    values = array[:, 1:] * unit_scale[unit]
    return values, {"reader": "csv", "source_channels": names, "source_sfreq_hz": 1 / dt,
                    "source_reference": None, "source_unit": unit, "xmin_s": float(times[0]),
                    "trials": 1, "selected_epoch": None, "events": []}, [path]


def _read_mne(path: Path) -> tuple[np.ndarray, dict, list[Path]]:
    try:
        mne = importlib.import_module("mne")
    except ImportError as exc:
        raise ValueError("This format requires MNE: install mne, or export canonical CSV / EEGLAB .set") from exc
    suffix = path.suffix.lower()
    readers = {".edf": "read_raw_edf", ".bdf": "read_raw_bdf", ".vhdr": "read_raw_brainvision",
               ".fif": "read_raw_fif"}
    if path.name.lower().endswith(".fif.gz"):
        suffix = ".fif"
    if suffix not in readers:
        raise ValueError("Supported recordings: .csv, .set, .edf, .bdf, .vhdr, .fif, .fif.gz")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw = getattr(mne.io, readers[suffix])(str(path), preload=False, verbose="ERROR")
    try:
        if any("not unique" in str(w.message).lower() for w in caught):
            raise ValueError("Recording contains duplicate channel names")
        names = _labels(raw.ch_names, "MNE channels")
        values = raw.get_data(reject_by_annotation="NaN").T * 1e6
        info = {"reader": "mne", "mne_version": mne.__version__, "source_channels": names,
                "source_sfreq_hz": float(raw.info["sfreq"]), "source_reference": None,
                "source_unit": "V", "xmin_s": 0.0, "trials": 1, "selected_epoch": None,
                "channel_types": raw.get_channel_types(), "bad_channels": list(raw.info["bads"]),
                "events": [], "custom_reference_applied_flag": int(raw.info.get("custom_ref_applied", 0))}
        filenames = [Path(p) for p in raw.filenames if p is not None]
        return values, info, list(dict.fromkeys([path, *filenames]))
    finally:
        raw.close()


def _window(info: dict, n: int, *, event_code, event_occurrence, window_start_ms,
            window_ms, max_seconds, epoch) -> tuple[int, int, dict]:
    rate = info["source_sfreq_hz"]
    start_ms = _number(window_start_ms, "window_start_ms")
    occurrence = _integer(event_occurrence, "event_occurrence", 1)
    event = None
    anchor = 0.0
    if event_code is not None:
        if info["reader"] != "scipy-eeglab":
            raise ValueError("Event locking currently supports continuous EEGLAB .set only")
        if info.get("is_epoched", False) or info["trials"] != 1 or epoch is not None:
            raise ValueError("Event locking plus epoch selection is unsupported; select a continuous .set or one epoch without event_code")
        wanted = normalize_event_code(event_code)
        matched = sorted((e for e in info["events"] if e["code"] == wanted), key=lambda e: e["latency"])
        if len(matched) < occurrence:
            raise ValueError(f"Event code {wanted!r} occurrence {occurrence} absent; found {len(matched)}")
        event = matched[occurrence - 1]
        if not 1 <= event["latency"] <= n:
            raise ValueError("Selected event latency is outside the recording")
        anchor = event["latency"] - 1.0
    elif occurrence != 1:
        raise ValueError("event_occurrence requires event_code")
    start_exact = anchor + start_ms * rate / 1000
    if window_ms is not None and max_seconds is not None:
        raise ValueError("Choose window_ms or max_seconds, not both")
    requested_duration = None
    if window_ms is not None:
        requested_duration = _number(window_ms, "window_ms", positive=True) / 1000
        stop_exact = start_exact + requested_duration * rate
        if stop_exact > n + 1e-8:
            raise ValueError("Requested window ends outside the recording")
    elif max_seconds is not None:
        requested_duration = _number(max_seconds, "max_seconds", positive=True)
        stop_exact = min(float(n), start_exact + requested_duration * rate)
    else:
        stop_exact = float(n)
    if start_exact < -1e-8 or start_exact >= n or stop_exact <= start_exact:
        raise ValueError("Requested window is outside the recording")
    # Include samples whose timestamps lie in the half-open requested interval.
    start = int(math.ceil(max(0.0, start_exact) - 1e-9))
    stop = min(n, int(math.ceil(stop_exact - 1e-9)))
    if stop - start < 2:
        raise ValueError("Selected window must contain at least two source samples")
    _check_continuous(info, start, stop)
    return start, stop, {"start_sample_zero_based": start, "stop_sample_exclusive": stop,
                         "requested_window_start_ms": start_ms, "requested_window_ms": window_ms,
                         "requested_max_seconds": max_seconds, "selected_event": event,
                         "event_occurrence": occurrence if event else None,
                         "requested_duration_s": requested_duration,
                         "source_start_time_s": info.get("xmin_s", 0) + start / rate}


def _check_continuous(info: dict, start: int, stop: int) -> None:
    if info["reader"] == "scipy-eeglab":
        selected = info.get("selected_epoch") or 0
        if any(start < cut < stop for cut in _boundary_cuts(info).get(selected, ())):
            raise ValueError("Selected window crosses an EEGLAB boundary/discontinuity; choose a window within one continuous segment")


def _sample_window(info: dict, n: int, sample_range) -> tuple[int, int, dict]:
    if not isinstance(sample_range, (tuple, list)) or len(sample_range) != 2:
        raise ValueError("sample_range must be (start, stop) source sample indices")
    start, stop = (_integer(v, "sample_range index", 0) for v in sample_range)
    if not 0 <= start < stop <= n:
        raise ValueError("sample_range must be nonempty and inside the selected epoch/recording")
    _check_continuous(info, start, stop)
    return start, stop, {"start_sample_zero_based": start, "stop_sample_exclusive": stop,
                        "sample_range": [start, stop], "selection": "exact_source_samples",
                        "requested_window_start_ms": None, "requested_window_ms": None,
                        "requested_max_seconds": None, "requested_duration_s": None,
                        "selected_event": None, "event_occurrence": None,
                        "source_start_time_s": info.get("xmin_s", 0) + start / info["source_sfreq_hz"]}


def prepare_drive(recording: Path, montage_names: list[str], output: Path, *,
                  scale_uv: float = 100.0, csv_unit: str = "uV",
                  reference: str = "as_recorded", allow_extra_channels: bool = False,
                  max_seconds: float | None = None, epoch: int | None = None,
                  event_code: str | None = None, event_occurrence: int = 1,
                  window_start_ms: int = 0, window_ms: int | None = None,
                  sample_range: tuple[int, int] | None = None) -> dict:
    """Write RINGSEEG + <II(samples,28) + sample-major little-endian float64.

    montage_names contains exactly 28 signal channels, no geometry-only reference
    electrode. Matching ignores case and surrounding whitespace, but applies no
    alias, bipolar, or template inference. Extra channels require explicit opt-in.
    Output is signed microvolts / scale_uv. Caller owns reference/group policy.
    Samples cover [0,N/fs) at k/1000; reported duration includes the final 1 ms
    integration interval. Polyphase FIR uses linear boundary extension. A window
    or preview limits the output to complete 1 ms intervals within its duration.
    Exact ``sample_range=(start,stop)`` uses source indices without time rounding,
    retaining all selected samples. It cannot be combined with event/time windows.
    Independent segments produce ceil(N*1000/fs) output ticks; the last integration
    interval can extend less than 1 ms beyond source duration. A one-sample segment
    uses constant edge extension instead of undefined linear extrapolation.
    """
    recording, output = Path(recording), Path(output)
    if recording.resolve() == output.resolve():
        raise ValueError("Output must not overwrite the recording")
    names = _labels(montage_names, "montage_names")
    if len(names) != CHANNELS:
        raise ValueError("montage_names must contain exactly 28 signal channels")
    scale = _number(scale_uv, "scale_uv", positive=True)
    if reference not in {"as_recorded", "average"}:
        raise ValueError("reference must be as_recorded or explicit average")
    if sample_range is not None and (event_code is not None or event_occurrence != 1
            or window_start_ms != 0 or window_ms is not None or max_seconds is not None):
        raise ValueError("sample_range is mutually exclusive with event/time windows and max_seconds")
    if recording.suffix.lower() == ".set":
        values, info, sources = _read_eeglab(recording, epoch)
    else:
        if epoch is not None:
            raise ValueError("epoch selection currently supports EEGLAB .set only")
        values, info, sources = (_read_csv(recording, csv_unit) if recording.suffix.lower() == ".csv"
                                 else _read_mne(recording))
    if any(output.resolve() == source.resolve() for source in sources):
        raise ValueError("Output must not overwrite an input/sidecar")
    source_names = _labels(info["source_channels"], "recording")
    lookup = {name.casefold(): i for i, name in enumerate(source_names)}
    missing = [name for name in names if name.casefold() not in lookup]
    extra = [name for name in source_names if name.casefold() not in {n.casefold() for n in names}]
    if missing:
        raise ValueError("Missing montage channels: " + ", ".join(missing))
    if extra and not allow_extra_channels:
        raise ValueError("Unhandled extra channels: " + ", ".join(extra) + "; explicitly allow_extra_channels=True to exclude them")
    picks = [lookup[name.casefold()] for name in names]
    allowed_types = {"eeg", ""} if info["reader"] == "scipy-eeglab" else {"eeg"}
    if "channel_types" in info and any(info["channel_types"][i] not in allowed_types for i in picks):
        raise ValueError("Selected montage channels must be typed EEG")
    if {name.casefold() for name in info.get("bad_channels", [])} & {name.casefold() for name in names}:
        raise ValueError("Selected montage includes channels marked bad")
    if sample_range is None:
        start, stop, window = _window(info, len(values), event_code=event_code,
            event_occurrence=event_occurrence, window_start_ms=window_start_ms,
            window_ms=window_ms, max_seconds=max_seconds, epoch=epoch)
    else:
        start, stop, window = _sample_window(info, len(values), sample_range)
    values = np.array(values[start:stop, picks], dtype=np.float64, copy=True)
    if values.ndim != 2 or values.shape[1] != CHANNELS or not np.isfinite(values).all():
        raise ValueError("Selected EEG data must be finite; bad/NaN segments are not interpolated")
    if reference == "average":
        values -= values.mean(axis=1, keepdims=True)
    rate = _number(info["source_sfreq_hz"], "source sampling rate", positive=True)
    ratio = Fraction(TARGET_HZ / rate).limit_denominator(10000)
    if max(ratio.numerator, ratio.denominator) > 20000 or not math.isclose(
            float(ratio), TARGET_HZ / rate, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Sampling rate cannot be represented safely for 1000 Hz polyphase resampling")
    source_samples = len(values)
    extension = "edge" if source_samples == 1 else "line"
    if ratio != 1:
        values = resample_poly(values, ratio.numerator, ratio.denominator, axis=0,
                               window=("kaiser", 5.0), padtype=extension)
    limit_s = window["requested_duration_s"]
    if limit_s is not None:
        values = values[:int(math.floor(limit_s * TARGET_HZ + 1e-9))]
    if not len(values) or len(values) > 2**32 - 1:
        raise ValueError("Output sample count must fit uint32 and contain at least one 1 ms tick")
    with np.errstate(over="ignore", invalid="ignore"):
        drive = np.ascontiguousarray(values / scale, dtype="<f8")
    if not np.isfinite(drive).all():
        raise ValueError("Resampling/scaling produced nonfinite output")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(b"RINGSEEG")
            handle.write(struct.pack("<II", len(drive), CHANNELS))
            handle.write(drive.tobytes(order="C"))
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    metadata = {key: value for key, value in info.items() if key != "events"}
    metadata.update({"format": "RINGSEEG-v1", "samples": len(drive), "n_channels": CHANNELS,
        "channels": names, "excluded_channels": extra, "sfreq_hz": TARGET_HZ,
        "source_samples_selected": source_samples, "source_duration_s": source_samples / rate,
        "source_last_sample_time_s": window["source_start_time_s"] + (source_samples - 1) / rate,
        "duration_s": len(drive) / TARGET_HZ, "last_sample_time_s": (len(drive) - 1) / TARGET_HZ,
        "scale_uv": scale, "reference": reference, "window": window,
        "preprocessing": {"bandpass": None, "notch": None, "dc_removal": False,
            "rectification": False, "clipping": False,
            "average_reference": reference == "average",
            "resampling": "scipy.signal.resample_poly" if ratio != 1 else "identity",
            "up": ratio.numerator, "down": ratio.denominator,
            "filter_window": ["kaiser", 5.0] if ratio != 1 else None,
            "boundary_extension": extension if ratio != 1 else None},
        "sources": [{"filename": p.name, "bytes": p.stat().st_size, "sha256": _sha256(p)} for p in sources],
        "output": str(output), "output_sha256": _sha256(output),
        "drive_min": float(drive.min()), "drive_max": float(drive.max())})
    return _json_value(metadata)
