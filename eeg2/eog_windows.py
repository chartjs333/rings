"""Preselect duration-matched VEOG-peak and quiet windows from a saved night plan."""
import math

import numpy as np

from check_eog import NAMES, peaks_for, read_segments


def _valid_quiet_starts(values, thresholds, width, guard):
    """Require both EOG leads below threshold throughout the window and its margins."""
    length = len(values)
    starts = np.arange(guard, length - width - guard + 1, dtype=np.int64)
    if not len(starts):
        return starts
    high = (np.abs(values) >= thresholds).any(axis=1)
    exc = np.concatenate(([0], np.cumsum(high, dtype=np.int64)))
    ends = starts + width
    eligible = exc[ends + guard] == exc[starts - guard]
    # A flat line or a disconnected electrode does not establish EOG quietness.
    changes = np.vstack((np.zeros(2, dtype=np.int64),
                         np.cumsum(values[1:] != values[:-1], axis=0, dtype=np.int64)))
    eligible &= np.all(changes[ends - 1] > changes[starts], axis=1)
    return starts[eligible]


def eligible_pairs(record, pairs=5, seconds=2.0, *, dominant_veog=False):
    """Yield all eligible (event, nearest quiet) options for each stratum in time order."""
    if not isinstance(pairs, int) or pairs < 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive pair count and window duration")
    rate = float(record["rate"])
    exact_width = seconds * rate
    width = round(exact_width)
    if width < 2 or not math.isclose(width, exact_width, rel_tol=0, abs_tol=1e-7):
        raise ValueError("Window duration must be an integer number of source samples")
    guard = max(1, math.ceil(.25 * rate))
    parts = read_segments(record)
    vertical, horizontal = (NAMES.index(name) for name in ("VEOG", "HEOG"))
    eog = [part[:, [vertical, horizontal]] for part in parts]
    thresholds = 5.0 * 1.4826 * np.median(np.abs(np.concatenate(eog)), axis=0)
    if not np.all(np.isfinite(thresholds) & (thresholds > 0)):
        raise ValueError(f"{record['recording_id']}: zero/invalid EOG MAD")
    spans = np.cumsum([0] + [len(part) for part in parts])
    peaks = [peaks_for(x[:, 0], thresholds[0], guard) for x in eog]
    quiet = [_valid_quiet_starts(x, thresholds, width, guard) for x in eog]
    for stratum in range(pairs):
        lo = int(spans[-1]) * stratum // pairs
        hi = int(spans[-1]) * (stratum + 1) // pairs
        options = []
        for j, part in enumerate(parts):
            offset = int(spans[j])
            first = max(0, lo - offset)
            last = min(len(part), hi - offset) - width
            if first > last:
                continue
            q = quiet[j]
            q = q[q.searchsorted(first):q.searchsorted(last, side="right")]
            if not len(q):
                continue
            for center in peaks[j]:
                start = int(center) - width // 2
                if not first <= start <= last:
                    continue
                amp = abs(float(part[center, vertical]))
                if dominant_veog and np.max(np.abs(part[start:start+width, vertical])) > amp:
                    continue
                prev = int(q.searchsorted(start - width - guard, side="right")) - 1
                nxt = int(q.searchsorted(start + width + guard))
                neighbours = []
                if prev >= 0:
                    neighbours.append(int(q[prev]))
                if nxt < len(q):
                    neighbours.append(int(q[nxt]))
                if not neighbours:
                    continue
                nearest = min(neighbours, key=lambda v: abs(v - start))
                epoch, seg_start, _ = record["segments"][j]
                pair = []
                for condition, index in (("veog_peak", start), ("quiet", nearest)):
                    w = dict(pair=stratum + 1, condition=condition, epoch=epoch,
                             start=seg_start + index, stop=seg_start + index + width,
                             segment=j+1, center_sample=seg_start + index + width//2,
                             stored_start_s=(offset + index)/rate,
                             veog_peak_uv=amp if condition == "veog_peak" else None,
                             veog_threshold_uv=float(thresholds[0]),
                             heog_threshold_uv=float(thresholds[1]))
                    if dominant_veog:
                        maxima = np.abs(part[index:index+width]).max(axis=0)
                        for name, mv in zip(NAMES, maxima):
                            w[f"{name.lower()}_max_abs_uv"] = float(mv)
                    pair.append(w)
                options.append(pair)
        yield options


def select_windows(record, pairs=5, seconds=2.0):
    """Select the largest eligible vertical peak and nearest quiet window in each stratum."""
    windows = []
    for i, options in enumerate(eligible_pairs(record, pairs, seconds)):
        if not options:
            raise ValueError(f"{record['recording_id']}: no eligible peak/quiet pair in stratum "
                             f"{i+1}/{pairs}; cannot perform the prespecified comparison")
        windows.extend(max(options, key=lambda option: option[0]["veog_peak_uv"]))
    return windows
