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


def select_windows(record, pairs=5, seconds=2.0):
    """One matched pair per equal-duration stratum of *stored* original EEG.

    Choose the largest eligible absolute vertical peak in each stratum, then
    the nearest eligible quiet window in the same original segment and stratum.
    Ties prefer earlier times. Both windows stay within the stratum so the
    complete set is disjoint. Peak centres use the same MAD-based detector as
    check_eog. Quiet windows exclude *all* threshold excursions in both EOG
    leads, with 250 ms guard on either side. All indices are source samples.
    """
    if not isinstance(pairs, int) or pairs < 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Expected a positive pair count and window duration")
    rate = float(record["rate"])
    exact_width = seconds * rate
    width = round(exact_width)
    if width < 2 or not math.isclose(width, exact_width, rel_tol=0, abs_tol=1e-7):
        raise ValueError("Window duration must be an integer number of source samples")
    guard = max(1, math.ceil(.25 * rate))
    eog = [NAMES.index(name) for name in ("VEOG", "HEOG")]
    parts = [part[:, eog] for part in read_segments(record)]
    thresholds = 5.0 * 1.4826 * np.median(np.abs(np.concatenate(parts)), axis=0)
    if not np.all(np.isfinite(thresholds) & (thresholds > 0)):
        raise ValueError(f"{record['recording_id']}: zero/invalid EOG MAD")
    spans = np.cumsum([0] + [len(part) for part in parts])
    peaks = [peaks_for(part[:, 0], thresholds[0], guard) for part in parts]
    quiet = [_valid_quiet_starts(part, thresholds, width, guard) for part in parts]
    windows = []
    for stratum in range(pairs):
        lo = int(spans[-1]) * stratum // pairs
        hi = int(spans[-1]) * (stratum + 1) // pairs
        best = None
        for j, part in enumerate(parts):
            # Offset from the original night's first retained sample on the stored clock.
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
                amp = abs(float(part[center, 0]))
                if best is not None and amp <= best[0]:
                    continue
                # Enforce a 250 ms gap between members of the same pair.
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
                best = (amp, j, start, nearest)
        if best is None:
            raise ValueError(f"{record['recording_id']}: no eligible peak/quiet pair in stratum "
                             f"{stratum+1}/{pairs}; cannot perform the prespecified comparison")
        amp, j, event_start, quiet_start = best
        epoch, seg_start, _ = record["segments"][j]
        for condition, start in (("veog_peak", event_start), ("quiet", quiet_start)):
            windows.append(dict(pair=stratum + 1, condition=condition, epoch=epoch,
                                start=seg_start + start, stop=seg_start + start + width,
                                segment=j+1, center_sample=seg_start + start + width//2,
                                stored_start_s=(int(spans[j]) + start) / rate,
                                veog_peak_uv=amp if condition == "veog_peak" else None,
                                veog_threshold_uv=float(thresholds[0]),
                                heog_threshold_uv=float(thresholds[1])))
    return windows
