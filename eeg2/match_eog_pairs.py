"""Select peak/quiet EEG windows with cross-participant absolute VEOG amplitude matching."""
from bisect import bisect_left
import math

from eog_windows import eligible_pairs


def best_match(options_a, options_b, max_ratio):
    """Maximize the smaller event amplitude, then minimize physical amplitude mismatch.

    Candidate options arrive in chronological order. Exact amplitude ties therefore
    retain the earliest A event and then the earliest B event.
    """
    by_amplitude = {}
    for pair_b in options_b:
        by_amplitude.setdefault(pair_b[0]["veog_peak_uv"], pair_b)
    amplitudes = sorted(by_amplitude)
    best, best_score = None, None
    for pair_a in options_a:
        a = pair_a[0]["veog_peak_uv"]
        pos = bisect_left(amplitudes, a)
        # Below a, the largest b maximizes the shared amplitude. At/above a,
        # the smallest b minimizes the mismatch at that shared amplitude.
        for b in amplitudes[max(0, pos-1):pos+1]:
            pair_b = by_amplitude[b]
            low, high = min(a, b), max(a, b)
            ratio = high / low
            if ratio <= max_ratio:
                score = (low, -ratio)
                if best_score is None or score > best_score:
                    best = (pair_a, pair_b, a, b, ratio)
                    best_score = score
    return best


def match_records(record_a, record_b, strata=5, seconds=2.0, max_ratio=1.10):
    """Return lists of selected windows for A, B and any unmatchable strata.

    Amplitudes are absolute deflections in native microvolts from each continuous
    segment median. Candidate peak must dominate its entire selection window.
    The caliper limits the larger amplitude divided by the smaller amplitude.
    """
    if not math.isfinite(max_ratio) or max_ratio < 1:
        raise ValueError("Expected a finite amplitude ratio limit of at least 1")
    options_a = eligible_pairs(record_a, strata, seconds, dominant_veog=True)
    options_b = eligible_pairs(record_b, strata, seconds, dominant_veog=True)
    selected_a, selected_b, unmatched = [], [], []
    for stratum, (opts_a, opts_b) in enumerate(zip(options_a, options_b, strict=True), 1):
        match = best_match(opts_a, opts_b, max_ratio)
        if match is None:
            reason = ("no_eligible_event_and_quiet" if not opts_a or not opts_b
                      else "no_pair_within_amplitude_caliper")
            row = dict(stratum=stratum, reason=reason, max_ratio=max_ratio)
            for prefix, options in (("a", opts_a), ("b", opts_b)):
                peaks = [pair[0]["veog_peak_uv"] for pair in options]
                row[f"{prefix}_eligible_events"] = len(peaks)
                row[f"{prefix}_min_uv"] = min(peaks, default=None)
                row[f"{prefix}_max_uv"] = max(peaks, default=None)
            unmatched.append(row)
            continue
        pair_a, pair_b, a, b, ratio = match
        for selected, pair in ((selected_a, pair_a), (selected_b, pair_b)):
            for w in pair:
                selected.append(dict(w, matched_a_peak_uv=a, matched_b_peak_uv=b,
                                     matched_ratio=ratio, max_ratio=max_ratio))
    return selected_a, selected_b, unmatched
