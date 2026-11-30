"""Describe held-out matched pairs. All prevalence denominators count people or pairs."""
import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np


CONDITIONS = ("veog_peak", "quiet")
GROUPS = ("A", "B")
PRIMARY = 0  # At least one of the 28 EEG channels.
FRONTAL = 1  # At least one of Fp1, Fp2, F7 and F8.


def _group_observations(observations, roots):
    # pairs[pair_id][group] = (participant_id, {stratum: {condition: both masks}})
    pairs = {}
    assignments = {}
    for pair, participant, group, stratum, condition, any_hit, frontal_hit in observations:
        if not isinstance(participant, str) or not participant.strip() or pair in (None, ""):
            raise ValueError("Expected pair and participant IDs for each observation")
        if group not in GROUPS or condition not in CONDITIONS or stratum not in range(1, 6):
            raise ValueError("Invalid group, condition or time stratum")
        assignment = (pair, group, participant)
        if assignments.setdefault(participant.casefold(), assignment) != assignment:
            raise ValueError("A participant belongs to multiple pairs or groups, or has inconsistent casing")
        by_group = pairs.setdefault(pair, {})
        person, strata = by_group.setdefault(group, (participant, {}))
        if person != participant:
            raise ValueError(f"Pair {pair} has multiple participants in group {group}")
        cell = strata.setdefault(stratum, {})
        if condition in cell:
            raise ValueError(f"Duplicate observation for {participant}, stratum {stratum}, {condition}")
        any_hit, frontal_hit = np.asarray(any_hit), np.asarray(frontal_hit)
        if (any_hit.shape != (len(roots),) or frontal_hit.shape != any_hit.shape or
                any_hit.dtype != bool or frontal_hit.dtype != bool or (frontal_hit & ~any_hit).any()):
            raise ValueError("Invalid candidate masks")
        cell[condition] = np.stack((any_hit, frontal_hit))
    for pair, people in pairs.items():
        if people.keys() != set(GROUPS) or people["A"][1].keys() != people["B"][1].keys():
            raise ValueError(f"Unmatched participants or strata in pair {pair}")
        for person, strata in people.values():
            if any(cell.keys() != set(CONDITIONS) for cell in strata.values()):
                raise ValueError(f"Missing peak or quiet observation in pair {pair}: {person}")
    return pairs


def write_validation_reports(out, root_ids, observations, *, cohort_labels=None):
    """Write descriptive results for completed matched strata, preserving exact root IDs."""
    roots = tuple(str(root) for root in root_ids)
    if (not roots or len(set(roots)) != len(roots) or
            any(not r.isascii() or not r.isdecimal() or str(int(r)) != r or int(r) >= 2**64 for r in roots)):
        raise ValueError("Expected unique unsigned decimal FlyWire IDs")
    pairs = _group_observations(observations, roots)
    cohorts = {g: g for g in GROUPS} if cohort_labels is None else cohort_labels
    cohort_a, cohort_b = (cohorts[g] for g in GROUPS)
    out = Path(out)
    files = {}
    with ExitStack() as stack:
        def table(name, header):
            path = out / (name + ".csv")
            writer = csv.writer(stack.enter_context(path.open("w", newline="", encoding="utf-8")))
            writer.writerow(header.split())
            files[name] = path
            return writer

        windows_table = table("windows", "pair_id participant_id group stratum condition root_id any_hit frontal_hit source_group_label")
        participants = table("participants", "pair_id participant_id group condition matched_windows candidates "
                             "unique_any_hits unique_frontal_hits all_windows_any_hits all_windows_frontal_hits "
                             "mean_any_hits_per_window mean_frontal_hits_per_window source_group_label")
        candidates = table("candidates", "pair_id participant_id group root_id windows_per_condition "
                           "peak_any_hit_windows quiet_any_hit_windows peak_frontal_hit_windows quiet_frontal_hit_windows source_group_label")
        by_pair = table("pairs", "pair_id participant_a participant_b matched_strata candidates "
                        "a_peak_mean_any_hits b_peak_mean_any_hits a_quiet_mean_any_hits b_quiet_mean_any_hits "
                        "peak_b_minus_a quiet_b_minus_a peak_minus_quiet_b_minus_a strict_pattern_any_roots pilot_a_cohort pilot_b_cohort")
        prevalence = table("prevalence", "root_id group condition participants_observed participants_any_hit "
                           "participants_hit_every_window mean_participant_hit_fraction "
                           "participants_frontal_hit participants_frontal_hit_every_window "
                           "mean_participant_frontal_hit_fraction source_group_label")
        replication = table("replication", "root_id matched_pairs pairs_strict_pattern_any_matched_strata "
                            "pairs_with_five_strata pairs_strict_pattern_all_five pilot_a_cohort pilot_b_cohort")
        people_counts = {(g, c): [] for g in GROUPS for c in CONDITIONS}
        replicated = np.zeros(len(roots), dtype=int)
        replicated_five = np.zeros_like(replicated)
        full_pairs = 0
        for pair, people in pairs.items():
            primary_counts = {}
            n = len(people["A"][1])
            for group in GROUPS:
                person, strata = people[group]
                counts = {}
                for condition in CONDITIONS:
                    for stratum, cell in sorted(strata.items()):
                        any_flags, frontal_flags = cell[condition]
                        windows_table.writerows((pair, person, group, stratum, condition, root, int(any_flags[i]),
                                                 int(frontal_flags[i]), cohorts[group]) for i, root in enumerate(roots))
                    totals = np.sum([cell[condition] for cell in strata.values()], axis=0, dtype=np.int64)
                    counts[condition] = totals
                    any_n, frontal_n = totals
                    participants.writerow((pair, person, group, condition, n, len(roots),
                                           (any_n > 0).sum(), (frontal_n > 0).sum(),
                                           (any_n == n).sum(), (frontal_n == n).sum(),
                                           any_n.sum()/n, frontal_n.sum()/n, cohorts[group]))
                    people_counts[group, condition].append((totals, n))
                    primary_counts[group, condition] = any_n
                peak, quiet = (counts[condition] for condition in CONDITIONS)
                candidates.writerows((pair, person, group, root, n,
                                      peak[PRIMARY, i], quiet[PRIMARY, i], peak[FRONTAL, i], quiet[FRONTAL, i], cohorts[group])
                                     for i, root in enumerate(roots))
            a_peak, b_peak, a_quiet, b_quiet = (primary_counts[group, cond] for cond in CONDITIONS for group in GROUPS)
            strict = (b_peak == n) & (a_peak == 0) & (a_quiet == 0) & (b_quiet == 0)
            replicated += strict
            if n == 5:
                replicated_five += strict
                full_pairs += 1
            ap, bp, aq, bq = (v.sum()/n for v in (a_peak, b_peak, a_quiet, b_quiet))
            by_pair.writerow((pair, people["A"][0], people["B"][0], n, len(roots),
                              ap, bp, aq, bq, bp-ap, bq-aq, (bp-bq)-(ap-aq), strict.sum(), cohort_a, cohort_b))

        for (group, condition), subjects in people_counts.items():
            if not subjects:
                continue
            hits = np.stack([totals for totals, _ in subjects])
            windows = np.array([n for _, n in subjects])[:, None, None]
            ever = np.count_nonzero(hits > 0, axis=0)
            every = np.count_nonzero(hits == windows, axis=0)
            fractions = (hits/windows).mean(axis=0)
            prevalence.writerows((root, group, condition, len(subjects),
                                  ever[PRIMARY, i], every[PRIMARY, i], fractions[PRIMARY, i],
                                  ever[FRONTAL, i], every[FRONTAL, i], fractions[FRONTAL, i], cohorts[group])
                                 for i, root in enumerate(roots))
        if pairs:
            replication.writerows((root, len(pairs), replicated[i], full_pairs, replicated_five[i], cohort_a, cohort_b)
                                  for i, root in enumerate(roots))
    return list(files.values())
