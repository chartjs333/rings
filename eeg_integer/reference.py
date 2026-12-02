"""Slow arbitrary-precision oracle for the new integer profile, not a production CPU engine."""
from __future__ import annotations

import numpy as np

from .graph import Graph
from .profile import FIELD_NAMES, I32_MAX, PHASE_QUARTER, Profile, checked_i32, round_even


def initial_state(nodes: int, channels: int) -> np.ndarray:
    state = np.zeros((len(FIELD_NAMES), nodes, channels), dtype="<i4")
    state[3].fill(-1)
    return state


def step(graph: Graph, profile: Profile, state: np.ndarray, ticks: np.ndarray,
         drive: np.ndarray, enabled: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One simultaneous neural tick; never read outputs produced during this tick."""
    nodes, channels = state.shape[1:]
    if nodes != graph.nodes or state.shape != (7, nodes, channels):
        raise ValueError("invalid oracle state shape")
    active = np.ones(channels, dtype=bool) if enabled is None else np.asarray(enabled, dtype=bool)
    target = state.copy()
    next_ticks = ticks.copy()
    for c in range(channels):
        if not active[c]:
            continue
        if not 0 <= int(ticks[c]) < I32_MAX:
            raise OverflowError("tick/metric range exhausted")
        for n in range(nodes):
            total = sum(int(graph.weights[e]) * int(state[1, int(graph.pre[e]), c])
                        for e in range(int(graph.row[n]), int(graph.row[n + 1])))
            u = checked_i32(round_even(total, profile.coupling_denominator) +
                            (int(drive[c]) if n == graph.stimulus else 0))
            phase = profile.phase_advance(int(state[0, n, c]), u)
            out = u if abs(phase) <= PHASE_QUARTER and u > 0 else 0
            target[0, n, c], target[1, n, c] = phase, out
            if ticks[c] >= profile.warmup_ms:
                target[6, n, c] = max(int(state[6, n, c]), out)
                if profile.above_threshold(out):
                    streak = checked_i32(int(state[2, n, c]) + 1)
                    target[2, n, c] = streak
                    if streak == profile.minimum:
                        if state[3, n, c] < 0:
                            target[3, n, c] = checked_i32(int(ticks[c]) - profile.warmup_ms + 1)
                        target[4, n, c] = checked_i32(int(state[4, n, c]) + 1)
                        target[5, n, c] = checked_i32(int(state[5, n, c]) + profile.minimum)
                    elif streak > profile.minimum:
                        target[5, n, c] = checked_i32(int(state[5, n, c]) + 1)
                else:
                    target[2, n, c] = 0
        next_ticks[c] += 1
    return target, next_ticks
