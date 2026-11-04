"""Locomotion state labelling and bouts. Three labelling rules exist on purpose and DISAGREE; each study says which
it uses (never silently swap them):

    threshold_states   frame-wise |v| threshold (signal_behavior.prepare / norm_decode.add_behaviour_columns:
                       v_thresh 0.005 resp. 0.01 mm/s on the low-passed velocity)            -> 'state'
    hysteresis_states  sustained-entry, persistent bouts (states.label_states: V_ON 0.005 for D_ON 1 s,
                       V_PAUSE 0.003 for D_PAUSE 3 s)                                         -> 'state2'
    merged_reverse     stitched reversal mask (rev_glm.label_reverse: v < -0.002 mm/s, gaps < 5 s merged,
                       bouts < 1 s dropped); label_states3 adds stitched forward             -> 'rev' / 3-state
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .signals import runs
from .style import STATE_NAMES  # noqa: F401  (re-export)

# states.py
V_ON = 0.005
V_PAUSE = 0.003
D_ON = 1.0
D_PAUSE = 3.0
HORIZON_S = 10.0
# rev_glm.py
V_NEG = 0.002
MERGE_S = 5.0
MIN_DUR_S = 1.0


def threshold_states(v: np.ndarray, v_thresh: float) -> np.ndarray:
    """+1 forward (v > thr), -1 reverse (v < -thr), 0 pause, NaN where v is NaN."""
    v = np.asarray(v, float)
    st = np.where(v > v_thresh, 1, np.where(v < -v_thresh, -1, 0)).astype(float)
    st[~np.isfinite(v)] = np.nan
    return st


def hysteresis_states(v: np.ndarray, dt: float, v_on: float = V_ON, v_pause: float = V_PAUSE, d_on: float = D_ON,
                      d_pause: float = D_PAUSE) -> np.ndarray:
    """(T,) persistent state (+1 forward, 0 pause, -1 reverse; NaN before the first onset) = states.label_states."""
    v = np.asarray(v, float)
    T = v.size
    n_on, n_pause = max(1, int(round(d_on / dt))), max(1, int(round(d_pause / dt)))
    crit = {-1: (v < -v_on, n_on), 1: (v > v_on, n_on), 0: (np.abs(v) < v_pause, n_pause)}
    onsets = []
    for k, (mask, n) in crit.items():
        mask = mask & np.isfinite(v)
        for a, b in runs(mask):
            if b - a >= n:
                onsets.append((a, k))
    onsets.sort()
    state = np.full(T, np.nan)
    cur = None
    for a, k in onsets:
        if k == cur:
            continue
        state[a:] = k
        cur = k
    return state


def bouts(state: np.ndarray, dt: float, v: np.ndarray = None) -> pd.DataFrame:
    """One row per bout: state, name, onset / offset frame, onset time, duration (s), mean velocity (states.bouts)."""
    rows = []
    s = np.where(np.isfinite(state), state, 99)
    a = 0
    for b in range(1, s.size + 1):
        if b == s.size or s[b] != s[a]:
            if s[a] != 99:
                rows.append({"state": int(s[a]), "name": STATE_NAMES[int(s[a])], "onset": a, "offset": b, "t_on": a * dt,
                             "duration_s": (b - a) * dt, "mean_v": float(np.nanmean(v[a:b])) if v is not None else np.nan})
            a = b
    return pd.DataFrame(rows)


def onset_within(state: np.ndarray, k: int, dt: float, horizon_s: float = HORIZON_S) -> np.ndarray:
    """1 if a bout of state ``k`` begins within the next ``horizon_s`` s, 0 otherwise; NaN while already in ``k`` or
    where the state is undefined (states.onset_within)."""
    T = state.size
    h = int(round(horizon_s / dt))
    ons = np.flatnonzero(np.diff(np.r_[99, np.where(np.isfinite(state), state, 99)]) != 0)
    ons = np.array([o for o in ons if np.isfinite(state[o]) and state[o] == k], int)
    y = np.zeros(T)
    for o in ons:
        y[max(0, o - h) : o] = 1
    y[~np.isfinite(state) | (state == k)] = np.nan
    return y


def stitched_mask(cond: np.ndarray, dt: float, merge_s: float = MERGE_S, min_dur_s: float = MIN_DUR_S) -> np.ndarray:
    """Fill gaps shorter than ``merge_s`` between True runs, then drop runs shorter than ``min_dur_s`` (rev_glm)."""
    m = np.asarray(cond, bool).copy()
    rr = runs(m)
    for (a0, b0), (a1, b1) in zip(rr[:-1], rr[1:]):
        if (a1 - b0) * dt < merge_s:
            m[b0:a1] = True
    for a, b in runs(m):
        if (b - a) * dt < min_dur_s:
            m[a:b] = False
    return m


def merged_reverse(v: np.ndarray, dt: float, v_neg: float = V_NEG, merge_s: float = MERGE_S, min_dur_s: float = MIN_DUR_S) -> np.ndarray:
    """1 while reversing (stitched), 0 otherwise, NaN where the velocity is missing (rev_glm.label_reverse)."""
    v = np.asarray(v, float)
    rev = stitched_mask(np.isfinite(v) & (v < -v_neg), dt, merge_s, min_dur_s)
    out = rev.astype(float)
    out[~np.isfinite(v)] = np.nan
    return out


def merged_states3(v: np.ndarray, dt: float, v_neg: float = V_NEG, merge_s: float = MERGE_S, min_dur_s: float = MIN_DUR_S) -> np.ndarray:
    """-1 reverse (stitched), +1 forward (stitched on +v, where not reversing), 0 otherwise (rev_glm.label_states3)."""
    rev = merged_reverse(v, dt, v_neg, merge_s, min_dur_s) == 1
    fwd = stitched_mask(np.isfinite(v) & (v > v_neg) & ~rev, dt, merge_s, min_dur_s) & ~rev
    s = np.where(rev, -1.0, np.where(fwd, 1.0, 0.0))
    s[~np.isfinite(np.asarray(v, float))] = np.nan
    return s


def bout_table(rev: np.ndarray, dt: float) -> pd.DataFrame:
    """Onset / offset / duration of each run of ``rev == 1`` (rev_glm.bout_table)."""
    rows = [{"onset": a, "offset": b, "t_on": a * dt, "duration_s": (b - a) * dt} for a, b in runs(rev == 1)]
    return pd.DataFrame(rows)


def event_triggered(y: np.ndarray, idx, h: int) -> np.ndarray:
    """(n_events, 2h+1) windows of ``y`` around the sample indices ``idx`` (NaN outside the trace)."""
    y = np.asarray(y, float)
    out = np.full((len(idx), 2 * h + 1), np.nan)
    for r, i in enumerate(idx):
        a, b = max(0, i - h), min(y.size, i + h + 1)
        out[r, a - (i - h) : b - (i - h)] = y[a:b]
    return out


def eta_mean_sem(W: np.ndarray):
    """Mean and SEM over events of an event-triggered matrix (NaN-aware)."""
    n = np.isfinite(W).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(W, 0), np.nanstd(W, 0) / np.sqrt(np.maximum(n, 1))
