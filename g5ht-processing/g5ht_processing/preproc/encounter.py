"""Infer the food-encounter frame from the data (stage B, used when nothing is labelled).

On food, pumping jumps up, speed drops and 5-HT (global ratio) rises. Each available signal is
smoothed, z-scored and fit with a single mean-shift changepoint (the split minimizing the
within-segment squared error) constrained to the expected direction. Estimates that agree within
``enc_tolerance_s`` make the suggestion confident.
"""
from __future__ import annotations

import numpy as np

from .temporal import interpolate_gaps, running_median

# expected direction of the step at the encounter
EXPECTED_SIGN = {'pumping': +1, 'speed': -1, 'global_signal': +1}


def changepoint(x: np.ndarray, min_seg: int, sign: int = 0):
    """Best single mean-shift split of a 1-D series.

    Args:
        x: (T,) series (NaN allowed; interior gaps are interpolated).
        min_seg: minimum samples per segment.
        sign: +1 / -1 to require an increase / decrease; 0 for either.

    Returns:
        (k, effect) where k is the first index of the second segment and effect is the
        standardized mean difference (Cohen's d); (None, 0.0) if no valid split.
    """
    y, _ = interpolate_gaps(np.asarray(x, np.float32))
    ok = np.isfinite(y)
    if ok.sum() < 2 * min_seg + 2:
        return None, 0.0
    idx = np.flatnonzero(ok)
    v = y[ok].astype(float)
    n = v.size
    cs, cs2 = np.cumsum(v), np.cumsum(v * v)
    k = np.arange(min_seg, n - min_seg)
    n1, n2 = k, n - k
    s1, s2 = cs[k - 1], cs[-1] - cs[k - 1]
    q1, q2 = cs2[k - 1], cs2[-1] - cs2[k - 1]
    sse = (q1 - s1 ** 2 / n1) + (q2 - s2 ** 2 / n2)
    diff = s2 / n2 - s1 / n1
    if sign:
        sse = np.where(np.sign(diff) == sign, sse, np.inf)
    if not np.isfinite(sse).any():
        return None, 0.0
    j = int(np.argmin(sse))
    sd = np.sqrt(sse[j] / max(n - 2, 1))
    return int(idx[k[j]]), float(abs(diff[j]) / (sd + 1e-12))


def infer_encounter(signals: dict, fps: float, p) -> dict:
    """Combine per-signal changepoints into one suggestion.

    Args:
        signals: {name: (T,) array on the confocal-volume clock}; names in EXPECTED_SIGN.
        fps: volumes per second.
        p: PreprocParams.

    Returns:
        dict(frame, confidence in [0, 1], confident bool, estimates {name: {frame, effect}})
    """
    win = max(1, int(round(p.enc_smooth_s * fps)))
    min_seg = max(3, int(round(p.enc_min_segment_s * fps)))
    est = {}
    for name, x in signals.items():
        if x is None:
            continue
        x = np.asarray(x, float)
        if np.isfinite(x).sum() < 2 * min_seg + 2 or np.nanstd(x) == 0:
            continue
        xs = running_median(x, win)
        k, eff = changepoint(xs, min_seg, EXPECTED_SIGN.get(name, 0))
        if k is not None:
            est[name] = {'frame': int(k), 'effect': round(eff, 3)}
    out = {'frame': None, 'confidence': 0.0, 'confident': False, 'estimates': est}
    strong = {k: v for k, v in est.items() if v['effect'] >= 0.8}
    if not strong:
        return out
    frames = np.array([v['frame'] for v in strong.values()])
    tol = p.enc_tolerance_s * fps
    # largest cluster of mutually-agreeing estimates
    best = max(([f for f in frames if abs(f - c) <= tol] for c in frames), key=len)
    out['frame'] = int(np.median(best))
    n_avail = max(len(est), 1)
    out['confidence'] = round(len(best) / n_avail, 3)
    out['confident'] = len(best) >= 2
    return out
