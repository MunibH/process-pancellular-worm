"""Upper and lower envelope of the posture velocity.

Plain words
    v_posture (rad/s) is how fast the body shape changes. Within every bending cycle it rises and falls (the body
    is momentarily still at the extreme of a bend), so its average over a confocal volume depends on where in the
    cycle the volume falls. The UPPER envelope rides on the peaks: how vigorous the movement is, without the
    within-cycle dips. The LOWER envelope rides on the troughs: it only rises when the worm never stops changing
    shape. upper - lower = how much v_posture swings within a cycle.

    'rolling': the running maximum (minimum) over ``win_s``, then a moving average over the same window, so the
    envelope touches the peaks without being a staircase. 'peaks': straight lines through the local maxima
    (minima) at least win_s / 2 apart.

    Invalid NIR frames stay NaN; gaps up to ``max_gap_s`` are bridged first, longer gaps split the trace.
"""
from __future__ import annotations

import numpy as np

from ..common.signals import runs


def _bridge(x: np.ndarray, max_gap: int) -> tuple:
    x = np.array(x, float)
    use = np.isfinite(x)
    for a, b in runs(~use):
        if b - a <= max_gap and a > 0 and b < len(x):
            x[a:b] = np.interp(np.arange(a, b), [a - 1, b], [x[a - 1], x[b]])
            use[a:b] = True
    return x, use


def envelope(x: np.ndarray, fs: float, win_s: float = 2.0, method: str = 'rolling', max_gap_s: float = 0.25) -> tuple:
    """(upper, lower) envelopes of x (N,), same units, NaN where x is NaN."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
    from scipy.signal import find_peaks
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    xf, use = _bridge(x, int(round(max_gap_s * fs)))
    n = max(3, int(round(win_s * fs)) | 1)
    up, lo = np.full(x.size, np.nan), np.full(x.size, np.nan)
    for a, b in runs(use):
        seg = xf[a:b]
        if method == 'rolling':
            up[a:b] = uniform_filter1d(maximum_filter1d(seg, n, mode='nearest'), n, mode='nearest')
            lo[a:b] = uniform_filter1d(minimum_filter1d(seg, n, mode='nearest'), n, mode='nearest')
        elif method == 'peaks':
            i = np.arange(b - a)
            for out, s in ((up, 1.0), (lo, -1.0)):
                pk, _ = find_peaks(s * seg, distance=max(1, n // 2))
                out[a:b] = np.interp(i, pk, seg[pk]) if len(pk) >= 2 else seg
            up[a:b] = np.maximum(up[a:b], seg)
            lo[a:b] = np.minimum(lo[a:b], seg)
        else:
            raise ValueError(f"env.method {method!r}: 'rolling' | 'peaks'")
    up[~ok] = np.nan
    lo[~ok] = np.nan
    return up, lo


def add(d) -> dict:
    """Compute the envelopes of ``kin.v_post`` (20 Hz) and add their volume means to ``d.D``:
    vpost_up, vpost_lo (rad/s), vpost_range = up - lo. Returns (and stores in d.extra['env']) the 20 Hz arrays."""
    from ..kinematics.data import align
    from ..kinematics.posture import to_volumes
    import pandas as pd
    kin, ec = d.extra['kin'], d.cfg.env
    up, lo = envelope(kin.v_post, kin.fs, ec.win_s, ec.method, d.cfg.kin.max_gap_s)
    j = align(d.D, pd.DataFrame(dict(t=kin.t_vol)), d.dt)
    for name, x in (('vpost_up', up), ('vpost_lo', lo)):
        v = to_volumes(x, kin.vol, kin.T, None, 'mean', ec.min_valid_frac)[0]
        d.D[name] = np.where(j >= 0, v[np.clip(j, 0, None)], np.nan)
    d.D['vpost_range'] = d.D['vpost_up'] - d.D['vpost_lo']
    d.extra['env'] = dict(t=kin.t, v=kin.v_post, up=up, lo=lo, win_s=ec.win_s, method=ec.method)
    return d.extra['env']
