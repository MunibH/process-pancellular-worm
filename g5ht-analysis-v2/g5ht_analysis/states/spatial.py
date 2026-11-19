"""Behaviour states and bending against the A-P kymograph K(x, t).

Plain words
    K(x, t) is the signal at each position x along the head (µm from the nose), each position with its own time
    mean removed, in pooled-SD units (``kinematics.apxcorr.kymograph``).
    profile_by_state    the mean of K at every position while the worm is in each state: where along the body the
                        signal is higher / lower during that behaviour. Null: state labels shifted in time.
    triggered_kymo      the kymograph around every onset of a behaviour (each position's value just before the
                        onset subtracted), averaged over onsets: does the change start at the front or the back,
                        and does it spread? Null: random onset times; contour = map-wide (family-wise) threshold.
    xcorr               r(x, tau) of every position with a behaviour trace (``kinematics.apxcorr.xcorr``).
"""
from __future__ import annotations

import warnings

import numpy as np

from ..common.stats import shift_idx
from ..kinematics import apxcorr as AX
from . import evoke as EV


def kymo(d) -> dict:
    if 'kymo_z' not in d.extra:
        d.extra['kymo_z'] = AX.kymograph(d, d.cfg.xcorr)
    return d.extra['kymo_z']


def profile_by_state(d, m: str, seed: int = 0) -> dict:
    """mean (K_states, B) of K weighted by each state's occupancy; null_lo / null_hi (2.5 / 97.5 % of shifted
    labels); fwer = (1 - alpha) quantile of the largest |mean| over positions and states."""
    e = d.cfg.evoke
    ky = kymo(d)
    K = ky['K']
    O = d.D[EV.occ_cols(d, m)].to_numpy(float)
    ok = np.isfinite(O).all(1)
    Kz, fin = np.nan_to_num(K), np.isfinite(K)

    def prof(Oi):
        w = np.where(ok[:, None], Oi, 0.0)
        with np.errstate(all='ignore'):
            return (w.T @ Kz) / (w.T @ fin)

    mean = prof(O)
    rng = np.random.default_rng(seed)
    null = np.array([prof(np.roll(O, s, axis=0)) for s in shift_idx(len(O), d.dt, e.n_shift, rng, e.min_shift_s)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(null, 2.5, 0), np.nanpercentile(null, 97.5, 0)
        fwer = float(np.nanpercentile(np.nanmax(np.abs(null), axis=(1, 2)), 100 * (1 - e.alpha)))
    return dict(x=ky['x'], mean=mean, null_lo=lo, null_hi=hi, fwer=fwer, model=m)


def triggered_kymo(d, idx: np.ndarray, seed: int = 0) -> dict:
    """mean (B, L) of K around the onset rows ``idx`` (baseline evoke.baseline_s subtracted per position and
    onset), pointwise null band and map-wide threshold from random onset times."""
    e = d.cfg.evoke
    ky = kymo(d)
    K = ky['K']
    pre, post = int(round(e.trig_pre_s / d.dt)), int(round(e.trig_post_s / d.dt))
    nb = max(1, int(round(e.baseline_s / d.dt)))
    lags = np.arange(-pre, post + 1)
    T = len(K)

    def avg(ix):
        ix = np.asarray(ix, int)
        ix = ix[(ix >= pre) & (ix < T - post)]
        if not len(ix):
            return np.full((K.shape[1], lags.size), np.nan), 0
        A = K[ix[:, None] + lags[None, :]]                            # (n, L, B)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            A = A - np.nanmean(A[:, pre - nb:pre], axis=1, keepdims=True)
            return np.nanmean(A, 0).T, len(ix)

    mean, n = avg(idx)
    rng = np.random.default_rng(seed)
    out = dict(t=lags * d.dt, x=ky['x'], mean=mean, n=n)
    if n:
        null = np.array([avg(rng.integers(pre, T - post, n))[0] for _ in range(e.n_null)])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            out.update(null_lo=np.nanpercentile(null, 2.5, 0), null_hi=np.nanpercentile(null, 97.5, 0),
                       fwer=float(np.nanpercentile(np.nanmax(np.abs(null), axis=(1, 2)), 100 * (1 - e.alpha))))
    else:
        out.update(null_lo=mean, null_hi=mean, fwer=np.nan)
    return out


def onset_lag(tk: dict, frac: float = 0.5) -> np.ndarray:
    """(B,) time after the onset at which each position first reaches ``frac`` of its largest post-onset change
    (NaN where that change stays inside the map-wide threshold)."""
    t, M = tk['t'], tk['mean']
    post = t >= 0
    out = np.full(len(M), np.nan)
    for b, row in enumerate(M):
        r = row[post]
        if not np.isfinite(r).any():
            continue
        j = int(np.nanargmax(np.abs(r)))
        if not np.isfinite(tk['fwer']) or abs(r[j]) <= tk['fwer']:
            continue
        hit = np.flatnonzero(np.sign(r[j]) * r >= frac * abs(r[j]))
        out[b] = t[post][hit[0]]
    return out


def xcorr(d, col: str) -> dict:
    """r(x, tau) of every A-P position with the per-volume behaviour column ``col`` (tau > 0: the position follows)."""
    return AX.xcorr(d, d.cfg.xcorr, reference_=col, kymo=kymo(d))
