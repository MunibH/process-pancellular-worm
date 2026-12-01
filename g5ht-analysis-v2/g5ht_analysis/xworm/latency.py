"""When does each pixel respond, relative to the encounter, and how much of it is on before the encounter?

Every "pixel" is one trace over time (an A-P column, an A-P x D-V pixel, a ring pixel, a region ...). For each:

    amp        response size: the ``latency.top_pct`` percentile of the smoothed trace in ``latency.post_s``
    noise      the pixel's noise (``latency.noise``; default: robust s.d. of its change over 10 s, / sqrt 2)
    responds   amp > k_sigma x noise and amp > min_amp
    t10, t50, t90   the MAIN RISE: walk back in time from the moment the trace first reaches 90 % of amp after
               the encounter; t50 = the last time before that at which it was still below 50 % of amp (and so
               on). Negative = before the encounter.                       rise = t90 - t10
    level      the "active" level: max(k_sigma x noise, on_frac x amp, min_amp)
    t_on       FIRST ACTIVE: the first time the trace stays above ``level`` for ``hold_s``. A pixel that steps
               up long before the encounter has an early t_on even when its main rise is at the encounter.
    a_pre      level reached at the encounter: mean of the trace in ``latency.pre_s``
    pre_ratio  a_pre / amp: the fraction of the response that is already on at the encounter
    occ        fraction of the pre-encounter time spent above ``level``

``a_pre``, ``pre_ratio`` and ``occ`` do not depend on WHEN a worm activates before the encounter, only on whether
and where: they are the quantities to average when the timing differs between worms.

    bin_space(X, by)             average neighbouring pixels (less noise per trace)
    times(X, t, cfg, win)        all of the above for one worm, X (T, ...)
    maps(X, D, cfg)              the same for a stack X (W, Tg, ...) of the bundle D -> arrays (W, ...)
    pool(M, D, cfg)              across-worm summaries of ``maps``
    realign(X, t, shift, span)   every worm shifted to its own time zero (e.g. its own first-active time)
"""
from __future__ import annotations

import warnings

import numpy as np

from . import baseline as B

KEYS = ('amp', 'noise', 'responds', 't10', 't50', 't90', 'rise', 'level', 't_on', 'a_pre', 'pre_ratio', 'occ')


def _q(fn, a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, **kw)


def bin_space(X, by) -> np.ndarray:
    """Average blocks of pixels over the trailing axes: ``by`` = one block size per trailing axis (1 = keep).
    NaN pixels are ignored; a block without finite pixel is NaN. Trailing remainders are dropped."""
    X = np.asarray(X)
    by = tuple(int(b) for b in np.atleast_1d(by))
    lead = X.ndim - len(by)
    shp = list(X.shape[:lead])
    idx = [slice(None)] * lead
    for n, b in zip(X.shape[lead:], by):
        shp += [n // b, b]
        idx.append(slice(0, (n // b) * b))
    Y = X[tuple(idx)].reshape(shp)
    axes = tuple(lead + 2 * k + 1 for k in range(len(by)))
    return _q(np.nanmean, Y, axis=axes)


def bin_axis(x, b: int) -> np.ndarray:
    """Centres of an axis after ``bin_space`` with block size b."""
    x = np.asarray(x, float)
    n = len(x) // int(b)
    return x[:n * int(b)].reshape(n, int(b)).mean(1)


def _first_true(mask, t, fill=np.nan):
    """Time of the first True along axis 0 (``fill`` where there is none)."""
    any_ = mask.any(0)
    return np.where(any_, t[np.argmax(mask, axis=0)], fill)


def _crossing_back(ys, t, level, i_ref):
    """Walk back from sample ``i_ref`` (per pixel): the time at which the trace last rose through ``level``
    (linear interpolation between the last sample below and the next one). NaN when it was never below."""
    T = len(t)
    i = np.arange(T).reshape((T,) + (1,) * (ys.ndim - 1))
    below = (ys < level) & (i < i_ref)
    has = below.any(0)
    k = np.where(has, T - 1 - np.argmax(below[::-1], axis=0), 0)       # last sample below, before i_ref
    k1 = np.minimum(k + 1, T - 1)
    y0 = np.take_along_axis(ys, k[None], 0)[0]
    y1 = np.take_along_axis(ys, k1[None], 0)[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        w = np.where(np.isfinite(y1) & (y1 > y0), (level - y0) / (y1 - y0), 1.0)
    w = np.clip(w, 0.0, 1.0)
    return np.where(has, t[k] + w * (t[k1] - t[k]), np.nan)


def times(X, t, cfg, win: dict | None = None) -> dict:
    """Response times of every pixel of one worm. X (T, ...) re-based signal, t (T,) s from the encounter,
    ``win`` the worm's quiet window (only for ``latency.noise = 'quiet_sd'``). Returns the arrays of ``KEYS``,
    each of shape X.shape[1:]. Pixels that do not respond have NaN times (their amp, a_pre and occ are kept)."""
    L = cfg.latency
    X, t = np.asarray(X, float), np.asarray(t, float)
    shape = X.shape[1:]
    dt = float(np.nanmedian(np.diff(t)))
    ys = B.smooth(X, int(round(L.smooth_s / dt)) if L.smooth_s else 1)
    data_t = t[np.isfinite(ys).reshape(len(t), -1).any(1)] if ys.size else t[:0]
    t_first = data_t[0] if len(data_t) else t[0]
    pre = (t < 0) & (t >= t_first + cfg.baseline.skip_start_s)
    if not pre.any():
        pre = t < 0
    post = (t >= L.post_s[0]) & (t <= L.post_s[1])
    nan = np.full(shape, np.nan)
    if not post.any() or not np.isfinite(ys[post]).any():
        return {**{k: nan.copy() for k in KEYS}, 'responds': np.zeros(shape, bool)}
    amp = _q(np.nanpercentile, ys[post], q=L.top_pct, axis=0)
    if L.noise == 'quiet_sd' and win is not None and win.get('i1', 0) - win.get('i0', 0) > 2:
        a, z = np.searchsorted(t, win['t0'] - dt / 2), np.searchsorted(t, win['t1'] + dt / 2)
        noise = _q(np.nanstd, ys[a:z], axis=0)
    elif L.noise == 'diff':
        lag = max(1, int(round(L.noise_lag_s / dt)))
        yp = ys[pre]
        if len(yp) > 2 * lag:
            d = yp[lag:] - yp[:-lag]
            noise = 1.4826 * _q(np.nanmedian, np.abs(d - _q(np.nanmedian, d, axis=0)), axis=0) / np.sqrt(2)
        else:                                                # too little pre-encounter time for a lagged change
            noise = 1.4826 * _q(np.nanmedian, np.abs(yp - _q(np.nanmedian, yp, axis=0)), axis=0)
    elif L.noise in ('pre_mad', 'quiet_sd'):
        med = _q(np.nanmedian, ys[pre], axis=0)
        noise = 1.4826 * _q(np.nanmedian, np.abs(ys[pre] - med), axis=0)
    else:
        raise ValueError(f"latency.noise must be 'diff', 'pre_mad' or 'quiet_sd', not {L.noise!r}")
    with np.errstate(invalid='ignore'):
        responds = np.isfinite(amp) & np.isfinite(noise) & (amp > L.k_sigma * noise) & (amp > L.min_amp)
    # main rise: back from the first time the trace reaches 90 % of amp at / after the start of the post window
    T = len(t)
    i = np.arange(T).reshape((T,) + (1,) * len(shape))
    with np.errstate(invalid='ignore'):
        top = (ys >= 0.9 * amp) & post.reshape(i.shape)
    i_ref = np.where(top.any(0), np.argmax(top, axis=0), T - 1)
    out = {'amp': amp, 'noise': noise, 'responds': responds}
    for f, name in zip((0.1, 0.5, 0.9), ('t10', 't50', 't90')):
        out[name] = np.where(responds, _crossing_back(ys, t, f * amp, i_ref), np.nan)
    out['rise'] = out['t90'] - out['t10']
    # first active: the first time the trace stays above the active level for hold_s
    level = np.maximum(np.maximum(L.k_sigma * noise, L.on_frac * amp), L.min_amp)
    h = max(1, int(round(L.hold_s / dt)))
    with np.errstate(invalid='ignore'):
        above = ys > level
    run = B.moving_mean(above.astype(float), h, min_frac=1.0) >= 1.0 if T >= h else np.zeros((0,) + shape, bool)
    ok_t = (t[:len(run)] >= L.search_from_s)
    run = run & ok_t.reshape((len(run),) + (1,) * len(shape))
    out['level'] = level
    out['t_on'] = np.where(responds, _first_true(run, t[:len(run)]), np.nan)
    a_pre = _q(np.nanmean, ys[(t >= L.pre_s[0]) & (t < L.pre_s[1])], axis=0)
    out['a_pre'] = a_pre
    with np.errstate(invalid='ignore', divide='ignore'):
        out['pre_ratio'] = np.where(responds, a_pre / amp, np.nan)
        n_pre = np.isfinite(ys[pre]).sum(0)
        out['occ'] = np.where(n_pre > 0, (above[pre] & np.isfinite(ys[pre])).sum(0) / np.maximum(n_pre, 1), np.nan)
    return out


def maps(X, D: dict, cfg=None) -> dict:
    """``times`` for every worm of a stack X (W, Tg, ...) of the bundle D -> {key: (W, ...)}."""
    cfg = cfg or D['cfg']
    per = [times(X[i], D['t'], cfg, D['win'][i]) for i in range(len(X))]
    return {k: np.stack([p[k] for p in per]) for k in KEYS} if per else {k: np.zeros((0,) + X.shape[2:]) for k in KEYS}


def pool(M: dict, D: dict, cfg=None, min_worms: int | None = None) -> dict:
    """Across-worm summaries of ``maps`` (only the worms of ``D['avg']``).

        n_data      worms with a finite trace at the pixel         n_resp   worms that respond there
        frac_resp   n_resp / n_data
        t50, t_on, rise, pre_ratio   median over the responding worms (NaN below ``min_worms`` responders)
        a_pre, occ, amp              mean over the worms with data (NaN below ``min_worms``)
        frac_pre    fraction of the worms with data whose pixel is active before the encounter (t_on < 0)
        frac_on     fraction of the worms with data whose level at the encounter exceeds their active level"""
    cfg = cfg or D['cfg']
    mw = cfg.time.min_worms if min_worms is None else min_worms
    sel = np.asarray(D['avg'], bool)
    m = {k: v[sel] for k, v in M.items()}
    has = np.isfinite(m['amp'])
    n_data, n_resp = has.sum(0), m['responds'].sum(0)
    out = {'n_data': n_data, 'n_resp': n_resp, 'n_worms': int(sel.sum())}
    with np.errstate(invalid='ignore', divide='ignore'):
        out['frac_resp'] = np.where(n_data >= mw, n_resp / np.maximum(n_data, 1), np.nan)
        for k in ('t50', 't_on', 'rise', 'pre_ratio', 't10', 't90'):
            out[k] = np.where(n_resp >= mw, _q(np.nanmedian, m[k], axis=0), np.nan)
        for k in ('a_pre', 'occ', 'amp'):
            out[k] = np.where(n_data >= mw, _q(np.nanmean, m[k], axis=0), np.nan)
        out['frac_pre'] = np.where(n_data >= mw, (m['t_on'] < 0).sum(0) / np.maximum(n_data, 1), np.nan)
        out['frac_on'] = np.where(n_data >= mw, (m['a_pre'] > m['level']).sum(0) / np.maximum(n_data, 1), np.nan)
    return out


AXES = {     # what -> ((axis key in D, label), ...) of the trailing axes
    'ap': (('x_um', 'A-P position on worm001 (µm)'),),
    'ang': (('theta_deg', 'angle around the ring (deg)'),),
    'rad': (('rho', 'normalised radius (1 inner edge, 2 outer edge)'),),
    'apdv': (('y_um', 'D-V position (µm)'), ('x_um', 'A-P position on worm001 (µm)')),
    'sec': (('ml_um', 'M-L = imaging depth (µm)'), ('dv_um', 'D-V position (µm)')),
    'polar': (('theta_deg', 'angle around the ring (deg)'), ('rho', 'normalised radius')),
    'g': (), 'zones': (('zone_names', ''),), 'sect': (('sect_names', ''),),
}


def run(D: dict, what: str = 'ap', cfg=None, bins=None) -> dict:
    """The whole latency analysis of one signal of the bundle.

    what: 'ap' | 'apdv' | 'sec' | 'polar' | 'ang' | 'rad' | 'zones' | 'sect' | 'g' (whole head).
    ``bins`` = pixels averaged per latency pixel along each trailing axis; default from ``cfg.latency``
    (bin_ap, bin_dv, bin_sec; ring-coordinate signals are not binned). Returns
        X (W, Tg, ...)   the binned stack          axes [(values, label), ...]
        M                ``maps``: per worm        P     ``pool``: across worms        what, bins"""
    cfg = cfg or D['cfg']
    L = cfg.latency
    X = D[what]
    if what == 'g':
        X = X[..., None]
    default = {'ap': (L.bin_ap,), 'apdv': (L.bin_dv, L.bin_ap), 'sec': (L.bin_sec, L.bin_sec)}
    bins = tuple(bins) if bins is not None else default.get(what, (1,) * (X.ndim - 2))
    Xb = bin_space(X, bins) if any(b > 1 for b in bins) else np.asarray(X)
    axes = []
    for (key, lab), b in zip(AXES[what], bins):
        v = np.degrees(D['theta']) if key == 'theta_deg' else D[key]
        axes.append((bin_axis(v, b) if b > 1 else np.asarray(v), lab))
    M = maps(Xb, D, cfg)
    return {'X': Xb, 'axes': axes, 'M': M, 'P': pool(M, D, cfg), 'what': what, 'bins': bins}


def realign(X, t, shift, span=(-60.0, 60.0)) -> tuple:
    """Every worm of X (W, Tg, ...) on a new clock whose zero is ``shift[w]`` (s from the encounter):
    -> (Xr (W, Tn, ...), tn). Worms with a NaN shift are all-NaN. Whole samples only (no interpolation)."""
    t = np.asarray(t, float)
    dt = float(np.nanmedian(np.diff(t)))
    k = np.arange(int(np.floor(span[0] / dt)), int(np.ceil(span[1] / dt)) + 1)
    out = np.full((len(X), len(k)) + X.shape[2:], np.nan, X.dtype)
    for w, s in enumerate(np.asarray(shift, float)):
        if not np.isfinite(s):
            continue
        j = int(np.argmin(np.abs(t - s))) + k
        ok = (j >= 0) & (j < len(t))
        out[w, ok] = X[w, j[ok]]
    return out, k * dt
