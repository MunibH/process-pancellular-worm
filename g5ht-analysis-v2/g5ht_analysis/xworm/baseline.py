"""The "quiet" baseline of notebook 26.

The product's dR/R0 uses the median of the whole pre-encounter period as R0. A worm whose signal steps up long
before the encounter therefore has part of that step inside its R0, and its pre-encounter activation is
understated. Here every signal is re-expressed relative to a short stretch before the encounter in which the
worm's signal was at its lowest: the quiet window.

    moving_mean(X, n)            mean of every stretch of n samples along time (NaN-aware)
    quiet_window(g, t, cfg)      the quiet window of one worm, from its whole-head trace g(t)
    rebase(X, t, cfg, win)       X relative to its level in the window (or, per pixel, in its own quietest
                                 stretch) -> X', the level b that was removed, the noise there

With product values x = R/R0 - 1 and the window level b = R_quiet/R0 - 1, the re-based value is
x' = (1 + x) / (1 + b) - 1 = R / R_quiet - 1: the same ratio signal with the quiet window as its reference.
"""
from __future__ import annotations

import warnings

import numpy as np

MIN_FINITE = 0.4        # a stretch needs this fraction of finite samples (some worms lose half their pre-encounter frames)


def moving_mean(X, n: int, min_frac: float = MIN_FINITE):
    """Mean of X[i:i+n] along axis 0 for every start i -> (T - n + 1, ...); NaN where fewer than ``min_frac`` of
    the n samples are finite."""
    X = np.asarray(X, float)
    n = int(max(1, min(n, len(X))))
    ok = np.isfinite(X)
    pad = np.zeros((1,) + X.shape[1:])
    cs = np.concatenate([pad, np.cumsum(np.where(ok, X, 0.0), axis=0)])
    cn = np.concatenate([pad, np.cumsum(ok, axis=0)])
    s, c = cs[n:] - cs[:-n], cn[n:] - cn[:-n]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(c >= min_frac * n, s / np.maximum(c, 1), np.nan)


def smooth(X, n: int):
    """Centred moving average of n samples along axis 0, same length as X; NaN-aware (a sample is NaN only when
    its whole neighbourhood is)."""
    X = np.asarray(X, float)
    n = int(n)
    if n <= 1:
        return X.copy()
    h = n // 2
    ok = np.isfinite(X)
    pad = np.zeros((1,) + X.shape[1:])
    cs = np.concatenate([pad, np.cumsum(np.where(ok, X, 0.0), axis=0)])
    cn = np.concatenate([pad, np.cumsum(ok, axis=0)])
    i = np.arange(len(X))
    lo, hi = np.clip(i - h, 0, len(X)), np.clip(i + h + 1, 0, len(X))
    s, c = cs[hi] - cs[lo], cn[hi] - cn[lo]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def _dt(t) -> float:
    return float(np.nanmedian(np.diff(t)))


def _allowed(t, cfg) -> tuple:
    """(first, last) sample index a quiet stretch may cover: after the start-up seconds, before the encounter."""
    b = cfg.baseline
    lo = int(np.searchsorted(t, t[0] + b.skip_start_s))
    hi = len(t) if b.scope == 'all' else int(np.searchsorted(t, -abs(b.end_s)))   # first sample at / after the limit
    if b.scope not in ('pre', 'all'):
        raise ValueError(f"baseline.scope must be 'pre' or 'all', not {b.scope!r}")
    return lo, hi


def lowpass(X, t, cfg):
    """The extra low-pass of ``cfg.filter`` along time (axis 0) of X (T, ...); t (T,) s from the encounter.
    Zero-phase Butterworth; gaps are bridged for the filter and put back as NaN afterwards. ``filter.where``
    decides which samples are filtered ('pre' | 'split' | 'all'); the pre-encounter piece stops ``filter.guard_s``
    before the encounter; pieces shorter than two filter periods are left as they are."""
    f = cfg.filter
    X = np.asarray(X)
    if not f.lowpass_hz:
        return X
    if f.where not in ('pre', 'split', 'all'):
        raise ValueError(f"filter.where must be 'pre', 'split' or 'all', not {f.where!r}")
    from scipy.signal import butter, sosfiltfilt
    t = np.asarray(t, float)
    fps = 1.0 / _dt(t)
    if f.lowpass_hz >= 0.5 * fps:
        return X
    i0 = int(np.searchsorted(t, 0.0))
    ig = int(np.searchsorted(t, -abs(f.guard_s)))          # the pre-encounter piece ends guard_s before it
    pieces = {'pre': [(0, ig)], 'split': [(0, ig), (i0, len(t))], 'all': [(0, len(t))]}[f.where]
    sos = butter(f.order, f.lowpass_hz, btype='low', fs=fps, output='sos')
    out = np.array(X, np.float32 if X.dtype == np.float32 else float)
    flat = out.reshape(len(out), -1)
    for a, z in pieces:
        n = z - a
        if n < 2.0 * fps / f.lowpass_hz:
            continue
        seg = flat[a:z]
        fin = np.isfinite(seg)
        cols = np.flatnonzero(fin.sum(0) >= 12)
        if not len(cols):
            continue
        Z = _bridge(seg[:, cols].astype(float))
        # 'even' padding mirrors the trace at each end: the filter sees no step and no trend beyond the piece, so
        # a rise in the last samples is not extended backward (the default 'odd' padding continues the slope)
        y = sosfiltfilt(sos, Z, axis=0, padtype='even', padlen=min(int(3 * fps / f.lowpass_hz), n - 1))
        y[~fin[:, cols]] = np.nan
        flat[a:z, cols] = y.astype(flat.dtype)
    return out


def _bridge(Z):
    """Fill NaN along axis 0 for filtering: linear inside gaps, nearest value at the two ends. Z (n, P) float,
    every column with at least one finite sample."""
    n = len(Z)
    idx = np.arange(n)
    for j in np.flatnonzero(~np.isfinite(Z).all(0)):
        g = np.isfinite(Z[:, j])
        Z[:, j] = np.interp(idx, idx[g], Z[g, j])
    return Z


def quiet_window(g, t, cfg, worm: str = '') -> dict:
    """The quiet window of one worm.

    g (T,) the worm's whole-head trace, t (T,) s from the encounter. Returns
        t0, t1     the window, s from the encounter (NaN when there is none)
        i0, i1     its sample range [i0, i1)
        how        'quiet' | 'first' | 'by hand' (``baseline.windows``) | 'short' (less pre-encounter time than one window: all of it is used) |
                   'none' (no usable pre-encounter sample)
        means, starts   the stretch means that were compared and their start times ('quiet' only)"""
    b = cfg.baseline
    g, t = np.asarray(g, float), np.asarray(t, float)
    none = {'t0': np.nan, 't1': np.nan, 'i0': 0, 'i1': 0, 'how': 'none', 'means': np.zeros(0), 'starts': np.zeros(0)}
    if b.method == 'product':
        return {**none, 'how': 'product'}
    if worm and worm in (b.windows or {}):
        a, z = (float(v) for v in b.windows[worm])
        i0, i1 = int(np.searchsorted(t, a)), int(np.searchsorted(t, min(z, 0.0)))
        if i1 - i0 < 2 or not np.isfinite(g[i0:i1]).any():
            raise ValueError(f'baseline.windows[{worm!r}] = ({a:g}, {z:g}) s holds no pre-encounter data of that worm')
        return {**none, 't0': t[i0], 't1': t[i1 - 1], 'i0': i0, 'i1': i1, 'how': 'by hand'}
    if b.method == 'first':
        i0 = int(np.searchsorted(t, t[0] + b.first_s[0]))
        i1 = int(np.searchsorted(t, min(t[0] + b.first_s[1], 0.0)))
        if i1 - i0 < 2 or not np.isfinite(g[i0:i1]).any():
            return none
        return {**none, 't0': t[i0], 't1': t[i1 - 1], 'i0': i0, 'i1': i1, 'how': 'first'}
    if b.method != 'quiet':
        raise ValueError(f"baseline.method must be 'quiet', 'first' or 'product', not {b.method!r}")
    lo, hi = _allowed(t, cfg)
    if hi - lo < 2 or not np.isfinite(g[lo:hi]).any():
        lo = 0                                              # very short pre-encounter period: use the start too
        if hi - lo < 2 or not np.isfinite(g[lo:hi]).any():
            return none
    n = int(round(b.window_s / _dt(t)))
    if hi - lo <= n:
        return {**none, 't0': t[lo], 't1': t[hi - 1], 'i0': lo, 'i1': hi, 'how': 'short'}
    m = moving_mean(g[lo:hi], n)
    if not np.isfinite(m).any():
        return {**none, 't0': t[lo], 't1': t[hi - 1], 'i0': lo, 'i1': hi, 'how': 'short'}
    k = _pick(m, b.pct)
    return {'t0': t[lo + k], 't1': t[lo + k + n - 1], 'i0': lo + k, 'i1': lo + k + n, 'how': 'quiet',
            'means': m, 'starts': t[lo:lo + len(m)]}


def _pick(m, pct: float) -> int:
    """Index of the stretch whose mean is the ``pct`` percentile of the finite stretch means (0 = the lowest)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        target = np.nanpercentile(m, pct)
    return int(np.nanargmin(np.abs(m - target)))


def rebase(X, t, cfg, win: dict | None = None) -> dict:
    """``X`` (T, ...) relative to the quiet level.

    ``baseline.per = 'worm'`` (default): every pixel's level b is its mean inside the worm's quiet window ``win``
    (from ``quiet_window``). A mean over a window chosen without looking at the pixel is unbiased, so noisy pixels
    are not pushed up. ``'pixel'``: every pixel uses its own quietest stretch; each pixel then starts from its own
    lowest level, but the lowest of many noisy stretch means lies below the true level, so noisy pixels read
    high by a few times their stretch noise.

        X   (T, ...)  re-based signal, x' = (1 + x) / (1 + b) - 1
        b   (...)     level removed (product units)
        sd  (...)     s.d. of the re-based signal inside the quiet stretch: the noise the latency analysis uses
        tq  (...)     centre of the stretch used, s from the encounter"""
    b = cfg.baseline
    X, t = np.asarray(X, float), np.asarray(t, float)
    shape = X.shape[1:]
    if b.method == 'product' or win is None or win['how'] in ('none', 'product'):
        if b.method == 'product':
            lo, hi = _allowed(t, cfg)
            sd = _nanstd(X[lo:hi]) if hi - lo > 2 else np.full(shape, np.nan)
            return {'X': X.copy(), 'b': np.zeros(shape), 'sd': sd, 'tq': np.full(shape, np.nan)}
        return {'X': np.full(X.shape, np.nan), 'b': np.full(shape, np.nan), 'sd': np.full(shape, np.nan),
                'tq': np.full(shape, np.nan)}
    if b.per == 'worm' or win['how'] != 'quiet':
        seg = X[win['i0']:win['i1']]
        lvl = _nanmean(seg)
        lvl = np.where(np.isfinite(seg).mean(0) >= MIN_FINITE, lvl, np.nan)
        tq = np.full(shape, 0.5 * (win['t0'] + win['t1']))
        i0 = np.full(shape, win['i0'])
        n = win['i1'] - win['i0']
    elif b.per == 'pixel':
        lo, hi = _allowed(t, cfg)
        n = win['i1'] - win['i0']
        m = moving_mean(X[lo:hi], n)                       # (S, ...)
        good = np.isfinite(m).any(0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            target = np.nanpercentile(m, b.pct, axis=0)
        k = np.argmin(np.where(np.isfinite(m), np.abs(m - target), np.inf), axis=0)
        lvl = np.where(good, np.take_along_axis(m, k[None], 0)[0], np.nan)
        i0 = lo + k
        tq = np.where(good, t[np.clip(i0 + n // 2, 0, len(t) - 1)], np.nan)
    else:
        raise ValueError(f"baseline.per must be 'worm' or 'pixel', not {b.per!r}")
    with np.errstate(invalid='ignore', divide='ignore'):
        Y = (1.0 + X) / (1.0 + lvl) - 1.0
    Y[..., ~(np.isfinite(lvl) & (1.0 + lvl > 0.05))] = np.nan      # no level, or a level near R = 0: undefined
    idx = (np.asarray(i0)[None] + np.arange(n).reshape((n,) + (1,) * len(shape))).clip(0, len(t) - 1)
    sd = _nanstd(np.take_along_axis(Y, idx, 0))
    return {'X': Y, 'b': np.where(np.isfinite(Y).any(0), lvl, np.nan), 'sd': sd, 'tq': tq}


def _nanmean(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=0)


def _nanstd(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanstd(a, axis=0)
