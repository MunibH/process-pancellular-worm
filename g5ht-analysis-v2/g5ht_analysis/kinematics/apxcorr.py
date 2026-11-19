"""Cross-correlation of a 1-D reference trace with every A-P position of the kymograph.

Plain words
    The kymograph K(x, t) is the signal at each position x along the head (µm from the nose, posterior positive;
    the D-V / lateral dimension already averaged away). For every position separately we ask: does K at x follow
    the global trace, lead it, or ignore it?  r_x(tau) = corr(ref(t), K_x(t + tau)); tau > 0 means position x
    FOLLOWS the reference by tau seconds. Stacking r_x(tau) gives a map: y = A-P position, x = lag.

    Self-correlation: S (global_zmip) and m0 (kymograph mean) contain every position, including x itself, so part
    of r_x(0) is x correlating with its own contribution. reference='m0_lbo' removes it exactly (the mean of the
    *other* positions); comparing the 'S' and 'm0_lbo' maps shows how big the effect is.

    Null: the reference is circularly shifted by >= min_shift_s (n_shift times) and the whole map recomputed.
    Pointwise band = 2.5 / 97.5 % per (x, tau); map-wide threshold = the (1 - alpha) quantile of the largest |r|
    anywhere on each null map (controls the family-wise error over all positions and lags).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.stats import shift_idx
from ..spatial import spatiotemporal as st
from .config import XcorrCfg


def _deriv(X: np.ndarray, dt: float, win_s: float) -> np.ndarray:
    """Savitzky-Golay d/dt of each column, NaN gaps bridged for the filter and restored afterwards."""
    from scipy.signal import savgol_filter
    X2 = X.reshape(len(X), -1)
    out = np.full(X2.shape, np.nan)
    w = max(5, int(round(win_s / dt)) | 1)
    for j in range(X2.shape[1]):
        x = pd.Series(X2[:, j]).interpolate(limit_area='inside').to_numpy(float)
        ok = np.isfinite(x)
        if ok.sum() > w:
            a, b = np.flatnonzero(ok)[[0, -1]]
            out[a:b + 1, j] = savgol_filter(x[a:b + 1], w, 2, deriv=1, delta=dt)
        out[~np.isfinite(X2[:, j]), j] = np.nan
    return out.reshape(X.shape)


def kymograph(d, xc: XcorrCfg) -> dict:
    """K (T, B) in pooled-SD units of m0 with each position's time mean removed, x (B,) µm, the support."""
    from ..global1d.data import pooled_sd
    if 'kymo' not in d.extra:
        raise KeyError("no kymograph in this Data: load with cfg.load.source='cache'")
    raw = np.asarray(d.extra['kymo'], float)
    sup = st.worm_support(raw, xc.support_frac)
    if xc.coarse:
        K, x = st.coarsen(raw, st.coarse_edges(sup))
    else:
        ix = np.flatnonzero(sup)
        K, x = raw[:, ix], st.ap_um(ix)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        K = (K - np.nanmean(K, 0)) / pooled_sd('m0')
    return dict(K=K, x=x, support=sup)


def _colcorr(A: np.ndarray, B: np.ndarray, min_n: int = 30) -> np.ndarray:
    """Pearson r per column of (n, k) arrays (A may be (n,) or (n, k)), complete pairs only."""
    if A.ndim == 1:
        A = np.broadcast_to(A[:, None], B.shape)
    ok = np.isfinite(A) & np.isfinite(B)
    n = ok.sum(0)
    with np.errstate(all='ignore'):
        A0, B0 = np.where(ok, A, 0.0), np.where(ok, B, 0.0)
        ma, mb = A0.sum(0) / n, B0.sum(0) / n
        Ac, Bc = np.where(ok, A - ma, 0.0), np.where(ok, B - mb, 0.0)
        r = (Ac * Bc).sum(0) / np.sqrt((Ac ** 2).sum(0) * (Bc ** 2).sum(0))
    r[n < min_n] = np.nan
    return r


def lag_map(ref: np.ndarray, K: np.ndarray, L: int) -> np.ndarray:
    """(B, 2L+1) r of ref(t) with K_b(t + lag); ``ref`` (T,) or (T, B) (a separate reference per position)."""
    T, B = K.shape
    out = np.full((B, 2 * L + 1), np.nan)
    for i, lag in enumerate(range(-L, L + 1)):
        if lag >= 0:
            a, b = ref[: T - lag], K[lag:]
        else:
            a, b = ref[-lag:], K[: T + lag]
        out[:, i] = _colcorr(a, b)
    return out


def reference(d, K: np.ndarray, kind: str) -> np.ndarray:
    """(T,) or (T, B) reference: S | m0 (mean of K) | m0_lbo (mean of K without each column) | any column of d.D."""
    if kind == 'S':
        return d.y
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        if kind == 'm0':
            return np.nanmean(K, 1)
        if kind == 'm0_lbo':
            fin = np.isfinite(K)
            tot, cnt = np.nansum(K, 1, keepdims=True), fin.sum(1, keepdims=True)
            return (tot - np.where(fin, K, 0)) / (cnt - fin)
    if kind in d.D:
        return d.D[kind].to_numpy(float)
    raise ValueError(f'reference {kind!r}: S | m0 | m0_lbo | a column of d.D')


def xcorr(d, xc: XcorrCfg | None = None, reference_: str | None = None, seed: int = 0, kymo: dict | None = None) -> dict:
    """The r(x, tau) map with its null, per-position peak lags, and the propagation fit.

    Returns dict: lags_s (L,), x (B,) µm, r (B, L), null_lo / null_hi (B, L), fwer (|r| threshold), peak_lag (B,),
    r_peak (B,), sig (B,) |r_peak| > fwer, at_edge (B,) peak on the +-peak_win_s edge (lag unresolved: widen it
    or use deriv=True), prop (spatiotemporal.propagation of the significant, resolved peak lags),
    K, ref, reference, deriv.
    """
    xc = xc or d.cfg.xcorr
    kind = reference_ or xc.reference
    ky = kymo or kymograph(d, xc)
    K, x = ky['K'], ky['x']
    ref = reference(d, K, kind)
    if xc.deriv:
        K, ref = _deriv(K, d.dt, xc.deriv_s), _deriv(ref, d.dt, xc.deriv_s)
    L = int(round(xc.max_lag_s / d.dt))
    r = lag_map(ref, K, L)
    rng = np.random.default_rng(seed)
    nulls = np.array([lag_map(np.roll(ref, k, axis=0), K, L) for k in shift_idx(len(K), d.dt, xc.n_shift, rng,
                                                                                xc.min_shift_s)])
    lags = np.arange(-L, L + 1) * d.dt
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(nulls, 2.5, 0), np.nanpercentile(nulls, 97.5, 0)
        fwer = float(np.nanpercentile(np.nanmax(np.abs(nulls), axis=(1, 2)), 100 * (1 - xc.alpha)))
    win = np.abs(lags) <= xc.peak_win_s
    rw = np.where(win[None], r, np.nan)
    pk = np.array([np.nanargmax(np.abs(row)) if np.isfinite(row).any() else 0 for row in rw])
    peak_lag = np.where(np.isfinite(rw).any(1), lags[pk], np.nan)
    r_peak = rw[np.arange(len(rw)), pk]
    at_edge = np.abs(np.abs(peak_lag) - lags[win].max()) < d.dt / 2      # peak on the search edge: lag not resolved
    sig = np.abs(r_peak) > fwer
    prop = st.propagation(np.where(sig & ~at_edge, peak_lag, np.nan), x)
    return dict(lags_s=lags, x=x, r=r, null_lo=lo, null_hi=hi, fwer=fwer, peak_lag=peak_lag, r_peak=r_peak, sig=sig,
                at_edge=at_edge, prop=prop, K=K, ref=ref, reference=kind, deriv=xc.deriv)


def picks(res: dict, xc: XcorrCfg) -> list:
    """Row indices of the example positions (xc.picks_um, or 10 / 50 / 90 % of the range)."""
    x = res['x']
    targets = xc.picks_um or tuple(np.quantile(x, [0.1, 0.5, 0.9]))
    return [int(np.argmin(np.abs(x - p))) for p in targets]


def summary(res: dict) -> pd.DataFrame:
    """Per-position table: r at lag 0, peak r and lag, significant."""
    i0 = int(np.argmin(np.abs(res['lags_s'])))
    return pd.DataFrame(dict(x_um=res['x'], r_at_0=res['r'][:, i0], r_peak=res['r_peak'], peak_lag_s=res['peak_lag'],
                             significant=res['sig'], at_edge=res['at_edge']))
