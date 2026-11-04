"""Vectorized, NaN-aware temporal operations on (T, N) matrices (time x voxels).

Gaps (NaN runs) are handled explicitly: short interior gaps can be linearly filled, and filters run
on a fully-interpolated copy whose output is re-NaN'd wherever the input had an unfilled gap, so a
filter never invents data across a long gap or past the recording edges.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def _prev_next(isnan: np.ndarray):
    """Index of the previous / next finite sample for every (t, n) (-1 / T if none)."""
    T = isnan.shape[0]
    idx = np.arange(T, dtype=np.int32)[:, None]
    prev = np.where(~isnan, idx, -1)
    np.maximum.accumulate(prev, axis=0, out=prev)
    nxt = np.where(~isnan, idx, T)[::-1]
    nxt = np.minimum.accumulate(nxt, axis=0)[::-1]
    return prev, nxt


def interpolate_gaps(Y: np.ndarray, max_gap: int | None = None):
    """Linearly fill interior NaN gaps of length <= ``max_gap`` (all interior gaps if None).

    Edge runs (before the first / after the last finite sample) are never filled.

    Returns:
        (filled copy of Y, bool mask of the samples that were filled)
    """
    Y = np.asarray(Y)
    squeeze = Y.ndim == 1
    if squeeze:
        Y = Y[:, None]
    out = Y.astype(np.float32, copy=True)
    isnan = ~np.isfinite(out)
    if not isnan.any():
        filled = np.zeros_like(isnan)
        return (out[:, 0], filled[:, 0]) if squeeze else (out, filled)
    T = out.shape[0]
    prev, nxt = _prev_next(isnan)
    fill = isnan & (prev >= 0) & (nxt < T)
    if max_gap is not None:
        fill &= (nxt - prev - 1) <= max_gap
    if fill.any():
        t_idx, n_idx = np.nonzero(fill)
        p, q = prev[t_idx, n_idx], nxt[t_idx, n_idx]
        w = (t_idx - p) / (q - p)
        out[t_idx, n_idx] = (1 - w) * out[p, n_idx] + w * out[q, n_idx]
    return (out[:, 0], fill[:, 0]) if squeeze else (out, fill)


def _sos(kind: str, cutoff_hz: float, fps: float, order: int):
    nyq = fps / 2.0
    wn = min(max(cutoff_hz / nyq, 1e-6), 0.99)
    return butter(order, wn, btype=kind, output='sos')


def _filter_nan(Y: np.ndarray, sos) -> np.ndarray:
    """sosfiltfilt along axis 0 on interpolated data; NaN wherever Y was NaN."""
    Y = np.asarray(Y, dtype=np.float32)
    squeeze = Y.ndim == 1
    if squeeze:
        Y = Y[:, None]
    out = np.full(Y.shape, np.nan, dtype=np.float32)
    finite = np.isfinite(Y)
    ok_cols = finite.sum(0) >= 12          # need enough samples for filtfilt padding
    if not ok_cols.any():
        return out[:, 0] if squeeze else out
    Z, _ = interpolate_gaps(Y[:, ok_cols])
    # edges: hold nearest finite value so the filter has a full-length input
    zn = ~np.isfinite(Z)
    if zn.any():
        prev, nxt = _prev_next(zn)
        T = Z.shape[0]
        t_idx, n_idx = np.nonzero(zn)
        src = np.where(prev[t_idx, n_idx] >= 0, prev[t_idx, n_idx], nxt[t_idx, n_idx])
        src = np.clip(src, 0, T - 1)
        Z[t_idx, n_idx] = Z[src, n_idx]
    padlen = min(3 * (2 * sos.shape[0] + 1), Z.shape[0] - 1)
    res = sosfiltfilt(sos, Z, axis=0, padlen=padlen).astype(np.float32)
    res[~finite[:, ok_cols]] = np.nan
    out[:, ok_cols] = res
    return out[:, 0] if squeeze else out


def lowpass(Y, fps: float, cutoff_hz: float | None, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass along time; NaN-preserving. None cutoff -> copy."""
    if cutoff_hz is None:
        return np.array(Y, dtype=np.float32, copy=True)
    return _filter_nan(Y, _sos('low', cutoff_hz, fps, order))


def highpass(Y, fps: float, cutoff_hz: float, order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth high-pass along time; NaN-preserving."""
    return _filter_nan(Y, _sos('high', cutoff_hz, fps, order))


def running_median(x: np.ndarray, win: int) -> np.ndarray:
    """Centered running median of a 1-D series, NaN-aware (pandas)."""
    import pandas as pd
    win = max(1, int(win))
    return pd.Series(np.asarray(x, float)).rolling(win, center=True, min_periods=1).median().to_numpy()


def robust_z(x: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 MAD), NaN-aware."""
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = 1.4826 * np.nanmedian(np.abs(x - med)) + 1e-12
    return (x - med) / mad


def nan_corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def running_percentile(Y: np.ndarray, fps: float, window_s: float, pct: float = 20.0) -> np.ndarray:
    """Centered running percentile along time of a (T, N) matrix, NaN-aware.

    Gaps are linearly filled (edges held) before ``scipy.ndimage.percentile_filter`` and the output
    is re-NaN'd wherever the input was NaN. A slow, robust trend estimate (photobleaching, the
    sustained post-encounter level) that is not pulled down by transient dips as a running
    minimum would be.
    """
    from scipy.ndimage import percentile_filter
    Y = np.asarray(Y, np.float32)
    squeeze = Y.ndim == 1
    if squeeze:
        Y = Y[:, None]
    T = Y.shape[0]
    win = int(round(window_s * fps))
    win = max(3, min(win | 1, T if T % 2 else T - 1))     # odd, <= T
    finite = np.isfinite(Y)
    Z, _ = interpolate_gaps(Y)
    zn = ~np.isfinite(Z)
    if zn.any():
        prev, nxt = _prev_next(zn)
        t_idx, n_idx = np.nonzero(zn)
        src = np.where(prev[t_idx, n_idx] >= 0, prev[t_idx, n_idx], nxt[t_idx, n_idx])
        src = np.clip(src, 0, T - 1)
        Z[t_idx, n_idx] = Z[src, n_idx]
    Z = np.where(np.isfinite(Z), Z, 0.0).astype(np.float32)
    out = percentile_filter(Z, pct, size=(win, 1), mode='nearest').astype(np.float32)
    out[~finite] = np.nan
    return out[:, 0] if squeeze else out


def detrend_slow(Y: np.ndarray, fps: float, window_s: float = 90.0, pct: float = 20.0):
    """Remove a running-percentile trend: ``Y - running_percentile(Y)``.

    Returns:
        (detrended (T, N), trend (T, N))
    """
    trend = running_percentile(Y, fps, window_s, pct)
    return (np.asarray(Y, np.float32) - trend).astype(np.float32), trend
