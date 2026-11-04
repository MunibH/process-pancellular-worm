"""Per-volume signal helpers (one copy each; the old private ``signal_behavior._*`` / ``norm_decode.lowpass`` /
``leaky_integral`` / ``lagged_corr`` that nine modules imported).

All functions are NaN-aware: gaps split the trace into segments that are processed separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- runs / gaps
def segments(ok: np.ndarray, min_len: int = 1) -> list:
    """(start, stop) of runs of True at least ``min_len`` long (= signal_behavior._segments)."""
    d = np.diff(np.r_[0, np.asarray(ok, bool).astype(int), 0])
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_len]


def runs(mask: np.ndarray) -> list:
    """(start, stop) of every run of True (= the ``_runs`` of states / spatiotemporal / rev_glm / pres_figures)."""
    d = np.diff(np.r_[0, np.asarray(mask, bool).astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def fill_short_gaps(y: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation over NaN runs of at most ``max_gap`` samples (interior only)."""
    y = np.asarray(y, float).copy()
    bad = ~np.isfinite(y)
    for a, b in segments(bad, 1):
        if b - a <= max_gap and a > 0 and b < y.size:
            y[a:b] = np.interp(np.arange(a, b), [a - 1, b], [y[a - 1], y[b]])
    return y


def fill_gaps_cols(K: np.ndarray, dt: float, max_gap_s: float) -> np.ndarray:
    """(T, B) copy with gaps <= ``max_gap_s`` interpolated along time in every column (spatiotemporal._fill_gaps_cols)."""
    k = int(round(max_gap_s / dt))
    return np.column_stack([fill_short_gaps(K[:, b], k) for b in range(K.shape[1])])


# ----------------------------------------------------------------------------- smoothing / filtering
def savgol(y: np.ndarray, win: int, dt: float, deriv: int = 0) -> np.ndarray:
    """Savitzky-Golay (order 2) smoothing / derivative per finite segment; window forced odd and >= 5."""
    from scipy.signal import savgol_filter

    out = np.full(y.size, np.nan)
    win = max(5, win | 1)
    for a, b in segments(np.isfinite(y), win):
        out[a:b] = savgol_filter(y[a:b], win, 2, deriv=deriv, delta=dt)
    return out


def lowpass(x, dt: float, cutoff_hz: float, order: int = 4, max_gap_s: float = 5.0) -> np.ndarray:
    """Zero-phase Butterworth low-pass (= norm_decode.lowpass). Gaps <= ``max_gap_s`` are interpolated first; each
    remaining finite segment is filtered on its own (sosfiltfilt) so NaN gaps never smear into the data; segments
    too short to filter are left as they are."""
    from scipy.signal import butter, sosfiltfilt

    y = fill_short_gaps(np.asarray(x, float), int(round(max_gap_s / dt)))
    fs = 1.0 / dt
    if cutoff_hz >= fs / 2:
        return y
    sos = butter(order, cutoff_hz, fs=fs, output="sos")
    pad = 3 * (2 * len(sos) + 1)
    out = y.copy()
    for a, b in segments(np.isfinite(y), pad + 1):
        out[a:b] = sosfiltfilt(sos, y[a:b])
    return out


def band_phase(y: np.ndarray, dt: float, band_s: tuple, min_len: int):
    """Hilbert phase and amplitude of ``y`` band-passed to periods ``band_s`` (s), per finite segment
    (= signal_behavior._band_phase). Returns (band-passed, phase, amplitude)."""
    from scipy.signal import butter, hilbert, sosfiltfilt

    lo_s, hi_s = sorted(band_s)
    sos = butter(2, [1.0 / hi_s, 1.0 / lo_s], btype="band", fs=1.0 / dt, output="sos")
    bp, ph, amp = (np.full(y.size, np.nan) for _ in range(3))
    for a, b in segments(np.isfinite(y), min_len):
        f = sosfiltfilt(sos, y[a:b] - np.mean(y[a:b]))
        h = hilbert(f)
        bp[a:b], ph[a:b], amp[a:b] = f, np.angle(h), np.abs(h)
    return bp, ph, amp


def leaky_integral(v: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """Causal exponentially weighted mean of ``v`` with time constant ``tau`` (s) (= norm_decode.leaky_integral):
    unit-gain leaky integrator in the input's units; NaNs are skipped, not zero-filled; tau = 0 returns ``v``."""
    v = np.asarray(v, float)
    if tau <= 0:
        return v.copy()
    out = np.array(pd.Series(v).ewm(alpha=1 - np.exp(-dt / tau), adjust=True, ignore_na=True).mean(), float)
    out[: int(np.argmax(np.isfinite(v)))] = np.nan
    return out


# ----------------------------------------------------------------------------- correlation / limits
def lagged_corr(x: np.ndarray, y: np.ndarray, max_lag: int) -> np.ndarray:
    """Pearson r of x(t) with y(t + lag) for lag in [-max_lag, max_lag] (positive lag: y follows x)
    (= signal_behavior.lagged_corr)."""
    out = np.full(2 * max_lag + 1, np.nan)
    for i, L in enumerate(range(-max_lag, max_lag + 1)):
        a, b = (x[: x.size - L], y[L:]) if L >= 0 else (x[-L:], y[: y.size + L])
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 20:
            out[i] = np.corrcoef(a[ok], b[ok])[0, 1]
    return out


def pct_limits(x, lo=1, hi=99, sym=False):
    """Percentile colour limits (= validation_utils._pct_limits); ``sym`` -> symmetric about 0."""
    f = np.asarray(x, float)
    f = f[np.isfinite(f)]
    if f.size == 0:
        return (-1, 1) if sym else (0, 1)
    a, b = np.percentile(f, [lo, hi])
    if sym:
        m = max(abs(a), abs(b))
        return -m, m
    return a, b


def lims(F, pct=98.0, signed=False):
    """Colour limits by percentile (= flow_figures._lims / spatiotemporal_figures._lims / neural_pde_figures._lims)."""
    v = np.asarray(F)[np.isfinite(F)]
    if v.size == 0:
        return (-1, 1) if signed else (0, 1)
    if signed:
        a = np.percentile(np.abs(v), pct)
        return -a, a
    return np.percentile(v, 100 - pct), np.percentile(v, pct)
