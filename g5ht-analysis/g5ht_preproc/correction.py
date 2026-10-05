"""Photobleaching models and motion/expression correction of GFP by the static RFP (stage B).

Correction modes (``PreprocParams.correction``):

* ``ratio``        Q = G(t) / R(t). Classic ratiometric; cancels any artifact that scales both
                   channels, but adds the per-sample RFP noise to the signal.
* ``ratio_static`` Q = G(t) / R_ref. Normalizes by expression only, adding no RFP noise; relies
                   on the per-sample RFP flags to remove mis-registered samples.
* ``regress``      Q = (G(t) - beta * hp(R)(t)) / lp(R)(t), with beta fitted per voxel on the
                   high-passed channels (TMAC-like, Creamer et al. 2022). The fast artifact shared
                   by both channels is regressed out instead of divided out (no per-frame RFP
                   noise in the signal), while dividing by the *slow* RFP still cancels bleaching
                   and slow expression/focus drift exactly like the ratio does.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from .temporal import highpass


def _exp_model(t, a, tau, c):
    return a * np.exp(-t / tau) + c


def fit_bleach(t_s: np.ndarray, level: np.ndarray, ok: np.ndarray, min_tau_s: float):
    """Fit level(t) = a*exp(-t/tau) + c on good frames; return the curve normalized to t=0.

    Returns:
        (curve (T,) with curve[0] == 1, info dict). Falls back to a flat curve on failure.
    """
    t = np.asarray(t_s, float) - float(np.nanmin(t_s))
    y = np.asarray(level, float)
    sel = np.asarray(ok, bool) & np.isfinite(y) & np.isfinite(t)
    flat = np.ones_like(t, dtype=np.float32)
    if sel.sum() < 20 or not np.nanmax(y[sel]) > 0:
        return flat, {'ok': False}
    y0 = float(np.nanmedian(y[sel][:max(5, sel.sum() // 20)]))
    y1 = float(np.nanmedian(y[sel][-max(5, sel.sum() // 20):]))
    tmax = max(t[sel].max(), min_tau_s * 1.01)
    p0 = (max(y0 - y1, 1e-3), max(tmax / 3, min_tau_s * 1.01), max(y1, 1e-3))
    try:
        popt, _ = curve_fit(_exp_model, t[sel], y[sel], p0=p0, maxfev=20000,
                            bounds=([0, min_tau_s, 0], [np.inf, 50 * tmax, np.inf]))
    except Exception as e:  # noqa: BLE001
        return flat, {'ok': False, 'error': str(e)}
    fit = _exp_model(t, *popt)
    curve = (fit / fit[0]).astype(np.float32)
    return curve, {'ok': True, 'a': float(popt[0]), 'tau_s': float(popt[1]), 'c': float(popt[2]),
                   'loss_pct': float(100 * (1 - curve[-1]))}


def correct(G: np.ndarray, R: np.ndarray, R_ref: np.ndarray, mode: str, fps: float,
            hp_hz: float = 0.05):
    """Apply a correction mode to (T, N) background-subtracted channels.

    Args:
        G, R: (T, N) GFP / RFP (already bleach-corrected if requested), NaN = missing.
        R_ref: (N,) static expression level (median RFP over good samples).
        mode: 'ratio' | 'ratio_static' | 'regress'.

    Returns:
        Q (T, N) float32, beta (N,) float32 (zeros unless mode == 'regress')
    """
    N = G.shape[1]
    beta = np.zeros(N, np.float32)
    ref = np.where(R_ref > 0, R_ref, np.nan).astype(np.float32)
    with np.errstate(all='ignore'):
        if mode == 'ratio':
            # an RFP sample far below its level (out-of-FOV edge, debris) makes the ratio explode
            Rs = np.where(R > 0.2 * ref[None], R, np.nan)
            Q = G / Rs
        elif mode == 'ratio_static':
            Q = G / ref[None]
        elif mode == 'regress':
            hG = highpass(G, fps, hp_hz)
            hR = highpass(R, fps, hp_hz)
            ok = np.isfinite(hG) & np.isfinite(hR)
            num = np.where(ok, hG * hR, 0).sum(0)
            den = np.where(ok, hR * hR, 0).sum(0)
            beta = np.clip(num / np.maximum(den, 1e-9), 0, None).astype(np.float32)
            beta[ok.sum(0) < 20] = 0
            Gc = G - beta[None] * np.where(np.isfinite(hR), hR, 0)
            R_slow = R - hR
            R_slow = np.where(R_slow > 0.2 * ref[None], R_slow, np.nan)
            Q = Gc / R_slow
        else:
            raise ValueError(f'unknown correction mode {mode!r}')
    return Q.astype(np.float32), beta
