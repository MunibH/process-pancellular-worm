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
* ``gfp_nuisance`` Q = (G(t) - nuisance fit) / R_ref: NON-ratiometric. The static expression normalises the
                   level, the per-sample RFP never enters the denominator (no RFP shot noise, no gradient-
                   mismatch artifact), and the same RFP-derived nuisance regressors as ``regress_rfp_modes``
                   remove the shared registration / defocus structure. Loses the cancellation of shared
                   intensity fluctuations that the ratio gives; the GFP-control benchmark decides.
* ``regress_local`` as ``regress`` with two more RFP-derived nuisance regressors per voxel: the
                   high-passed local registration quality (ZNCC of the voxel's image patch) and the
                   high-passed global RFP. Misregistration during fast movement changes G/R even
                   when both channels move together (their spatial gradients differ), and that
                   residual tracks the patch ZNCC; behaviour traces are never used.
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


def _nuisance_fit(hG: np.ndarray, covs, min_n: int = 20, ridge: float = 1e-3):
    """Per-column least squares of hG (T, N) on standardised covariates, with a small ridge; the first
    (RFP) coefficient is constrained >= 0.

    Covariates are (T, N) ("wide", one per voxel) or (T, 1) ("narrow", shared by all voxels). Narrow ones
    are never broadcast to (T, N): their Gram entries come from matrix products with the per-voxel finite
    indicator, so a dozen shared modes cost no more memory than one wide covariate.

    Returns:
        beta (N, k) in the covariates' own units, fitted (T, N) float32, ok mask (T, N)
    """
    T, N = hG.shape
    k = len(covs)
    wide = [np.asarray(c, np.float32).shape[1] != 1 for c in covs]
    X = [np.asarray(c, np.float32) for c in covs]
    ok = np.isfinite(hG)
    for x, w in zip(X, wide):
        ok &= np.isfinite(x) if w else np.isfinite(x)[:, 0][:, None]
    okf = ok.astype(np.float32)
    n = ok.sum(0)
    y = np.where(ok, hG, 0.0).astype(np.float32)
    # standardisation (masked): wide -> per column; narrow -> per column via the indicator
    sd = []
    with np.errstate(all='ignore'):
        for x, w in zip(X, wide):
            if w:
                v = (np.where(ok, x, 0.0) ** 2).sum(0, dtype=np.float64) / np.maximum(n, 1)
            else:
                v = (okf.T @ (x[:, 0] ** 2).astype(np.float64)) / np.maximum(n, 1)
            sd.append(np.where(v > 0, np.sqrt(v), 1.0))
    Xs = [(np.where(ok, x, 0.0) / s_[None]).astype(np.float32) if w else np.nan_to_num(x[:, 0]).astype(np.float64)
          for x, w, s_ in zip(X, wide, sd)]
    narrow_idx = [a for a in range(k) if not wide[a]]
    narrow_sd = np.array([sd[a] for a in narrow_idx]) if narrow_idx else None   # (nn, N)
    A = np.empty((N, k, k))
    b = np.empty((N, k))
    for a in range(k):
        if wide[a]:
            b[:, a] = (Xs[a] * y).sum(0, dtype=np.float64)
        else:
            b[:, a] = (y.T.astype(np.float64) @ Xs[a]) / sd[a]
        for c in range(a, k):
            if wide[a] and wide[c]:
                A[:, a, c] = (Xs[a] * Xs[c]).sum(0, dtype=np.float64)
            elif wide[a]:
                A[:, a, c] = (Xs[a].T.astype(np.float64) @ Xs[c]) / sd[c]
            elif wide[c]:
                A[:, a, c] = (Xs[c].T.astype(np.float64) @ Xs[a]) / sd[a]
            else:
                A[:, a, c] = (okf.T.astype(np.float64) @ (Xs[a] * Xs[c])) / (sd[a] * sd[c])
            A[:, c, a] = A[:, a, c]
    tr = np.einsum('nii->n', A) / k
    A = A + (ridge * np.maximum(tr, 1e-12))[:, None, None] * np.eye(k)[None]
    beta = np.linalg.solve(A, b[..., None])[..., 0]
    if k > 1:
        neg = beta[:, 0] < 0
        if neg.any():                                   # refit without the RFP term
            beta[neg, 0] = 0.0
            beta[neg, 1:] = np.linalg.solve(A[neg][:, 1:, 1:], b[neg, 1:, None])[..., 0]
    else:
        beta = np.clip(beta, 0, None)
    beta[n < min_n] = 0.0
    fitted = np.zeros((T, N), np.float32)
    for a in range(k):
        if wide[a]:
            fitted += beta[:, a][None].astype(np.float32) * Xs[a]
        else:
            fitted += np.outer(Xs[a], beta[:, a] / sd[a]).astype(np.float32)
    fitted *= okf
    beta_units = beta / np.stack(sd, 1)
    return beta_units.astype(np.float32), fitted, ok


def correct(G: np.ndarray, R: np.ndarray, R_ref: np.ndarray, mode: str, fps: float,
            hp_hz: float = 0.05, R_den: np.ndarray | None = None, Z_patch: np.ndarray | None = None,
            g_rfp: np.ndarray | None = None, modes: np.ndarray | None = None):
    """Apply a correction mode to (T, N) background-subtracted channels.

    Args:
        G, R: (T, N) GFP / RFP (already bleach-corrected if requested), NaN = missing.
        R_ref: (N,) static expression level (median RFP over good samples).
        mode: 'ratio' | 'ratio_static' | 'regress' | 'regress_local'.
        R_den: optional (T, N) denominator RFP (e.g. the per-sample RFP after 3-D spatial smoothing,
            computed after per-sample flagging). ``ratio`` divides by it instead of the raw R;
            ``regress*`` still fit the fast artifact on the raw R but divide by it instead of the
            slow R. The ``0.2 * R_ref`` guard is always applied to the raw R.
        Z_patch: (T, N) local registration quality (patch ZNCC) per voxel ('regress_local', 'regress_rfp_modes').
        g_rfp: (T,) global RFP level ('regress_local', 'regress_rfp_modes').
        modes: (T, k) temporal modes of the high-passed relative RFP over the whole worm
            ('regress_rfp_modes'): the shared registration / defocus artifact, posture-locked or not.

    Returns:
        Q (T, N) float32, beta (N,) float32 RFP coefficient (zeros unless mode == 'regress*'),
        extra dict: 'beta_zncc', 'beta_grfp', 'nuisance_var_frac' (N,) for 'regress_local'
    """
    N = G.shape[1]
    beta = np.zeros(N, np.float32)
    extra = {}
    ref = np.where(R_ref > 0, R_ref, np.nan).astype(np.float32)
    with np.errstate(all='ignore'):
        if mode == 'ratio':
            # an RFP sample far below its level (out-of-FOV edge, debris) makes the ratio explode
            guard = R > 0.2 * ref[None]
            Rs = np.where(guard, R if R_den is None else R_den, np.nan)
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
            if R_den is None:
                R_slow = R - hR
            else:                               # spatially smoothed AND temporally slow denominator
                R_slow = R_den - highpass(R_den, fps, hp_hz)
            R_slow = np.where((R > 0.2 * ref[None]) & (R_slow > 0.2 * ref[None]), R_slow, np.nan)
            Q = Gc / R_slow
        elif mode in ('regress_local', 'regress_rfp_modes', 'gfp_nuisance'):
            if Z_patch is None or g_rfp is None:
                raise ValueError(f"{mode} needs Z_patch (T, N) and g_rfp (T,)")
            if mode in ('regress_rfp_modes', 'gfp_nuisance') and modes is None:
                raise ValueError(f'{mode} needs modes (T, k)')
            hG = highpass(G, fps, hp_hz)
            hR = highpass(R, fps, hp_hz)
            hZ = highpass(np.asarray(Z_patch, np.float32), fps, hp_hz)
            hg = highpass(np.asarray(g_rfp, np.float32).reshape(-1, 1), fps, hp_hz)
            covs = [hR, hZ, hg]
            if mode in ('regress_rfp_modes', 'gfp_nuisance'):
                M = np.asarray(modes, np.float32)
                covs += [M[:, i:i + 1] for i in range(M.shape[1])]
            B, fitted, ok = _nuisance_fit(hG, covs)
            beta = B[:, 0]
            extra = {'beta_zncc': B[:, 1], 'beta_grfp': B[:, 2]}
            if mode in ('regress_rfp_modes', 'gfp_nuisance'):
                extra['beta_modes'] = B[:, 3:]
            y = np.where(ok, hG, 0.0)
            ss = (y ** 2).sum(0)
            extra['nuisance_var_frac'] = np.where(ss > 0, 1.0 - ((y - np.where(ok, fitted, 0.0)) ** 2).sum(0) / np.maximum(ss, 1e-12), 0.0).astype(np.float32)
            Gc = G - np.where(np.isfinite(fitted), fitted, 0.0)
            if mode == 'gfp_nuisance':                       # non-ratiometric: static expression only
                # same misregistration guard as the ratio modes: a sample whose RFP fell below 20 % of the
                # voxel's reference is not that voxel any more, so its GFP is not either
                Q = np.where(R > 0.2 * ref[None], Gc / ref[None], np.nan)
            else:
                if R_den is None:
                    R_slow = R - hR
                else:
                    R_slow = R_den - highpass(R_den, fps, hp_hz)
                R_slow = np.where((R > 0.2 * ref[None]) & (R_slow > 0.2 * ref[None]), R_slow, np.nan)
                Q = Gc / R_slow
        else:
            raise ValueError(f'unknown correction mode {mode!r}')
    return Q.astype(np.float32), beta, extra
