"""Expression-dependent noise model and per-sample RFP misregistration flags (stage B).

Fluorescence noise grows with intensity (shot noise) on top of a constant floor (read noise,
background), so per-sample variance is modelled as ``var = a + b * F``. Fitting this on the static
RFP channel (and on GFP) gives, for every voxel, the noise it *should* have given its expression.
Voxels whose RFP fluctuates far more than predicted are mis-registered, and individual samples that
deviate far from the voxel's RFP level mark local misregistration at that moment.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from .temporal import lowpass


def diff_sigma(Y: np.ndarray) -> np.ndarray:
    """Robust white-noise sigma per column from first differences: 1.4826*MAD(dY)/sqrt(2)."""
    d = np.diff(np.asarray(Y, np.float32), axis=0)
    with np.errstate(all='ignore'):
        med = np.nanmedian(d, axis=0)
        mad = np.nanmedian(np.abs(d - med), axis=0)
    return (1.4826 * mad / np.sqrt(2)).astype(np.float32)


def fit_noise_model(mean: np.ndarray, sigma: np.ndarray, n_bins: int = 25):
    """Fit var = a + b*mean with a, b >= 0 on intensity-binned medians (outlier robust).

    Returns:
        (a, b, diag) where diag holds the binned points used for the fit (for plotting).
    """
    m = np.asarray(mean, float).ravel()
    s = np.asarray(sigma, float).ravel()
    ok = np.isfinite(m) & np.isfinite(s) & (m > 0)
    m, v = m[ok], s[ok] ** 2
    if m.size < 20:
        return 0.0, 1.0, {'x': m, 'y': v}
    edges = np.unique(np.percentile(m, np.linspace(1, 99, n_bins + 1)))
    which = np.digitize(m, edges[1:-1])
    xs, ys, ws = [], [], []
    for i in range(len(edges) - 1):
        sel = which == i
        if sel.sum() < 5:
            continue
        xs.append(np.median(m[sel]))
        ys.append(np.median(v[sel]))
        ws.append(np.sqrt(sel.sum()))
    xs, ys, ws = map(np.asarray, (xs, ys, ws))
    # weighted relative least squares: divide rows by y so all intensities matter
    scale = ws / np.maximum(ys, 1e-9)
    A = np.column_stack([np.ones_like(xs), xs]) * scale[:, None]
    (a, b), _ = nnls(A, ys * scale)
    return float(a), float(b), {'x': xs, 'y': ys}


def expected_sigma(mean: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.sqrt(np.maximum(a + b * np.clip(mean, 0, None), 1e-12)).astype(np.float32)


def rfp_sample_flags(R: np.ndarray, sigma_exp: np.ndarray, fps: float, z_k: float,
                     slow_dev_max: float, slow_hz: float, gfac: np.ndarray | None = None,
                     use_measured: bool = True):
    """Flag samples where the static RFP deviates *locally* from its own level.

    ``gfac`` (T,) is the per-frame global RFP factor (bleaching + whole-volume flicker/motion
    dips, normalized to ~1). R is divided by it first, so changes shared by the whole volume -
    which the ratio/regression corrects - are never flagged; only local misregistration is.

    Two complementary tests per voxel (columns of R):
      * fast: |R(t) - R_slow(t)| / sigma > z_k           (sudden local misregistration)
      * slow: |R_slow(t) / median(R) - 1| > slow_dev_max  (sustained local displacement)
    where sigma = max(expected from the noise model, measured robust noise of the voxel) when
    ``use_measured`` (motion adds noise the shot-noise model does not know about).

    Args:
        R: (T, N) background-subtracted RFP, NaN = missing.
        sigma_exp: (N,) expected per-sample sigma from the noise model.

    Returns:
        flags (T, N) uint8 bitfield (params.BAD_SAMPLE: rfp_fast=1, rfp_slow=2),
        excess (N,) measured/expected sigma of the fast residual
    """
    if gfac is not None:
        g = np.asarray(gfac, np.float32)
        g = np.where(np.isfinite(g) & (g > 0), g, 1.0)
        R = R / g[:, None]
    R_slow = lowpass(R, fps, slow_hz, order=2)
    meas = diff_sigma(R)
    sigma = np.maximum(sigma_exp, np.where(np.isfinite(meas), meas, 0)) if use_measured else sigma_exp
    with np.errstate(all='ignore'):
        z = (R - R_slow) / sigma[None]
        level = np.nanmedian(R, axis=0)
        slow_dev = np.abs(R_slow / level[None] - 1.0)
    fin = np.isfinite(R)
    flags = np.zeros(R.shape, np.uint8)
    flags[(np.abs(z) > z_k) & fin] |= 1
    flags[(slow_dev > slow_dev_max) & fin] |= 2
    excess = meas / np.maximum(sigma_exp, 1e-6)
    return flags, excess
