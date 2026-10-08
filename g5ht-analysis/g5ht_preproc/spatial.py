"""NaN-aware spatial operations on (Z, H, W) volumes and (T, H, W) plane stacks.

Shared by stage B (regional baseline, smoothed RFP denominator, local-coherence map) and by
``g5ht_dimred`` (spatial-scale sweep). Every function treats NaN as "missing", never as 0: the
data and a finite-indicator are filtered with the same kernel and divided, and outputs are NaN
wherever the indicator weight is too small to trust.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def sigma_vox(sigma_um, voxel_um_zyx) -> np.ndarray:
    """Gaussian sigma in voxels per axis from a sigma in um (0 -> no smoothing on that axis)."""
    v = np.asarray(voxel_um_zyx, float).ravel()
    if v.size != 3:
        v = np.full(3, float(v[0]))
    return np.asarray(sigma_um, float) / v


def nan_gaussian(vol: np.ndarray, sigma, min_weight: float = 0.3, truncate: float = 3.0,
                 keep_nan: bool = True) -> np.ndarray:
    """NaN-aware Gaussian smoothing of an N-D array (sigma per axis, in samples).

    ``out = G*(v, finite) / G*(finite)``; NaN where the normalised weight ``G*(finite)`` is below
    ``min_weight`` (so mask-edge voxels never extrapolate from a handful of neighbours) and, with
    ``keep_nan`` (default), wherever the input itself was NaN. ``keep_nan=False`` fills masked
    voxels from their neighbours (regional baseline). ``sigma`` all-zero -> copy.
    """
    v = np.asarray(vol, np.float32)
    s = np.broadcast_to(np.asarray(sigma, float), (v.ndim,)).astype(float)
    if not (s > 0).any():
        return v.copy()
    fin = np.isfinite(v)
    num = ndimage.gaussian_filter(np.where(fin, v, 0.0).astype(np.float32), s, truncate=truncate, mode='constant')
    den = ndimage.gaussian_filter(fin.astype(np.float32), s, truncate=truncate, mode='constant')
    with np.errstate(all='ignore'):
        out = np.where(den >= min_weight, num / den, np.nan).astype(np.float32)
    if keep_nan:
        out[~fin] = np.nan
    return out


def smooth_frames(stack: np.ndarray, sigma, min_weight: float = 0.3, pool=None, chunk: int = 32) -> np.ndarray:
    """``nan_gaussian`` applied to every leading-axis slice of a (T, ...) stack (optionally in a
    thread pool: scipy releases the GIL). Returns a new array."""
    T = stack.shape[0]
    out = np.empty(stack.shape, np.float32)

    def run(t0):
        for t in range(t0, min(T, t0 + chunk)):
            out[t] = nan_gaussian(stack[t], sigma, min_weight)
    starts = range(0, T, chunk)
    if pool is None:
        for t0 in starts:
            run(t0)
    else:
        list(pool.map(run, starts))
    return out


def ring_kernel(outer: int = 2, inner: int = 1) -> np.ndarray:
    """2-D square ring: ones at Chebyshev distance in (inner, outer]; e.g. (2,1) = 5x5 minus 3x3,
    (1,0) = the 8 nearest neighbours."""
    k = np.ones((2 * outer + 1, 2 * outer + 1), np.float32)
    c = outer
    k[c - inner:c + inner + 1, c - inner:c + inner + 1] = 0
    return k


def neighbour_mean(D: np.ndarray, kernel: np.ndarray, min_count: float = 3.0) -> np.ndarray:
    """NaN-aware mean over ``kernel`` neighbours, per 2-D slice of a (..., H, W) array
    (the centre is never included when the kernel centre is 0)."""
    D = np.asarray(D, np.float32)
    fin = np.isfinite(D)
    k = kernel[(None,) * (D.ndim - 2)] if D.ndim > 2 else kernel
    num = ndimage.convolve(np.where(fin, D, 0.0).astype(np.float32), k, mode='constant')
    cnt = ndimage.convolve(fin.astype(np.float32), k, mode='constant')
    with np.errstate(all='ignore'):
        return np.where(cnt >= min_count, num / cnt, np.nan).astype(np.float32)


def _zscore_t(X: np.ndarray) -> np.ndarray:
    with np.errstate(all='ignore'):
        mu = np.nanmean(X, axis=0, keepdims=True)
        sd = np.nanstd(X, axis=0, keepdims=True)
        return ((X - mu) / sd).astype(np.float32)


def local_coherence(D: np.ndarray, kernel: np.ndarray, n_null: int = 20, seed: int = 0, min_t: int = 20):
    """Per-voxel correlation of a (T, H, W) signal with the mean of its ring neighbours.

    A voxel carrying reproducible signal co-varies with its surroundings; a noise-only voxel does
    not. The ring (default: Chebyshev distance 2) skips the immediate neighbours because adjacent
    binned voxels share registration-resampling noise.

    Null: the same statistic after circularly shifting every voxel's trace by one random offset
    (one shift per draw, ``n_null`` draws). The null also destroys any shared resampling noise, so
    callers should keep a hard floor on top of the returned ``null95``.

    Returns:
        r (H, W) float32 (NaN if fewer than ``min_t`` paired samples), null95 float
    """
    D = np.asarray(D, np.float32)
    T = D.shape[0]
    N = neighbour_mean(D, kernel)
    zD, zN = _zscore_t(D), _zscore_t(N)
    both = np.isfinite(zD) & np.isfinite(zN)
    n = both.sum(0)
    with np.errstate(all='ignore'):
        r = np.where(both, zD * zN, 0.0).sum(0) / np.maximum(n, 1)
    r = np.where(n >= min_t, r, np.nan).astype(np.float32)
    null95 = np.nan
    if n_null > 0 and T >= 8:
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n_null):
            sh = int(rng.integers(T // 4, max(T // 4 + 1, 3 * T // 4)))
            zs = np.roll(zD, sh, axis=0)
            ok = np.isfinite(zs) & np.isfinite(zN)
            nn = ok.sum(0)
            with np.errstate(all='ignore'):
                rn = np.where(ok, zs * zN, 0.0).sum(0) / np.maximum(nn, 1)
            vals.append(rn[nn >= min_t])
        vals = np.concatenate(vals) if vals else np.zeros(0)
        if vals.size:
            null95 = float(np.nanpercentile(vals, 95))
    return r, null95


def plane_median_floor(R0: np.ndarray, frac: float) -> np.ndarray:
    """(Z,H,W) bool: R0 below ``frac`` x the robust (median) R0 of its own z-plane, or <= 0."""
    R0 = np.asarray(R0, np.float32)
    out = np.zeros(R0.shape, bool)
    for z in range(R0.shape[0]):
        pl = R0[z]
        fin = np.isfinite(pl) & (pl > 0)
        med = float(np.median(pl[fin])) if fin.sum() >= 10 else np.nan
        low = ~(pl > 0)
        if np.isfinite(med):
            low |= pl < frac * med
        out[z] = low & np.isfinite(pl)
    return out
