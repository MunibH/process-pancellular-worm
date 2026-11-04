"""Baseline (R0) definitions for dR/R0 (stage B).

* Pre-encounter: per-voxel median of the corrected signal over good frames in a window that ends
  ``guard`` seconds before the encounter (the last ~30 s before food are often already modulated
  by the approach). The guard shrinks toward ``min_guard_s`` when needed so that at least
  ``min_baseline_s`` of good frames remain; otherwise there is no pre-encounter baseline.
* Percentile: per-voxel low percentile of the *low-passed* signal over good frames. Taking the
  percentile after low-passing avoids the downward bias a raw low percentile has on noisy dim
  voxels (the 10th percentile of noise alone sits ~1.3 sigma below the mean).
* Regional (``baseline_space='local'``): either per-voxel map is then smoothed over its spatial
  neighbourhood (NaN-aware 3-D Gaussian, ``smooth_r0``). With ~4 counts of GFP a 75-frame median
  is noisy enough that a few voxels land at R0 ~ 0 and dominate dR/R0; the regional estimate
  removes that while keeping the slow anatomical variation of the baseline ratio.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def baseline_window(frame_ok: np.ndarray, fps: float, encounter_frame: Optional[int], p) -> dict:
    """Choose the pre-encounter baseline window.

    Returns:
        dict(window=(start, stop) or None, guard_s, n_good, reason)
    """
    info = {'window': None, 'guard_s': None, 'n_good': 0, 'reason': ''}
    if encounter_frame is None or encounter_frame < 0:
        info['reason'] = 'no encounter'
        return info
    ok = np.asarray(frame_ok, bool)
    need = int(np.ceil(p.min_baseline_s * fps))
    guards = np.linspace(p.pre_encounter_guard_s, p.min_guard_s, 6)
    for g in guards:
        stop = int(encounter_frame - round(g * fps))
        if stop <= 0:
            continue
        start = 0
        if p.max_baseline_s is not None:
            start = max(0, stop - int(round(p.max_baseline_s * fps)))
        n_good = int(ok[start:stop].sum())
        if n_good >= need:
            info.update(window=(start, stop), guard_s=float(g), n_good=n_good,
                        reason='ok' if g == guards[0] else 'guard shrunk')
            return info
    info['reason'] = f'fewer than {p.min_baseline_s:g}s of good frames before the encounter'
    return info


def r0_window(Q: np.ndarray, frame_ok: np.ndarray, window, min_frac: float) -> np.ndarray:
    """Per-voxel median of Q over good frames inside ``window``; NaN if too few samples."""
    start, stop = window
    sel = np.zeros(Q.shape[0], bool)
    sel[start:stop] = True
    sel &= np.asarray(frame_ok, bool)
    X = Q[sel]
    with np.errstate(all='ignore'):
        r0 = np.nanmedian(X, axis=0)
    n = np.isfinite(X).sum(0)
    r0[n < max(3, min_frac * sel.sum())] = np.nan
    return r0.astype(np.float32)


def r0_percentile(Q_lp: np.ndarray, frame_ok: np.ndarray, pct: float) -> np.ndarray:
    """Per-voxel ``pct`` percentile of the low-passed signal over good frames."""
    X = Q_lp[np.asarray(frame_ok, bool)]
    with np.errstate(all='ignore'):
        return np.nanpercentile(X, pct, axis=0).astype(np.float32)


def smooth_r0(R0: np.ndarray, sigma_um: float, voxel_um_zyx, min_weight: float = 0.3) -> np.ndarray:
    """Regional baseline: NaN-aware 3-D Gaussian of a (Z, H, W) R0 map (sigma in um)."""
    from .spatial import nan_gaussian, sigma_vox
    if not sigma_um or sigma_um <= 0:
        return np.asarray(R0, np.float32).copy()
    return nan_gaussian(np.asarray(R0, np.float32), sigma_vox(sigma_um, voxel_um_zyx), min_weight, keep_nan=False)
