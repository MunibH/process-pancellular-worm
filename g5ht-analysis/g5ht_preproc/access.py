"""Downstream helpers so analyses never re-implement preprocessing.

    from g5ht_preproc import load_preprocessed
    from g5ht_preproc.access import voxel_matrix, roi_traces, aligned_time

    pp = load_preprocessed(nd2)
    Y, coords, w = voxel_matrix(pp)              # (T, V) analysis-ready, voxel table, weights
    t = aligned_time(pp)                         # seconds from the encounter
    tr = roi_traces(pp, {'nerve_ring': mask_zhw})  # expression-weighted ROI means
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def voxel_matrix(pp, signal: str = 'dRR0_filtered', mask: Optional[np.ndarray] = None,
                 min_weight: float = 0.0, good_frames_only: bool = False):
    """Flatten valid voxels to a (T, V) matrix.

    Args:
        pp: Preprocessed (or stage-B result).
        signal: 'dRR0_filtered' (analysis-ready) | 'dRR0' | 'ratio'.
        mask: optional extra (Z, H, W) bool mask (e.g. an ROI), ANDed with valid_mask.
        min_weight: drop voxels whose noise weight is below this (1 = median voxel).
        good_frames_only: drop bad frames (rows) instead of keeping them as NaN.

    Returns:
        Y (T', V) float32, coords DataFrame (z, y, x, rfp, weight, R0), weights (V,)
    """
    sel = np.asarray(pp.valid_mask, bool).copy()
    if mask is not None:
        sel &= np.asarray(mask, bool)
    if min_weight > 0:
        sel &= np.asarray(pp.weight) >= min_weight
    zyx = np.argwhere(sel)
    X = getattr(pp, signal)
    Y = X[:, sel]
    if good_frames_only:
        Y = Y[np.asarray(pp.frame_ok, bool)]
    w = np.asarray(pp.weight)[sel]
    r0 = pp.R0_pre if getattr(pp, 'baseline_source', None) == 'pre_encounter' else pp.R0_pct
    coords = pd.DataFrame({'z': zyx[:, 0], 'y': zyx[:, 1], 'x': zyx[:, 2],
                           'rfp': np.asarray(pp.rfp_ref)[sel], 'weight': w, 'R0': np.asarray(r0)[sel]})
    return Y.astype(np.float32), coords, w


def roi_traces(pp, rois: Dict[str, np.ndarray], signal: str = 'dRR0_filtered',
               weighted: bool = True) -> pd.DataFrame:
    """Per-ROI mean traces over valid voxels; inverse-noise weighted by default.

    ROIs must be (Z, H, W) bool on the preprocessed (binned) grid; use ``downsample_roi`` for
    native-resolution label volumes.
    """
    X = getattr(pp, signal)
    valid = np.asarray(pp.valid_mask, bool)
    W = np.asarray(pp.weight, float)
    out = {}
    for name, m in rois.items():
        sel = valid & np.asarray(m, bool)
        if not sel.any():
            out[name] = np.full(X.shape[0], np.nan)
            continue
        Y = X[:, sel].astype(float)
        w = W[sel] if weighted else np.ones(sel.sum())
        ok = np.isfinite(Y)
        num = np.where(ok, Y * w[None], 0).sum(1)
        den = np.where(ok, w[None], 0).sum(1)
        with np.errstate(all='ignore'):
            out[name] = num / den
    df = pd.DataFrame(out)
    df.insert(0, 't_s', np.asarray(pp.t_s))
    df.insert(1, 'frame_ok', np.asarray(pp.frame_ok, bool))
    return df


def downsample_roi(roi_native: np.ndarray, bin_hw: int, shape_zhw, min_frac: float = 0.5) -> np.ndarray:
    """Native (Z, H, W) bool/label ROI -> binned grid (fraction >= min_frac)."""
    Z, Hb, Wb = shape_zhw
    r = np.asarray(roi_native, bool)[:, :Hb * bin_hw, :Wb * bin_hw]
    return r.reshape(Z, Hb, bin_hw, Wb, bin_hw).mean(axis=(2, 4)) >= min_frac


def zmip(pp, signal: str = 'dRR0_filtered') -> np.ndarray:
    """(T, H, W) max over z of valid voxels (the stored ``zmip`` for dRR0_filtered)."""
    if signal == 'dRR0_filtered' and hasattr(pp, 'zmip'):
        return pp.zmip
    X = getattr(pp, signal)
    with np.errstate(all='ignore'):
        return np.nanmax(np.where(pp.valid_mask[None], X, np.nan), axis=1)


def aligned_time(pp) -> np.ndarray:
    """Seconds relative to the encounter (raw seconds if there is no encounter)."""
    t = np.asarray(pp.t_s, float)
    f = getattr(pp, 'encounter_frame', None)
    return t - t[int(f)] if f is not None else t
