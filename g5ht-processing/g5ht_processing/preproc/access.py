"""Downstream helpers so analyses never re-implement preprocessing.

    from g5ht_processing.preproc import load_preprocessed
    from g5ht_processing.preproc.access import voxel_matrix, roi_traces, aligned_time, roi_masks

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


#: canonical ROI names (labelme labels) in the fixed order used by `g5ht roi build`: label value = index + 1
ROI_LABELS = ['ventral_nerve_cord', 'nerve_ring', 'isthmus', 'procorpus', 'dorsal_nerve_cord', 'terminal_bulb',
              'metacorpus']
ROI_ALIASES = {'pc': 'procorpus', 'mc': 'metacorpus', 'im': 'isthmus', 'tb': 'terminal_bulb', 'nr': 'nerve_ring',
               'vnc': 'ventral_nerve_cord', 'dnc': 'dorsal_nerve_cord'}
#: anterior -> posterior, for ordering ROI axes in figures
ROI_ORDER = ('procorpus', 'metacorpus', 'isthmus', 'terminal_bulb', 'nerve_ring', 'ventral_nerve_cord',
             'dorsal_nerve_cord')
ROI_COLORS = {'procorpus': '#F94144', 'metacorpus': '#FF9129', 'isthmus': '#F3BD3E', 'terminal_bulb': '#FFD981',
              'nerve_ring': '#90BE6D', 'ventral_nerve_cord': '#43AA8B', 'dorsal_nerve_cord': '#3275a8'}
_FALLBACK_COLORS = ['#17becf', '#bcbd22', '#7f7f7f', '#aec7e8', '#ffbb78', '#98df8a']


def canonical_roi_name(label) -> str:
    """Short / odd-case ROI label -> canonical long name ('NR' -> 'nerve_ring')."""
    s = str(label).strip()
    return ROI_ALIASES.get(s.lower(), s.lower() if s.lower() in ROI_COLORS else s)


def roi_color(label, fallback_idx: int = 0) -> str:
    return ROI_COLORS.get(canonical_roi_name(label), _FALLBACK_COLORS[fallback_idx % len(_FALLBACK_COLORS)])


def normalize_roi_labels(roi, labels):
    """ImageJ stores one label per SLICE, so the raw ``Labels`` list is usually longer than the number of ROIs
    and contains repeats/empties. Return a list of length ``roi.max()`` where ``out[v-1]`` names label value v."""
    n = int(np.nanmax(roi)) if np.size(roi) else 0
    if labels is None:
        return [f'roi_{i + 1}' for i in range(n)]
    seen, uniq = set(), []
    for s in labels:
        s = str(s).strip()
        if not s or s.lower() in ('none', 'nan') or s in seen:
            continue
        seen.add(s)
        uniq.append(s)
    if len(uniq) < n:
        uniq += [f'roi_{i + 1}' for i in range(len(uniq), n)]
    return [canonical_roi_name(s) for s in uniq[:n]]


def load_roi(out_dir: str, fname: str = 'roi.tif'):
    """``(roi (Z, H, W) int, names)`` from the labelme-derived ``<OUT_DIR>/roi.tif``; ``names[v-1]`` names value v."""
    import os
    import tifffile
    path = os.path.join(out_dir, fname)
    roi = tifffile.imread(path)
    with tifffile.TiffFile(path) as tif:
        meta = tif.imagej_metadata or {}
    return np.asarray(roi), normalize_roi_labels(roi, meta.get('Labels'))


def roi_masks(out_dir: str, shape_zhw, bin_hw: int, min_frac: float = 0.5):
    """Hand-drawn anatomical ROIs (<OUT_DIR>/roi.tif, labelme polygons in fixed-frame space) as
    {name: (Z, H, W) bool} on the binned grid, plus the native label volume and names.
    Returns ({}, None, []) when there is no roi.tif."""
    import os
    if not os.path.exists(os.path.join(out_dir, 'roi.tif')):
        return {}, None, []
    roi, names = load_roi(out_dir)
    Z = shape_zhw[0]
    roi = np.asarray(roi)[:Z]
    masks = {nm: downsample_roi(roi == i + 1, bin_hw, shape_zhw, min_frac) for i, nm in enumerate(names)}
    return masks, roi, list(names)


def null_region_mask(out_dir: str, shape_zhw, bin_hw: int, tissue_binned: np.ndarray,
                     null_roi: str = 'procorpus', ref_roi: str = 'metacorpus'):
    """Negative-control region: voxels where no 5-HT release site exists (the user's anatomy:
    nothing anterior of the metacorpus). = ``null_roi`` ∪ tissue on the anterior side of the
    ``ref_roi``'s edge, where "anterior" is the side of the null ROI's centroid.

    Returns:
        (mask (Z, H, W) bool or None, info dict with 'reason' / extents)
    """
    masks, roi, names = roi_masks(out_dir, shape_zhw, bin_hw)
    if null_roi not in masks or ref_roi not in masks:
        return None, {'reason': 'no roi.tif' if not masks else f'missing ROI {null_roi!r} or {ref_roi!r}',
                      'available': names}
    null_nat = roi == names.index(null_roi) + 1
    ref_nat = roi == names.index(ref_roi) + 1
    xs_null = np.flatnonzero(null_nat.any((0, 1)))
    xs_ref = np.flatnonzero(ref_nat.any((0, 1)))
    if xs_null.size == 0 or xs_ref.size == 0:
        return None, {'reason': 'empty ROI'}
    anterior_is_low_x = xs_null.mean() < xs_ref.mean()
    edge_native = int(xs_ref.min()) if anterior_is_low_x else int(xs_ref.max())
    Z, Hb, Wb = shape_zhw
    xb = np.arange(Wb) * bin_hw + bin_hw / 2.0
    ant = (xb < edge_native) if anterior_is_low_x else (xb > edge_native)
    mask = masks[null_roi] | (np.asarray(tissue_binned, bool) & ant[None, None, :])
    return mask, {'reason': 'ok', 'null_roi': null_roi, 'ref_roi': ref_roi, 'anterior_is_low_x': bool(anterior_is_low_x),
                  'edge_native_x': edge_native, 'n_voxels': int(mask.sum())}
