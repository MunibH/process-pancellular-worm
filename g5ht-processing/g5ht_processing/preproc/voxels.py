"""Voxel validity: tissue/expression masking, artifact-based exclusions and informative-voxel
criteria (stage B).

Artifact reasons (tissue, expression, noise model, RFP instability, saturation, coverage, baseline)
come first. Three *signal-based* criteria then drop voxels that cannot carry a usable dR/R0 even if
registered perfectly: ``low_baseline`` (R0 far below its plane's level, so dR/R0 is ill-conditioned),
``incoherent`` (the voxel does not co-vary with its spatial surroundings beyond a circular-shift
null: noise-only) and ``low_snr`` (low-passed variance at the white-noise floor). Each is disabled
by setting its parameter to None. Every excluded voxel records why in the ``exclude_reason``
bitfield (see ``params.EXCL``).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn import mixture

from .params import EXCL


def gmm_threshold(values: np.ndarray, prob: float = 0.5, n_q: int = 2000, seed: int = 0):
    """Intensity at which P(tissue) == prob under a 2-component GMM (ported from
    preprocess_methods.gmm_intensity_threshold; fit on quantiles for speed/stability).

    Returns:
        (threshold, diag dict with 'x' intensities and 'p' P(tissue))
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size < 50:
        return 0.0, {'x': v, 'p': np.ones_like(v)}
    x = np.percentile(v, np.linspace(1, 99, n_q))[:, None]
    gmm = mixture.GaussianMixture(n_components=2, n_init=5, random_state=seed).fit(np.log(x))
    pr = gmm.predict_proba(np.log(x))
    tissue = int(np.argmax(gmm.means_.ravel()))
    pt = pr[:, tissue]
    # first crossing from background to tissue along increasing intensity
    above = np.flatnonzero(pt >= prob)
    thr = float(x[above[0], 0]) if above.size else float(x[-1, 0])
    return thr, {'x': x[:, 0], 'p': pt}


def keep_components(valid: np.ndarray, largest: bool, min_voxels: int) -> np.ndarray:
    """Drop small 3-D connected components (6-connectivity); optionally keep only the largest."""
    lab, n = ndimage.label(valid)
    if n == 0:
        return valid
    sizes = ndimage.sum(valid, lab, index=np.arange(1, n + 1))
    keep = sizes >= min_voxels
    if largest and keep.any():
        keep = np.zeros(n, bool)
        keep[int(np.argmax(sizes))] = True
    return np.isin(lab, np.flatnonzero(keep) + 1)


def build_valid(maps: dict, bad_z: np.ndarray, p):
    """Combine per-voxel QC maps into ``valid_mask`` and an ``exclude_reason`` bitfield.

    Args:
        maps: dict of (Z, H, W) arrays: tissue_frac, rfp_ref, rel_noise (expected per-sample dR/R
            noise), rfp_excess, bad_sample_frac, sat_frac, finite_frac, and optionally
            r0_missing (bool, no baseline), r0_low (bool, regional R0 below the plane floor),
            coherence (float r), coherence_null95 (float or (Z,) per plane), snr (float).
        bad_z: (Z,) chronically bad planes.
        p: PreprocParams.

    Returns:
        valid (Z,H,W) bool, reason (Z,H,W) uint16, info dict (thresholds used)
    """
    shape = maps['rfp_ref'].shape
    reason = np.zeros(shape, np.uint16)
    tissue = maps['tissue_frac'] >= p.min_tissue_frac
    reason[~tissue] |= EXCL['outside_tissue']

    rref = maps['rfp_ref']
    reason[tissue & ~(rref > 0)] |= EXCL['low_expression']
    thr, diag = None, None
    if p.gmm_prob is not None:
        thr, diag = gmm_threshold(rref[tissue], p.gmm_prob)
        reason[tissue & ~(rref >= thr)] |= EXCL['low_expression']

    cand = reason == 0
    reason[cand & ~(maps['rel_noise'] <= p.max_rel_noise)] |= EXCL['noisy']

    le = np.log(np.clip(maps['rfp_excess'], 1e-6, None))
    vals = le[cand & np.isfinite(le)]
    excess_thr = np.inf
    if vals.size > 20:
        med = np.median(vals)
        mad = 1.4826 * np.median(np.abs(vals - med)) + 1e-6
        excess_thr = float(np.exp(med + p.rfp_excess_k * mad))
        reason[cand & ~(maps['rfp_excess'] <= excess_thr)] |= EXCL['rfp_unstable']

    reason[cand & (maps['bad_sample_frac'] > p.max_bad_sample_frac)] |= EXCL['bad_samples']
    if maps.get('patch_bad_frac') is not None and getattr(p, 'max_patch_bad_frac', None) is not None:
        reason[cand & (np.asarray(maps['patch_bad_frac']) > p.max_patch_bad_frac)] |= EXCL['bad_samples']
    reason[cand & (maps['sat_frac'] > p.max_sat_frac)] |= EXCL['saturated']
    reason[cand & ~(maps['finite_frac'] >= p.min_finite_frac)] |= EXCL['low_finite']
    if maps.get('r0_missing') is not None:
        reason[cand & maps['r0_missing']] |= EXCL['no_baseline']
    # ---- informative-voxel criteria (signal based)
    if maps.get('r0_low') is not None and getattr(p, 'min_R0_frac', None) is not None:
        reason[cand & np.asarray(maps['r0_low'], bool)] |= EXCL['low_baseline']
    coh = maps.get('coherence')
    if coh is not None and getattr(p, 'min_coherence', None) is not None:
        null = maps.get('coherence_null95') if getattr(p, 'coherence_use_null', False) else None
        coh_thr = np.full(shape, float(p.min_coherence), np.float32)
        if null is not None:
            nz = np.asarray(null, float).reshape(-1)
            nz = np.broadcast_to(nz if nz.size == shape[0] else nz[:1], (shape[0],))
            coh_thr = np.maximum(coh_thr, np.where(np.isfinite(nz), nz, -np.inf)[:, None, None].astype(np.float32))
        reason[cand & ~(np.asarray(coh, np.float32) >= coh_thr)] |= EXCL['incoherent']
    if maps.get('snr') is not None and getattr(p, 'min_snr', None) is not None:
        reason[cand & ~(np.asarray(maps['snr'], np.float32) >= p.min_snr)] |= EXCL['low_snr']
    # ---- registration noise (RFP noise far above the shot-noise model; nuisance dominates the fast GFP)
    if getattr(p, 'rfp_excess_max', None) is not None:
        reason[cand & (np.asarray(maps['rfp_excess'], np.float32) > p.rfp_excess_max)] |= EXCL['reg_noisy']
    nf = maps.get('nuisance_var_frac')
    if nf is not None and getattr(p, 'max_nuisance_frac', None) is not None:
        reason[cand & (np.asarray(nf, np.float32) > p.max_nuisance_frac)] |= EXCL['reg_noisy']
    if bad_z is not None and np.any(bad_z):
        reason[np.asarray(bad_z, bool)] |= EXCL['bad_zplane']

    valid = reason == 0
    if p.keep_largest_component or p.min_component_voxels > 1:
        kept = keep_components(valid, p.keep_largest_component, p.min_component_voxels)
        reason[valid & ~kept] |= EXCL['small_component']
        valid = kept
    info = {'gmm_threshold': thr, 'rfp_excess_threshold': excess_thr,  # thr None if GMM off
            'gmm_diag': diag}
    return valid, reason, info


def reason_counts(reason: np.ndarray, candidates: np.ndarray | None = None) -> dict:
    """{reason name: number of voxels carrying that bit} (optionally within ``candidates``)."""
    r = reason if candidates is None else reason[candidates]
    return {k: int(((r & b) > 0).sum()) for k, b in EXCL.items()}


def primary_reason(reason: np.ndarray) -> np.ndarray:
    """Index (1-based, in EXCL order) of the lowest set bit; 0 = valid. For colour maps."""
    out = np.zeros(reason.shape, np.uint8)
    for i, b in enumerate(EXCL.values(), start=1):
        out[(out == 0) & ((reason & b) > 0)] = i
    return out
