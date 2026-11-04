# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/preprocess_tools/reliability.py
# Verbatim legacy code; reads v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Registration-reliability QC for pre-registered ratiometric volumes.

Two complementary, tractable reliability layers (not full per-voxel-per-frame tracking):
  1. A (T, Z) zero-normalized cross-correlation (ZNCC) of each frame's RFP z-slice against a
     temporal reference, used to flag chronically bad z-planes (dropped) and transient bad
     (frame, z) instances (interpolated over time -- never dropped or left NaN, to preserve
     frame-index alignment with behavior/NIR sync data and compatibility with the
     full-column-finiteness assumptions in preprocess_methods.py's temporal_lowpass/rolling
     baseline).
  2. A static (Z, H, W) per-voxel reliability map (RFP high-frequency-residual coefficient of
     variation), used to exclude noisy voxels from the tissue mask before the ratio is computed.

The ZNCC formula matches the one already validated in g5ht-pipeline/benchmark.py
(zncc_2d / zncc_per_zslice), reimplemented here to avoid a cross-repo dependency.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from preprocess_methods import PreprocConfig


def zncc_2d(a, b, eps=1e-8):
    """Zero-normalized cross-correlation between two 2-D arrays."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ac = a - a.mean()
    bc = b - b.mean()
    num = np.sum(ac * bc)
    den = np.sqrt(np.sum(ac ** 2) * np.sum(bc ** 2)) + eps
    return float(num / den)


def zncc_frame_z_matrix(rfp_tzhw, rfp_ref_zhw):
    """Per-(frame, z-slice) ZNCC of rfp_tzhw against the temporal reference rfp_ref_zhw."""
    T, Z = rfp_tzhw.shape[0], rfp_tzhw.shape[1]
    zncc = np.empty((T, Z), dtype=np.float64)
    for t in range(T):
        for z in range(Z):
            zncc[t, z] = zncc_2d(rfp_ref_zhw[z], rfp_tzhw[t, z])
    return zncc


def suggest_chronic_floor(mean_zncc_per_z):
    """Diagnostic-only auto cutoff: knee of the sorted per-z mean-ZNCC curve."""
    from preprocess_methods import _find_knee
    order = np.argsort(mean_zncc_per_z)
    sorted_vals = mean_zncc_per_z[order]
    x = np.arange(len(sorted_vals))
    knee_x = _find_knee(x, sorted_vals)
    idx = int(np.clip(round(knee_x), 0, len(sorted_vals) - 1))
    return float(sorted_vals[idx])


def flag_chronic_bad_zplanes(zncc_tz, chronic_mean_floor=0.5, frac_thresh=0.3, chronic_frame_floor=0.5):
    """A z-plane is chronically bad if its mean ZNCC over time is too low, or too many individual
    frames fall below chronic_frame_floor. Returns (bad_z, mean_zncc_per_z, frac_below_floor)."""
    mean_z = np.nanmean(zncc_tz, axis=0)
    frac_below = np.mean(zncc_tz < chronic_frame_floor, axis=0)
    bad_z = (mean_z < chronic_mean_floor) | (frac_below > frac_thresh)
    return bad_z, mean_z, frac_below


def flag_transient_bad_frames(zncc_tz, good_z_mask, mad_k=4.0):
    """Robust (median/MAD) per-z outlier detection of individual bad frames, restricted to
    z-planes that are not already chronically bad (those are dropped wholesale instead)."""
    T, Z = zncc_tz.shape
    bad_tz = np.zeros((T, Z), dtype=bool)
    for z in range(Z):
        if not good_z_mask[z]:
            continue
        col = zncc_tz[:, z]
        med = np.median(col)
        mad = np.median(np.abs(col - med)) * 1.4826 + 1e-8
        bad_tz[:, z] = col < (med - mad_k * mad)
    return bad_tz


def interpolate_flagged(vol_tzhw, bad_tz_mask):
    """Per-voxel linear interpolation over time at flagged (t, z) positions (edges filled via
    nearest valid value). Returns (filled_vol, n_interpolated_per_z).

    Mutates vol_tzhw IN PLACE (no full-array copy) -- these volumes are ~19-37GB each, and a
    defensive .copy() here was doubling memory use for no benefit, since every call site treats
    the input as disposable once interpolated. Pass a throwaway array if you need the original
    preserved."""
    T, Z, H, W = vol_tzhw.shape
    n_interp = np.zeros(Z, dtype=int)
    for z in range(Z):
        bad_t = bad_tz_mask[:, z]
        if not bad_t.any():
            continue
        n_interp[z] = int(bad_t.sum())
        flat = vol_tzhw[:, z].reshape(T, -1).astype(np.float32)
        flat[bad_t] = np.nan
        df = pd.DataFrame(flat).interpolate(method='linear', axis=0, limit_direction='both').ffill().bfill()
        vol_tzhw[:, z] = df.to_numpy().reshape(T, H, W).astype(vol_tzhw.dtype)
    return vol_tzhw, n_interp


def voxel_reliability_map(rfp_tzhw, cfg: PreprocConfig, rel_cfg, eps=1e-6):
    """Per-voxel coefficient of variation of the high-frequency RFP residual relative to its
    temporal mean; high CV indicates poor registration reliability at that voxel. Zero-phase
    (acausal) low-pass, computed one Z-slice (T,H,W) at a time rather than handing the whole
    (T,Z,H,W) volume to preprocess_methods.temporal_lowpass -- that call allocates 2-3 extra
    copies the full size of its input, which at this pipeline stage (still native-resolution,
    pre-binning) is tens of GB and was the dominant cause of OOM."""
    T, Z, H, W = rfp_tzhw.shape
    if rel_cfg.voxel_lowpass_cutoff_hz is None:
        return np.zeros((Z, H, W), dtype=np.float32)

    nyq = cfg.fps / 2
    b, a = butter(4, rel_cfg.voxel_lowpass_cutoff_hz / nyq, btype='low')

    cv = np.empty((Z, H, W), dtype=np.float32)
    for z in range(Z):
        chunk = rfp_tzhw[:, z].reshape(T, -1)   # (T, H*W) view, no copy
        smooth = filtfilt(b, a, chunk, axis=0)  # (T, H*W) new, one z-slice's worth only
        noise_std = np.std(chunk - smooth, axis=0)
        mean_val = np.mean(chunk, axis=0)
        cv[z] = (noise_std / (np.abs(mean_val) + eps)).reshape(H, W)
    return cv


def flag_unreliable_voxels(reliability_map, valid_zhw, pct_thresh=90.0):
    """Flag the noisiest voxels (top (100 - pct_thresh)% by CV) within valid_zhw."""
    vals = reliability_map[valid_zhw]
    if vals.size == 0:
        return np.zeros_like(valid_zhw, dtype=bool)
    thresh = np.percentile(vals, pct_thresh)
    return valid_zhw & (reliability_map > thresh)


@dataclass
class ReliabilityResult:
    gfp: np.ndarray                        # (T,Z,H,W) time-interpolated
    rfp: np.ndarray                        # (T,Z,H,W) time-interpolated
    zncc_tz: np.ndarray                    # (T,Z)
    bad_z: np.ndarray                      # (Z,) chronic-bad z-planes
    bad_tz: np.ndarray                     # (T,Z) transient bad frames (already interpolated)
    n_interpolated: np.ndarray             # (Z,) frames interpolated per z
    mean_zncc_per_z: np.ndarray            # (Z,)
    frac_below_floor_per_z: np.ndarray     # (Z,)
    suggested_chronic_floor: float
    reliability_map: np.ndarray            # (Z,H,W) per-voxel RFP temporal-CV


def compute_reliability(gfp, rfp, rfp_ref, cfg: PreprocConfig, rel_cfg) -> ReliabilityResult:
    """Run the full reliability QC pipeline: ZNCC -> chronic/transient flags -> interpolation ->
    per-voxel reliability map."""
    zncc_tz = zncc_frame_z_matrix(rfp, rfp_ref)
    bad_z, mean_z, frac_below = flag_chronic_bad_zplanes(
        zncc_tz, rel_cfg.chronic_mean_floor, rel_cfg.chronic_frac_thresh, rel_cfg.chronic_frame_floor)
    bad_tz = flag_transient_bad_frames(zncc_tz, ~bad_z, rel_cfg.transient_mad_k)

    gfp_filled, n_interp = interpolate_flagged(gfp, bad_tz)
    rfp_filled, _ = interpolate_flagged(rfp, bad_tz)

    reliability_map = voxel_reliability_map(rfp_filled, cfg, rel_cfg)
    suggested_floor = suggest_chronic_floor(mean_z)

    return ReliabilityResult(
        gfp=gfp_filled, rfp=rfp_filled, zncc_tz=zncc_tz, bad_z=bad_z, bad_tz=bad_tz,
        n_interpolated=n_interp, mean_zncc_per_z=mean_z, frac_below_floor_per_z=frac_below,
        suggested_chronic_floor=suggested_floor, reliability_map=reliability_map,
    )
