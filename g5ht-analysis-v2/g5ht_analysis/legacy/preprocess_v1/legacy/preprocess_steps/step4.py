# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/preprocess_steps/step4.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Step 4: apply the reliability-refined mask, smooth spatially, and compute the ratiometric,
normalized, temporally-filtered signal, then apply a second, post-ratio reliability pass (output
SNR) that catches voxels whose FINAL signal is noise-dominated even when the pre-ratio RFP channel
looked fine -- e.g. registration jitter amplified at high-intensity-gradient edges. Cell
segmentation (voluseg step4/4a-e, NNMF) is skipped -- no per-cell ROIs are needed.

Memory note: gfp/rfp are ~19-37GB each at native (pre-binning) resolution. Masking is done IN
PLACE (never via preprocess_methods.apply_valid_mask, which copies) and each native-resolution
channel is freed as soon as its binned/smoothed replacement exists, rather than keeping both
channels' native data (and every superseded copy) alive until the function returns.
"""
import os

import numpy as np

import preprocess_methods as ppm
import preprocess_tools.figures as fig_tools
from preprocess_tools.io import ReliableProcessedRecording


def _mask_inplace(arr, valid):
    """Like preprocess_methods.apply_valid_mask but mutates arr instead of copying it -- safe
    here since every call site below owns arr and never needs the unmasked version again."""
    arr[:, ~valid] = np.nan
    return arr


def process_signal(reliability, valid_mask, rfp_ref, cfg, rel_cfg, dirs=None, save_figures=True) -> ReliableProcessedRecording:
    """Step 4: mask, spatially smooth/bin, ratio (GFP/RFP), normalize to dR/R0 and filter.

    Args:
        reliability: output of step 2 (gfp/rfp arrays are consumed and released).
        valid_mask (np.ndarray): (Z, H, W) voxel mask from step 3.
        rfp_ref (np.ndarray): (Z, H, W) RFP reference volume.
        cfg (PreprocConfig): preprocessing configuration.
        rel_cfg (ReliabilityConfig): reliability thresholds.
        dirs (dict | None): output directories for figures.
        save_figures (bool): whether to write diagnostic figures.

    Returns:
        ReliableProcessedRecording: processed signals, masks and QC maps.
    """
    gfp = _mask_inplace(reliability.gfp, valid_mask)
    reliability.gfp = None
    rfp = _mask_inplace(reliability.rfp, valid_mask)
    reliability.rfp = None

    if cfg.spatial_method == 'bin':
        valid_f = valid_mask[None].astype(float)
        valid_s = ppm.spatial_bin(valid_f, cfg.bin_z, cfg.bin_h, cfg.bin_w)[0] > 0.5
        del valid_f

        gfp_s = ppm.spatial_bin(gfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        del gfp
        rfp_s = ppm.spatial_bin(rfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        del rfp

        rfp_ref_s = ppm.spatial_bin_zhw(rfp_ref, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        reliability_map_s = ppm.spatial_bin_zhw(reliability.reliability_map, cfg.bin_z, cfg.bin_h, cfg.bin_w)
    elif cfg.spatial_method == 'gaussian':
        gfp_s = ppm.gaussian_smooth_spatial(gfp, valid_mask, cfg.smooth_sigma)
        del gfp
        rfp_s = ppm.gaussian_smooth_spatial(rfp, valid_mask, cfg.smooth_sigma)
        del rfp
        valid_s, rfp_ref_s, reliability_map_s = valid_mask, rfp_ref, reliability.reliability_map
    elif cfg.spatial_method == 'bin_gaussian':
        valid_f = valid_mask[None].astype(float)
        valid_s = ppm.spatial_bin(valid_f, cfg.bin_z, cfg.bin_h, cfg.bin_w)[0] > 0.5
        del valid_f

        gfp_b = ppm.spatial_bin(gfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        del gfp
        gfp_s = ppm.gaussian_smooth_spatial(gfp_b, valid_s, cfg.smooth_sigma)
        del gfp_b

        rfp_b = ppm.spatial_bin(rfp, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        del rfp
        rfp_s = ppm.gaussian_smooth_spatial(rfp_b, valid_s, cfg.smooth_sigma)
        del rfp_b

        rfp_ref_s = ppm.spatial_bin_zhw(rfp_ref, cfg.bin_z, cfg.bin_h, cfg.bin_w)
        reliability_map_s = ppm.spatial_bin_zhw(reliability.reliability_map, cfg.bin_z, cfg.bin_h, cfg.bin_w)
    elif cfg.spatial_method == 'none':
        gfp_s, rfp_s, valid_s, rfp_ref_s = gfp, rfp, valid_mask, rfp_ref
        reliability_map_s = reliability.reliability_map
    else:
        raise ValueError(f"spatial_method must be 'gaussian'/'bin'/'bin_gaussian'/'none', got {cfg.spatial_method!r}")

    ratio = ppm.compute_ratio(gfp_s, rfp_s, cfg)
    dRR0 = ppm.normalize(ratio, cfg)
    dRR0_f = ppm.temporal_lowpass(dRR0, cfg)
    snr_map = ppm.compute_snr_map(dRR0, dRR0_f, valid_s)

    valid_pre_snr = valid_s
    if rel_cfg.snr_reliability_thresh is not None:
        low_snr = valid_s & (snr_map < rel_cfg.snr_reliability_thresh)
        valid_s = ppm.cleanup_mask(valid_s & ~low_snr, cfg)
        gfp_s = _mask_inplace(gfp_s, valid_s)
        rfp_s = _mask_inplace(rfp_s, valid_s)
        ratio = _mask_inplace(ratio, valid_s)
        dRR0 = _mask_inplace(dRR0, valid_s)
        dRR0_f = _mask_inplace(dRR0_f, valid_s)
        snr_map = ppm.compute_snr_map(dRR0, dRR0_f, valid_s)

        if save_figures and dirs is not None:
            fig = fig_tools.plot_snr_refinement(rfp_ref_s, valid_pre_snr, valid_s, snr_map)
            fig_tools.save_figures([fig], os.path.join(dirs['reliability'], 'snr_refinement.png'))

    return ReliableProcessedRecording(
        gfp=gfp_s, rfp=rfp_s, ratio=ratio, dRR0=dRR0, dRR0_filtered=dRR0_f,
        valid_mask=valid_s, cfg=cfg, rfp_ref=rfp_ref_s, snr_map=snr_map,
        bad_z=reliability.bad_z, bad_tz=reliability.bad_tz, zncc_tz=reliability.zncc_tz,
        reliability_map=reliability_map_s, n_interpolated=reliability.n_interpolated,
        valid_mask_pre_snr=valid_pre_snr,
    )
