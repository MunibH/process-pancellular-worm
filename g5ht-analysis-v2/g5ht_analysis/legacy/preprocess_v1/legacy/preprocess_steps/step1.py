# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/preprocess_steps/step1.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Step 1: load the registered zarr, anatomical mask, and RFP temporal reference. Registration
itself (voluseg step2/ANTs) is skipped -- this data is already registered upstream."""
from dataclasses import dataclass

import numpy as np

import preprocess_methods as ppm
from preprocess_methods import PreprocConfig


@dataclass
class RawData:
    gfp: np.ndarray       # (T,Z,H,W) raw
    rfp: np.ndarray       # (T,Z,H,W) raw
    mask2d: np.ndarray    # (H,W) anatomical mask
    rfp_ref: np.ndarray   # (Z,H,W) temporal reference


def load_data(cfg: PreprocConfig) -> RawData:
    """Step 1: load the registered zarr, crop it, and split GFP/RFP channels.

    Args:
        cfg (PreprocConfig): preprocessing configuration (zarr/mask paths, crop, channels).

    Returns:
        RawData: gfp/rfp arrays (T, Z, H, W), 2D mask, and the RFP reference volume.
    """
    data = ppm.open_zarr(cfg.zarr_path, mode='r')
    mask2d = ppm.load_mask(cfg.mask_path)
    arr = ppm.load_crop(data, cfg)
    gfp = arr[:, cfg.gfp_chan]
    rfp = arr[:, cfg.rfp_chan]
    rfp_ref = ppm.reference_volume(rfp, cfg.ref_method)
    return RawData(gfp=gfp, rfp=rfp, mask2d=mask2d, rfp_ref=rfp_ref)
