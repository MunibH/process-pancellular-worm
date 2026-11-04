# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/preprocess_steps/step3.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Step 3: build the tissue mask. Reuses preprocess_methods.build_valid_mask (RFP-intensity
GMM/anatomical masking) and refines it with step2's reliability QC: chronically bad z-planes are
dropped and per-voxel unreliable RFP is excluded before the mask is finalized."""
import os

import numpy as np
from skimage.morphology import binary_erosion

import preprocess_methods as ppm
import preprocess_tools.figures as fig_tools
import preprocess_tools.reliability as rel


def build_mask(raw, reliability, cfg, rel_cfg, dirs, save_figures=True):
    """Returns (valid_final, rfp_ref) at raw (pre-spatial-smoothing) resolution."""
    mask2d_eff = (binary_erosion(raw.mask2d, np.ones((2 * cfg.mask_erosion_radius + 1, 1), dtype=bool))
                  if cfg.mask_erosion_radius > 0 else raw.mask2d)

    rfp_ref = ppm.reference_volume(reliability.rfp, cfg.ref_method)
    valid_anat, mask_diag = ppm.build_valid_mask(mask2d_eff, rfp_ref, cfg, return_diag=True)

    valid_anat_noz = valid_anat.copy()
    valid_anat_noz[reliability.bad_z] = False

    unreliable = rel.flag_unreliable_voxels(
        reliability.reliability_map, valid_anat_noz, rel_cfg.voxel_reliability_pct)
    valid_final = ppm.cleanup_mask(valid_anat_noz & ~unreliable, cfg)

    if save_figures:
        figs = fig_tools.capture_new_figures(ppm.plot_mask_diagnostics, rfp_ref, valid_final, mask_diag)
        fig_tools.save_figures(figs, os.path.join(dirs['mask'], 'mask_diagnostics.png'))

        refine_fig = fig_tools.plot_mask_refinement(rfp_ref, valid_anat, valid_final)
        fig_tools.save_figures([refine_fig], os.path.join(dirs['mask'], 'mask_refinement.png'))

        voxel_fig = fig_tools.plot_voxel_reliability(reliability.reliability_map, valid_anat_noz, unreliable)
        fig_tools.save_figures([voxel_fig], os.path.join(dirs['reliability'], 'voxel_reliability.png'))

    return valid_final, rfp_ref
