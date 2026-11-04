# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/preprocess_steps/step2.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Step 2: registration reliability QC. Replaces voluseg's ANTs alignment step (step2) since
the data is already registered -- here we instead quantify how reliable that registration is,
flag/interpolate bad (frame, z-slice) instances, and build a per-voxel RFP reliability map."""
import os

import preprocess_tools.figures as fig_tools
import preprocess_tools.reliability as rel


def reliability_qc(raw, cfg, rel_cfg, dirs, save_figures=True):
    """Returns a preprocess_tools.reliability.ReliabilityResult."""
    result = rel.compute_reliability(raw.gfp, raw.rfp, raw.rfp_ref, cfg, rel_cfg)
    # interpolate_flagged mutates in place, so raw.gfp/rfp *are* result.gfp/rfp (same buffer) --
    # drop RawData's references so step4 is the only thing keeping the ~19-37GB data alive.
    raw.gfp = None
    raw.rfp = None

    if save_figures:
        zncc_fig = fig_tools.plot_zncc_diagnostics(
            result.zncc_tz, result.bad_z, result.bad_tz,
            result.suggested_chronic_floor, rel_cfg.chronic_mean_floor)
        fig_tools.save_figures([zncc_fig], os.path.join(dirs['reliability'], 'zncc_diagnostics.png'))

    return result
