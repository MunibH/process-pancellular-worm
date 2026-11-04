# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/preprocess_steps/__init__.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""voluseg-inspired preprocessing pipeline for ratiometric confocal recordings (pan-cellular GFP
sensor + static RFP). Registration (voluseg step2/ANTs) and cell segmentation (voluseg
step4/4a-e, NNMF) are intentionally skipped -- data arrives pre-registered and no per-cell ROIs
are needed.

Pipeline: step0 (config) -> step1 (load) -> step2 (registration reliability QC) ->
step3 (mask) -> step4 (ratio/normalize/filter) -> step5 (save + figures).
"""
from . import step0, step1, step2, step3, step4, step5


def run_all(nd2_path, reg_type='registered_finetuned', cfg_overrides=None, rel_cfg_overrides=None,
            save_figures=True):
    """Run the full pipeline for one dataset. Returns (proc, dirs, summary)."""
    cfg, rel_cfg, out_dir, dirs = step0.define_parameters(
        nd2_path, reg_type=reg_type, cfg_overrides=cfg_overrides, rel_cfg_overrides=rel_cfg_overrides)

    raw = step1.load_data(cfg)
    reliability = step2.reliability_qc(raw, cfg, rel_cfg, dirs, save_figures=save_figures)
    valid_mask, rfp_ref = step3.build_mask(raw, reliability, cfg, rel_cfg, dirs, save_figures=save_figures)
    del raw  # only raw.mask2d was needed, by step3; drop the (now-None) gfp/rfp references too

    proc = step4.process_signal(reliability, valid_mask, rfp_ref, cfg, rel_cfg,
                                 dirs=dirs, save_figures=save_figures)
    del reliability  # fully consumed by step4

    _zarr_path, summary = step5.save_outputs(proc, dirs, rel_cfg, save_figures=save_figures)

    return proc, dirs, summary
