# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/preprocess_steps/step0.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Step 0: resolve dataset paths, build config, and create output directories
(voluseg-style define_parameters). Registration is skipped -- data arrives pre-registered."""
import glob
import os

import preprocess_methods as ppm
from utils import get_output_dir
from preprocess_tools.params import ReliabilityConfig, save_pipeline_config
from preprocess_tools.figures import ensure_preprocess_dirs


def _resolve_mask_path(out_dir, data):
    """Return the fixed-mask path: the zarr ``fixed_mask_path`` attr, else ``fixed_mask_*.tif``, else ``mask.tif``.

    Args:
        out_dir (str): dataset output directory.
        data: opened zarr array/group whose attrs may hold ``fixed_mask_path``.

    Returns:
        str
    """
    try:
        return data.attrs['fixed_mask_path']
    except Exception:
        mask_files = sorted(glob.glob(os.path.join(out_dir, 'fixed_mask_*.tif')))
        return mask_files[0] if mask_files else os.path.join(out_dir, 'mask.tif')


def define_parameters(nd2_path, reg_type='registered_finetuned', cfg_overrides=None, rel_cfg_overrides=None):
    """Resolve OUT_DIR/zarr/mask paths and build the (PreprocConfig, ReliabilityConfig) pair.
    Returns (cfg, rel_cfg, out_dir, dirs)."""
    out_dir = get_output_dir(nd2_path)
    zarr_path = os.path.join(out_dir, f'{reg_type}.zarr')
    data = ppm.open_zarr(zarr_path, mode='r')
    mask_path = _resolve_mask_path(out_dir, data)

    cfg = ppm.PreprocConfig(zarr_path=zarr_path, mask_path=mask_path)
    for k, v in (cfg_overrides or {}).items():
        setattr(cfg, k, v)

    rel_cfg = ReliabilityConfig()
    for k, v in (rel_cfg_overrides or {}).items():
        setattr(rel_cfg, k, v)

    dirs = ensure_preprocess_dirs(out_dir)
    save_pipeline_config(cfg, rel_cfg, os.path.join(dirs['root'], 'config.json'))
    return cfg, rel_cfg, out_dir, dirs
