# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/legacy/preprocess_steps/step5.py
# Verbatim legacy code; reads registered zarr -> v1 preprocessed.zarr. Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Step 5: save the cleaned time series + mask + reliability provenance, and write final QC
figures/report into OUT_DIR/preprocess/."""
import json
import os

import numpy as np

import preprocess_methods as ppm
import preprocess_tools.figures as fig_tools
from preprocess_tools.io import save_reliable_processed
from preprocess_tools.reliability import flag_unreliable_voxels


def save_outputs(proc, dirs, rel_cfg, save_figures=True):
    """Step 5: save ``preprocessed.zarr`` plus QC figures, ``qc_report.txt`` and ``summary.json``.

    Args:
        proc (ReliableProcessedRecording): output of step 4.
        dirs (dict): output directories (``root``, ``qc``, ...).
        rel_cfg (ReliabilityConfig): reliability thresholds.
        save_figures (bool): whether to write the full QC figure.

    Returns:
        tuple[str, dict]: (zarr path, summary metrics).
    """
    zarr_path = os.path.join(dirs['root'], 'preprocessed.zarr')
    save_reliable_processed(proc, zarr_path)

    if save_figures:
        figs = fig_tools.capture_new_figures(ppm.plot_full_qc, proc)
        fig_tools.save_figures(figs, os.path.join(dirs['qc'], 'full_qc.png'))

    msgs = ppm.qc_report(proc)
    with open(os.path.join(dirs['qc'], 'qc_report.txt'), 'w') as f:
        f.write('\n'.join(f'[{status}] {msg}' for status, msg in msgs) + '\n')

    unreliable = flag_unreliable_voxels(proc.reliability_map, proc.valid_mask, rel_cfg.voxel_reliability_pct)

    snr_excluded_pct = None
    if proc.valid_mask_pre_snr is not None:
        n_pre = int(proc.valid_mask_pre_snr.sum())
        n_excluded = int((proc.valid_mask_pre_snr & ~proc.valid_mask).sum())
        snr_excluded_pct = float(n_excluded / n_pre * 100) if n_pre else 0.0

    summary = {
        'valid_mask_pct': float(proc.valid_mask.mean() * 100),
        'n_bad_z_planes': int(proc.bad_z.sum()),
        'pct_frames_interpolated_mean': float(np.mean(proc.n_interpolated) / proc.zncc_tz.shape[0] * 100),
        'pct_voxels_unreliable_pre_ratio': float(unreliable[proc.valid_mask].mean() * 100) if proc.valid_mask.any() else 0.0,
        'pct_voxels_excluded_by_snr': snr_excluded_pct,
        'zarr_path': zarr_path,
    }
    with open(os.path.join(dirs['qc'], 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    return zarr_path, summary
