# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/run_behavior_analysis.py
# Verbatim legacy code; reads preprocessed.zarr (driver of behavior_toolkit; stops after step 4). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Behavior <-> extracellular 5-HT analysis, driver script.

All parameters live in ``behavior.analysis.Config`` and can be overridden on
the command line, e.g.

    ! uv run --no-sync python run_behavior_analysis.py /path/to/file.nd2 \
        --pre-encounter-s 120 --detrend true --n-shuffles-pixel 30 --n-jobs 8 \
        --lag-min-s -8 --lag-max-s 20 --skip-pixel
"""
from __future__ import annotations

import os
import argparse

import numpy as np
import matplotlib.pyplot as plt

# --- project modules -------------------------------------------------------
import utils
from g5ht_preproc import load_preprocessed
from nir.aggregate import load_behavior
from plot_utils import default_plt_params

# --- analysis library (behavior/analysis.py) -------------------------------
import behavior.analysis as ba
from behavior.analysis import Config


# ===========================================================================
# CLI
# ===========================================================================
def parse_args(argv=None):
    """Parse CLI args; every ``behavior.analysis.Config`` field is exposed as a flag.

    Args:
        argv (list[str] | None): arguments (defaults to ``sys.argv[1:]``).

    Returns:
        argparse.Namespace
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('nd2_path', nargs='?',
                   default='/orcd/data/flavell/001/g5ht/DATA/20251028/'
                           'date-20251028_time-1500_strain-ISg5HT_condition-'
                           'starvedpatch_worm001.nd2')
    p.add_argument('--trace-kind', default='vox', choices=['vox', 'mip'],
                   help='per-ROI trace type used for modeling')
    p.add_argument('--skip-pixel', action='store_true',
                   help='skip the slow pixelwise map + pixel decoder')
    p.add_argument('--no-show', action='store_true')
    ba.add_config_arguments(p)                     # one flag per Config field
    return p.parse_args(argv)


def main(argv=None):
    """Run the behavior <-> 5-HT analysis for one dataset and save figures/CSVs to ``cfg.fig_dir``.

    Args:
        argv (list[str] | None): arguments (defaults to ``sys.argv[1:]``).

    Returns:
        dict | None: intermediate results (cfg, session, ROI traces, models, ...) for
        interactive use.
    """
    args = parse_args(argv)
    default_plt_params()
    cfg = ba.config_from_args(args)

    # ----------------------------------------------------------------- 0. paths
    out_dir = utils.get_output_dir(args.nd2_path)
    cfg.fig_dir = cfg.fig_dir or os.path.join(out_dir, 'figures', 'behavior')
    os.makedirs(cfg.fig_dir, exist_ok=True)
    cfg.save(os.path.join(cfg.fig_dir, 'analysis_config.json'))

    # ------------------------------------------------------- 1. load everything
    # g5ht_preproc output (schema v2; legacy v1 outputs are still readable). Lazy: arrays load
    # on first access. proc.dRR0_filtered is the analysis-ready (gap-handled, zero-phase) signal.
    proc = load_preprocessed(out_dir)
    print(f'OUT_DIR: {out_dir}')
    if hasattr(proc, 'meta'):
        m = proc.meta
        print(f"preprocess: {m['created_at']}  fps={proc.fps:.3f} Hz  correction={m['params']['correction']}  "
              f"baseline={m['baseline']['source']}  encounter={m['encounter']['frame']} ({m['encounter']['source']})")
    print('dRR0_filtered (T,Z,H,W):', proc.dRR0_filtered.shape)
    print('valid_mask coverage: {:.1%}'.format(np.asarray(proc.valid_mask).mean()))

    sess = ba.load_session(out_dir, load_behavior, cfg)
    print(f'encounter: volume {sess.encounter_frame}, t={sess.encounter_time_s:.1f}s')

    # ------------------------------------- 2. imaging preprocessing + pixel mask
    img = ba.prepare_imaging(proc, sess, cfg)
    ba.plot_mask_provenance(img, cfg)

    # ------------------------------- 3. ROIs: full-res labels -> binned grid
    roi_full, roi_labels = ba.load_roi(out_dir)
    fixed_ref = ba.load_fixed(out_dir)
    binned_shape = proc.dRR0_filtered.shape[1:]                 # (Z,H,W)
    rs = ba.bin_label_volume(roi_full, roi_labels, binned_shape, cfg)
    print(f'[roi] bin factors {rs.bin_factors}; binned voxel size '
          f'{rs.voxel_um_binned} um')
    print(rs.validation.round(3).to_string())
    ba.plot_roi_mapping_validation(rs, fixed_ref, img, cfg)

    rs = ba.restrict_roi_masks(rs, img.pix_mask, cfg)
    rs.validation.to_csv(os.path.join(cfg.fig_dir, 'roi_binning_validation.csv'))

    # ------------------------------------------- 4. ROI traces + validation
    traces_all = ba.extract_roi_traces(proc, img, rs, cfg)
    cmp_df = ba.compare_roi_traces(traces_all['vox'], sess.quantified_roi)
    if cmp_df is not None:
        print('[roi] extracted vs quantified_roi.csv:\n',
              cmp_df.round(4).to_string())
    ba.plot_roi_trace_validation(traces_all, img, cmp_df, cfg,
                                 reference=sess.quantified_roi)
    ba.plot_roi_vox_trace_heatmap(traces_all, img, cmp_df, cfg,
                                 reference=sess.quantified_roi)
    return

    traces = traces_all[args.trace_kind]
    if cfg.detrend:
        traces = ba.detrend_traces(traces, img.dt, cfg)

    # ----------------------------------------------- 5. behavior + features
    beh_df = ba.behavior_dataframe(sess.beh, img.T, cfg)
    angles = np.asarray(sess.beh.angle_matrix_confocal[:img.T], float)
    features = ba.build_features(beh_df, angles, img.dt, cfg)
    ba.plot_behavior_overview(beh_df, traces, img.g_raw, img, cfg)

    # ------------------------------------- 6. model-free per-ROI relationships
    fig, binned_stats = ba.plot_quick_relationships(traces, beh_df, cfg)
    binned_stats.to_csv(os.path.join(cfg.fig_dir, 'roi_binned_stats.csv'), index=False)

    _, state_df = ba.plot_roi_state_comparison(traces, features, cfg)
    state_df.to_csv(os.path.join(cfg.fig_dir, 'roi_forward_vs_reversal.csv'))

    feat_names = list(features)
    lag_samples = np.arange(int(round(cfg.lag_min_s / img.dt)),
                            int(round(cfg.lag_max_s / img.dt)) + 1)
    lc = ba.lagged_corr_matrix(
        traces.to_numpy(), np.column_stack([features[f] for f in feat_names]),
        lag_samples, n_shuffles=cfg.n_shuffles_roi, dt=img.dt,
        min_shift_s=cfg.min_shift_s, seed=cfg.seed)
    ba.plot_roi_lagged_corr(lc, list(traces.columns), feat_names, cfg)

    # --------------------------------------- 7. design matrix + CV scheme
    des = ba.build_design(img, features, cfg)
    ba.plot_design_diagnostics(des, features, img, cfg)

    # --------------------------------------------- 8. bulk encoding models
    glob_res = ba.fit_global_models(des, img, cfg)
    ba.plot_global_encoding(glob_res, des, features, cfg)
    ba.plot_global_kernels(glob_res['kernels'], des, cfg)

    # ---------------------------- 9. PER-ROI encoding: which / how / when
    enc = ba.fit_roi_encoding(traces, des, cfg)
    print(enc.summary.round(4).to_string())
    enc.summary.to_csv(os.path.join(cfg.fig_dir, 'roi_encoding_summary.csv'))
    ba.plot_roi_encoding(enc, cfg)

    # ---------------------------------------------- 10. WHEN are they coupled
    ba.plot_roi_time_resolved(traces, features, enc, des, img, cfg)
    ba.plot_roi_event_triggered(traces, features, img, cfg)
    pp = ba.pre_post_encounter_coupling(traces, features, img, cfg)
    if not pp.empty:
        pp.to_csv(os.path.join(cfg.fig_dir, 'roi_pre_post_encounter.csv'), index=False)
        print(pp.pivot_table(index='roi', columns=['feature', 'epoch'],
                             values='r').round(3).to_string())

    # ------------------------------ 11. decoding from the ROI channel set
    dec_roi = ba.run_decoding(traces.to_numpy()[des.rows], features, des, cfg,
                              n_pcs=None, null_for='velocity')
    ba.plot_decoding(dec_roi, features, des, img, cfg, pix=None,
                     target='velocity', units='mm/s', rs=rs)

    # ------------------------------------- 12. pixelwise map + pixel decoder
    pix = dec_pix = None
    if not args.skip_pixel:
        pix = ba.fit_pixel_encoding(img, des, cfg, feature_for_maps='velocity')
        ba.plot_pixel_encoding(pix, img, des, cfg, rs=rs)
        dec_pix = ba.run_decoding(pix['Yfit'], features, des, cfg,
                                  n_pcs=cfg.n_signal_pcs, null_for='velocity')
        ba.plot_decoding(dec_pix, features, des, img, cfg, pix=pix,
                         target='velocity', units='mm/s', rs=rs)

    # ------------------------------------------------------- 13. summary
    ba.summarize(glob_res, enc, dec_pix or dec_roi, pix, des, cfg,
                 path=os.path.join(cfg.fig_dir, 'summary.csv'))

    if not args.no_show:
        plt.show()
    return dict(cfg=cfg, sess=sess, img=img, rs=rs, traces=traces_all,
                beh_df=beh_df, features=features, des=des, glob=glob_res,
                roi_enc=enc, lagged=lc, dec_roi=dec_roi, pix=pix, dec_pix=dec_pix)


if __name__ == '__main__':
    main()