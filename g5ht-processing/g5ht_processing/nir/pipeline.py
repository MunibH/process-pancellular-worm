"""NIR behaviour pipeline for one dataset: sync -> segment -> spline -> orient -> DLC orientation
check -> manual flips -> locomotion -> posture -> nir_rez.h5 (format 2) -> figures + video.

Inputs: ``<date_dir>/<name>.h5`` (img_nir, pos_stage, pos_feature, daqmx, img_metadata).
Outputs: ``<ds>/nir/{nir_rez.h5, nir_params.json, sync_results.h5, orient_check.csv/png, *.png, nir_video_spline.mp4}``.
"""
from __future__ import annotations

import os
import time

import numpy as np

from ..common.datasets import Dataset
from . import locomotion as loco
from . import orient, orient_check, posture, segment as seg, sync as nir_sync
from .params import Params
from .rez import save_rez_h5
from .utils import load_raw_tracking

REZ_FILENAME = "nir_rez.h5"
PARAMS_FILENAME = "nir_params.json"


def default_n_workers() -> int:
    env = os.environ.get("SLURM_CPUS_PER_TASK")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, (os.cpu_count() or 2) - 1)


def params_for(ds: Dataset, cfg=None, params: Params | None = None) -> Params:
    """Params for a dataset: defaults <- existing nir_params.json <- PipelineConfig nir_* fields."""
    p = params
    if p is None:
        path = os.path.join(ds.nir_dir, PARAMS_FILENAME)
        p = Params.from_json(path) if os.path.exists(path) else Params()
    if cfg is not None:
        p.half_window_s = cfg.nir_half_window_s
        p.reversal_thresh = cfg.nir_reversal_thresh
        p.reversal_min_s = cfg.nir_reversal_min_s
        p.orient_check = cfg.nir_orient_check
    return p


def run(ds: Dataset, cfg=None, params: Params | None = None, force=False, max_frames=None,
        save=True, figures=True, video=True, verbose=True):
    """Process the NIR recording of ``ds``; returns the result bundle (dict) or None if skipped."""
    t0 = time.time()
    ds = ds if isinstance(ds, Dataset) else Dataset.from_path(ds)
    p = params_for(ds, cfg, params)
    h5_path = ds.nir_h5
    if not os.path.exists(h5_path):
        print(f"[nir] {ds.name}: NIR h5 not found at {h5_path}; skipping")
        return None
    out_dir = ds.mkdir("nir")
    rez_path = os.path.join(out_dir, REZ_FILENAME)
    if save and not force and os.path.exists(rez_path):
        print(f"[nir] {ds.name}: {rez_path} exists (use --force). Skipping.")
        return None
    if max_frames is not None:
        p.frames = list(range(int(max_frames))) if p.frames is None else list(p.frames)[:int(max_frames)]

    # 1. sync
    _, sync_path = nir_sync.sync_dataset(h5_path, output_dir=out_dir, force=True, max_trigger_mismatch=p.max_trigger_mismatch)
    sync = nir_sync.load_sync_h5(sync_path)

    # 2. segmentation + spline
    n_workers = default_n_workers()
    if verbose:
        print(f"[nir] {ds.name}: segment + spline ({n_workers} workers)")
    rez = seg.process_frames(h5_path, frames=p.frames, weights_path=p.segmentation_weights,
                             segmentation_threshold=p.segmentation_threshold, hyst_refinement=p.refine_seg_hyst,
                             n_spline_points=p.n_spline_points, n_pcs=4, cuda_device=0, keep_seg=p.keep_seg,
                             keep_proba=p.keep_proba_seg, hyst_low=p.hyst_low, hyst_high=p.hyst_high,
                             hyst_close_size=p.hyst_close_size, smooth_skeleton=p.smooth_skeleton,
                             savgol_window=p.savgol_window, savgol_polyorder=p.savgol_polyorder)

    # 3. orientation (intensity + continuity), then the DLC check
    rez = orient.orient_splines(rez)
    pos_stage_mm, pos_feature = load_raw_tracking(h5_path, p)
    rez["pos_stage_mm"] = pos_stage_mm
    rez["pos_feature"] = pos_feature
    fi = np.asarray(rez["frame_indices"], int)
    if p.orient_check:
        votes = orient_check.check_in_memory(rez, p, apply=True, verbose=verbose)
        votes.to_csv(os.path.join(out_dir, orient_check.CHECK_CSV), index=False)
    manual_csv = os.path.join(out_dir, orient_check.MANUAL_CSV)
    if os.path.exists(manual_csv):
        frames = orient_check.read_manual_csv(manual_csv)
        pos = {f: i for i, f in enumerate(fi)}
        orient_check.flip_frames(rez, [pos[f] for f in frames if f in pos], record_key="manual_flips")
        if verbose:
            print(f"[nir] re-applied {len(frames)} manual flip(s) from {manual_csv}")
    rez = orient.refit_pca(rez, n_pcs=4)

    # 4. locomotion (world = stage - offset; facing grinder -> nose) and posture
    rez["sync"] = sync
    rez["locomotion"] = loco.compute_locomotion(rez, p, cfg=cfg, sync=sync, verbose=verbose)
    rez["posture"] = posture.compute_posture_metrics(rez, p, verbose=verbose)
    rez["confocal"] = {"status": "use aggregate.load_behavior for the confocal clock"}
    rez["exp"] = ds.dir

    # 5. save
    if save:
        if verbose:
            print(f"[nir] writing {rez_path}")
        save_rez_h5(rez, rez_path)
        p.save(os.path.join(out_dir, PARAMS_FILENAME))

    # 6. figures + video
    if figures:
        try:
            from . import plots as nplt

            nplt.plot_oriented_splines(rez, save_pth=out_dir)
            nplt.plot_behaviors(rez, p, save_pth=out_dir)
            nplt.plot_intensity_along_spline(rez, save_pth=out_dir)
            nplt.plot_worm_tracking(rez, save_pth=out_dir)
            if p.orient_check and "orient_check" in rez:
                import pandas as pd

                orient_check.plot_check(pd.read_csv(os.path.join(out_dir, orient_check.CHECK_CSV)), rez, h5_path,
                                        os.path.join(out_dir, orient_check.CHECK_PNG))
        except Exception as e:  # noqa: BLE001
            print(f"[nir] figures failed: {type(e).__name__}: {e}")
    if video:
        try:
            from . import video as nvid

            nvid.make_nir_video(h5_path, rez=rez, out_dir=ds.dir, sync=sync, draw_spline=True) # with spline to check orientation
            nvid.make_nir_video(h5_path, rez=rez, out_dir=ds.dir, sync=sync, draw_spline=False) # without spline to annotate pumping
        except Exception as e:  # noqa: BLE001
            print(f"[nir] video failed: {type(e).__name__}: {e}")
    if verbose:
        dt = time.time() - t0
        print(f"[nir] done {ds.name}: {len(fi)} frames in {dt:.0f} s ({dt / 60:.1f} min)")
    return rez
