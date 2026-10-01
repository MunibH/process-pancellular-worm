# nir_pipeline.py  (UPDATED)
"""Main entry point for processing NIR behaviour data.

Per dataset:
  sync -> segmentation -> spline/skeleton -> head/tail orientation ->
  locomotion -> posture, then the full result bundle ('rez') is written to
  <exp_dir>/nir/nir_rez.h5 (see `save_rez_h5`). Load it back with
  `nir.nir_utils.load_rez_h5`.

Designed to run either interactively or as a Slurm array task (one dataset per
task); see parbatch/launch_nir.py + parbatch/run_nir.py.


Hardware requirements:
    - GPU (NVIDIA) for segmentation (CUDA 12.2, PyTorch 2.1, TorchVision 0.16)
        - H100, A100, V100, or similar
        - CPU-only fallback is supported but slower (segmentation falls back to CPU)
    - ~8 GB RAM per worker (CPU or GPU)
    - ~10 GB disk space per dataset (for intermediate seg stacks)

Software requirements:
    - Python 3.10+
    - PyTorch 2.1, TorchVision 0.16
    - h5py, numpy, pandas, scikit-learn, scipy, tqdm
    - OpenCV (cv2) for image processing
    - Slurm for batch processing (optional; can run interactively)

"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
import h5py
import numpy as np
import json
from dataclasses import asdict


from nir.params import Params
import nir.sync as nir_sync
import nir.nir_segment as seg
import nir.orient as orient
import nir.locomotion as loco
import nir.posture as posture
import nir.nir_plots as nplt
import nir.nir_video as nvid


# name of the saved result bundle, written into the output directory
REZ_FILENAME = "nir_rez.h5"
PARAMS_FILENAME = "nir_params.json"

# per-frame fields whose None-pattern is exactly ~valid_mask (see nir_segment)
_PER_FRAME_FIELDS = ("splines", "angles", "widths", "normals",
                     "perp_endpoints", "intensity_profiles")

# ═══════════════════════════════════════════════════════════════════════════
#  Saving 'rez' to HDF5
# ═══════════════════════════════════════════════════════════════════════════
#
# 'rez' mixes several kinds of data: a large uint8 segmentation stack, fixed-
# length per-frame arrays (splines, angles, widths, ...) that are None for
# invalid frames, variable-length skeletons, a fitted sklearn PCA object, and
# nested metric dicts (locomotion / posture / confocal). We store it in a single
# HDF5 file because it (a) compresses the big arrays, (b) is chunked for partial
# reads, and (c) is readable from Julia / MATLAB (matching the sync.py
# convention). Symmetric loader: nir.nir_utils.load_rez_h5.
#
# Layout
# ------
#   /                       attrs: format_version
#   /valid_mask             (N,)   bool  — True where a spline was fit
#   /areas                  (N,)   float
#   /frame_indices          (N,)   int64
#   /seg                    (N,H,W) uint8, chunked per-frame + gzip
#   /per_frame/<field>      (N, ...) float, NaN where invalid (None <-> ~valid)
#                           fields: splines, angles, widths, normals,
#                                   perp_endpoints, intensity_profiles
#   /skeletons/present      (N,) bool
#   /skeletons/<i>          (M_i, 2) int — one dataset per present frame
#   /angle_matrix, /pca_scores, /eigenworms, /explained_var
#   /flipped, /orient_score, /intensity_template          (orientation extras)
#   /pos_stage_mm, /pos_feature                           (raw stage/DLC)
#   /pca/{components_,mean_,explained_variance_,explained_variance_ratio_}
#   /locomotion/*, /posture/*, /confocal/*                (metric dict groups)




def default_n_workers() -> int:
    """Return the worker count: ``$SLURM_CPUS_PER_TASK`` if set, else ``os.cpu_count() - 1``.

    Returns:
        int: at least 1.
    """
    env = os.environ.get("SLURM_CPUS_PER_TASK")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, (os.cpu_count() or 2) - 1)


def _stack_optional(items):
    """Stack a list of equal-shape arrays (or None) into one array with a
    leading frame axis, inserting NaN for missing (None) frames.

    Returns None if every entry is missing.
    """
    ref = next((np.asarray(x, dtype=float) for x in items if x is not None), None)
    if ref is None:
        return None
    out = np.full((len(items),) + ref.shape, np.nan, dtype=float)
    for i, x in enumerate(items):
        if x is not None:
            out[i] = np.asarray(x, dtype=float)
    return out


def _write_group(group, d, compression="gzip"):
    """Recursively write a (nested) results dict into an h5py group.

    Arrays become (gzip-compressed if > 64 elements) datasets; strings and scalars become
    attributes; nested dicts become subgroups. ``None``, ragged and object-dtype values are
    skipped with a message.

    Args:
        group (h5py.Group): destination group.
        d (dict): results to write.
        compression (str): h5py compression filter for array datasets.
    """
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, dict):
            _write_group(group.create_group(k), v, compression=compression)
        elif isinstance(v, (str, bytes)):
            group.attrs[k] = v
        elif isinstance(v, (np.ndarray, list, tuple)):
            try:
                arr = np.asarray(v)
            except ValueError:
                # ragged / inhomogeneous sequence — can't store as a plain dataset
                print(f"[save_rez_h5] skipping ragged field '{k}'")
                continue
            if arr.dtype == object:
                print(f"[save_rez_h5] skipping object-dtype field '{k}'")
                continue
            kw = dict(compression=compression) if arr.size > 64 else {}
            group.create_dataset(k, data=arr, **kw)
        elif np.isscalar(v):
            group.attrs[k] = v
        else:
            print(f"[save_rez_h5] skipping unsupported field '{k}' ({type(v)})")


def save_rez_h5(rez: dict, path: str, compression: str = "gzip") -> None:
    """Serialise the full NIR result bundle to a single (compressed) HDF5 file.

    Parameters
    ----------
    rez : dict returned by `analyze_dataset` (segmentation + orientation +
          locomotion + posture + raw stage/feature arrays).
    path : output .h5 path.
    compression : h5py compression for the large arrays (default 'gzip').

    See the module-level layout comment for the on-disk structure. Load with
    `nir.nir_utils.load_rez_h5`.
    """
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = 1

        # --- core per-frame bookkeeping ------------------------------------
        f.create_dataset("exp", data=rez["exp"])
        valid = np.asarray(rez["valid_mask"])
        f.create_dataset("valid_mask", data=valid)
        f.create_dataset("areas", data=np.asarray(rez["areas"], dtype=float))
        f.create_dataset("frame_indices",
                         data=np.asarray(rez["frame_indices"], dtype=np.int64))

        # --- segmentation stack (big; chunk per-frame + compress) ----------
        segm = np.asarray(rez["seg"], dtype=np.uint8)
        f.create_dataset("seg", data=segm,
                         chunks=(1,) + segm.shape[1:], compression=compression)

        # --- fixed-length per-frame fields (None <-> ~valid_mask) ----------
        pf = f.create_group("per_frame")
        for key in _PER_FRAME_FIELDS:
            arr = _stack_optional(rez[key])
            if arr is not None:
                pf.create_dataset(key, data=arr, compression=compression)

        # --- variable-length skeletons ------------------------------------
        sk = f.create_group("skeletons")
        present = np.array([s is not None for s in rez["skeletons"]])
        sk.create_dataset("present", data=present)
        for i, s in enumerate(rez["skeletons"]):
            if s is not None:
                sk.create_dataset(str(i), data=np.asarray(s), compression=compression)

        # --- PCA / eigenworm arrays ---------------------------------------
        for key in ("angle_matrix", "pca_scores", "eigenworms", "explained_var"):
            if rez.get(key) is not None and np.asarray(rez[key]).size:
                f.create_dataset(key, data=np.asarray(rez[key]))

        pca = rez.get("pca")
        if pca is not None:
            g = f.create_group("pca")
            g.create_dataset("components_", data=pca.components_)
            g.create_dataset("mean_", data=pca.mean_)
            g.create_dataset("explained_variance_", data=pca.explained_variance_)
            g.create_dataset("explained_variance_ratio_",
                             data=pca.explained_variance_ratio_)
            g.attrs["n_components"] = int(pca.components_.shape[0])

        # --- orientation extras -------------------------------------------
        for key in ("flipped", "orient_score", "intensity_template"):
            if rez.get(key) is not None:
                f.create_dataset(key, data=np.asarray(rez[key]))

        # --- raw stage / DLC feature arrays -------------------------------
        for key in ("pos_stage_mm", "pos_feature"):
            if key in rez and rez[key] is not None:
                f.create_dataset(key, data=np.asarray(rez[key]), compression=compression)

        # --- metric dicts --------------------------------------------------
        for key in ("locomotion", "posture", "confocal"):
            if isinstance(rez.get(key), dict):
                _write_group(f.create_group(key), rez[key], compression=compression)
                
        # --- synchronization data -----------------------------------------
        if "sync" in rez and isinstance(rez["sync"], dict):
            _write_group(f.create_group("sync"), rez["sync"], compression=compression)

def save_params(params: Params, path: str) -> None:
    """Save the Params object to a JSON file."""
    import json
    from dataclasses import asdict
    
    class CustomEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)
    
    with open(path, 'w') as f:
        json.dump(asdict(params), f, indent=2, cls=CustomEncoder)


# ═══════════════════════════════════════════════════════════════════════════
#  Main entry point
# ═══════════════════════════════════════════════════════════════════════════

def analyze_dataset(exp_dir: str | Path | None = None,
                    params: Params | None = None,
                    max_frames: int | None = None,
                    output_dir: str | None = None,
                    verbose: bool = True,
                    n_workers: int | None = None,
                    force: bool = False,
                    save: bool = True,
                    fig_pth: str | Path | None = None):
    """Process NIR data for a single dataset.

    Performs NIR-to-confocal synchronization, segmentation, spline fitting,
    head/tail orientation, and behaviour-metric computation (velocity, head/body
    curvature, angular velocity), then saves the full 'rez' bundle to
    ``<output_dir>/nir_rez.h5``.

    Parameters
    ----------
    exp_dir : str or Path
        Experiment directory, OR a ``.nd2`` path (the ``.nd2`` suffix is stripped
        to yield the experiment directory). The NIR ``.h5`` is expected as a
        sibling named ``<exp_dir_name>.h5`` one directory above ``exp_dir``.
    params : Params, optional. Defaults to `Params()`.
    max_frames : int, optional. If given (and `params.frames` is None), only the
        first ``max_frames`` NIR frames are processed. Handy for smoke tests.
    output_dir : str, optional. Defaults to ``<exp_dir>/nir``.
    verbose : bool. Print progress.
    n_workers : int, optional. Defaults to SLURM_CPUS_PER_TASK or cpu_count-1.
    force : bool. If False and the saved rez already exists, skip and return None.
    save : bool. If True (default), write the rez bundle to HDF5.
    fig_pth: str or Path. path to save nir validation figures

    Returns
    -------
    dict   — the full result bundle (on success), or
    None   — skipped because output already exists and `force` is False, or
    Warning — prerequisites missing (e.g. no ``.h5`` found).
    """
    t0 = time.time()
    p = params or Params()

    # --- resolve inputs ---
    if exp_dir is None:
        return Warning("No experiment directory provided. Please specify exp_dir.")

    exp_dir_str = exp_dir
    exp_dir = Path(exp_dir)

    # if exp_dir is actually a .nd2 file, strip the suffix to get the
    # experiment directory (e.g. /data/foo.nd2 -> /data/foo). NOTE: use
    # with_suffix('') (NOT .parent) so the h5 sibling resolves correctly.
    if exp_dir.suffix == ".nd2":
        exp_dir = exp_dir.with_suffix("")

    name = exp_dir.name
    if output_dir is None:
        output_dir = os.path.join(exp_dir, "nir")

    # h5 file path, located one directory above the experiment directory
    h5_path = exp_dir.parent / f"{name}.h5"

    if not os.path.exists(h5_path):
        return Warning(f"H5 file not found for dataset {name}. Expected at: {h5_path}")

    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    rez_path = os.path.join(output_dir, REZ_FILENAME)

    # --- force / skip logic ---
    if save and not force and os.path.exists(rez_path):
        print(f"[analyze_dataset] {name}: rez already exists at {rez_path} "
              f"(use force=True to re-process). Skipping.")
        return None

    print(f"Analyzing dataset: {name}")
    print(f"Output directory: {output_dir}")
    print(f"h5 file path: {h5_path}")

    # --- apply max_frames (only meaningful when no explicit frame list) ---
    if max_frames is not None:
        if p.frames is None:
            p.frames = list(range(int(max_frames)))
        elif isinstance(p.frames, int):
            p.frames = min(p.frames, int(max_frames))
        elif isinstance(p.frames, list):
            p.frames = p.frames[:int(max_frames)]
        if verbose:
            print(f"  [max_frames] limiting to first {max_frames} frames")

    # --- fig path ----
    if fig_pth is None:
        fig_pth = os.path.join(exp_dir, 'nir')
    os.makedirs(fig_pth, exist_ok=True)

    # ---------------------------------------------------------------------------
    # Synchronization step
    # ---------------------------------------------------------------------------
    sync_bool, sync_path = nir_sync.sync_dataset(h5_path, output_dir=output_dir, force=True, max_trigger_mismatch=p.max_trigger_mismatch)
    sync = nir_sync.load_sync_h5(sync_path)

    # ---------------------------------------------------------------------------
    # Segment, spline, angles, eigenworms
    # ---------------------------------------------------------------------------
    if p.frames is None:
        n_frames = sync['timing_nir'].shape[0]
    elif isinstance(p.frames, list):
        n_frames = len(p.frames)
        # ensure n_frames does not exceed the number of frames in the NIR timing array
        n_frames = min(n_frames, sync['timing_nir'].shape[0])
    elif isinstance(p.frames, int):
        n_frames = p.frames
        n_frames = min(n_frames, sync['timing_nir'].shape[0])
    else:
        raise ValueError(f"Invalid type for p.frames: {type(p.frames)}. "
                         f"Must be None, int, or list of ints.")

    n_workers = n_workers or default_n_workers()
    if verbose:
        print(f"  [process] {n_frames} frames, {n_workers} workers ")

    rez = seg.process_frames(h5_path, frames=p.frames, weights_path=p.segmentation_weights,
                             segmentation_threshold=p.segmentation_threshold, hyst_refinement=p.refine_seg_hyst,
                             n_spline_points=p.n_spline_points, n_pcs=4, cuda_device=0, keep_seg=p.keep_seg, keep_proba=p.keep_proba_seg,
                             hyst_low=p.hyst_low, hyst_high=p.hyst_high, hyst_close_size=p.hyst_close_size,
                             smooth_skeleton=p.smooth_skeleton,
                             savgol_window=p.savgol_window, savgol_polyorder=p.savgol_polyorder)

    # orient splines so index 0 = HEAD (consistent head/tail)
    rez = orient.orient_splines(rez)

    # ---------------------------------------------------------------------------
    # Stage and DLC position
    # ---------------------------------------------------------------------------
    with h5py.File(h5_path, 'r') as f:
        pos_stage_mm = f['pos_stage'][:] / p.stage_unit_per_mm  # (samples,[x,y]) mm
        pos_feature = f['pos_feature'][:]  # (samples,[x,y,conf],feature) px
    rez['pos_stage_mm'] = pos_stage_mm
    rez['pos_feature'] = pos_feature

    # ---------------------------------------------------------------------------
    # Behaviour metrics (NIR frame rate, 20 Hz)
    # ---------------------------------------------------------------------------
    if verbose:
        print("  [metrics] locomotion ")
    rez['locomotion'] = loco.compute_locomotion(rez, p, h5_path, verbose=verbose)

    if verbose:
        print("  [metrics] posture (head/body curvature, angular velocity) ")
    rez['posture'] = posture.compute_posture_metrics(rez, p, verbose=verbose)

    # ---------------------------------------------------------------------------
    # Transform metrics into the confocal timeframe
    # ---------------------------------------------------------------------------
    rez['confocal'] = {'status': 'aggregated behavioral metrics to confocal timebase, not implemented, see nir_v2.ipynb though'}

    # ---------------------------------------------------------------------------
    # Save the full result bundle
    # ---------------------------------------------------------------------------
    # first add sync to rez, 'confocal_to_nir' field doesn't get saved since it's a dict of arrays (not a single array)
    rez['sync'] = sync
    
    rez['exp'] = exp_dir_str
    if save:
        if verbose:
            print(f"  [save] writing rez -> {rez_path}")
        save_rez_h5(rez, rez_path)
        save_params(p, os.path.join(output_dir, PARAMS_FILENAME))


    # ---------------------------------------------------------------------------
    # Save figures and NIR video
    # ---------------------------------------------------------------------------
    nplt.plot_oriented_splines(rez, save_pth=fig_pth)
    nplt.plot_behaviors(rez, p, save_pth=fig_pth)
    nplt.plot_intensity_along_spline(rez, save_pth=fig_pth)
    nplt.plot_worm_tracking(rez, save_pth=fig_pth)
    nvid.make_nir_video(h5_path, rez=rez, draw_spline=True)

    if verbose:
        dt = time.time() - t0
        print(f"  [done] {name}: {n_frames} frames in {dt:.1f}s ({dt / 60:.2f} min)")

    return rez