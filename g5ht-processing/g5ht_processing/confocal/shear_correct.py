"""Step 1: shear correction of each volume by slice-to-slice rigid registration (elastix, RFP).

Each volume is read from the ``.nd2``, noise-subtracted, trimmed to ``cfg.z_keep_for(ds)`` and
registered outward from the brightest RFP plane. Output: ``<ds>/shear_corrected/NNNN.tif``
(Z, C, H, W) uint16. Failed slice registrations keep the original slice and leave diagnostics in
``<ds>/elx_log_shear_correct/frame_NNNN/``.
"""
from __future__ import annotations

import os
from functools import partial

import numpy as np
import tifffile

from ..common.datasets import Dataset
from ..common.elastix import to_image
from ..common.nd2 import nd2_info, noise_stack, read_volume
from ..common.parallel import cpu_count, run_parallel_frames
from ..common.paths import NOISE_TIF
from ..common.tifs import tif_indices, tif_path
from ..config import PipelineConfig

OUT_DIR = "shear_corrected"


def _parameter_object():
    import itk

    po = itk.ParameterObject.New()
    po.AddParameterMap(po.GetDefaultParameterMap("rigid", 4))
    return po


def _fallback_parameter_object():
    """Simpler rigid preset for difficult slices."""
    import itk

    po = itk.ParameterObject.New()
    pm = po.GetDefaultParameterMap("rigid", 2)
    pm["AutomaticTransformInitialization"] = ["true"]
    pm["AutomaticTransformInitializationMethod"] = ["CenterOfGravity"]
    pm["MaximumNumberOfIterations"] = ["512"]
    pm["NumberOfSpatialSamples"] = ["2048"]
    po.AddParameterMap(pm)
    return po


def _save_failure_debug(frame_dir, frame_index, slice_index, fixed, moving, error):
    if frame_dir is None:
        return
    os.makedirs(frame_dir, exist_ok=True)
    fixed, moving = np.asarray(fixed, np.float32), np.asarray(moving, np.float32)
    with open(os.path.join(frame_dir, f"slice_{slice_index:02d}_error.txt"), "w") as f:
        f.write(f"frame_index={frame_index}\nslice_index={slice_index}\n")
        f.write(f"error={type(error).__name__}: {error}\n")
        for name, a in (("fixed", fixed), ("moving", moving)):
            f.write(f"{name}_shape={a.shape}, min={float(a.min())}, max={float(a.max())}, "
                    f"mean={float(a.mean())}, std={float(a.std())}\n")
    tifffile.imwrite(os.path.join(frame_dir, f"slice_{slice_index:02d}_fixed.tif"), fixed, imagej=True)
    tifffile.imwrite(os.path.join(frame_dir, f"slice_{slice_index:02d}_moving.tif"), moving, imagej=True)


def register(fixed, moving, parameter_object, threads=8, log_dir=None, log_name=None):
    """Rigid 2-D registration of ``moving`` onto ``fixed``; returns ``(result, transform)``."""
    import itk

    kw = dict(parameter_object=parameter_object, number_of_threads=threads, log_to_console=False)
    if log_dir is not None and log_name is not None:
        os.makedirs(log_dir, exist_ok=True)
        kw.update(log_to_file=True, log_file_name=log_name, output_directory=log_dir)
    return itk.elastix_registration_method(to_image(fixed), to_image(moving), **kw)


def shear_correct_volume(stack, parameter_object=None, log_dir=None, frame_index=None):
    """Register each plane to its neighbour, propagating outward from the brightest RFP plane.

    Args:
        stack: (Z, 2, H, W) float32 volume (channel 0 GFP, 1 RFP).
    Returns:
        (Z, 2, H, W) float32 corrected volume.
    """
    import itk

    parameter_object = parameter_object or _parameter_object()
    rfp_means = np.mean(stack[:, 1], axis=(1, 2))
    max_rfp_z = int(np.argmax(rfp_means))
    output = stack.copy()
    frame_dir = os.path.join(log_dir, f"frame_{frame_index:04d}") if (log_dir and frame_index is not None) else None

    def _register_pair(rfp_fixed, rfp_moving, slice_index, direction):
        try:
            return register(rfp_fixed, rfp_moving, parameter_object)
        except Exception:
            log_name = f"slice_{slice_index:02d}.log" if frame_dir is not None else None
            try:
                return register(rfp_fixed, rfp_moving, _fallback_parameter_object(), log_dir=frame_dir, log_name=log_name)
            except Exception as err:
                _save_failure_debug(frame_dir, frame_index, slice_index, rfp_fixed, rfp_moving, err)
                print(f"Frame {frame_index} {direction} slice {slice_index}: registration failed, keeping original slice.")
                return None, None

    def _apply(i, rfp_reg, params):
        gfp_reg = itk.transformix_filter(to_image(output[i, 0]), params)
        output[i, 0] = np.asarray(gfp_reg)
        output[i, 1] = np.asarray(rfp_reg)

    for i in range(max_rfp_z - 1, -1, -1):
        rfp_reg, params = _register_pair(output[i + 1, 1], output[i, 1], i, "upward")
        if params is not None:
            _apply(i, rfp_reg, params)
    for i in range(max_rfp_z + 1, len(output)):
        rfp_reg, params = _register_pair(output[i - 1, 1], output[i, 1], i, "downward")
        if params is not None:
            _apply(i, rfp_reg, params)
    return output


def process_one(index, nd2, noise, out_dir, stack_shape, z_keep, skip_shear_correction=False, force=False):
    """Shear-correct one volume and write ``out_dir/NNNN.tif`` (atomic)."""
    try:
        out = tif_path(out_dir, index)
        if not force and os.path.exists(out):
            return
        stack = read_volume(nd2, index, noise, stack_shape, z_keep)
        if skip_shear_correction:
            corrected = stack
        else:
            log_dir = os.path.join(os.path.dirname(out_dir), "elx_log_shear_correct")
            corrected = shear_correct_volume(stack, _parameter_object(), log_dir=log_dir, frame_index=index)
        corrected = np.clip(corrected, 0, 4095).astype(np.uint16)
        tmp = out + ".tmp"
        tifffile.imwrite(tmp, corrected, imagej=True)
        os.replace(tmp, out)
    except Exception as e:  # pickle-safe re-raise for the worker pool
        raise RuntimeError(f"Frame {index}: {type(e).__name__}: {e}") from None


def run(ds: Dataset, cfg: PipelineConfig, *, force=False, n_jobs=None, indices=None, skip_shear_correction=False):
    """Shear-correct every volume of ``ds`` (or ``indices``) in parallel."""
    stack_length = cfg.stack_length_for(ds)
    num_frames, h, w, c = nd2_info(ds.nd2, stack_length)
    stack_shape = (stack_length, c, h, w)
    out_dir = ds.mkdir("not_shear_corrected" if skip_shear_correction else OUT_DIR)
    noise = noise_stack(NOISE_TIF, stack_length)
    all_idx = list(indices) if indices is not None else list(range(num_frames))
    todo = all_idx if force else [i for i in all_idx if i not in tif_indices(out_dir)]
    if len(todo) < len(all_idx):
        print(f"Skipping {len(all_idx) - len(todo)} already shear-corrected frame(s); processing {len(todo)} remaining.")
    if not todo:
        print("Nothing to do for shear_correct (all frames already exist).")
        return
    n_jobs = n_jobs or cpu_count()
    print(f"Processing {len(todo)} stacks using {n_jobs} workers...", flush=True)
    run_parallel_frames(todo, partial(process_one, nd2=ds.nd2, noise=noise, out_dir=out_dir, stack_shape=stack_shape,
                                      z_keep=cfg.z_keep_for(ds), skip_shear_correction=skip_shear_correction, force=force),
                        n_workers=n_jobs, desc="shear_correct")
    print("Parallel shear correction complete.", flush=True)
