"""Step 11 (register): elastix registration of every straightened volume to the fixed frame.

Reads ``warped/NNNN.tif``, ``masks/NNNN.tif``, ``fixed_NNNN.tif`` and ``fixed_mask_NNNN.tif``; writes
``registered_elastix/NNNN.tif`` (Z, 2, 200, 500) uint16 with the preset recorded in the ImageJ
``Info`` metadata (:data:`PRESET_KEY`) and ``registered_elastix_masks/NNNN.tif`` (the moving worm
mask carried through the same transform).

Presets (``cfg.reg_preset`` / ``$G5HT_REG_PRESET``; ``g5ht presets`` lists them): ``auto`` = the
dataset's benchmark selection (``REG_EVAL_DIR/<dataset>/selected_preset.json``) or ``baseline``
without one; a preset name; or a fallback chain ``p1>p2`` (next preset if a result folds / does
not improve). elastix scales poorly with threads, so :func:`register_many` runs several volumes
in parallel with a few threads each (``$G5HT_REG_THREADS``, default 4).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import tifffile
from scipy import ndimage as ndi

from ..common.datasets import Dataset
from ..common.tifs import tif_indices, tif_path

PRESET_KEY = "g5ht_reg_preset"


def output_dir(dataset_dir, zoom=1):
    return os.path.join(dataset_dir, "registered_elastix" + (f"_zoom{zoom}" if zoom != 1 else ""))


def resolve_preset(dataset_dir, preset=None):
    """``auto`` -> the benchmark selection (or ``baseline``); anything else unchanged."""
    preset = preset or os.environ.get("G5HT_REG_PRESET", "auto")
    if preset == "auto":
        from ..registration.adaptive import load_selected_preset

        preset = load_selected_preset(dataset_dir)
    return preset


def register_index(dataset_dir, index, zoom=1, preset=None, threads=None):
    """Register volume ``index`` to the fixed frame and write the outputs (see module docstring).

    ``preset`` is resolved with :func:`resolve_preset`; ``threads`` = elastix/ITK threads
    (None = ``$SLURM_CPUS_PER_TASK`` or 4).
    """
    from ..registration.adaptive import register_with_fallback
    from ..registration.data import DEFAULT_SPACING_XYZ
    from ..registration.elastix_register import register_volume

    ds = Dataset.from_path(dataset_dir)
    index, zoom = int(index), int(zoom)
    reg_dir = output_dir(ds.dir, zoom)
    os.makedirs(reg_dir, exist_ok=True)
    moving = ndi.zoom(tifffile.imread(tif_path(ds.path("warped"), index)).astype(np.float32), zoom=(zoom, 1, 1, 1))
    fixed = ndi.zoom(tifffile.imread(ds.fixed_tif).astype(np.float32), zoom=(zoom, 1, 1, 1))
    fixed_mask = tifffile.imread(ds.fixed_mask_tif)
    moving_mask = tifffile.imread(tif_path(ds.path("masks"), index))

    preset = resolve_preset(ds.dir, preset)
    spacing = (DEFAULT_SPACING_XYZ[0], DEFAULT_SPACING_XYZ[1], DEFAULT_SPACING_XYZ[2] / zoom)
    if zoom != 1 and "_iso" in preset:
        raise ValueError(f"{preset!r} already upsamples z; use zoom 1")
    if ">" in preset:
        res, attempts = register_with_fallback(fixed, moving, fixed_mask, moving_mask, preset.split(">"),
                                               spacing_xyz=spacing, threads=threads)
        print(f"volume {index}: " + ", ".join(f"{a['preset']}={'ok' if a['accepted'] else 'rejected'}" for a in attempts))
    else:
        res = register_volume(fixed, moving, fixed_mask, moving_mask, preset, spacing_xyz=spacing,
                              diagnostics=False, threads=threads)
    if res.moving_mask_reg is not None:
        mask_dir = reg_dir + "_masks"
        os.makedirs(mask_dir, exist_ok=True)
        tifffile.imwrite(tif_path(mask_dir, index), res.moving_mask_reg.astype(np.uint8), compression="zlib")
    # Record the preset (as given, e.g. a chain 'p1>p2') so WHOLISTIC can check it refines the benchmarked input.
    tifffile.imwrite(tif_path(reg_dir, index), res.registered.astype(np.uint16), imagej=True,
                     metadata={"Info": json.dumps({PRESET_KEY: preset})})


def read_registered_preset(path):
    """The preset recorded in a ``registered_elastix/<i>.tif``, or None (older volumes)."""
    with tifffile.TiffFile(path) as t:
        info = (t.imagej_metadata or {}).get("Info")
    try:
        return json.loads(info).get(PRESET_KEY) if info else None
    except ValueError:
        return None


def _worker(args):
    dataset_dir, index, zoom, preset, threads = args
    t0 = time.time()
    try:
        register_index(dataset_dir, index, zoom, preset, threads)
        return index, None, time.time() - t0
    except Exception as e:  # one bad volume must not stop the others
        return index, f"{type(e).__name__}: {e}", time.time() - t0


def register_many(dataset_dir, indices, zoom=1, preset=None, workers=None, threads=None):
    """Register many volumes in parallel (``workers`` processes x ``threads`` elastix threads).

    Defaults: ``threads`` = ``$G5HT_REG_THREADS`` or 4; ``workers`` = ``$SLURM_CPUS_PER_TASK`` (or
    ``os.cpu_count()``) // threads. ``preset='auto'`` is resolved once. Returns the failed indices.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    indices = [int(i) for i in indices]
    if not indices:
        return []
    preset = resolve_preset(dataset_dir, preset)
    total = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    threads = int(threads or os.environ.get("G5HT_REG_THREADS", 4))
    workers = max(1, min(int(workers or total // threads), len(indices)))
    print(f"[register_many] {len(indices)} volume(s), preset {preset!r}, {workers} worker(s) x {threads} thread(s)", flush=True)
    t0, failed = time.time(), []
    jobs = [(dataset_dir, i, zoom, preset, threads) for i in indices]
    # spawn: never fork a process that has already initialized ITK's thread pool
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for n, (i, err, dt) in enumerate(ex.map(_worker, jobs), 1):
            if err:
                failed.append(i)
                print(f"  volume {i}: FAILED {err}", flush=True)
            elif n % max(1, len(jobs) // 20) == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)} done ({dt:.0f} s for volume {i}; {el / n:.1f} s/volume wall, "
                      f"ETA {el / n * (len(jobs) - n) / 60:.0f} min)", flush=True)
    print(f"[register_many] done in {(time.time() - t0) / 60:.1f} min; {len(failed)} failed", flush=True)
    return failed


def run(ds: Dataset, cfg=None, *, start=0, end=None, force=False) -> list[int]:
    """Register volumes ``[start, end)`` (default: every warped volume), skipping done ones unless ``force``.

    Returns the list of failed indices (empty = success).
    """
    preset = cfg.reg_preset if cfg is not None else None
    zoom = cfg.reg_zoom if cfg is not None else 1
    threads = cfg.reg_threads if cfg is not None else None
    if ds.fixed_tif is None or ds.fixed_mask_tif is None:
        raise FileNotFoundError(f"{ds.name}: no fixed_NNNN.tif / fixed_mask_NNNN.tif (run step 10 first)")
    available = sorted(tif_indices(ds.path("warped")))
    if end is None:
        end = (max(available) + 1) if available else 0
    todo = [i for i in available if start <= i < end]
    if not force:
        done = tif_indices(output_dir(ds.dir, zoom))
        skipped = [i for i in todo if i in done]
        todo = [i for i in todo if i not in done]
        if skipped:
            print(f"  Skipped {len(skipped)} already-registered volume(s).")
    if not todo:
        print("  Nothing to register.")
        return []
    failed = register_many(ds.dir, todo, zoom, preset, threads=threads)
    if failed:
        print(f"  {len(failed)} volume(s) failed to register: {failed[:20]}{' ...' if len(failed) > 20 else ''}")
    return failed
