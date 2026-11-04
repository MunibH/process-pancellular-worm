"""Stage 1 orchestrator: steps 1-7 for one recording (``g5ht stage1``).

A step is skipped when its outputs already exist (at least ``cfg.done_fraction`` of the expected
volumes for per-volume outputs) unless ``force``.
"""
from __future__ import annotations

import os

from ..common.datasets import Dataset
from ..common.nd2 import nd2_info
from ..common.tifs import fraction_done
from ..config import PipelineConfig, load_config

STEP_NAMES = {1: "shear", 2: "channel_align", 3: "bleach", 4: "mip", 5: "z_select", 6: "segment", 7: "spline"}
ALL_STEPS = tuple(STEP_NAMES)


def step_done(step, ds: Dataset, num_frames, done_fraction=0.95) -> bool:
    """True if ``step``'s outputs already exist on disk."""
    frac = lambda d: fraction_done(ds.path(d), num_frames, done_fraction)
    if step == 1:
        return frac("shear_corrected")
    if step == 2:
        return ds.exists("chan_align_params.csv") and frac("channel_aligned")
    if step == 3:
        return frac("bleach_corrected")
    if step == 4:
        return ds.exists("mip_bleach_corrected.tif")
    if step == 5:
        return ds.exists("sharpness.csv") and ds.exists("z_selection.csv")
    if step == 6:
        return ds.exists("label.tif")
    if step == 7:
        return ds.exists("spline.json") and ds.exists("dilated.tif")
    return False


def is_complete(ds: Dataset) -> bool:
    return ds.exists("spline.json")


def run(ds: Dataset, steps=None, force=False, cfg: PipelineConfig | None = None, n_jobs=None) -> bool:
    """Run the requested stage-1 steps on ``ds``. Returns False if the recording is missing."""
    from . import bleach_correct, channel_align, mip, segment, shear_correct, spline, z_select

    if not os.path.exists(ds.nd2):
        print(f"Skipping (not found): {ds.nd2}")
        return False
    cfg = cfg or load_config(ds)
    steps = set(steps or ALL_STEPS)
    channel_align._single_thread_env()   # legacy: pinned for the whole stage by the old driver
    ds.mkdir()
    num_frames = nd2_info(ds.nd2, cfg.stack_length_for(ds))[0]

    todo = set()
    for s in sorted(steps):
        if not force and step_done(s, ds, num_frames, cfg.done_fraction):
            print(f"  SKIP step {s} ({STEP_NAMES[s]}): outputs already exist; use --force to re-run")
        else:
            todo.add(s)
    if not todo:
        print(f"All requested steps are already complete for {ds.name}")
        return True

    runners = {1: shear_correct.run, 2: channel_align.run, 3: bleach_correct.run, 4: mip.run,
               5: z_select.run, 6: segment.run, 7: spline.run}
    for s in sorted(todo):
        print(f"\n--- Step {s}: {STEP_NAMES[s]} ---", flush=True)
        runners[s](ds, cfg, force=force, n_jobs=n_jobs)
    print(f"\nFinished stage1: {ds.name}")
    return True
