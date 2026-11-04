"""Stage 2 orchestrator: steps 8 (orient) -> 9 (warp) -> 10 (fixed frame) -> 11 (elastix register).

Prerequisites: stage 1 outputs (``spline.json``, ``dilated.tif``, ``bleach_corrected/``) and the manual
nose annotation ``orient_nose.csv`` (``notebooks/annotate_nose.ipynb``). Warp and registration count
as done when >= ``cfg.done_fraction`` (95 %) of the bleach-corrected volumes have outputs (some
volumes legitimately fail). Step 8 always re-runs; step 10 keeps an existing / pinned fixed frame.

For whole recordings, step 11 is faster as a Slurm array over volume chunks: run
``g5ht stage2 --steps 8 9 10`` then ``g5ht slurm register``.
"""
from __future__ import annotations

import os

from ..common.datasets import Dataset
from ..common.tifs import tif_indices
from ..config import PipelineConfig, load_config
from . import orient, register, select_fixed, warp

STEPS = (8, 9, 10, 11)
STAGE1_REQUIRED = {"spline.json": "Step 7 (spline)", "dilated.tif": "Step 7 (spline)",
                   "bleach_corrected": "Step 3 (bleach correction)"}


def check_stage1(ds: Dataset) -> list[str]:
    """Missing stage-1 outputs (empty = ready)."""
    return [f"{n} ({step})" for n, step in STAGE1_REQUIRED.items() if not ds.exists(n)]


def progress(ds: Dataset, done_fraction=0.95):
    """``(warp_complete, registration_complete)`` relative to the number of bleach-corrected volumes."""
    bleach = ds.path("bleach_corrected")
    if not os.path.isdir(bleach):
        return False, False
    n = len(tif_indices(bleach)) or len(os.listdir(bleach))
    n_w, n_r = len(tif_indices(ds.path("warped"))), len(tif_indices(ds.path("registered_elastix")))
    return (n > 0 and n_w >= done_fraction * n), (n > 0 and n_r >= done_fraction * n)


def status(ds: Dataset, cfg: PipelineConfig | None = None) -> str:
    """One-line readiness summary used by ``--dry-run``-style listings."""
    if not os.path.exists(ds.nd2):
        return "NOT FOUND"
    parts = []
    if check_stage1(ds):
        parts.append("STAGE1 INCOMPLETE")
    if not ds.exists("orient_nose.csv"):
        parts.append("NO NOSE CSV")
    w, r = progress(ds, (cfg or PipelineConfig()).done_fraction)
    if w and r:
        parts.append("ALREADY DONE")
    return ", ".join(parts) or "READY"


def run(ds: Dataset, steps=None, force=False, cfg: PipelineConfig | None = None) -> bool:
    """Run stage 2 on one dataset. Returns False if skipped for missing prerequisites."""
    cfg = cfg or load_config(ds)
    steps = set(steps or STEPS)
    print(f"Stage 2 {ds.name}: steps {sorted(steps)}, force={force}, reg preset {cfg.reg_preset!r}")
    if not os.path.exists(ds.nd2):
        print(f"  SKIP: nd2 not found: {ds.nd2}")
        return False
    warp_done, reg_done = progress(ds, cfg.done_fraction)
    if not force and warp_done and reg_done:
        print("  SKIP: already processed (warp and registration complete)")
        return True
    missing = check_stage1(ds)
    if missing:
        print("  SKIP: stage 1 incomplete; missing: " + ", ".join(missing))
        return False
    if not ds.exists("orient_nose.csv"):
        print(f"  SKIP: {ds.path('orient_nose.csv')} not found; annotate the nose first (notebooks/annotate_nose.ipynb)")
        return False

    if 8 in steps:  # cheap; always re-run so a changed annotation takes effect
        print("\n--- Step 8: Orient ---")
        orient.run(ds, cfg)
    if 9 in steps and (not warp_done or force):
        print("\n--- Step 9: Warp ---")
        warp.run(ds, cfg, force=force)
    if 10 in steps:
        print("\n--- Step 10: Select fixed frame ---")
        select_fixed.run(ds, cfg, force=force)
    if 11 in steps and (not reg_done or force):
        print("\n--- Step 11: Register ---")
        register.run(ds, cfg, force=force)
    print(f"\nFinished stage 2: {ds.name}")
    return True
