"""Thin driver for WHOLISTIC fine-tuning, which lives in its own checkout and uv env (GPU, cupy, zarr 2).

Nothing of the WHOLISTIC library is copied here. ``run`` executes
``uv run --no-sync python wholistic_g5ht.py --dataset <dir> --preset <preset> --gpu <id> ...``
inside ``WHOLISTIC_DIR`` (``$WHOLISTIC_DIR`` or ``<repo>/wholistic_registration``). Reads
``<dataset>/registered_elastix/``, ``fixed_*.tif``, ``fixed_mask_*.tif``; writes
``<dataset>/registered_finetuned/``.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

from .common.datasets import Dataset
from .common.imaging import VOXEL_SIZE_XYZ_UM
from .common.paths import REG_EVAL_DIR, WHOLISTIC_DIR

PRESETS = ("auto", "recommended", "warped-mask", "legacy")


def check_env(strict=True) -> bool:
    """True if the WHOLISTIC checkout and its venv (with CuPy) exist."""
    script = WHOLISTIC_DIR / "wholistic_g5ht.py"
    ok = script.exists() and bool(glob.glob(str(WHOLISTIC_DIR / ".venv/lib/python*/site-packages/cupy")))
    if not ok:
        msg = (f"WHOLISTIC env not ready at {WHOLISTIC_DIR}: need wholistic_g5ht.py and a .venv with CuPy.\n"
               f"    cd {WHOLISTIC_DIR} && uv sync --frozen   (then test on a GPU node, see GUIDE.md)")
        if strict:
            raise SystemExit(msg)
        print("WARNING: " + msg, file=sys.stderr)
    return ok


def auto_status(ds: Dataset):
    """``(status, reason)`` of ``--preset auto``: 'none' (verdict: skip WHOLISTIC), 'stale', or (None, None)."""
    sel = REG_EVAL_DIR / ds.name / "selected_wholistic.json"
    if not sel.is_file():
        return None, None
    d = json.load(open(sel))
    vox = d.get("voxel_size_xyz_um")
    if vox is None or any(abs(a - b) > 1e-3 for a, b in zip(vox, VOXEL_SIZE_XYZ_UM)):
        return None, None
    el = sel.parent / "selected_preset.json"
    elastix = json.load(open(el))["best_preset"] if el.is_file() else None
    if d.get("refines") is None or d["refines"] != elastix:
        return "stale", (f"WHOLISTIC benchmarked on elastix output {d.get('refines')!r} but the elastix "
                         f"selection is {elastix!r}; re-run `g5ht benchmark`")
    if d.get("best_preset") == "none":
        return "none", d.get("reason", "no variant improves on elastix")
    return None, None


def filter_auto(nd2_paths):
    keep = []
    for p in nd2_paths:
        ds = Dataset(p)
        status, reason = auto_status(ds)
        if status == "none":
            print(f"SKIP {ds.name}: benchmark verdict is no WHOLISTIC ({reason}); use --reg-type registered_elastix downstream")
        elif status == "stale":
            print(f"SKIP {ds.name}: stale benchmark: {reason}", file=sys.stderr)
        else:
            keep.append(p)
    return keep


def command(ds: Dataset, preset="auto", gpu=0, extra=()):
    return ["uv", "run", "--no-sync", "python", str(WHOLISTIC_DIR / "wholistic_g5ht.py"),
            "--dataset", ds.dir, "--preset", preset, "--gpu", str(gpu), *extra]


def run(ds: Dataset, preset="auto", gpu=0, extra=(), dry_run=False) -> int:
    """Fine-tune one dataset. Exit code 2 from wholistic_g5ht means the preset is stale/mismatched."""
    check_env()
    cmd = command(ds, preset, gpu, extra)
    print("[wholistic] " + " ".join(cmd), flush=True)
    if dry_run:
        return 0
    env = dict(os.environ, PATH=f"{os.path.expanduser('~/.local/bin')}:{os.environ.get('PATH', '')}")
    return subprocess.call(cmd, cwd=str(WHOLISTIC_DIR), env=env)
