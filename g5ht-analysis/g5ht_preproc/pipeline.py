"""Orchestration: run stage A (extract) and/or stage B (signal) for one dataset."""
from __future__ import annotations

import os
import shutil
from typing import Iterable, Optional

import zarr

from . import io
from .extract import cache_is_current, run_extract
from .params import resolve_params
from .signal import run_signal


def default_jobs() -> int:
    return int(os.environ.get('SLURM_CPUS_PER_TASK') or min(8, os.cpu_count() or 1))


def move_legacy_output(out_dir: str) -> Optional[str]:
    """Move a schema-v1 ``preprocess/`` folder to ``preprocess_legacy/`` (never deletes)."""
    pre = io.preprocess_dir(out_dir)
    old = os.path.join(pre, 'preprocessed.zarr')
    if not os.path.exists(old):
        return None
    try:
        v = int(zarr.open_group(old, mode='r').attrs.get('schema_version', 1))
    except Exception:  # noqa: BLE001
        v = 1
    if v >= 2:
        return None
    dest = os.path.join(out_dir, 'preprocess_legacy')
    if os.path.exists(dest):
        dest = dest + '_' + str(int(os.path.getmtime(old)))
    keep = [f for f in ('params.json', 'annotations.json') if os.path.exists(os.path.join(pre, f))]
    os.rename(pre, dest)
    os.makedirs(pre, exist_ok=True)
    for f in keep:
        shutil.move(os.path.join(dest, f), os.path.join(pre, f))
    print(f'[pipeline] moved legacy (v1) preprocess/ -> {dest}')
    return dest


def run(target: str, stages: Iterable[str] = ('extract', 'signal'), overrides: Optional[dict] = None,
        n_jobs: Optional[int] = None, force: bool = False, figures: Optional[bool] = None):
    """Preprocess one dataset.

    Args:
        target: nd2 path or dataset OUT_DIR.
        stages: subset of ('extract', 'signal').
        overrides: parameter overrides (applied on top of preprocess/params.json).
        n_jobs: worker threads (default: $SLURM_CPUS_PER_TASK or min(8, cpus)).
        force: re-run extract even if the cache is current.
        figures: override params.save_figures.

    Returns:
        stage-B result namespace, or None if only extract ran.
    """
    out_dir = io.out_dir_from(target)
    n_jobs = n_jobs or default_jobs()
    move_legacy_output(out_dir)
    p = resolve_params(out_dir, overrides)
    stages = list(stages)
    if 'extract' in stages:
        _, attrs = io.open_source(out_dir, p.reg_type)
        if force or not cache_is_current(out_dir, p, attrs):
            run_extract(out_dir, p, n_jobs=n_jobs)
        else:
            print('[pipeline] extract cache is current (use --force to rebuild)')
    res = None
    if 'signal' in stages:
        res = run_signal(out_dir, p, n_jobs=n_jobs, figures=figures)
    return res
