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


def run(target, stages=None, overrides=None, reg_type=None, tag=None, force: bool = False,
        n_jobs: Optional[int] = None, figures: Optional[bool] = True, save_params: bool = False, qc_checks: bool = True):
    """Preprocess one dataset (``g5ht preprocess``).

    Args:
        target: Dataset, nd2 path or dataset OUT_DIR.
        stages: subset of ('extract', 'signal'); default both.
        overrides: parameter overrides: a dict, or a list of 'key=value' strings (``--set``).
        reg_type: registered zarr basename (default PreprocParams.reg_type = registered_finetuned).
        tag: output folder suffix preprocess_<tag>/ (sets env G5HT_TAG for this process).
        force: re-run extract even if the cache is current.
        n_jobs: worker threads (default: $SLURM_CPUS_PER_TASK or min(8, cpus)).
        figures: write QC figures/report (None = params.save_figures).
        save_params: persist the overrides into <OUT_DIR>/preprocess/params.json.
        qc_checks: print the QC checks of the stage-B result.

    Returns:
        stage-B result namespace, or None if only extract ran.
    """
    from .params import parse_overrides, save_dataset_params

    if tag:
        os.environ['G5HT_TAG'] = tag
    out_dir = io.out_dir_from(target)
    if overrides is None or isinstance(overrides, (list, tuple)):
        overrides = parse_overrides(list(overrides or []))
    else:
        overrides = dict(overrides)
    if reg_type:
        overrides['reg_type'] = reg_type
    n_jobs = n_jobs or default_jobs()
    move_legacy_output(out_dir)
    p = resolve_params(out_dir, overrides)
    if save_params and overrides:
        print(f'[pipeline] saved parameters -> {save_dataset_params(out_dir, p)}')
    stages = list(stages or ('extract', 'signal'))
    if 'extract' in stages:
        _, attrs = io.open_source(out_dir, p.reg_type)
        if force or not cache_is_current(out_dir, p, attrs):
            run_extract(out_dir, p, n_jobs=n_jobs)
        else:
            print('[pipeline] extract cache is current (use --force to rebuild)')
    res = None
    if 'signal' in stages:
        if 'extract' not in stages:
            from .extract import _has_gaps
            _, attrs = io.open_source(out_dir, p.reg_type)
            E = io.load_extract(out_dir)
            if E is not None and not E.has('volume_dropped') and _has_gaps(attrs.get('frame_indices')):
                raise SystemExit(f'[pipeline] {out_dir}: the extract cache predates the acquisition-volume grid and '
                                 'this recording has dropped volumes (behaviour / encounter would be misaligned). '
                                 'Re-run with the extract stage (drop --stages signal).')
        res = run_signal(out_dir, p, n_jobs=n_jobs, figures=figures)
        if qc_checks:
            from .qc import qc_checks as _checks
            for st, m in _checks(res):
                print(f'  [{st}] {m}')
    print(f'[pipeline] PASS -> {io.preprocess_dir(out_dir)}')
    return res
