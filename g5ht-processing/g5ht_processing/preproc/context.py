"""Optional dataset context: NIR behavior (pumping, speed) and the confocal clock.

Everything here degrades gracefully: datasets without NIR/sync files still preprocess, with
``t_s = frame / fps`` and imaging-only encounter inference.
"""
from __future__ import annotations

import os
import subprocess

import numpy as np

from ..common.paths import REPO_ROOT


def load_behavior_safe(out_dir: str, verbose: bool = True):
    """``g5ht_processing.nir.aggregate.load_behavior`` for this dataset, or None if files are missing/broken.

    The returned BehaviorData carries the confocal-clock traces ``velocity_confocal`` (signed, mm/s, world =
    stage - camera offset), ``speed_confocal``, ``reversal_confocal``, ``pumping_rate_confocal``, ``confocal_time``
    and ``metrics_confocal``."""
    nir = os.path.join(out_dir, 'nir')
    rez, sync = os.path.join(nir, 'nir_rez.h5'), os.path.join(nir, 'sync_results.h5')
    if not (os.path.exists(rez) and os.path.exists(sync)):
        if verbose:
            print(f'[context] no NIR behavior in {nir} (encounter inference uses imaging only)')
        return None
    try:
        from ..nir.aggregate import load_behavior
        # metrics only: skip the per-frame spline/geometry lists (the bulk of nir_rez.h5)
        return load_behavior(rez, sync, os.path.join(nir, 'nir_params.json'),
                             pumps_path=os.path.join(nir, 'pumps.csv'), load_per_frame=False)
    except Exception as e:  # noqa: BLE001
        if verbose:
            print(f'[context] failed to load behavior ({type(e).__name__}: {e}); continuing without it')
        return None


def confocal_time(behavior, T: int, fps: float) -> np.ndarray:
    """Seconds per confocal volume: from NIR sync when available (gaps -> fps-based), else frame/fps."""
    fallback = np.arange(T, dtype=float) / fps
    if behavior is None or getattr(behavior, 'confocal_time', None) is None:
        return fallback
    ct = np.asarray(behavior.confocal_time, float)
    if ct.size < T:
        ct = np.concatenate([ct, np.full(T - ct.size, np.nan)])
    ct = ct[:T]
    ok = np.isfinite(ct)
    if ok.sum() < 10:
        return fallback
    # fill unsynced volumes by linear fit of time vs index (keeps a monotone clock)
    a, b = np.polyfit(np.flatnonzero(ok), ct[ok], 1)
    ct[~ok] = a * np.flatnonzero(~ok) + b
    return ct


def behavior_signals(behavior, T: int) -> dict:
    """Confocal-clock behaviour traces, each (T,) or None: ``pumping`` (Hz), ``speed`` (mm/s, unsigned),
    ``velocity`` (mm/s, signed: > 0 forward) and ``reversal`` (fraction of NIR frames in a reversal bout).

    ``pumping`` and ``speed`` feed encounter inference; all four are stored as ``beh_*`` in preprocessed.zarr.
    """
    out = {'pumping': None, 'speed': None, 'velocity': None, 'reversal': None}
    if behavior is None:
        return out

    def fit(x):
        if x is None:
            return None
        x = np.asarray(x, float).ravel()
        return np.concatenate([x, np.full(max(0, T - x.size), np.nan)])[:T]

    out['pumping'] = fit(getattr(behavior, 'pumping_rate_confocal', None))
    metrics = getattr(behavior, 'metrics_confocal', None) or {}
    vel = getattr(behavior, 'velocity_confocal', None)
    if vel is None:
        vel = metrics.get('velocity')
    sp = getattr(behavior, 'speed_confocal', None)
    if sp is None:
        sp = metrics.get('speed')
    if sp is None and vel is not None:          # old nir_rez.h5 without a speed trace
        sp = np.abs(np.asarray(vel, float))
    rev = getattr(behavior, 'reversal_confocal', None)
    if rev is None:
        rev = metrics.get('reversal', getattr(behavior, 'reversals_confocal', None))
    out['speed'] = fit(sp)
    out['velocity'] = fit(vel)
    out['reversal'] = fit(rev)
    return out


def git_rev() -> str:
    try:
        return subprocess.check_output(['git', '-C', str(REPO_ROOT), 'describe', '--always', '--dirty'],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return 'unknown'
