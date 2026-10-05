"""Optional dataset context: NIR behavior (pumping, speed) and the confocal clock.

Everything here degrades gracefully: datasets without NIR/sync files still preprocess, with
``t_s = frame / fps`` and imaging-only encounter inference.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

_ANALYSIS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_DIR = os.path.dirname(_ANALYSIS_DIR)
for _p in (_ANALYSIS_DIR, _REPO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_behavior_safe(out_dir: str, verbose: bool = True):
    """nir.aggregate.load_behavior for this dataset, or None if files are missing/broken."""
    nir = os.path.join(out_dir, 'nir')
    rez, sync = os.path.join(nir, 'nir_rez.h5'), os.path.join(nir, 'sync_results.h5')
    if not (os.path.exists(rez) and os.path.exists(sync)):
        if verbose:
            print(f'[context] no NIR behavior in {nir} (encounter inference uses imaging only)')
        return None
    try:
        from nir.aggregate import load_behavior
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
    """Confocal-clock pumping rate and speed for encounter inference (None if unavailable)."""
    out = {'pumping': None, 'speed': None}
    if behavior is None:
        return out

    def fit(x):
        if x is None:
            return None
        x = np.asarray(x, float).ravel()
        return np.concatenate([x, np.full(max(0, T - x.size), np.nan)])[:T]

    out['pumping'] = fit(getattr(behavior, 'pumping_rate_confocal', None))
    sp = behavior.metrics_confocal.get('speed') if getattr(behavior, 'metrics_confocal', None) else None
    if sp is None and getattr(behavior, 'velocity_confocal', None) is not None:
        sp = np.abs(np.asarray(behavior.velocity_confocal, float))
    out['speed'] = fit(sp)
    return out


def git_rev() -> str:
    try:
        return subprocess.check_output(['git', '-C', _REPO_DIR, 'describe', '--always', '--dirty'],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return 'unknown'
