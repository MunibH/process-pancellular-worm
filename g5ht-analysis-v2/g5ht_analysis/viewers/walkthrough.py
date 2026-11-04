"""Exploratory use of the preprocessed data (was ``notebooks/preprocess_walkthrough.ipynb``), as functions.

Every function takes the dataset (nd2 path, output dir or ``Recording``) and returns a Figure / table; nothing is
written unless the function name says so. ``dry_run_signal`` re-runs stage B on a few planes WITHOUT writing.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from g5ht_processing.preproc import io, load_preprocessed, resolve_params
from g5ht_processing.preproc.access import aligned_time, voxel_matrix
from g5ht_processing.preproc.context import behavior_signals, load_behavior_safe
from g5ht_processing.preproc.qc import population_traces, qc_checks
from g5ht_processing.preproc.temporal import lowpass

from ..common.recording import Recording


def _pp_out(target):
    """(Preprocessed, out_dir) from an nd2 / dir / Recording."""
    if isinstance(target, Recording):
        return target.pp, target.out_dir
    out = io.out_dir_from(target)
    return load_preprocessed(target), out


def report_path(target) -> str:
    _, out = _pp_out(target)
    return os.path.join(io.qc_dir(out), 'report.html')


def checks(target) -> list:
    """``[(status, message)]`` of the QC checks on the stored output."""
    pp, _ = _pp_out(target)
    return qc_checks(pp)


def fig_population(target, speed_lp_hz: float = 0.3, figsize=(12, 3)):
    """The population mean dR/R0 with the primary (pre-encounter) and the percentile baseline, bad frames as red
    ticks, and the velocity (NIR, mm/s) on a second axis; time from the encounter (s)."""
    import matplotlib.pyplot as plt
    pp, out = _pp_out(target)
    prim, pct = population_traces(pp)
    t = aligned_time(pp)
    fig, ax1 = plt.subplots(figsize=figsize)
    ax1.plot(t, prim, label=f'primary baseline ({pp.baseline_source})')
    ax1.plot(t, pct, label='percentile baseline', alpha=0.7)
    bad = ~np.asarray(pp.frame_ok, bool)
    ax1.plot(t[bad], np.zeros(bad.sum()), 'r|', label='bad frames')
    ax1.axvline(0, c='k')
    ax1.set_xlabel('time from encounter (s)')
    ax1.set_ylabel('mean dR/R0')
    beh = load_behavior_safe(out, verbose=False)
    if beh is not None:
        ax2 = ax1.twinx()
        v = np.asarray(beh.velocity_confocal, float)
        v = lowpass(v, pp.fps, speed_lp_hz) if speed_lp_hz else v
        ax2.plot(t[: v.size], v[: t.size], color='gray', lw=1, label='velocity', alpha=0.6)
        ax2.set_ylabel('velocity (mm/s)')
        l1, n1 = ax1.get_legend_handles_labels()
        l2, n2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, n1 + n2, loc='upper right')
    else:
        ax1.legend(loc='upper right')
    fig.tight_layout()
    return fig


def voxel_behaviour_map(target, behaviour: str = 'velocity', pct: float = 80, figsize=(10, 2.5)):
    """z-mean of the per-voxel Pearson r between dRR0_filtered and a behaviour trace ('velocity' | 'speed' |
    'pumping'), over good frames; symmetric colour limits at the given percentile of |r|. Returns (fig, rmap)."""
    import matplotlib.pyplot as plt
    pp, out = _pp_out(target)
    Y, coords, w = voxel_matrix(pp)
    beh = load_behavior_safe(out, verbose=False)
    if beh is None:
        raise RuntimeError('no NIR behaviour for this dataset')
    b = {'velocity': np.asarray(beh.velocity_confocal, float),
         'speed': np.abs(np.asarray(beh.velocity_confocal, float)),
         'pumping': np.asarray(beh.pumping_rate_confocal, float) if getattr(beh, 'pumping_rate_confocal', None) is not None else None}[behaviour]
    if b is None:
        raise RuntimeError(f'{behaviour} not available')
    b = b[: Y.shape[0]]
    ok = np.asarray(pp.frame_ok, bool)[: b.size] & np.isfinite(b)
    with np.errstate(all='ignore'):
        Yz = (Y[ok] - np.nanmean(Y[ok], 0)) / np.nanstd(Y[ok], 0)
        sz = (b[ok] - b[ok].mean()) / b[ok].std()
        r = np.nanmean(Yz * sz[:, None], 0)
    rmap = np.full(pp.valid_mask.shape, np.nan)
    rmap[np.asarray(pp.valid_mask, bool)] = r
    img = np.nanmean(rmap, 0)
    vabs = np.nanpercentile(np.abs(img), pct)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(img, cmap='RdBu_r', vmin=-vabs, vmax=vabs)
    fig.colorbar(im, ax=ax, label='Pearson r')
    ax.set_title(f'r(voxel dR/R0, {behaviour}), mean over z')
    return fig, rmap


def zmip_sorted(target, lp_hz: float = 0.1, n: int = 3000, sort_lp_hz: float = 10.0, figsize=(13, 5)):
    """The z-MIP pixels as rows sorted by their maximum dR/R0 (low-passed at ``lp_hz``), the ``n`` smallest shown:
    a quick look at how many pixels carry a response. Returns (fig, order)."""
    import matplotlib.pyplot as plt
    pp, _ = _pp_out(target)
    with np.errstate(all='ignore'):
        Y = np.nanmax(np.asarray(pp.dRR0_filtered), 1)
    Y = Y.reshape(Y.shape[0], -1)
    Y = lowpass(Y, pp.fps, lp_hz)
    order = np.argsort(np.nanmax(Y, 0))
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(lowpass(Y[:, order[:n]], pp.fps, sort_lp_hz).T, aspect='auto')
    ax.set_xlabel('volume')
    ax.set_ylabel(f'z-MIP pixel (sorted by max dR/R0, {n} lowest)')
    return fig, order


def exclusion_reasons(target) -> pd.DataFrame:
    """Why voxels were excluded (counts per reason among tissue candidates)."""
    from g5ht_processing.preproc.voxels import reason_counts
    pp, _ = _pp_out(target)
    cand = np.asarray(pp.tissue_frac) >= pp.meta['params']['min_tissue_frac']
    out = reason_counts(np.asarray(pp.exclude_reason), cand)
    return pd.Series(out, name='n_voxels').to_frame() if isinstance(out, dict) else out


def dry_run_signal(target, modes=('ratio', 'regress'), zs=(10, 20, 30), n_jobs: int = 4, figsize=(12, 3)):
    """Stage B on a few planes per correction mode, nothing written; the population traces compared. Needs the
    extract cache; takes seconds per plane on a compute node."""
    import matplotlib.pyplot as plt
    from g5ht_processing.preproc.signal import run_signal
    pp, out = _pp_out(target)
    E = io.load_extract(out)
    beh = load_behavior_safe(out, verbose=False)
    res = {}
    for mode in modes:
        p = resolve_params(out, {'correction': mode})
        res[mode] = run_signal(out, p, n_jobs=n_jobs, z_sel=list(zs), write=False, extract=E, behavior=beh, verbose=False)
    fig, ax = plt.subplots(figsize=figsize)
    for k, r in res.items():
        ax.plot(r.t_s, population_traces(r)[0], label=k)
    ax.legend()
    ax.set_xlabel('time (s)')
    ax.set_ylabel('mean dR/R0')
    ax.set_title(f'planes {list(zs)}')
    return fig, res


def annotation_state(target) -> dict:
    """The resolved encounter label and the manual bad frames (what stage B will use)."""
    from g5ht_processing.preproc import annotations as ann
    pp, out = _pp_out(target)
    return {'encounter': ann.resolve_encounter(out, pp.meta.get('encounter_suggestion')),
            'manual_bad_frames': ann.manual_bad_frames(out)}


def annotate(target, encounter: int = None, bad_frames: str = None, mode: str = 'add', note: str = ''):
    """Write an encounter label and / or bad frames (same as ``g5ht encounter set`` / the Studio), then re-run
    stage B with ``g5ht preprocess --stages signal``."""
    from g5ht_processing.preproc import annotations as ann
    pp, out = _pp_out(target)
    if encounter is not None:
        beh = load_behavior_safe(out, verbose=False)
        ann.save_encounter(out, int(encounter), t_s=np.asarray(pp.t_s), behavior=beh, note=note)
    if bad_frames is not None:
        ann.set_bad_frames(out, bad_frames, mode=mode)
    return annotation_state(target)
