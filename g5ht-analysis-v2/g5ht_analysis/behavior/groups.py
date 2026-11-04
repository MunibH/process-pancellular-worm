"""Genotype-group comparisons of ROI dR/R0 traces, and signal / velocity / P(reversal) against the distance to food.

Ported from the pre-``preprocessed.zarr`` notebooks ``g5ht-pipeline/roi_quantify.ipynb`` (encounter-aligned group
mean ± 95 % CI on a common grid, with ``max_gap`` blanking of bad-frame blocks), ``ROI_signal_time_dist.ipynb``
(ΔR/R0, velocity and reversal probability binned by the distance to the food) and ``zmip_roi_ts.ipynb`` cell 12
(EWM smoothing + exponential bleach fit of the group mean; its hand-set fit parameter is NOT reproduced). The
hand-tuned per-group shifts / scalings of those notebooks (``GROUP_ADJUST``, ``- sub``, ``/ 3``) are not reproduced
either: everything here is the raw normalised data.

The faithful reproduction of the ROI_signal_time_dist approach plots (its own dataset list and csv-based ΔR/R0 for
the signal; the registry sensor worms, NIR only, for velocity / P(reversal); plus pumping) is ``approach.py``; the
distance figures here are the genotype-group version on the preprocessed.zarr signal.

Inputs per dataset: ``preprocess/preprocessed.zarr`` (``dRR0_filtered`` via ``access.roi_traces`` on the labelme
ROIs of ``roi.tif``; ``t_s``, encounter, ``beh_velocity``, ``beh_reversal``), and for the distance analysis the NIR
world positions (``nir/nir_rez.h5`` v2 ``locomotion/pos_nose_mm`` put on the volume clock by
``g5ht_processing.nir.aggregate.load_behavior``; the food = the nose position at the encounter).

    from g5ht_analysis.behavior import groups as gp
    recs = gp.load_group_traces(gp.datasets_by_group(), roi='nerve_ring')     # cached per dataset
    gp.fig_group_traces(recs); gp.fig_group_heatmaps(recs)
    dist = gp.load_distance(recs); gp.fig_vs_distance(dist)
"""
from __future__ import annotations

import os
import re
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..common.paths import cache_dir

# ----------------------------------------------------------------------------- groups
GROUP_ORDER = ('IS-WT', 'IS-ADF-TeTx', 'IS-NSM-TeTx', 'EX-WT', 'EX-NSM-TeTx', 'EX-mod5', 'GFP-control', 'other')
GROUP_COLORS = {'IS-WT': '#1b7837', 'IS-ADF-TeTx': '#e08214', 'IS-NSM-TeTx': '#d7191c', 'EX-WT': '#5aae61',
                'EX-NSM-TeTx': '#fdb863', 'EX-mod5': '#2c7bb6', 'GFP-control': '#762a83', 'other': '0.5'}
ROI_COLORS = {'procorpus': '#F94144', 'metacorpus': '#FF9129', 'isthmus': '#F3BD3E', 'terminal_bulb': '#FFD981',
              'nerve_ring': '#90BE6D', 'ventral_nerve_cord': '#43AA8B', 'dorsal_nerve_cord': '#000000'}
GRID_DT = 0.533            # common-grid step (s), ~ one volume interval
CACHE = 'groups'


def genotype_group(name_or_path: str) -> str:
    """Genotype / condition group from the dataset name (``strain-...``)."""
    s = os.path.basename(str(name_or_path)).lower()
    m = re.search(r'strain-([^_]+)', s)
    strain = m.group(1) if m else s
    if 'gfprfp' in strain:
        return 'GFP-control'
    if 'mod5' in strain or 'mod-5' in strain:
        return 'EX-mod5'
    nsm = 'nsm' in strain
    adf = 'adf' in strain
    if strain.startswith('isg5ht'):
        return 'IS-NSM-TeTx' if nsm else 'IS-ADF-TeTx' if adf else 'IS-WT'
    if strain.startswith('exg5ht'):
        return 'EX-NSM-TeTx' if nsm else 'EX-WT'
    return 'other'


def datasets_by_group(nd2_paths=None, section: str = 'PREPROCESS') -> Dict[str, list]:
    """{group: [nd2, ...]} from an explicit list or a datasets.txt section (``g5ht-processing/datasets.txt``)."""
    if nd2_paths is None:
        from g5ht_processing.common.datasets import parse_datasets
        from g5ht_processing.common.paths import DATASETS_TXT

        nd2_paths = parse_datasets(DATASETS_TXT, section)
    out: Dict[str, list] = {}
    for p in nd2_paths:
        out.setdefault(genotype_group(p), []).append(p)
    return {g: out[g] for g in GROUP_ORDER if g in out} | {g: v for g, v in out.items() if g not in GROUP_ORDER}


def short_name(nd2_path: str) -> str:
    return os.path.basename(nd2_path).replace('.nd2', '').replace('date-', '')


# ----------------------------------------------------------------------------- per-dataset records
def _cache_path(nd2_path: str, roi: str) -> str:
    return os.path.join(cache_dir(CACHE), f'{short_name(nd2_path)}__{roi}.npz')


def load_record(nd2_path: str, roi: str = 'nerve_ring', force: bool = False) -> Optional[dict]:
    """One dataset: ROI ΔR/R0 trace, time, encounter, velocity, reversal, nose position (mm) per volume.
    Cached in ``cache/groups/``. None when the preprocessed output or the ROI is missing."""
    f = _cache_path(nd2_path, roi)
    if os.path.exists(f) and not force:
        z = np.load(f, allow_pickle=False)
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    from g5ht_processing.common.datasets import Dataset
    from g5ht_processing.preproc import access
    from g5ht_processing.preproc.io import load_preprocessed

    ds = Dataset(nd2_path)
    try:
        pp = load_preprocessed(ds)
    except (FileNotFoundError, ValueError) as e:
        print(f'[groups] skip {short_name(nd2_path)}: {e}')
        return None
    shape = tuple(np.asarray(pp.valid_mask).shape)
    bin_hw = int(pp.meta.get('bin_hw', 3))
    masks, _, names = access.roi_masks(ds.dir, shape, bin_hw)
    if roi not in masks:
        print(f'[groups] skip {short_name(nd2_path)}: no ROI {roi!r} (has {names})')
        return None
    tr = access.roi_traces(pp, {roi: masks[roi]}, 'dRR0_filtered')
    t_s = np.asarray(pp.t_s, float)
    enc = pp.encounter_frame
    rec = dict(name=short_name(nd2_path), nd2=nd2_path, group=genotype_group(nd2_path), roi=roi, t_s=t_s,
               dR=tr[roi].to_numpy(float), frame_ok=np.asarray(pp.frame_ok, bool),
               encounter_row=-1 if enc is None else int(enc),
               encounter_time=np.nan if enc is None else float(t_s[int(enc)]),
               velocity=np.asarray(pp.beh_velocity, float) if pp.has('beh_velocity') else np.full(t_s.size, np.nan),
               reversal=np.asarray(pp.beh_reversal, float) if pp.has('beh_reversal') else np.full(t_s.size, np.nan),
               nose_mm=_nose_positions(ds, t_s.size))
    np.savez_compressed(f, **rec)
    return rec


def _nose_positions(ds, T: int) -> np.ndarray:
    """(T, 2) nose world position (mm) per volume from the NIR behaviour (NaN when NIR is missing)."""
    nir = ds.nir_dir
    rez, sync = os.path.join(nir, 'nir_rez.h5'), os.path.join(nir, 'sync_results.h5')
    out = np.full((T, 2), np.nan)
    if not (os.path.exists(rez) and os.path.exists(sync)):
        return out
    try:
        from g5ht_processing.nir.aggregate import load_behavior

        beh = load_behavior(rez, sync, os.path.join(nir, 'nir_params.json'), load_per_frame=False)
        pos = np.asarray(beh.positions_confocal['nose'], float)
    except Exception as e:  # noqa: BLE001
        print(f'[groups] no NIR positions for {ds.name}: {type(e).__name__}: {e}')
        return out
    n = min(T, len(pos))
    out[:n] = pos[:n]
    return out


def load_group_traces(groups: Dict[str, list], roi: str = 'nerve_ring', force: bool = False) -> Dict[str, dict]:
    """{dataset name: record} for every dataset of every group (datasets without output / ROI are skipped)."""
    recs = {}
    for g, paths in groups.items():
        for p in paths:
            r = load_record(p, roi, force)
            if r is not None:
                recs[r['name']] = r
    return recs


# ----------------------------------------------------------------------------- encounter alignment
def resample_to_grid(t_rel: np.ndarray, y: np.ndarray, grid: np.ndarray, max_gap: float) -> np.ndarray:
    """Linearly resample (t_rel, y) onto ``grid``; NaN outside the data's time range and inside any gap between
    valid samples larger than ``max_gap`` (bad-frame blocks are not interpolated across)."""
    valid = np.isfinite(t_rel) & np.isfinite(y)
    out = np.full(grid.shape, np.nan)
    if valid.sum() < 2:
        return out
    tv, yv = t_rel[valid], y[valid]
    order = np.argsort(tv)
    tv, yv = tv[order], yv[order]
    inside = (grid >= tv[0]) & (grid <= tv[-1])
    out[inside] = np.interp(grid[inside], tv, yv)
    idx = np.clip(np.searchsorted(tv, grid), 1, len(tv) - 1)
    out[(tv[idx] - tv[idx - 1]) > max_gap] = np.nan
    return out


def mean_ci(arr: np.ndarray, level: float = 0.95):
    """Per-column mean, SEM, t-based half-width CI and count over the finite rows."""
    import scipy.stats as st

    n = np.sum(np.isfinite(arr), axis=0)
    with np.errstate(invalid='ignore'):
        mean = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0, ddof=1)
    sem = sd / np.sqrt(np.where(n > 0, n, np.nan))
    tcrit = np.where(n > 1, st.t.ppf(0.5 + level / 2, np.maximum(n - 1, 1)), np.nan)
    return mean, sem, tcrit * sem, n


def align_groups(recs: Dict[str, dict], window_pre: float = 45.0, window_post: float = 100.0,
                 grid_dt: float = GRID_DT, max_gap: Optional[float] = None, key: str = 'dR'):
    """(grid, {group: (n_datasets, n_grid) array}) of ``key`` aligned to the encounter (t = 0); datasets without an
    encounter are skipped."""
    max_gap = 5 * grid_dt if max_gap is None else max_gap
    grid = np.arange(-window_pre, window_post + grid_dt, grid_dt)
    out: Dict[str, list] = {}
    for r in recs.values():
        if not np.isfinite(r['encounter_time']):
            print(f"[groups] skipping (no encounter): {r['name']}")
            continue
        out.setdefault(r['group'], []).append(resample_to_grid(r['t_s'] - r['encounter_time'], r[key], grid, max_gap))
    return grid, {g: np.vstack(v) for g, v in out.items()}


def smooth_and_debleach(grid: np.ndarray, mean: np.ndarray, ewm_span: int = 15, n_base: int = 20):
    """zmip_roi_ts cell 12 on a group mean: EWM smoothing, pre-encounter baseline removal, and a mono-exponential
    bleach trend fitted to the post-encounter part and subtracted (continuous at t = 0). Returns (trace, popt)."""
    from scipy.optimize import curve_fit

    y = pd.Series(mean).ewm(span=ewm_span, adjust=False).mean().to_numpy()
    y = y - np.nanmean(y[:n_base])
    post = grid >= 0
    popt = None
    if post.any() and np.isfinite(y[post]).sum() > 5:
        tp, yp = grid[post], y[post]
        ok = np.isfinite(yp)

        def exp_decay(t, a, b, c):
            return a * np.exp(-b * t) + c

        try:
            p0 = [yp[ok][0] - yp[ok][-1], 0.01, yp[ok][-1]]
            popt, _ = curve_fit(exp_decay, tp[ok], yp[ok], p0=p0, maxfev=5000)
            trend = exp_decay(tp, *popt)
            y[post] = yp - (trend - trend[0])
        except RuntimeError:
            popt = None
    return y, popt


# ----------------------------------------------------------------------------- distance to food
def distance_to_food(nose_mm: np.ndarray, encounter_row: int, half_window: int = 2) -> np.ndarray:
    """Distance (mm) of the nose to its position at the encounter (nan-mean over ± ``half_window`` volumes)."""
    lo, hi = max(0, encounter_row - half_window), encounter_row + half_window + 1
    food = np.nanmean(nose_mm[lo:hi], axis=0)
    return np.linalg.norm(nose_mm - food, axis=1)


def load_distance(recs: Dict[str, dict]) -> Dict[str, dict]:
    """Add ``dist`` (mm) to every record with NIR positions and an encounter; records without are dropped.
    Records without ``beh_reversal`` (all-NaN ``reversal``) get reversal = velocity < 0 (the
    ROI_signal_time_dist definition, ``approach.reversal_mask``)."""
    from .approach import reversal_mask

    out = {}
    for n, r in recs.items():
        if r['encounter_row'] < 0 or not np.isfinite(r['nose_mm']).any():
            continue
        rev = r['reversal']
        if not np.isfinite(rev).any() and np.isfinite(r['velocity']).any():
            rev = reversal_mask(r['velocity'])
        out[n] = dict(r, dist=distance_to_food(r['nose_mm'], r['encounter_row']), reversal=rev)
    return out


def bin_by_distance(rec: dict, key: str, edges: np.ndarray, pre_only: bool = True) -> np.ndarray:
    """Per-bin mean of ``rec[key]`` over valid (pre-encounter) volumes."""
    y = np.asarray(rec[key], float)
    keep = np.isfinite(rec['dist']) & np.isfinite(y)
    if pre_only:
        keep &= np.arange(y.size) <= rec['encounter_row']
    idx = np.digitize(rec['dist'][keep], edges) - 1
    yy = y[keep]
    row = np.full(len(edges) - 1, np.nan)
    for i in np.unique(idx[(idx >= 0) & (idx < len(row))]):
        row[i] = np.mean(yy[idx == i])
    return row


def distance_table(dist: Dict[str, dict], dist_bin: float = 0.1, dist_max: float = 4.25, keys=('dR', 'velocity', 'reversal')):
    """(centres, {key: {group: (n_datasets, n_bins)}}): each dataset averaged within distance bins first."""
    edges = np.arange(0, dist_max + dist_bin, dist_bin)
    centres = 0.5 * (edges[1:] + edges[:-1])
    out = {k: {} for k in keys}
    for r in dist.values():
        for k in keys:
            out[k].setdefault(r['group'], []).append(bin_by_distance(r, k, edges))
    return centres, {k: {g: np.vstack(v) for g, v in d.items()} for k, d in out.items()}


def summary_table(recs: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for r in recs.values():
        pre = slice(0, max(r['encounter_row'], 0) + 1)
        rows.append(dict(name=r['name'], group=r['group'], volumes=r['t_s'].size, encounter_s=r['encounter_time'],
                         bad_frames=float(np.mean(~r['frame_ok'])), nir=bool(np.isfinite(r['nose_mm']).any()),
                         pre_reversal_frac=float(np.nanmean(r['reversal'][pre])) if np.isfinite(r['reversal']).any() else np.nan))
    return pd.DataFrame(rows).set_index('name')


# ----------------------------------------------------------------------------- figures
def _color(group: str) -> str:
    return GROUP_COLORS.get(group, '0.5')


def fig_individual_traces(recs: Dict[str, dict], ncols: int = 2):
    """Every dataset's ROI ΔR/R0 trace with its encounter (roi_quantify cell 7)."""
    import matplotlib.pyplot as plt

    names = list(recs)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 2.4 * nrows), squeeze=False)
    for ax, n in zip(axes.flat, names):
        r = recs[n]
        ax.plot(r['t_s'], r['dR'], color=_color(r['group']), lw=1)
        if np.isfinite(r['encounter_time']):
            ax.axvline(r['encounter_time'], ls='--', color='gray', lw=1)
        ax.axhline(0, ls=':', color='k', lw=0.8, zorder=0)
        ax.set_title(f"[{r['group']}] {n}", fontsize=8)
        ax.set_xlabel('time (s)')
        ax.set_ylabel('ΔR/R0')
    for ax in axes.flat[len(names):]:
        ax.axis('off')
    fig.tight_layout()
    return fig


def fig_group_traces(recs: Dict[str, dict], window_pre: float = 45.0, window_post: float = 100.0, plot_ci: bool = True,
                     debleach: bool = False, figsize=(7, 3.5)):
    """Encounter-aligned group mean (± 95 % t CI) of the ROI ΔR/R0 on a common grid (roi_quantify cell 9;
    ``debleach`` applies the EWM + exponential-trend treatment of zmip_roi_ts cell 12 to each group mean)."""
    import matplotlib.pyplot as plt

    grid, G = align_groups(recs, window_pre, window_post)
    fig, ax = plt.subplots(figsize=figsize)
    for g, arr in G.items():
        mean, sem, ci, n = mean_ci(arr)
        if debleach:
            mean, _ = smooth_and_debleach(grid, mean)
        ax.plot(grid, mean, color=_color(g), lw=2.5, label=f'{g} (n={arr.shape[0]})')
        if plot_ci and not debleach:
            ax.fill_between(grid, mean - ci, mean + ci, color=_color(g), alpha=0.2, lw=0)
    yl = ax.get_ylim()
    ax.fill_betweenx(yl, -2, 2, color='gray', alpha=0.4, lw=0)
    ax.set_ylim(yl)
    ax.axhline(0, ls='--', color='k', lw=0.8, zorder=0)
    ax.set_xlim(-window_pre, window_post)
    ax.set_xlabel('time from encounter (s)')
    ax.set_ylabel('ΔR/R0')
    roi = next(iter(recs.values()))['roi'] if recs else ''
    ax.set_title(roi.replace('_', ' ') + (' (EWM + bleach trend removed)' if debleach else ''), fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def fig_group_heatmaps(recs: Dict[str, dict], window_pre: float = 100.0, window_post: float = 300.0, sort_s=(0.0, 10.0)):
    """One heatmap per group, datasets sorted by their mean response in ``sort_s`` after the encounter
    (roi_quantify cell 10)."""
    import matplotlib.pyplot as plt

    grid, G = align_groups(recs, window_pre, window_post)
    fig, axes = plt.subplots(len(G), 1, figsize=(8, 3.2 * max(len(G), 1)), squeeze=False)
    for ax, (g, arr) in zip(axes[:, 0], G.items()):
        win = (grid >= sort_s[0]) & (grid <= sort_s[1])
        with np.errstate(all='ignore'):
            order = np.argsort(np.nanmean(arr[:, win], axis=1))
        im = ax.imshow(arr[order], aspect='auto', cmap='magma', extent=[-window_pre, window_post, 0, arr.shape[0]],
                       origin='lower', interpolation='none')
        ax.axvline(0, ls='--', color='white', lw=1)
        ax.set_title(f'{g}: individual traces (sorted by {sort_s[0]:g}–{sort_s[1]:g} s response)', fontsize=9)
        ax.set_ylabel('dataset')
        fig.colorbar(im, ax=ax, label='ΔR/R0')
    axes[-1, 0].set_xlabel('time from encounter (s)')
    fig.tight_layout()
    return fig


def fig_distance_individual(dist: Dict[str, dict], ncols: int = 2):
    """Per dataset: ΔR/R0 against the distance to food during the approach, coloured by time to encounter
    (ROI_signal_time_dist cell 18)."""
    import matplotlib.pyplot as plt

    names = list(dist)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 2.8 * nrows), squeeze=False)
    for ax, n in zip(axes.flat, names):
        r = dist[n]
        keep = (np.arange(r['dR'].size) <= r['encounter_row']) & np.isfinite(r['dist']) & np.isfinite(r['dR'])
        x, y, t_rel = r['dist'][keep], r['dR'][keep], (r['t_s'] - r['encounter_time'])[keep]
        ax.plot(x, y, color=_color(r['group']), lw=1, alpha=0.6, zorder=1)
        sc = ax.scatter(x, y, c=t_rel, cmap='viridis', s=6, zorder=2)
        ax.axhline(0, ls=':', color='k', lw=0.8, zorder=0)
        ax.invert_xaxis()
        ax.set_title(f"[{r['group']}] {n}", fontsize=8)
        ax.set_xlabel('distance to food (mm)')
        ax.set_ylabel('ΔR/R0')
        fig.colorbar(sc, ax=ax, label='t − encounter (s)')
    for ax in axes.flat[len(names):]:
        ax.axis('off')
    fig.tight_layout()
    return fig


def fig_vs_distance(dist: Dict[str, dict], dist_bin: float = 0.1, dist_max: float = 4.25,
                    keys=(('dR', 'ΔR/R0'), ('velocity', 'velocity (mm/s)'), ('reversal', 'P(reversal)')), figsize=(7, 8)):
    """Group mean ± SEM of ΔR/R0, signed velocity and reversal probability in distance bins during the approach
    (each dataset averaged within bins first, so long dwell times do not dominate; ROI_signal_time_dist cells 19–20).
    The x axis is inverted so the approach reads left to right."""
    import matplotlib.pyplot as plt

    centres, tab = distance_table(dist, dist_bin, dist_max, keys=[k for k, _ in keys])
    fig, axes = plt.subplots(len(keys), 1, figsize=figsize, sharex=True)
    for ax, (key, ylabel) in zip(np.atleast_1d(axes), keys):
        for g, arr in tab[key].items():
            mean, sem, _, _ = mean_ci(arr)
            ax.plot(centres, mean, color=_color(g), lw=2.5, label=f'{g} (n={arr.shape[0]})')
            ax.fill_between(centres, mean - sem, mean + sem, color=_color(g), alpha=0.25, lw=0)
        ax.axhline(0, ls='--', color='k', lw=0.8, zorder=0)
        ax.set_ylabel(ylabel)
        if key == 'reversal':
            ax.set_ylim(bottom=0)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9)
    np.atleast_1d(axes)[0].set_title('pre-encounter approach (mean ± SEM over datasets)', fontsize=11)
    np.atleast_1d(axes)[-1].set_xlim(dist_max, 0)
    np.atleast_1d(axes)[-1].set_xlabel('distance to food (mm)')
    fig.tight_layout()
    return fig
