"""The approach to food: ΔR/R0, velocity, P(reversal) and pumping against the distance to the food patch.

A faithful port of ``g5ht-pipeline/ROI_signal_time_dist.ipynb`` (cell numbers below). The two analyses there use
DIFFERENT data, and are kept apart here:

* **Signal** (old cells 4, 7, 8, 18, 19): the hand-picked ``SIGNAL_DATASETS`` (the old ``wt_datasets``, pooled as one
  group ``wt``). ΔR/R0 = (R − R0)/R0 of the raw ROI ratio in ``quantified_roi.csv``, R0 = mean over the
  ``metadata.json`` baseline window; encounter = metadata ``encounter_frame`` (a row of the csv).
* **Sensor NIR** (old cells 21–23): the registry SENSOR worms, NIR tracking only (every confocal volume of the sync,
  no ROI needed). Encounter = ``qc/encounter.json`` (manual) -> ``metadata.json``; the automatic suggestion is NOT
  used by default (it is off by up to 175 volumes and partly derived from a speed change). Reversal = velocity < 0.
  Pumping (``nir/pumps.csv``, where annotated) is computed on the same records.

Shared definitions (old cells 7, 14, 19, 20): world position = stage − (DLC feature − image centre)·mm_per_px (the
image moves with the stage); velocity = metacorpus central difference over ± 2 volumes projected on grinder -> nose
(> 0 forward); distance = nose to its position at the encounter (± 2 volumes); each worm is averaged within 0.1 mm
distance bins first, then worms are averaged (mean ± SEM), so long dwell times do not dominate.

The old figures contained hand edits that are not in the data: the sensor P(reversal) bins 0–1 mm were divided by 6
(rows /3 in place, then mean and SEM /2) and the velocity SEM band of the signal figure was drawn at 3 × SEM. They are
reproduced only with ``old_hand_edits=True`` (and the title then says so).

    from g5ht_analysis.behavior import approach as ap
    sig = ap.load_signal_records(); ap.fig_signal_distance_individual(sig); ap.fig_signal_vs_distance(sig)
    sensor, summary = ap.load_sensor_nir(); ap.fig_sensor_vs_distance(sensor)
    ap.fig_pumping_vs_time(sensor); ap.fig_pumping_vs_distance(sensor)
"""
from __future__ import annotations

import contextlib
import json
import os
import warnings
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .groups import mean_ci, resample_to_grid

DATA_ROOT = '/orcd/data/flavell/001/g5ht/DATA'
# old wt_datasets, verbatim (NSM-TeTx 20260220 worm008 was "still processing" and has no outputs: skipped)
SIGNAL_DATASETS = [
    f'{DATA_ROOT}/20260610/date-20260610_strain-ISg5HT_condition-starvedpatch_worm011.nd2',
    f'{DATA_ROOT}/20260617/date-20260617_strain-ISg5HT_condition-starvedpatch_worm012.nd2',
    f'{DATA_ROOT}/20260617/date-20260617_strain-ISg5HT_condition-starvedpatch_worm016.nd2',
    f'{DATA_ROOT}/20260220/date-20260220_strain-ISg5HT-NSM-TeTx_condition-starvedpatch_worm008.nd2',
    f'{DATA_ROOT}/20260701/date-20260701_strain-EXg5HT_condition-starvedpatch_worm002.nd2',
    f'{DATA_ROOT}/20260722/date-20260722_strain-EXg5HT_condition-starvedpatch_worm003.nd2',
    f'{DATA_ROOT}/20260722/date-20260722_strain-EXg5HT_condition-starvedpatch_worm006.nd2',
    f'{DATA_ROOT}/20260714/date-20260714_strain-EXg5HT-NSMT_condition_starvedpatch_worm001.nd2',
    f'{DATA_ROOT}/20260714/date-20260714_strain-EXg5HT-NSMT_condition_starvedpatch_worm002.nd2',
    f'{DATA_ROOT}/20260714/date-20260714_strain-EXg5HT-NSMT_condition_starvedpatch_worm005.nd2',
    f'{DATA_ROOT}/20260722/date-20260722_strain-EXg5HT-NSMT_condition-starvedpatch_worm002.nd2',
]
SIGNAL_GROUP = 'wt'
ROI_COLORS = {'procorpus': '#F94144', 'metacorpus': '#FF9129', 'isthmus': '#F3BD3E', 'terminal_bulb': '#FFD981',
              'nerve_ring': '#90BE6D', 'ventral_nerve_cord': '#43AA8B', 'dorsal_nerve_cord': '#000000'}
DLC_PARTS = ('nose', 'metacorpus', 'grinder')
CONFOCAL_FPS = 1 / 0.533          # volumes/s (= metadata['fps'])
GRID_DT = 0.533                   # encounter-aligned grid step (s)
DIST_BIN, DIST_MAX = 0.1, 4.25    # mm
MIN_REV_FRAMES, REV_VEL_THRESH = 1, 0.0
OLD_EDIT_NOTE = ' [old hand edits]'


# ----------------------------------------------------------------------------- style (old plot_utils)
@contextlib.contextmanager
def old_style(font_size: int = 15):
    """matplotlib defaults + font size 15 (``plot_utils.default_plt_params`` of the old notebook)."""
    import matplotlib as mpl

    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update({'font.size': font_size, 'font.family': 'sans-serif'})
        yield


def _style_axis(ax, font_size: int = 15):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=font_size)        # tick labels are drawn after old_style() exits: fix their size


def _distance_ticks(ax):
    """Whole-mm ticks, as in the old figures (the automatic tick density is decided at draw time, i.e. with the
    notebook's own smaller font, which would give 0.5 mm ticks)."""
    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))


# ----------------------------------------------------------------------------- shared definitions (old cells 7, 20)
def dataset_dir(nd2_path: str) -> str:
    return os.path.splitext(nd2_path)[0]


def short_name(nd2_path: str) -> str:
    return os.path.basename(nd2_path).replace('.nd2', '').replace('date-', '')


def _read_c2n(sync_path: str) -> list:
    import h5py

    with h5py.File(sync_path, 'r') as f:
        c2n = f['confocal_to_nir']
        return [c2n[i] for i in range(c2n.shape[0])]


def load_nir_positions(out_dir: str, volume_number: np.ndarray, confocal_to_nir: list = None) -> Optional[dict]:
    """DLC nose / metacorpus / grinder world positions (mm) per confocal volume, {part: (n, 2)}, or None without NIR.
    World = stage − (feature − image centre)·mm_per_px (``rez['locomotion/pos_*_mm']`` of old pipelines added it)."""
    import h5py

    from g5ht_processing.nir.aggregate import aggregate_to_confocal

    nir = os.path.join(out_dir, 'nir')
    rez_path, sync_path, params_path = (os.path.join(nir, f) for f in ('nir_rez.h5', 'sync_results.h5',
                                                                       'nir_params.json'))
    if not all(os.path.exists(p) for p in (rez_path, sync_path, params_path)):
        return None
    with open(params_path) as f:
        params = json.load(f)
    c2n = confocal_to_nir if confocal_to_nir is not None else _read_c2n(sync_path)
    with h5py.File(rez_path, 'r') as f:
        stage_mm = f['pos_stage_mm'][:]
        feat_px = f['pos_feature'][:, 0:2, :]          # (n_nir, [x, y], part) in pixels
    center_px = np.array([params['full_image_width'] / 2, params['full_image_height'] / 2])
    volume_number = np.asarray(volume_number, int)
    ok = volume_number < len(c2n)
    out = {}
    for i, part in enumerate(DLC_PARTS):
        world = stage_mm - (feat_px[:, :, i] - center_px) * params['mm_per_px']
        conf = aggregate_to_confocal(world, c2n)
        pos = np.full((len(volume_number), 2), np.nan)
        pos[ok] = conf[volume_number[ok]]
        out[part] = pos
    return out


def signed_velocity(pos: dict, time_sec: np.ndarray, half_window: int = 2) -> np.ndarray:
    """Metacorpus velocity (mm/s) along the grinder -> nose axis, > 0 forward; central difference over
    ± ``half_window`` volumes using the real times."""
    mc = pos['metacorpus']
    facing = pos['nose'] - pos['grinder']
    with np.errstate(invalid='ignore', divide='ignore'):
        facing = facing / np.linalg.norm(facing, axis=1, keepdims=True)
        k = half_window
        vel = np.full(len(time_sec), np.nan)
        dxy = (mc[2 * k:] - mc[:-2 * k]) / (time_sec[2 * k:] - time_sec[:-2 * k])[:, None]
        vel[k:-k] = np.einsum('ij,ij->i', dxy, facing[k:-k])
    return vel


def distance_to_food(pos: np.ndarray, encounter_row: int, half_window: int = 2) -> np.ndarray:
    """Distance (mm) to the position at the encounter (nan-mean over ± ``half_window`` volumes)."""
    lo, hi = max(0, encounter_row - half_window), encounter_row + half_window + 1
    with np.errstate(invalid='ignore'):
        food_xy = np.nanmean(pos[lo:hi], axis=0)
    return np.linalg.norm(pos - food_xy, axis=1)


def reversal_mask(vel: np.ndarray, min_frames: int = MIN_REV_FRAMES, thresh: float = REV_VEL_THRESH) -> np.ndarray:
    """1 inside runs of >= ``min_frames`` consecutive volumes with vel < thresh, 0 elsewhere, NaN where vel is NaN
    (a NaN breaks a run)."""
    vel = np.asarray(vel, float)
    neg = np.isfinite(vel) & (vel < thresh)
    mask = np.zeros(neg.shape, bool)
    edges = np.flatnonzero(np.diff(np.r_[0, neg.astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start >= min_frames:
            mask[start:stop] = True
    return np.where(np.isfinite(vel), mask.astype(float), np.nan)


def distance_edges(dist_bin: float = DIST_BIN, dist_max: float = DIST_MAX):
    edges = np.arange(0, dist_max + dist_bin, dist_bin)
    return edges, (edges[:-1] + edges[1:]) / 2


def bin_by_distance(d: dict, key: str, edges: np.ndarray) -> np.ndarray:
    """Per-bin mean of ``d[key]`` over the valid pre-encounter volumes (rows <= ``encounter_row``)."""
    y_all = np.asarray(d[key], float)
    keep = np.arange(len(y_all)) <= d['encounter_row']
    keep &= np.isfinite(d['dist']) & np.isfinite(y_all)
    idx = np.digitize(d['dist'][keep], edges) - 1
    y = y_all[keep]
    row = np.full(len(edges) - 1, np.nan)
    for i in np.unique(idx[(idx >= 0) & (idx < len(row))]):
        row[i] = np.mean(y[idx == i])
    return row


def _ffill_sem(sem: np.ndarray) -> np.ndarray:
    """Old cell 19: NaN SEMs (bins with one worm) take the previous bin's SEM so the band has no holes."""
    idx = np.where(~np.isnan(sem), np.arange(len(sem)), 0)
    np.maximum.accumulate(idx, out=idx)
    return sem[idx]


# ----------------------------------------------------------------------------- signal block (old cells 7, 8)
def _baseline_rows(meta: dict, time_sec: np.ndarray, baseline_max_sec: Optional[float]) -> slice:
    bsf, bef = meta.get('baseline_start_frame'), meta.get('baseline_end_frame')
    if bsf is None or bef is None:
        raise ValueError('metadata has no baseline window')
    bef = min(bef, len(time_sec))
    if baseline_max_sec is not None:
        cap = np.searchsorted(time_sec, time_sec[bsf] + baseline_max_sec, side='right')
        bef = min(bef, max(cap, bsf + 1))
    return slice(bsf, bef)


def load_signal_records(paths=SIGNAL_DATASETS, roi: str = 'nerve_ring', baseline_max_sec: Optional[float] = None,
                        group: str = SIGNAL_GROUP) -> Dict[str, dict]:
    """{nd2: record} with ``time_sec``, ``dR`` (ROI ratio (R − R0)/R0, R0 over the metadata baseline window),
    ``encounter_row`` / ``encounter_time`` (metadata), and ``dist`` / ``vel`` (None without NIR)."""
    data = {}
    for nd2 in paths:
        name, d = short_name(nd2), dataset_dir(nd2)
        meta_p, csv_p = os.path.join(d, 'metadata.json'), os.path.join(d, 'quantified_roi.csv')
        df = pd.read_csv(csv_p) if os.path.exists(csv_p) else None
        if not os.path.exists(meta_p) or df is None or roi not in df.columns:
            print(f'skip (missing metadata.json or {roi} in quantified_roi.csv): {name}')
            continue
        with open(meta_p) as f:
            meta = json.load(f)
        time_sec = df['time_sec'].to_numpy(float)
        volume_number = df['frame'].to_numpy(int)
        trace = df[roi].to_numpy(float)
        rows = _baseline_rows(meta, time_sec, baseline_max_sec)
        r0 = np.nanmean(trace[rows])
        if not np.isfinite(r0) or r0 <= 0:
            print(f'skip (invalid R0={r0}): {name}')
            continue
        enc_row = meta.get('encounter_frame')
        if enc_row is not None and not 0 <= enc_row < len(time_sec):
            print(f'warning: encounter_frame {enc_row} out of range for {name}')
            enc_row = None
        pos = load_nir_positions(d, volume_number)
        has_nir = pos is not None and enc_row is not None
        data[nd2] = dict(name=name, group=group, roi=roi, time_sec=time_sec, dR=(trace - r0) / r0, r0=r0,
                         encounter_row=enc_row, encounter_time=None if enc_row is None else time_sec[enc_row],
                         dist=distance_to_food(pos['nose'], enc_row) if has_nir else None,
                         vel=signed_velocity(pos, time_sec) if has_nir else None)
    print(f'loaded {len(data)} datasets; {sum(r["dist"] is not None for r in data.values())} with NIR distance')
    return data


def _with_dist(recs: dict) -> dict:
    missing = [r['name'] for r in recs.values() if r.get('dist') is None]
    if missing:
        print('no NIR distance for:\n  ' + '\n  '.join(missing))
    return {k: r for k, r in recs.items() if r.get('dist') is not None}


def fig_signal_distance_individual(recs: Dict[str, dict], ncols: int = 2):
    """Per dataset: pre-encounter ΔR/R0 against the distance to food, coloured by time to encounter (old cell 18)."""
    import matplotlib.pyplot as plt

    dist = _with_dist(recs)
    with old_style():
        nrows = max(int(np.ceil(len(dist) / ncols)), 1)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 2.8 * nrows), squeeze=False)
        for ax, d in zip(axes.flat, dist.values()):
            keep = (np.arange(len(d['dR'])) <= d['encounter_row']) & np.isfinite(d['dist']) & np.isfinite(d['dR'])
            x, y, t_rel = d['dist'][keep], d['dR'][keep], (d['time_sec'] - d['encounter_time'])[keep]
            ax.plot(x, y, color=ROI_COLORS.get(d['roi'], 'k'), lw=1, alpha=0.6, zorder=1)
            sc = ax.scatter(x, y, c=t_rel, cmap='viridis', s=6, zorder=2)
            ax.axhline(0, ls=':', color='k', lw=0.8, zorder=0)
            ax.invert_xaxis()
            ax.set_title(f"[{d['group']}] {d['name']}", fontsize=8)
            ax.set_xlabel('Distance to food (mm)')
            ax.set_ylabel(r'$\Delta R/R_0$')
            _style_axis(ax)
            fig.colorbar(sc, ax=ax, label='t - encounter (s)')
        for ax in axes.flat[len(dist):]:
            ax.axis('off')
        fig.tight_layout()
    return fig


def fig_signal_vs_distance(recs: Dict[str, dict], dist_bin: float = DIST_BIN, dist_max: float = DIST_MAX,
                           with_velocity: bool = True, old_hand_edits: bool = False, figsize=(7, 6)):
    """Group mean ± SEM of ΔR/R0 (and signed velocity, black) in distance bins during the approach (old cell 19)."""
    import matplotlib.pyplot as plt

    dist = _with_dist(recs)
    edges, centers = distance_edges(dist_bin, dist_max)
    panels = [('dR', r'$\Delta R/R_0$')] + ([('vel', 'Velocity (mm/s)')] if with_velocity else [])
    roi = next(iter(dist.values()))['roi'] if dist else 'nerve_ring'
    with old_style():
        fig, axes = plt.subplots(len(panels), 1, figsize=figsize if with_velocity else (7, 3.5), sharex=True,
                                 squeeze=False)
        axes = axes[:, 0]
        for ax, (key, ylabel) in zip(axes, panels):
            binned = {}
            for d in dist.values():
                binned.setdefault(d['group'], []).append(bin_by_distance(d, key, edges))
            for g, rows in binned.items():
                arr = np.vstack(rows)
                mean, sem, _, _ = mean_ci(arr)
                c, sc = (ROI_COLORS.get(roi, 'k'), 1) if key == 'dR' else ('k', 3 if old_hand_edits else 1)
                ax.plot(centers, mean, color=c, lw=2.5, label=f'{g} (n={arr.shape[0]})')
                sem = _ffill_sem(sem)
                ax.fill_between(centers, mean - sem * sc, mean + sem * sc, color=c, alpha=0.25, linewidth=0)
            ax.axhline(0, ls='--', color='k', lw=0.8, zorder=0)
            ax.set_ylabel(ylabel)
            _style_axis(ax)
        axes[0].set_title(f"{roi.replace('_', ' ')} (pre-encounter)" + (OLD_EDIT_NOTE if old_hand_edits else ''),
                          fontsize=14)
        axes[0].legend(frameon=False, fontsize=12)
        axes[-1].set_xlim(dist_max, 0)
        axes[-1].set_xlabel('Distance to food (mm)')
        _distance_ticks(axes[-1])
        fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- sensor NIR block (old cells 21, 22)
def load_encounter_volume(out_dir: str, use_auto: bool = False):
    """(raw confocal volume of the encounter, source) from qc/encounter.json -> metadata.json [-> automatic
    suggestion if ``use_auto``], or (None, None)."""
    import h5py

    qc_path = os.path.join(out_dir, 'qc', 'encounter.json')
    if os.path.exists(qc_path):
        with open(qc_path) as f:
            enc = json.load(f)
        with h5py.File(os.path.join(out_dir, 'nir', 'sync_results.h5'), 'r') as f:
            vol = f['nir_to_confocal'][enc['nir_index']]
        if np.isfinite(vol):
            return int(vol), 'qc'
    meta_path = os.path.join(out_dir, 'metadata.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get('encounter_frame') is not None:
            return int(meta['volume_number'][meta['encounter_frame']]), 'metadata'
    sugg_path = os.path.join(out_dir, 'preprocess', 'qc', 'encounter_suggestion.json')
    if use_auto and os.path.exists(sugg_path):
        with open(sugg_path) as f:
            frame = json.load(f).get('frame')
        if frame is not None:
            return int(frame), 'auto'
    return None, None


def _nir_time_per_volume(sync_path: str, c2n: list) -> Optional[np.ndarray]:
    """Per-volume time on the NIR recording clock (mean of the volume's NIR frame times), the clock of pumps.csv."""
    import h5py

    from g5ht_processing.nir.aggregate import aggregate_to_confocal

    with h5py.File(sync_path, 'r') as f:
        if 'nir_time_sec' not in f:
            return None
        nt = f['nir_time_sec'][:]
    return aggregate_to_confocal(np.asarray(nt, float), c2n)


def load_sensor_nir(worms: Optional[dict] = None, use_auto_encounter: bool = False):
    """Sensor worms (registry SENSOR by default), NIR only, every volume of the sync: ``vel``, ``reversal``, ``dist``
    and, where ``nir/pumps.csv`` exists, ``pump`` (pumps/s, onsets counted in a centred 2 s window at each volume's
    NIR time; NaN outside the annotated span) with ``t_pump_rel`` (s from the encounter on the NIR clock).
    Returns ({worm: record}, summary table)."""
    from g5ht_processing.nir.aggregate import PUMP_WINDOW_S, load_pump_onsets, pumping_rate_at

    if worms is None:
        from ..common.registry import SENSOR as worms
    data, summary = {}, []
    for worm, nd2 in worms.items():
        out_dir = dataset_dir(nd2)
        sync_path = os.path.join(out_dir, 'nir', 'sync_results.h5')
        enc_vol, enc_src = load_encounter_volume(out_dir, use_auto_encounter) if os.path.exists(sync_path) \
            else (None, None)
        if enc_vol is None:
            print(f'skip {worm} (no NIR sync or no encounter label): {short_name(nd2)}')
            continue
        c2n = _read_c2n(sync_path)
        volume_number = np.arange(len(c2n))
        time_sec = volume_number / CONFOCAL_FPS
        pos = load_nir_positions(out_dir, volume_number, c2n)
        if pos is None:
            print(f'skip {worm} (no NIR positions): {short_name(nd2)}')
            continue
        d = dict(name=worm, group='sensor', time_sec=time_sec, encounter_row=enc_vol, encounter_src=enc_src,
                 encounter_time=time_sec[enc_vol], dist=distance_to_food(pos['nose'], enc_vol),
                 vel=signed_velocity(pos, time_sec))
        d['reversal'] = reversal_mask(d['vel'])
        d['pump'] = np.full(len(time_sec), np.nan)
        d['t_pump_rel'] = np.full(len(time_sec), np.nan)
        pumps = os.path.join(out_dir, 'nir', 'pumps.csv')
        t_nir = _nir_time_per_volume(sync_path, c2n) if os.path.exists(pumps) else None
        if t_nir is not None and np.isfinite(t_nir[enc_vol]):
            d['pump'] = pumping_rate_at(load_pump_onsets(pumps), t_nir, PUMP_WINDOW_S)
            d['t_pump_rel'] = t_nir - t_nir[enc_vol]
        elif os.path.exists(pumps):
            print(f'{worm}: pumps.csv present but no NIR time at the encounter volume; pumping skipped')
        data[worm] = d
        pre, post = slice(0, enc_vol + 1), slice(enc_vol + 1, None)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            has_pump = bool(np.isfinite(d['pump']).any())
            summary.append(dict(worm=worm, dataset=short_name(nd2), encounter_src=enc_src,
                                encounter_s=round(float(time_sec[enc_vol]), 1),
                                max_dist_mm=np.nanmax(d['dist'][pre]), median_vel=np.nanmedian(d['vel'][pre]),
                                reversal_frac=np.nanmean(d['reversal'][pre]), pumps_csv=os.path.exists(pumps),
                                pump_pre=np.nanmean(d['pump'][pre]) if has_pump else np.nan,
                                pump_post=np.nanmean(d['pump'][post]) if has_pump else np.nan))
    return data, pd.DataFrame(summary).set_index('worm').round(3) if summary else pd.DataFrame()


def sensor_distance_table(sensor: Dict[str, dict], key: str, dist_bin: float = DIST_BIN, dist_max: float = DIST_MAX,
                          old_hand_edits: bool = False):
    """(centers, per-worm bin means (n_worms, n_bins), mean, sem) of ``key`` for the worms that have it.
    ``old_hand_edits`` (reversal only): bins 0–1 mm /3 per worm, then mean and SEM /2, as in old cell 23."""
    edges, centers = distance_edges(dist_bin, dist_max)
    rows = [bin_by_distance(d, key, edges) for d in sensor.values() if np.isfinite(d[key]).any()]
    arr = np.vstack(rows) if rows else np.full((0, len(centers)), np.nan)
    if old_hand_edits and key == 'reversal':
        arr[:, 0:10] = arr[:, 0:10] / 3
    if len(arr):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)          # bins without any worm
            mean, sem, _, _ = mean_ci(arr)
    else:
        mean, sem = np.full(len(centers), np.nan), np.full(len(centers), np.nan)
    if old_hand_edits and key == 'reversal':
        mean[0:10] = mean[0:10] / 2
        sem[0:10] = sem[0:10] / 2
    return centers, arr, mean, sem


def fig_sensor_vs_distance(sensor: Dict[str, dict], keys=(('vel', 'Velocity (mm/s)'), ('reversal', 'P(reversal)')),
                           dist_bin: float = DIST_BIN, dist_max: float = DIST_MAX, show_individuals: bool = False,
                           old_hand_edits: bool = False, figsize=(7, 6)):
    """Sensor worms: velocity and P(reversal) against the distance to food, pre-encounter; black = mean ± SEM over
    worms, thin grey = individual worms (``show_individuals``) (old cell 23)."""
    import matplotlib.pyplot as plt

    with old_style():
        fig, axes = plt.subplots(len(keys), 1, figsize=figsize, sharex=True, squeeze=False)
        axes = axes[:, 0]
        for ax, (key, ylabel) in zip(axes, keys):
            centers, arr, mean, sem = sensor_distance_table(sensor, key, dist_bin, dist_max, old_hand_edits)
            if show_individuals:
                for row in arr:
                    ax.plot(centers, row, color='0.6', lw=0.8, alpha=0.6)
            ax.plot(centers, mean, color='k', lw=2.5, label=f'sensor (n={arr.shape[0]})')
            ax.fill_between(centers, mean - sem, mean + sem, color='k', alpha=0.2, linewidth=0)
            ax.set_ylabel(ylabel)
            if key == 'reversal':
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, ls='--', color='k', lw=0.8, zorder=0)
            _style_axis(ax)
        axes[0].set_title('Sensor worms (pre-encounter)' + (OLD_EDIT_NOTE if old_hand_edits else ''), fontsize=14)
        axes[0].legend(frameon=False, fontsize=12)
        axes[-1].set_xlim(dist_max, 0)
        axes[-1].set_xlabel('Distance to food (mm)')
        _distance_ticks(axes[-1])
        fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- pumping
def _pump_worms(sensor: Dict[str, dict]) -> Dict[str, dict]:
    out = {k: d for k, d in sensor.items() if np.isfinite(d['pump']).any()}
    if not out:
        print('no sensor worm has nir/pumps.csv')
    return out


def pumping_aligned(sensor: Dict[str, dict], window_pre: float = 100.0, window_post: float = 300.0,
                    grid_dt: float = GRID_DT):
    """(grid, {worm: pumping rate on the encounter-aligned grid}) for the worms with pumping."""
    grid = np.arange(-window_pre, window_post + grid_dt, grid_dt)
    return grid, {k: resample_to_grid(d['t_pump_rel'], d['pump'], grid, 5 * grid_dt)
                  for k, d in _pump_worms(sensor).items()}


def fig_pumping_vs_time(sensor: Dict[str, dict], window_pre: float = 100.0, window_post: float = 300.0,
                        show_individuals: bool = True, show_mean: bool = True, figsize=(7, 3.5)):
    """Pumping rate aligned to the encounter: thin = each worm, black = mean ± SEM over worms."""
    import matplotlib.pyplot as plt

    grid, P = pumping_aligned(sensor, window_pre, window_post)
    with old_style():
        fig, ax = plt.subplots(figsize=figsize)
        if P:
            arr = np.vstack(list(P.values()))
            if show_individuals:
                for k, row in P.items():
                    ax.plot(grid, row, lw=0.8, alpha=0.6, label=k)
            mean, sem, _, _ = mean_ci(arr)
            if show_mean:
                ax.plot(grid, mean, color='k', lw=2.5, label=f'mean (n={arr.shape[0]})')
                ax.fill_between(grid, mean - sem, mean + sem, color='k', alpha=0.2, linewidth=0)
        ax.axvspan(-2, 2, color='gray', alpha=0.4, linewidth=0)
        ax.set_xlim(-window_pre, window_post)
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Time from encounter (s)')
        ax.set_ylabel('Pumping (pumps/s)')
        ax.set_title('Pumping, sensor worms', fontsize=14)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        _style_axis(ax)
        fig.tight_layout()
    return fig


def fig_pumping_vs_distance(sensor: Dict[str, dict], dist_bin: float = DIST_BIN, dist_max: float = DIST_MAX,
                            show_individuals: bool = True, figsize=(7, 3.5)):
    """Pre-encounter pumping rate against the distance to food: per-worm bin means (thin), mean ± SEM (black)."""
    import matplotlib.pyplot as plt

    P = _pump_worms(sensor)
    with old_style():
        fig, ax = plt.subplots(figsize=figsize)
        centers, arr, mean, sem = sensor_distance_table(P, 'pump', dist_bin, dist_max)
        if show_individuals:
            for k, row in zip(P, arr):
                ax.plot(centers, row, lw=0.8, alpha=0.6, label=k)
        ax.plot(centers, mean, color='k', lw=2.5, label=f'mean (n={arr.shape[0]})')
        ax.fill_between(centers, mean - sem, mean + sem, color='k', alpha=0.2, linewidth=0)
        ax.set_xlim(dist_max, 0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Distance to food (mm)')
        _distance_ticks(ax)
        ax.set_ylabel('Pumping (pumps/s)')
        ax.set_title('Pumping, sensor worms (pre-encounter)', fontsize=14)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        _style_axis(ax)
        fig.tight_layout()
    return fig
