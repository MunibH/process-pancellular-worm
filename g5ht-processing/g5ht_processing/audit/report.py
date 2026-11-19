"""Comparison figures and snippet movies of the audit, one folder per step.

    <ds>/preprocess_audit/_report/<step>/signal.png        global trace of every option against the default, speed below
    <ds>/preprocess_audit/_report/<step>/kymograph.png     A-P kymograph of every option (one linear colour scale)
    <ds>/preprocess_audit/_report/<step>/coverage.png      valid footprint (number of valid z-planes per pixel) and voxels per z-plane
    <ds>/preprocess_audit/_report/<step>/bad_volumes.png   which volumes each option drops, and why
    <ds>/preprocess_audit/_report/<step>/metrics.png       the step's key numbers as bars
    <ds>/preprocess_audit/_report/<step>/snr_noise.png     voxel SNR distribution and noise / motion-artifact numbers
    <ds>/preprocess_audit/_report/<step>/snip_<window>.mp4 the same 30 s of data under every option, side by side

Reads only the records written by ``audit/run.py`` (plus the registered volumes of the snippet
windows for the RFP+GFP reference tile). CLI: ``g5ht audit report``.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import matplotlib

if 'matplotlib.pyplot' not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..preproc import io  # noqa: E402
from ..preproc.params import FRAME_BAD  # noqa: E402
from . import metrics as M  # noqa: E402
from . import run as R  # noqa: E402
from . import variants as V  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#6250d6'
INK, MUTED, GRID, PALE = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7'
END_TO_END = 'end_to_end'
FIGURES = ('signal', 'kymograph', 'coverage', 'bad_volumes', 'metrics', 'snr_noise')
COMMON_METRICS = ('footprint_valid_frac', 'ap_valid_frac', 'bad_frame_frac', 'kymo_noise', 'voxel_noise', 'snr_median',
                  'response', 'response_over_pre_std', 'pre_std', 'posture_coupling', 'fast_slow_noise_ratio',
                  'corr_speed_pre', 'null_std_over_floor')


def report_dir(target, step: str) -> str:
    d = os.path.join(R.audit_dir(target), '_report', step)
    os.makedirs(d, exist_ok=True)
    return d


class Record:
    """One variant's saved record: ``.m`` metrics dict, ``.a`` lazily-read arrays, ``.label``."""

    def __init__(self, out_dir, name, label=None):
        d = R.record_dir(out_dir, name)
        self.name = name
        self.m = json.load(open(os.path.join(d, 'metrics.json')))
        self.a = np.load(os.path.join(d, 'arrays.npz'))
        self.label = label or self.m['_info'].get('label') or name

    def has(self, k):
        return k in self.a.files


def step_variants(step_key: str):
    """[(name, label)] of a step; the end-to-end step is default vs custom."""
    if step_key == END_TO_END:
        return [('default', 'default (pipeline)'), (V.CUSTOM, 'custom (your choice)')]
    return [(v.name, 'default' if v.name == 'default' else v.label) for v in V.STEP_BY_KEY[step_key].variants]


def load_step(target, step_key: str) -> list:
    """Records of the step's variants that exist, default first."""
    out_dir = io.out_dir_from(target)
    recs = []
    for name, label in step_variants(step_key):
        if os.path.exists(os.path.join(R.record_dir(out_dir, name), 'metrics.json')):
            recs.append(Record(out_dir, name, label))
    return recs


def _style(ax, grid='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _enc(ax, rec):
    e = rec.m.get('encounter')
    if e is not None and 0 <= int(e) < len(rec.a['t_s']):
        ax.axvline(rec.a['t_s'][int(e)], color=INK, lw=0.9, ls='--')


def _shade(ax, t, bad, color=MUTED, alpha=0.22):
    d = np.diff(np.r_[0, np.asarray(bad, int), 0])
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        ax.axvspan(t[s], t[min(e, len(t) - 1)], color=color, alpha=alpha, lw=0)


def _vmax(recs, key='kymo', pct=99):
    vals = [np.clip(r.a[key][r.a['frame_ok']], 0, None).ravel() for r in recs if r.has(key)]
    vals = np.concatenate([v[np.isfinite(v)] for v in vals]) if vals else np.array([1.0])
    return float(max(0.2, np.percentile(vals, pct))) if vals.size else 1.0


# ------------------------------------------------------------------------------------ figures
def fig_signal(recs):
    """Global signal (mean over the valid A-P extent) of every option (blue) on top of the default (grey);
    locomotion speed below. Grey bands = volumes that option dropped; dashed line = encounter."""
    ref = recs[0]
    others = recs[1:] or recs
    n = len(others)
    has_speed = ref.has('speed')
    fig, axes = plt.subplots(n + has_speed, 1, figsize=(12, 1.45 * (n + has_speed) + 0.9), sharex=True, squeeze=False)
    axes = axes[:, 0]
    t = ref.a['t_s']
    for ax, r in zip(axes, others):
        ax.plot(t, ref.a['global'], lw=1.0, color=PALE, label='default')
        if r is not ref:
            ax.plot(r.a['t_s'], r.a['global'], lw=0.9, color=BLUE, label=r.label)
        _shade(ax, r.a['t_s'], ~r.a['frame_ok'])
        _enc(ax, r)
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.set_ylabel('dR/R0', fontsize=8)
        ax.set_title(f'{r.label}' + ('' if r is ref else '  (blue)  vs default (grey)'), fontsize=9, loc='left', pad=2)
        _style(ax)
    if has_speed:
        ax = axes[-1]
        ax.plot(t, ref.a['speed'][:len(t)], lw=0.8, color=AQUA)
        ax.set_ylabel('speed\n(mm/s)', fontsize=8)
        _enc(ax, ref)
        _style(ax)
    axes[-1].set_xlabel('time (s)')
    fig.suptitle('Global signal: mean dR/R0 over the valid A-P extent', fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    return fig


def fig_kymograph(recs):
    """A-P kymographs: signal at each A-P position (rows, anterior at the top) against time. One linear colour
    scale for all options, 0 = baseline = black, negatives shown as 0, grey = no value."""
    vmax = _vmax(recs)
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad('#46464a')
    fig, axes = plt.subplots(len(recs), 1, figsize=(12, 1.75 * len(recs) + 0.7), sharex=True, squeeze=False)
    for ax, r in zip(axes[:, 0], recs):
        t = r.a['t_s']
        K = np.where(r.a['frame_ok'][:, None] & r.a['ap_valid'][None], r.a['kymo'], np.nan)
        im = ax.imshow(np.clip(K, 0, None).T, aspect='auto', cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest',
                       extent=[t[0], t[-1], K.shape[1] * float(r.a['bin_um']), 0])
        _enc(ax, r)
        ax.set_ylabel('A-P (um)', fontsize=8)
        ax.set_title(r.label, fontsize=9, loc='left', pad=2)
        ax.tick_params(colors=MUTED, labelsize=8)
        fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01).set_label('dR/R0', fontsize=8)
    axes[-1, 0].set_xlabel('time (s)')
    fig.suptitle(f'A-P kymograph (colour scale 0 to {vmax:.1f}; negatives shown as 0; grey = no value)', fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    return fig


def fig_coverage(recs):
    """Left: the worm's 2-D outline with, per pixel, how many z-planes are valid (or simply valid / not for
    projections). Right: voxels per z-plane, inside the 2-D mask (pale) and valid (blue)."""
    n = len(recs)
    fig, axes = plt.subplots(n, 2, figsize=(12, 1.55 * n + 0.8), squeeze=False, gridspec_kw={'width_ratios': [3.2, 1]})
    zmax = max([int(r.a['n_valid_z'].max()) for r in recs if r.has('n_valid_z')] + [1])
    cmap = plt.get_cmap('Blues').copy()
    cmap.set_bad('#ffffff')
    for i, r in enumerate(recs):
        ax = axes[i, 0]
        um = float(r.a['bin_um'])
        foot, worm = r.a['footprint'], r.a['worm_footprint']
        img = (r.a['n_valid_z'] if r.has('n_valid_z') else foot.astype(float) * zmax).astype(float)
        img = np.where(foot, img, np.nan)
        ext = [0, foot.shape[1] * um, foot.shape[0] * um, 0]
        im = ax.imshow(img, cmap=cmap, vmin=0, vmax=zmax, extent=ext, aspect='equal', interpolation='nearest')
        ax.contour(worm.astype(float), levels=[0.5], colors=[MUTED], linewidths=0.7, extent=[0, ext[1], 0, ext[2]], origin='upper')
        fv = r.m.get('footprint_valid_frac')
        ax.set_title(f"{r.label}:  footprint {100 * fv:.0f} %,  A-P extent {100 * (r.m.get('ap_valid_frac') or 0):.0f} %"
                     if fv is not None else r.label, fontsize=9, loc='left', pad=2)
        ax.set_ylabel('D-V (um)', fontsize=8)
        ax.tick_params(colors=MUTED, labelsize=7)
        if i == 0:
            fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).set_label('valid z-planes', fontsize=8)
        else:
            fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).ax.set_visible(False)
        ax2 = axes[i, 1]
        if r.has('valid_per_z'):
            z = np.arange(len(r.a['valid_per_z']))
            ax2.barh(z, r.a['tissue_per_z'], color='#cde2fb', height=0.85)
            ax2.barh(z, r.a['valid_per_z'], color=BLUE, height=0.85)
            ax2.invert_yaxis()
            ax2.set_ylabel('z-plane', fontsize=8)
            ax2.set_title(f"{r.m.get('n_valid_z_planes', '')} planes with signal", fontsize=8, loc='left', pad=2)
            _style(ax2, grid='x')
        else:
            ax2.set_axis_off()
            ax2.text(0, 0.5, 'projection of the default run:\nz-planes as in "default"', fontsize=8, color=MUTED, va='center')
    axes[-1, 0].set_xlabel('A-P (um), anterior at 0')
    if recs[-1].has('valid_per_z'):
        axes[-1, 1].set_xlabel('voxels (pale = in mask, blue = valid)', fontsize=8)
    fig.suptitle('Coverage: valid footprint and z-plane coverage (grey line = worm outline)', fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    return fig


def fig_bad_volumes(recs):
    """One row per option: black = volume dropped. The number on the right is the dropped share; below, the
    reasons for the default (a volume can have several)."""
    t = recs[0].a['t_s']
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(12, 0.34 * len(recs) + 2.6), sharex=True,
                                  gridspec_kw={'height_ratios': [max(len(recs), 2) * 0.34, 1.3]})
    Mx = np.stack([~r.a['frame_ok'] for r in recs]).astype(float)
    ax.imshow(Mx, aspect='auto', cmap='Greys', vmin=0, vmax=1.25, interpolation='nearest', extent=[t[0], t[-1], len(recs) - 0.5, -0.5])
    ax.set_yticks(range(len(recs)))
    ax.set_yticklabels([r.label for r in recs], fontsize=8)
    for i, r in enumerate(recs):
        ax.annotate(f"{100 * (~r.a['frame_ok']).mean():.1f} %", (t[-1], i), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=8, color=INK, annotation_clip=False)
    _enc(ax, recs[0])
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title('Dropped volumes (black) per option; right: share of all volumes', fontsize=10, loc='left')
    br = recs[0].a['bad_reason_t']
    names = list(FRAME_BAD)
    Rm = np.stack([(br & FRAME_BAD[k]) > 0 for k in names]).astype(float)
    axr.imshow(Rm, aspect='auto', cmap='Greys', vmin=0, vmax=1.25, interpolation='nearest', extent=[t[0], t[-1], len(names) - 0.5, -0.5])
    axr.set_yticks(range(len(names)))
    axr.set_yticklabels([f'{k} ({100 * Rm[i].mean():.1f} %)' for i, k in enumerate(names)], fontsize=7)
    axr.set_title(f'reasons, {recs[0].label}', fontsize=8, loc='left', pad=2)
    axr.set_xlabel('time (s)')
    axr.tick_params(colors=MUTED, labelsize=8)
    fig.subplots_adjust(right=0.93, hspace=0.35)
    return fig


def _bars(ax, recs, key):
    label, unit, direction, _ = M.METRICS[key]
    scale = 100 if key in M.PERCENT else 1
    vals = [(r.m.get(key) if r.m.get(key) is not None else np.nan) * scale for r in recs]
    y = np.arange(len(recs))
    cols = [INK if r.name == 'default' else BLUE for r in recs]
    ax.barh(y, np.nan_to_num(vals), color=cols, height=0.62)
    span = np.nanmax(np.abs(vals)) if np.isfinite(vals).any() else 1.0
    for yi, v in zip(y, vals):
        ax.annotate('n/a' if not np.isfinite(v) else f'{v:.3g}', (max(v, 0) if np.isfinite(v) else 0, yi), xytext=(3, 0),
                    textcoords='offset points', va='center', fontsize=7, color=INK)
    ax.set_xlim(min(0, np.nanmin(vals) * 1.15 if np.isfinite(vals).any() else 0), span * 1.28 + 1e-9)
    ax.set_yticks(y)
    ax.invert_yaxis()
    arrow = {1: 'higher is better', -1: 'lower is better', 0: 'for information'}[direction]
    ax.set_title(f"{label} ({'%' if key in M.PERCENT else unit}); {arrow}", fontsize=8, loc='left', pad=2)
    _style(ax, grid='x')


def fig_metrics(recs, keys):
    """One panel per metric, one bar per option (black = default). The panel title says the unit and which
    direction is better."""
    keys = [k for k in keys if any(r.m.get(k) is not None for r in recs)]
    if not keys:
        return None
    ncol = min(3, len(keys))
    nrow = -(-len(keys) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol + 1.2, (0.26 * len(recs) + 0.75) * nrow + 0.5), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for i, k in enumerate(keys):
        ax = axes[i // ncol, i % ncol]
        ax.set_axis_on()
        _bars(ax, recs, k)
        if i % ncol == 0:
            ax.set_yticklabels([r.label for r in recs], fontsize=8)
        else:
            ax.set_yticklabels([])
    fig.tight_layout()
    return fig


def fig_snr_noise(recs):
    """Left: distribution of the voxel SNR over valid voxels (line = 5-95 %, thick = 25-75 %, dot = median;
    dashed = white-noise level 0.47 and the pipeline's floor 0.6). Right: noise and movement numbers."""
    with_snr = [r for r in recs if r.has('snr_values')]
    keys = [k for k in ('kymo_noise', 'voxel_noise', 'fast_slow_noise_ratio', 'posture_coupling')
            if any(r.m.get(k) is not None for r in recs)]
    ncol = (1 if with_snr else 0) + len(keys)
    fig, axes = plt.subplots(1, ncol, figsize=(3.6 * ncol + 1.6, 0.3 * len(recs) + 1.5), squeeze=False)
    axes = axes[0]
    j = 0
    if with_snr:
        ax = axes[0]
        for i, r in enumerate(with_snr):
            x = r.a['snr_values'].astype(float)
            x = x[np.isfinite(x)]
            if x.size == 0:
                continue
            q = np.percentile(x, [5, 25, 50, 75, 95])
            c = INK if r.name == 'default' else BLUE
            ax.plot([q[0], q[4]], [i, i], color=c, lw=1)
            ax.plot([q[1], q[3]], [i, i], color=c, lw=4, solid_capstyle='butt')
            ax.plot(q[2], i, 'o', color='white', mec=c, ms=5)
        for x0 in (0.47, 0.6):
            ax.axvline(x0, color=MUTED, lw=0.8, ls='--')
        ax.set_yticks(range(len(with_snr)))
        ax.set_yticklabels([r.label for r in with_snr], fontsize=8)
        ax.invert_yaxis()
        ax.set_xscale('log')
        ax.set_title('voxel SNR (ratio); higher is better', fontsize=8, loc='left', pad=2)
        _style(ax, grid='x')
        j = 1
    for k in keys:
        _bars(axes[j], recs, k)
        axes[j].set_yticklabels([r.label for r in recs] if j == 0 else [], fontsize=8)
        j += 1
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------ snippet movies
def snippet_movie(target, recs, window: str, path: str, fps: int = 8, ncol: int = 2):
    """The same 30 s under every option: tile 1 = registered RFP (red) + GFP (green) z-projection, then one
    tile per option with its z-projected dR/R0 (linear scale from 0, negatives shown as 0, grey = excluded).
    A tile is dimmed and marked DROPPED where that option discards the volume."""
    import cv2
    import zarr

    from ..common.images import rgb_from_channels
    from ..common.movie import MovieWriter
    from ..qc import movies as QM
    out_dir = io.out_dir_from(target)
    wins = io.read_json(os.path.join(R.audit_dir(out_dir), 'windows.json'), {}) or {}
    key = f'snip__{window}'
    recs = [r for r in recs if r.has(key)]
    if window not in wins or not recs:
        return None
    w = wins[window]
    pp = io.load_preprocessed(out_dir)
    arr = zarr.open_array(os.path.join(out_dir, f"{pp.meta['params'].get('reg_type', 'registered_finetuned')}.zarr"), mode='r')
    fi = list(arr.attrs.get('frame_indices') or range(arr.shape[0]))
    row_of = {int(v): i for i, v in enumerate(fi)}
    H, W = arr.shape[3], arr.shape[4]
    hw = (H, W)                                                         # every tile at native x-y size
    try:
        from tifffile import imread
        mask2d = imread(io.resolve_mask_path(out_dir, dict(arr.attrs))).astype(bool)
    except Exception:  # noqa: BLE001
        mask2d = None
    rng = QM._ranges(arr, mask2d, n=12)
    lut = QM._sequential_lut()
    snips = [r.a[key].astype(np.float32) for r in recs]
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        vmax = float(max(0.2, np.nanpercentile(np.clip(np.concatenate([s.ravel() for s in snips]), 0, None), 99)))
    t_s = np.asarray(pp.t_s, float)
    enc = pp.encounter_frame
    n = w['stop'] - w['start']
    writer = MovieWriter(path + f'.{os.getpid()}.tmp.mp4', fps)

    def tag(img, text, sub=None):
        cv2.putText(img, text, (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if sub:
            cv2.putText(img, sub, (5, img.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 110, 110), 1, cv2.LINE_AA)
        return img

    try:
        for i in range(n):
            v = w['start'] + i
            row = row_of.get(v)
            if row is None:
                comp = np.zeros((H, W, 3), np.uint8)
            else:
                vol = np.asarray(arr[row]).astype(np.float32)
                comp = rgb_from_channels(vol[0].max(0), vol[1].max(0), rng[0][1], rng[1][1], gmin=rng[0][0], rmin=rng[1][0])
            tiles = [tag(cv2.resize(comp, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST), 'RFP (red) + GFP (green), registered')]
            for r, s in zip(recs, snips):
                img = cv2.resize(QM._signal_rgb(s[i], vmax, lut), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)
                dropped = not bool(r.a['frame_ok'][v])
                if dropped:
                    img = (img * 0.45).astype(np.uint8)
                tiles.append(tag(img, r.label, 'DROPPED' if dropped else None))
            while len(tiles) % ncol:
                tiles.append(np.zeros((hw[0], hw[1], 3), np.uint8))
            rows = [np.hstack(tiles[k:k + ncol]) for k in range(0, len(tiles), ncol)]
            frame = np.vstack(rows)
            sub = '' if enc is None else (f'encounter {t_s[v] - t_s[enc]:+.1f} s' if v >= enc else 'pre-encounter')
            ef = None if enc is None or not (w['start'] <= enc < w['stop']) else (enc - w['start']) / max(n - 1, 1)
            writer.write(QM._stamp(frame, f't = {t_s[v]:6.1f} s | vol {v:04d}   dR/R0: black 0 to bright {vmax:.1f}', '', sub,
                                   (i + 1) / n, ef))
    finally:
        writer.close()
    os.replace(path + f'.{os.getpid()}.tmp.mp4', path)
    return path


# ------------------------------------------------------------------------------------ driver
def step_metric_keys(step_key: str) -> list:
    first = list(V.STEP_BY_KEY[step_key].metrics) if step_key in V.STEP_BY_KEY else []
    return first + [k for k in COMMON_METRICS if k not in first]


def run_step(target, step_key: str, movies: bool = True, verbose: bool = True) -> dict:
    """Write the figures (and movies) of one step. Returns {file key: path}."""
    out_dir = io.out_dir_from(target)
    recs = load_step(out_dir, step_key)
    d = report_dir(out_dir, step_key)
    out = {}
    if len(recs) < 1 or (step_key == END_TO_END and len(recs) < 2):
        if verbose:
            print(f'[audit-report] {step_key}: no records yet')
        return out
    makers = {'signal': lambda: fig_signal(recs), 'kymograph': lambda: fig_kymograph(recs), 'coverage': lambda: fig_coverage(recs),
              'bad_volumes': lambda: fig_bad_volumes(recs), 'metrics': lambda: fig_metrics(recs, step_metric_keys(step_key)),
              'snr_noise': lambda: fig_snr_noise(recs)}
    for k in FIGURES:
        try:
            fig = makers[k]()
            if fig is None:
                continue
            p = os.path.join(d, f'{k}.png')
            fig.savefig(p, dpi=110, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            out[k] = p
        except Exception as e:  # noqa: BLE001  (one figure must not stop the report)
            print(f'[audit-report] {step_key}/{k} failed: {type(e).__name__}: {e}')
    if movies:
        wins = io.read_json(os.path.join(R.audit_dir(out_dir), 'windows.json'), {}) or {}
        for wname in wins:
            try:
                p = snippet_movie(out_dir, recs, wname, os.path.join(d, f'snip_{wname}.mp4'))
                if p:
                    out[f'snip_{wname}'] = p
            except Exception as e:  # noqa: BLE001
                print(f'[audit-report] {step_key}/snip_{wname} failed: {type(e).__name__}: {e}')
    io.write_json(os.path.join(d, 'report.json'), {'step': step_key, 'variants': [r.name for r in recs], 'files': sorted(out)})
    if verbose:
        print(f'[audit-report] {step_key}: {len(recs)} options, {len(out)} files -> {d}', flush=True)
    return out


def run(target, steps=None, movies: bool = True, force: bool = False):
    """``g5ht audit report``: every step that has records (and the end-to-end comparison if 'custom' exists)."""
    keys = [s.key for s in V.STEPS] + [END_TO_END]
    for k in keys:
        if steps and k not in steps:
            continue
        run_step(target, k, movies=movies)
    return R.audit_dir(target)
