"""Figures for the neural reaction-diffusion fits (notebooks/neural_pde.py). Every function returns a Figure and takes
only cached data (``load_input`` dicts, ``load_fit`` dicts, the pool tables). Conventions: images in the straightened
frame, x = A-P in µm from the nose (posterior positive), y = D-V in µm; signal colour map = flow_figures.CM['signal'],
signed maps = CM['fluc']; sensor fits in colour, nulls in grey; every axis carries its unit."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.style import NULL_C, set_style  # noqa: F401
from ..flow import figures as ff
from ..spatial import spatiotemporal as st
from . import neural_pde as npde

CM = ff.CM


# ----------------------------------------------------------------------------- helpers
def _np():
    return npde


def extent(inp: dict) -> list:
    """imshow extent (µm) of the input grid (handles binning)."""
    H, W, dx = inp['H'], inp['W'], inp['dx']
    b = dx / ff.fl.PX_UM
    x0 = st.ap_um(0) * 1.0 - dx / 2
    return [x0, x0 + W * dx, H * dx, 0.0]


def _im(ax, F, cmap, vmin=None, vmax=None, title='', cbar=True, label='', ext=None):
    H, W = F.shape
    im = ax.imshow(F, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, interpolation='nearest')
    ax.set_title(title, loc='left', fontsize=9, pad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if cbar:
        c = ax.figure.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        c.set_label(label)
        c.outline.set_visible(False)
    return im


def snap_frames(inp: dict, rel_s=None) -> list:
    rel_s = _np().SNAP_REL_S if rel_s is None else rel_s
    enc = inp['enc'] if inp['enc'] is not None else 0
    T = inp['T']
    out = []
    for r in rel_s:
        f = int(round(enc + r / inp['dt']))
        f = min(max(f, 0), T - 1)
        if not inp['ok'][f]:
            cand = np.flatnonzero(inp['ok'])
            f = int(cand[np.argmin(np.abs(cand - f))]) if cand.size else f
        out.append(f)
    return out


def _lims(X, pct=(1, 99.5)):
    v = np.asarray(X)[np.isfinite(X)]
    return (float(np.percentile(v, pct[0])), float(np.percentile(v, pct[1]))) if v.size else (0, 1)


def _roi_outline(ax, mask, ext, color='w', lw=0.6):
    from matplotlib import pyplot as plt  # noqa: F401
    H, W = mask.shape
    x = np.linspace(ext[0], ext[1], W + 1)[:-1] + (ext[1] - ext[0]) / W / 2
    y = np.linspace(ext[3], ext[2], H + 1)[:-1] + (ext[2] - ext[3]) / H / 2
    ax.contour(x, y, mask.astype(float), levels=[0.5], colors=color, linewidths=lw)


def _enc_line(ax, inp, color='k'):
    if inp.get('enc') is not None:
        ax.axvline(0.0, color=color, lw=0.8, ls='--')


# ----------------------------------------------------------------------------- data overview
def fig_data_overview(inp: dict, rel_s=None):
    """Snapshots of the input movie around the encounter, the ROI map, the noise map and the ROI mean traces."""
    import matplotlib.pyplot as plt
    npde = _np()
    frames = snap_frames(inp, rel_s)
    ext = extent(inp)
    n = len(frames)
    fig = plt.figure(figsize=(2.6 * n, 7.2))
    gs = fig.add_gridspec(3, n, height_ratios=[1, 1, 1.4])
    lo, hi = _lims(inp['S'][inp['ok']][:, inp['er']])
    for i, f in enumerate(frames):
        ax = fig.add_subplot(gs[0, i])
        _im(ax, inp['S'][f], CM['signal'], lo, hi, f't = {inp["t"][f]:+.0f} s (frame {f})', cbar=i == n - 1, label='ΔR/R₀', ext=ext)
    ax = fig.add_subplot(gs[1, 0:2])
    base = np.zeros(inp['dom'].shape, np.float32)
    for j, k in enumerate(npde.ROI_ORDER):
        if k in inp['rois']:
            base[inp['rois'][k] & inp['dom']] = j + 1
    _im(ax, np.where(inp['dom'], base, np.nan), 'tab10', 0, 10, 'ROIs: ' + ', '.join(f'{j + 1} {k}' for j, k in enumerate(npde.ROI_ORDER) if k in inp['rois']),
        cbar=False, ext=ext)
    ax = fig.add_subplot(gs[1, 2:4])
    _im(ax, np.where(inp['er'], inp['sigma_map'], np.nan), CM['rel'], 0, np.nanpercentile(inp['sigma_map'][inp['er']], 99), 'noise σ per pixel (lag-1 MAD)',
        label='ΔR/R₀', ext=ext)
    ax = fig.add_subplot(gs[1, 4:])
    _im(ax, np.where(inp['dom'], inp['b'], np.nan), CM['fluc'], *_lims(inp['b'][inp['dom']], (1, 99)), 'offset b(x,y) (pre-encounter mean, subtracted)',
        label='ΔR/R₀', ext=ext)
    ax = fig.add_subplot(gs[2, :])
    for k in npde.ROI_ORDER[:5]:
        if k in inp['rois'] and (inp['rois'][k] & inp['er']).any():
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                tr = np.nanmean(inp['S'][:, inp['rois'][k] & inp['er']], 1)
            tr[~inp['ok']] = np.nan
            ax.plot(inp['t'], tr, lw=1, label=k.replace('_', ' '))
    _enc_line(ax, inp)
    ax.set_xlabel('time from the encounter (s)')
    ax.set_ylabel('ΔR/R₀ (ROI mean, offset removed)')
    ax.legend(ncol=5, fontsize=8)
    ax.set_title(f'{inp["worm"]} · {npde.SIGNAL_LABELS.get(inp["signal"], inp["signal"])} · {int(inp["ok"].sum())}/{inp["T"]} ok frames · '
                 f'noise {inp["noise"]:.3f} ΔR/R₀ · dt {inp["dt"]:.3f} s · {int(inp["dom"].sum())} domain px of {inp["dx"]:.2f} µm', fontsize=9, loc='left')
    fig.tight_layout()
    return fig


def fig_projection_offsets(inp_mean: dict, inp_max: dict):
    """Why the mean projection: the per-pixel pre-encounter level of the max projection is a structured positive floor."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    ext = extent(inp_mean)
    for a, inp, name in ((ax[0], inp_mean, 'mean z'), (ax[1], inp_max, 'max z')):
        _im(a, np.where(inp['dom'], inp['b'], np.nan), CM['signal'], 0, max(float(np.nanpercentile(inp_max['b'][inp_max['dom']], 99)), 0.1),
            f'pre-encounter level, {name} projection', label='ΔR/R₀', ext=ext)
    for inp, name, c in ((inp_mean, 'mean z', '#00441b'), (inp_max, 'max z', '#5aae61')):
        ax[2].hist(inp['b'][inp['er']], bins=60, histtype='step', color=c, label=f'{name}: median {np.nanmedian(inp["b"][inp["er"]]):.2f}')
    ax[2].axvline(0, color='k', lw=0.6)
    ax[2].set_xlabel('pre-encounter per-pixel mean (ΔR/R₀)')
    ax[2].set_ylabel('pixels')
    ax[2].legend(fontsize=8)
    ax[2].set_title('the max projection carries a floor that a PDE must explain with R = k·C', fontsize=9, loc='left')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- synthetic didactics
def fig_didactic_synthetic(synths: list, rel_s=(0.0, 5.0, 15.0, 40.0)):
    """Known truths on the real domain: the clean field, the same after the pipeline (σ = 2 px, 0.3 Hz, noise) and the
    A-P kymograph; one row block per case. Read: diffusion shows as an onset lag growing with distance² and an
    amplitude falling with distance, not as a snapshot shape."""
    import matplotlib.pyplot as plt
    n = len(rel_s)
    fig, axes = plt.subplots(2 * len(synths), n + 1, figsize=(2.4 * (n + 1), 2.1 * 2 * len(synths)), squeeze=False)
    for r, syn in enumerate(synths):
        tr = syn['truth']
        ext = extent(syn)
        enc = syn['enc'] if syn['enc'] is not None else 0
        Cc = np.asarray(tr['C'], np.float32)
        hi = float(np.nanpercentile(Cc, 99.5)) if np.isfinite(Cc).any() else 1.0
        for i, rs in enumerate(rel_s):
            f = min(max(int(round(enc + 40 / syn['dt'] + rs / syn['dt'])), 0), syn['T'] - 1)   # first pulse at +40 s
            _im(axes[2 * r, i], Cc[f], CM['signal'], 0, hi, f'{tr["label"] if i == 0 else ""}\nclean, t = +{rs:.0f} s after the pulse', cbar=False, ext=ext)
            _im(axes[2 * r + 1, i], syn['S'][f], CM['signal'], 0, hi, 'with σ = 2 px, 0.3 Hz, noise', cbar=i == n - 1, label='ΔR/R₀', ext=ext)
        for row, X in ((2 * r, Cc), (2 * r + 1, syn['S'])):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                K = np.nanmean(np.where(syn['er'][None], X, np.nan), 1)
            ax = axes[row, n]
            ax.imshow(K.T, aspect='auto', cmap=CM['signal'], vmin=0, vmax=hi, extent=[syn['t'][0], syn['t'][-1], ext[1], ext[0]])
            ax.set_xlabel('time from the encounter (s)')
            ax.set_ylabel('A-P (µm from the nose)')
            ax.set_title('A-P kymograph', fontsize=9, loc='left')
    fig.tight_layout()
    return fig


def fig_synth_recovery(table: pd.DataFrame):
    """Truth vs estimate for the synthetic cases: fitted D and k of the free fits and the held-out R² profile over D_fixed."""
    import matplotlib.pyplot as plt
    npde = _np()
    syn = table[table['signal'].str.startswith('synth_')].copy()
    if syn.empty:
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.text(0.5, 0.5, 'no synthetic fits cached', ha='center')
        return fig
    syn['case'] = syn['signal'].str.replace('synth_', '', regex=False)
    cases = sorted(syn['case'].unique())
    fig, axes = plt.subplots(1, len(cases), figsize=(4 * len(cases), 3.2), squeeze=False)
    for ax, c in zip(axes[0], cases):
        d = syn[syn['case'] == c]
        truth = npde.SYNTH_CASES.get(c, {})
        prof = d[d['D_fixed'] != 'free'].copy()
        if not prof.empty:
            prof['Dv'] = prof['D_fixed'].astype(float)
            prof = prof.sort_values('Dv')
            for ru, mk in (('R0', 'o'), ('Rf', 's'), ('Rt', '^')):
                col = f'{ru}_h{npde.HORIZONS[2]}'
                if col in prof:
                    ax.plot(prof['Dv'] + 1, prof[col], marker=mk, ms=4, lw=1, label=f'{ru} held-out R² (h = {npde.HORIZONS[2]})')
        free = d[d['D_fixed'] == 'free']
        for _, r in free.iterrows():
            ax.axvline(r['D'] + 1, color=npde.MODEL_COLORS.get(r['model'], 'k'), lw=1.2, label=f'free fit {r["model"]}: D̂ = {r["D"]:.0f}, k̂ = {r["k"]:.3f}')
        if truth:
            ax.axvline(truth['D'] + 1, color='k', ls='--', lw=1, label=f'truth D = {truth["D"]:g}, k = {truth["k"]:g}')
        ax.set_xscale('log')
        ax.set_xlabel('D + 1 (µm²/s)')
        ax.set_ylabel('held-out increment R²')
        ax.set_title(truth.get('label', c), fontsize=9, loc='left')
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- data facts before fitting
def fig_spectral_rates(spectral: dict, others: dict | None = None, lag: int = 5):
    """Model-free decay rate of every Laplacian mode vs its eigenvalue λ (λ-binned, energy-weighted) with the
    straight-line fit rate = D̂ λ − k̂; grey = the same on the null signals. Read: a negative slope that is not seen on
    RFP is the signature of diffusion at the scales the data resolve; the intercept is the uptake rate."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    series = [('sensor', spectral, '#00441b')] + [(k, v, NULL_C if i else '#b2182b') for i, (k, v) in enumerate((others or {}).items())]
    for name, sp, c in series:
        L = sp['lags'].get(lag) or sp['lags'].get(str(lag))
        if L is None:
            continue
        ax[0].plot(-np.asarray(L['lam_c']), np.asarray(L['rate_c']), 'o', ms=3, color=c, label=f'{name}: D̂ = {L["D_hat"]:.0f} µm²/s, k̂ = {L["k_hat"]:.3f} /s (R² {L["r2"]:.2f})')
        lam = np.linspace(float(np.min(L['lam_c'])), 0, 50)
        ax[0].plot(-lam, L['D_hat'] * lam - L['k_hat'], '-', lw=1, color=c)
    ax[0].set_xscale('log')
    ax[0].set_xlabel('−λ of the Laplacian mode (1/µm²; large = fine spatial scale)')
    ax[0].set_ylabel(f'decay rate of the mode at lag {lag} frames (1/s)')
    ax[0].legend(fontsize=7)
    ax[0].set_title('modes decay faster at fine scales when diffusion acts', fontsize=9, loc='left')
    for name, sp, c in series:
        xs, ys = [], []
        for h, L in sp['lags'].items():
            xs.append(int(h))
            ys.append(L['D_hat'])
        ax[1].plot(xs, ys, 'o-', color=c, label=name)
    ax[1].set_xlabel('lag (frames)')
    ax[1].set_ylabel('D̂ (µm²/s)')
    ax[1].axhline(0, color='k', lw=0.5)
    ax[1].legend(fontsize=8)
    ax[1].set_title('stability of the model-free D̂ across lags', fontsize=9, loc='left')
    fig.tight_layout()
    return fig


def fig_onset_lags(df: pd.DataFrame | None, fit: dict):
    """Half-max onset of the post-encounter rise per A-P bin vs distance from the earliest bin, with the wave (∝ x) and
    diffusion (∝ x²) fits."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.4))
    if df is None or df.empty:
        ax.text(0.5, 0.5, 'no encounter rise found', ha='center')
        return fig
    x = np.linspace(0, df['dist_um'].max(), 50)
    t0 = df['onset_s'].min()
    ax.scatter(df['dist_um'], df['onset_s'], c=df['ap_um'], cmap=CM['time'], s=25)
    if fit:
        ax.plot(x, t0 + x / fit['wave_speed_um_s'], '-', color='#1f78b4', label=f'wave v = {fit["wave_speed_um_s"]:.1f} µm/s (R² {fit["wave_r2"]:.2f})')
        ax.plot(x, t0 + x ** 2 / (2 * fit['apparent_D_um2_s']), '--', color='#d95f02', label=f'diffusion D = {fit["apparent_D_um2_s"]:.0f} µm²/s (R² {fit["diff_r2"]:.2f})')
    ax.set_xlabel('distance from the earliest-rising bin (µm)')
    ax.set_ylabel('half-max onset after the encounter (s)')
    ax.legend(fontsize=8)
    ax.set_title('onset lag vs distance (colour = A-P position)', fontsize=9, loc='left')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- one fit
def fig_training(fitd: dict):
    """Loss curves and the trajectories of D and k during the full-data fit and the folds."""
    import matplotlib.pyplot as plt
    npde = _np()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    full = fitd['full']
    x = np.arange(len(full['loss_curve'])) * npde.EVAL_EVERY
    ax[0].plot(x, full['loss_curve'], label='train (noise units)')
    if len(full['val_curve']):
        ax[0].plot(x[:len(full['val_curve'])], full['val_curve'], label='monitoring windows (interleaved)')
    ax[0].set_yscale('log')
    ax[0].set_xlabel('Adam step')
    ax[0].set_ylabel('weighted MSE / noise²')
    ax[0].legend(fontsize=8)
    ax[1].plot(x, full['D_traj'], color='k', label='full fit')
    ax[2].plot(x, full['k_traj'], color='k')
    folds = fitd.get('folds') or {}
    for f, r in (folds.items() if isinstance(folds, dict) else enumerate(folds)):   # load_fit stores the folds as a list
        xf = np.arange(len(r['D_traj'])) * npde.EVAL_EVERY
        ax[1].plot(xf, r['D_traj'], color=NULL_C, lw=0.8)
        ax[2].plot(xf, r['k_traj'], color=NULL_C, lw=0.8)
    ax[1].set_ylabel('D (µm²/s)')
    ax[2].set_ylabel('k (1/s)')
    for a in ax[1:]:
        a.set_xlabel('Adam step')
    ax[1].legend(fontsize=8)
    fig.suptitle(f'{fitd["signal"]} · {npde.MODEL_LABELS.get(fitd["model"], fitd["model"])} · D_fixed {fitd.get("D_fixed")}', fontsize=9, x=0.01, ha='left')
    fig.tight_layout()
    return fig


def fig_fit_snapshots(inp: dict, fitd: dict, rel_s=None):
    """Observed / model (rolling in-sample prediction, lead 1–10 frames) / weighted residual at six times."""
    import matplotlib.pyplot as plt
    frames = snap_frames(inp, rel_s)
    ext = extent(inp)
    pm = np.asarray(fitd['full']['pred_movie'], np.float32)
    n = len(frames)
    fig, axes = plt.subplots(3, n, figsize=(2.6 * n, 6.2), squeeze=False)
    lo, hi = _lims(inp['S'][inp['ok']][:, inp['er']])
    sig = np.where(inp['er'], inp['sigma_map'], np.nan)
    for i, f in enumerate(frames):
        _im(axes[0, i], inp['S'][f], CM['signal'], lo, hi, f't = {inp["t"][f]:+.0f} s' + (' observed' if i == 0 else ''), cbar=i == n - 1, label='ΔR/R₀', ext=ext)
        _im(axes[1, i], pm[f], CM['signal'], lo, hi, 'model' if i == 0 else '', cbar=i == n - 1, label='ΔR/R₀', ext=ext)
        _im(axes[2, i], (pm[f] - inp['S'][f]) / sig, CM['fluc'], -4, 4, 'residual / noise σ' if i == 0 else '', cbar=i == n - 1, label='SD', ext=ext)
    fig.suptitle(f'{fitd["signal"]} · {_np().MODEL_LABELS.get(fitd["model"], fitd["model"])} · D = {fitd["full"]["params"]["D"]:.0f} µm²/s, '
                 f'k = {fitd["full"]["params"]["k"]:.4f} /s · in-sample R² {fitd["full"].get("train_r2", np.nan):.3f}', fontsize=9, x=0.01, ha='left')
    fig.tight_layout()
    return fig


def fig_r2_map(inp: dict, fitd: dict):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
    ext = extent(inp)
    _im(ax[0], np.where(inp['er'], fitd['full']['r2_map'], np.nan), CM['rel'], 0, 1, 'per-pixel in-sample R² of the rolling prediction', label='R²', ext=ext)
    for k, m in inp['rois'].items():
        if (m & inp['er']).any():
            _roi_outline(ax[0], m & inp['dom'], ext, 'w', 0.4)
    v = fitd['full']['r2_map'][inp['er']]
    ax[1].hist(v[np.isfinite(v)], bins=50, color='#1b7837')
    ax[1].set_xlabel('per-pixel R²')
    ax[1].set_ylabel('pixels')
    fig.tight_layout()
    return fig


def fig_roi_traces(inp: dict, fitd: dict, rois=None):
    """Observed vs model ROI mean time courses (rolling prediction) and the fitted source per ROI."""
    import matplotlib.pyplot as plt
    npde = _np()
    rois = rois or [k for k in npde.ROI_ORDER[:5] if k in fitd['full'].get('obs_roi', {})]
    fig, axes = plt.subplots(len(rois), 1, figsize=(11, 1.7 * len(rois)), sharex=True, squeeze=False)
    for ax, k in zip(axes[:, 0], rois):
        ax.plot(inp['t'], fitd['full']['obs_roi'][k], color='k', lw=0.9, label='observed')
        ax.plot(inp['t'], fitd['full']['pred_roi'][k], color='#d95f02', lw=0.9, label='model (lead 1–10 frames)')
        if 'R_roi' in fitd['full'] and k in fitd['full']['R_roi']:
            a2 = ax.twinx()
            a2.fill_between(inp['t'], 0, fitd['full']['R_roi'][k], color='#1b7837', alpha=0.25, lw=0, label='fitted source R')
            a2.set_ylabel('R (ΔR/R₀ /s)', color='#1b7837', fontsize=8)
            a2.spines['right'].set_visible(True)
        _enc_line(ax, inp)
        ax.set_ylabel(f'{k.replace("_", " ")}\nΔR/R₀', fontsize=8)
    axes[0, 0].legend(fontsize=8, ncol=2, loc='upper right')
    axes[-1, 0].set_xlabel('time from the encounter (s)')
    fig.tight_layout()
    return fig


def fig_sources(inp: dict, fitd: dict, rfp=None):
    """The fitted source: component maps a_j (or the time-averaged neural field) over the domain and their time
    courses b_j(t); the uptake map when fitted."""
    import matplotlib.pyplot as plt
    npde = _np()
    full = fitd['full']
    ext = extent(inp)
    if 'a_maps' in full:
        A = np.asarray(full['a_maps'], np.float32)
        J = A.shape[0]
        fig = plt.figure(figsize=(3.2 * max(J, 2), 5.6))
        gs = fig.add_gridspec(2, max(J, 2), height_ratios=[1, 1])
        b = np.asarray(full['b'], np.float32)
        order = np.argsort(-(A.reshape(J, -1).sum(1) * b.sum(1)))
        for i, j in enumerate(order):
            ax = fig.add_subplot(gs[0, i])
            _im(ax, np.where(inp['dom'], A[j], np.nan), CM['signal'], 0, max(float(np.nanmax(A[j])), 1e-6), f'a_{i + 1}(x,y)', label='', ext=ext)
            for k in ('nerve_ring', 'procorpus'):
                if k in inp['rois']:
                    _roi_outline(ax, inp['rois'][k] & inp['dom'], ext, 'w', 0.4)
        ax = fig.add_subplot(gs[1, :])
        for i, j in enumerate(order):
            ax.plot(inp['t'], b[j], lw=1, label=f'b_{i + 1}(t)')
        _enc_line(ax, inp)
        ax.set_xlabel('time from the encounter (s)')
        ax.set_ylabel('b_j (ΔR/R₀ /s at a_j = 1)')
        ax.legend(fontsize=8, ncol=J)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw=dict(width_ratios=[1, 1.6]))
        _im(axes[0], np.where(inp['dom'], full['R_mean'], np.nan), CM['signal'], 0, float(np.nanpercentile(full['R_mean'][inp['dom']], 99.5)),
            'time-averaged neural source R̄(x,y)', label='ΔR/R₀ /s', ext=ext)
        for k, v in full.get('R_roi', {}).items():
            axes[1].plot(inp['t'], v, lw=1, label=k.replace('_', ' '))
        _enc_line(axes[1], inp)
        axes[1].set_xlabel('time from the encounter (s)')
        axes[1].set_ylabel('R (ΔR/R₀ /s, ROI mean)')
        axes[1].legend(fontsize=8, ncol=3)
    fig.suptitle(f'{fitd["signal"]} · {npde.MODEL_LABELS.get(fitd["model"], fitd["model"])} · f_pro = {full.get("f_pro", np.nan):.3f} '
                 f'(share of ∫∫R in the procorpus)', fontsize=9, x=0.01, ha='left')
    fig.tight_layout()
    return fig


def fig_kmap(inp: dict, fitd: dict):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    k = fitd['full']['kmap']
    _im(ax, np.where(inp['dom'], k, np.nan), CM['rel'], 0, float(np.nanpercentile(k[inp['dom']], 99)), 'uptake map k(x,y)', label='1/s', ext=extent(inp))
    fig.tight_layout()
    return fig


def fig_budget(table: pd.DataFrame, signal: str = 'dRR0_mean'):
    """Share of the observed ∂S/∂t energy attributed to each term of the fitted operator, per model."""
    import matplotlib.pyplot as plt
    npde = _np()
    d = table[(table['signal'] == signal) & (table['D_fixed'] == 'free') & (table['k_fixed'].isna())]
    fig, ax = plt.subplots(figsize=(7, 3))
    terms = ['diffusion', 'uptake', 'source', 'residual']
    x = np.arange(len(d))
    bottom = np.zeros(len(d))
    for term, c in zip(terms, ('#1f78b4', '#8c6bb1', '#1b7837', '0.75')):
        v = d.get(f'budget_{term}', pd.Series(np.zeros(len(d)))).to_numpy(float)
        ax.bar(x, v, bottom=0, color=c, alpha=0.8, label=term, width=0.18 + 0.2 * terms.index(term) * 0)
        bottom = bottom
    ax.set_xticks(x)
    ax.set_xticklabels([npde.MODEL_LABELS.get(m, m).split(' (')[0] for m in d['model']], fontsize=8)
    ax.set_ylabel('‖term‖² / ‖∂S/∂t‖²')
    ax.legend(fontsize=8)
    ax.set_title('budget of the observed rate of change (eroded pixels, ok pairs)', fontsize=9, loc='left')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- comparisons
def _rule_cols(table, rule, hs):
    return [f'{rule}_h{h}' for h in hs if f'{rule}_h{h}' in table]


def fig_forecast_r2(table: pd.DataFrame, signals=('dRR0_mean',), models=None, rules=('R0', 'Rf', 'Rt', 'Rn'), hs=None):
    """Held-out increment R² vs horizon for every model (colour) and signal (sensor solid, nulls grey), one panel per
    source rule. 0 = persistence; the shaded band is the bootstrap 95 % CI. Read: a curve above 0 and above the decay-
    only model at short horizons is predictive physics; the gap between R0 and Rf/Rt is what the source adds."""
    import matplotlib.pyplot as plt
    npde = _np()
    hs = list(npde.HORIZONS) if hs is None else list(hs)
    models = models or [m for m in npde.MODELS if m in set(table['model'])]
    free = table[(table['D_fixed'] == 'free') & (table['k_fixed'].isna()) & (~table['k_map'].astype(bool))]
    rules = [r for r in rules if any(c in table for c in _rule_cols(table, r, hs))]
    fig, axes = plt.subplots(1, len(rules), figsize=(4.2 * len(rules), 3.4), squeeze=False, sharey=True)
    dt = float(table.attrs.get('dt', 0.525))
    for ax, ru in zip(axes[0], rules):
        for sig in signals:
            for m in models:
                d = free[(free['signal'] == sig) & (free['model'] == m)]
                if d.empty:
                    continue
                r = d.iloc[0]
                y = np.array([r.get(f'{ru}_h{h}', np.nan) for h in hs], float)
                if not np.isfinite(y).any():
                    continue
                lo = np.array([r.get(f'{ru}_h{h}_lo', np.nan) for h in hs], float)
                hi = np.array([r.get(f'{ru}_h{h}_hi', np.nan) for h in hs], float)
                null = sig in npde.NULL_SIGNALS
                c = NULL_C if null else npde.MODEL_COLORS.get(m, 'k')
                ls = {'dRR0_mean': '-', 'dRR0': ':'}.get(sig, '--')
                ax.plot(np.array(hs) * dt, y, ls, color=c, marker='o', ms=3, lw=1.3 if not null else 0.9,
                        label=f'{m}' + ('' if sig == signals[0] else f' · {sig}'))
                ax.fill_between(np.array(hs) * dt, lo, hi, color=c, alpha=0.12 if not null else 0.06, lw=0)
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xlabel('forecast horizon (s)')
        ax.set_title(f'{ru}: {npde.RULE_LABELS.get(ru, ru)}', fontsize=9, loc='left')
        ax.set_xscale('log')
    axes[0, 0].set_ylabel('held-out increment R² (0 = persistence)')
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_profile_D(table: pd.DataFrame, signal: str = 'dRR0_mean', model: str = 'lowrank', nulls=('rfp', 'gfp', 'noise', 'shuffle', 'reverse'),
                  rule_hs=(('R0', 5), ('Rf', 5), ('Rt', 5), ('R0', 20), ('Rt', 20))):
    """Profile over the fixed D: training loss, held-out R² (per rule / horizon), the fitted k and λ = √(D/k) along the
    profile; the free fit is the vertical line; nulls in grey. Read: a flat profile = D not identified (bound only); a
    minimum / maximum = D identified; the same curve on RFP / noise must be flat."""
    import matplotlib.pyplot as plt
    npde = _np()
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    series = [(signal, '#00441b')] + [(n, NULL_C) for n in nulls]

    def prof(sig):
        d = table[(table['signal'] == sig) & (table['model'] == model) & (table['k_fixed'].isna()) & (~table['k_map'].astype(bool))].copy()
        fixed = d[d['D_fixed'] != 'free'].copy()
        fixed['Dv'] = fixed['D_fixed'].astype(float)
        return fixed.sort_values('Dv'), d[d['D_fixed'] == 'free']
    for sig, c in series:
        fixed, free = prof(sig)
        if fixed.empty:
            continue
        x = fixed['Dv'].to_numpy() + 1
        ax[0].plot(x, fixed['train_loss'], 'o-', ms=3, color=c, label=sig)
        for (ru, h), mk in zip(rule_hs, ('o', 's', '^', 'v', 'D')):
            col = f'{ru}_h{h}'
            if col in fixed and np.isfinite(fixed[col]).any():
                ax[1].plot(x, fixed[col], ls='-' if sig == signal else ':', marker=mk, ms=3, color=c, lw=1, label=f'{sig} {ru} h={h}' if sig == signal else None)
        ax[2].plot(x, fixed['k'], 'o-', ms=3, color=c, label=sig)
        ax[3].plot(x, fixed['lam_um'], 'o-', ms=3, color=c, label=sig)
        if not free.empty:
            for a in ax:
                a.axvline(free['D'].iloc[0] + 1, color=c, lw=0.8, ls='--')
    ax[0].set_ylabel('training loss (weighted MSE / noise²)')
    ax[1].set_ylabel('held-out increment R²')
    ax[1].axhline(0, color='k', lw=0.5)
    ax[2].set_ylabel('fitted k (1/s)')
    ax[3].set_ylabel('λ = √(D/k) (µm)')
    for a in ax:
        a.set_xscale('log')
        a.set_xlabel('D + 1 (µm²/s, fixed)')
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=6)
    fig.suptitle(f'profile over D ({model}; dashed = free fit)', fontsize=9, x=0.01, ha='left')
    fig.tight_layout()
    return fig


def fig_profile_k(table: pd.DataFrame, signal: str = 'dRR0_mean', model: str = 'lowrank', rule_hs=(('R0', 5), ('Rt', 5), ('R0', 20))):
    """Profile over the fixed k (D free): fitted D along the profile shows the (D, k) ridge."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    d = table[(table['signal'] == signal) & (table['model'] == model) & (table['k_fixed'].notna())].copy()
    if d.empty:
        ax[0].text(0.5, 0.5, 'no k-profile fits cached', ha='center')
        return fig
    d = d.sort_values('k_fixed')
    ax[0].plot(d['k_fixed'], d['train_loss'], 'o-', ms=3, color='#00441b')
    for (ru, h), mk in zip(rule_hs, ('o', '^', 'v')):
        col = f'{ru}_h{h}'
        if col in d:
            ax[1].plot(d['k_fixed'], d[col], marker=mk, ms=3, lw=1, label=f'{ru} h={h}')
    ax[2].plot(d['k_fixed'], d['D'], 'o-', ms=3, color='#00441b')
    for a in ax:
        a.set_xscale('log')
        a.set_xlabel('k (1/s, fixed)')
    ax[0].set_ylabel('training loss')
    ax[1].set_ylabel('held-out increment R²')
    ax[1].legend(fontsize=7)
    ax[2].set_ylabel('fitted D (µm²/s)')
    fig.tight_layout()
    return fig


def ladder_table(table: pd.DataFrame, signal: str = 'dRR0_mean', hs=(5, 20)) -> pd.DataFrame:
    """Headline table: one row per model on ``signal`` (free fits): D, k, λ, in-sample R², budget, f_pro and the
    held-out increment R² per rule at the horizons ``hs``."""
    d = table[(table['signal'] == signal) & (table['D_fixed'] == 'free') & (table['k_fixed'].isna())].copy()
    cols = ['model', 'k_map', 'D', 'D_fold_sd', 'k', 'k_fold_sd', 'lam_um', 'train_r2', 'budget_diffusion', 'budget_uptake', 'budget_source',
            'budget_residual', 'f_pro']
    cols += [f'{ru}_h{h}' for ru in ('R0', 'Rf', 'Rt', 'Rn') for h in hs if f'{ru}_h{h}' in d]
    return d[[c for c in cols if c in d]].set_index('model').round(4)


def fig_ladder(table: pd.DataFrame, signal: str = 'dRR0_mean', h: int = 5, rules=('R0', 'Rf', 'Rt', 'Rn')):
    """Dots: held-out increment R² at horizon h per model and rule on the sensor (colour) and on every null (grey)."""
    import matplotlib.pyplot as plt
    npde = _np()
    free = table[(table['D_fixed'] == 'free') & (table['k_fixed'].isna()) & (~table['k_map'].astype(bool))]
    models = [m for m in npde.MODELS if m in set(free['model'])]
    fig, ax = plt.subplots(figsize=(1.6 * len(models) + 3, 3.4))
    x = np.arange(len(models))
    for j, ru in enumerate(rules):
        col = f'{ru}_h{h}'
        if col not in free:
            continue
        for sig in sorted(set(free['signal'])):
            d = free[free['signal'] == sig].set_index('model')
            y = np.array([d[col].get(m, np.nan) for m in models], float)
            null = sig in npde.NULL_SIGNALS
            ax.plot(x + (j - 1.5) * 0.15, y, 'o' if not null else 'x', color=('k' if sig == signal else NULL_C) if (null or sig == signal) else '#5aae61',
                    ms=6 if not null else 4, label=f'{sig} {ru}' if (sig == signal or j == 0) else None, alpha=0.9 if not null else 0.6)
            if not null:
                lo = np.array([d.get(f'{col}_lo', pd.Series()).get(m, np.nan) for m in models], float)
                hi = np.array([d.get(f'{col}_hi', pd.Series()).get(m, np.nan) for m in models], float)
                ax.vlines(x + (j - 1.5) * 0.15, lo, hi, color='k' if sig == signal else '#5aae61', lw=0.8)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel(f'held-out increment R² at h = {h} frames')
    ax.legend(fontsize=7, ncol=2)
    ax.set_title('model ladder: sensor (black, CI) vs nulls (grey crosses); rule offsets R0 / Rf / Rt / Rn', fontsize=9, loc='left')
    fig.tight_layout()
    return fig


def fig_procorpus(inp: dict, fitd: dict):
    """The negative-control region: observed vs model procorpus trace and the fitted source there vs the nerve ring."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(10, 4), sharex=True)
    full = fitd['full']
    for k, c in (('procorpus', '#b2182b'), ('nerve_ring', '#00441b')):
        if k in full.get('obs_roi', {}):
            ax[0].plot(inp['t'], full['obs_roi'][k], color=c, lw=0.9, label=f'{k} observed')
            ax[0].plot(inp['t'], full['pred_roi'][k], color=c, lw=0.9, ls=':', label=f'{k} model')
        if k in full.get('R_roi', {}):
            ax[1].plot(inp['t'], full['R_roi'][k], color=c, lw=0.9, label=f'{k} source R')
    for a in ax:
        _enc_line(a, inp)
        a.legend(fontsize=8, ncol=2)
    ax[0].set_ylabel('ΔR/R₀')
    ax[1].set_ylabel('R (ΔR/R₀ /s)')
    ax[1].set_xlabel('time from the encounter (s)')
    ax[0].set_title(f'procorpus (no release sites expected): f_pro = {full.get("f_pro", np.nan):.3f}', fontsize=9, loc='left')
    fig.tight_layout()
    return fig


def fig_event_source(inp: dict, fitd: dict, roi: str = 'nerve_ring', win_s=(-20.0, 40.0), n_shift: int = 200, seed: int = 0):
    """Fitted source in one ROI aligned to the encounter and to reversal / forward onsets (behaviour table of the
    input), mean ± SEM, with a circular-shift null band."""
    import matplotlib.pyplot as plt
    from ..flow import flow as fl
    full = fitd['full']
    R = full.get('R_roi', {}).get(roi)
    D = inp.get('D')
    fig, ax = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    if R is None or D is None:
        ax[0].text(0.5, 0.5, 'no source / behaviour available', ha='center')
        return fig
    dt = inp['dt']
    rel = np.arange(int(win_s[0] / dt), int(win_s[1] / dt) + 1)
    state = D['state'].to_numpy(float) if 'state' in D else np.full(inp['T'], np.nan)
    events = {'encounter': np.array([inp['enc']]) if inp['enc'] is not None else np.array([], int),
              'reverse onset': fl.offsets(state, -1, dt), 'forward onset': fl.offsets(state, 1, dt)}
    rng = np.random.default_rng(seed)
    for a, (name, ev) in zip(ax, events.items()):
        ev = ev[(ev + rel[0] >= 0) & (ev + rel[-1] < inp['T'])]
        if ev.size == 0:
            a.set_title(f'{name}: none', fontsize=9, loc='left')
            continue
        M = np.stack([R[e + rel] for e in ev])
        m, s = M.mean(0), M.std(0) / np.sqrt(max(ev.size, 1))
        a.plot(rel * dt, m, color='#00441b', lw=1.3, label=f'{name} (n = {ev.size})')
        a.fill_between(rel * dt, m - s, m + s, color='#00441b', alpha=0.2, lw=0)
        nulls = []
        for _ in range(n_shift):
            sh = rng.integers(int(60 / dt), inp['T'] - int(60 / dt))
            Rs = np.roll(R, sh)
            nulls.append(np.stack([Rs[e + rel] for e in ev]).mean(0))
        nulls = np.array(nulls)
        a.fill_between(rel * dt, np.percentile(nulls, 2.5, 0), np.percentile(nulls, 97.5, 0), color=NULL_C, alpha=0.4, lw=0, label='shift null 95 %')
        a.axvline(0, color='k', lw=0.6, ls='--')
        a.set_xlabel(f'time from {name} (s)')
        a.legend(fontsize=7)
    ax[0].set_ylabel(f'R in {roi.replace("_", " ")} (ΔR/R₀ /s)')
    fig.tight_layout()
    return fig
