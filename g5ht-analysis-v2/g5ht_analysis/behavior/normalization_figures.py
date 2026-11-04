"""Figures of the normalisation / decoding study (``normalization.py``; notebook 03). Every function returns a Figure.

Conventions: sensor worms green, GFP controls purple (``GROUP_COLORS``); forward / reverse raster blue / red behind
time series only when ``normalization.SHADE`` (or ``shade=True``); one y / colour scale shared across worms where
amplitudes are compared.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from ..common.signals import savgol
from . import normalization as nd
from .normalization import (BEHAVIOUR_UNITS, BEHAVIOUR_VARS, DEC_LAGS_S, FEATURES, GROUP_COLORS, GROUPS, LP_CUTOFF_HZ,  # noqa: F401
                            METHOD_LABELS, METHODS, PRIMARY, SCHEME_COLORS, TARGET_LABELS, TARGETS, TAU_INT, _shade_states,
                            _t, by_group, int_col, normalise_all, sweep_tau, tight_x)


def raw_traces_figure(worms: dict, shade=None, figsize=(15, 9)):
    """Raw (centred) S of every worm on one ΔR/R scale (optionally over the forward/reverse raster)."""
    import matplotlib.pyplot as plt
    n = len(worms)
    fig, axes = plt.subplots(n, 1, figsize=figsize, sharey=True)
    for ax, (name, W) in zip(np.atleast_1d(axes), worms.items()):
        D = W['D']
        c = np.nanmean(D.S)
        _shade_states(ax, W, shade=shade)
        ax.plot(_t(W), D.S - c, c=GROUP_COLORS[W['group']], lw=0.4, alpha=0.5)
        ax.plot(_t(W), D.S_s - c, c=GROUP_COLORS[W['group']], lw=1.2)
        tight_x(ax, _t(W))
        ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=8, color=GROUP_COLORS[W['group']])
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel('time from encounter (s)')
    fig.suptitle('global S (ΔR/R, own mean removed), common y-scale', fontsize=10)
    fig.tight_layout(h_pad=0.1)
    return fig


def spread_figure(stats: pd.DataFrame, figsize=(15, 3.6)):
    """Per-worm SD, frame noise, null-region SD and the two ratios, sensor vs control."""
    import matplotlib.pyplot as plt
    cols = [('sd', 'SD of S (ΔR/R)'), ('noise', 'frame noise (ΔR/R)'), ('null_sd', 'null-region SD (ΔR/R)'),
            ('sd_over_noise', 'SD / noise'), ('sd_over_null', 'SD / null SD')]
    fig, axes = plt.subplots(1, len(cols), figsize=figsize)
    for ax, (c, lab) in zip(axes, cols):
        for i, g in enumerate(GROUPS):
            v = stats.loc[stats.group == g, c]
            ax.scatter(np.full(v.size, i) + np.linspace(-0.12, 0.12, v.size), v, c=GROUP_COLORS[g], s=22, zorder=3)
            ax.hlines(v.median(), i - 0.25, i + 0.25, color='k', lw=1.5)
        ax.set_xticks(range(len(GROUPS)), GROUPS)
        ax.set_title(lab, fontsize=9)
        ax.set_xlim(-0.6, len(GROUPS) - 0.4)
    fig.tight_layout()
    return fig


def method_spread_figure(worms: dict, figsize=(15, 3.6)):
    """SD of the normalised S per worm under every method (log scale) and the sensor/control median SD ratio:
    what each method does to the amplitude difference between the groups."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    labels = []
    for j, m in enumerate(METHODS):
        Wn = normalise_all(worms, m)
        sd = pd.Series({n: np.nanstd(W['D'].S) for n, W in Wn.items()})
        g = pd.Series({n: W['group'] for n, W in Wn.items()})
        for i, grp in enumerate(GROUPS):
            v = sd[g == grp].to_numpy()
            x = j + (i - 0.5) * 0.35 + np.linspace(-0.08, 0.08, v.size)
            ax.scatter(x, v, c=GROUP_COLORS[grp], s=16, zorder=3, label=grp if j == 0 else None)
        ratio = sd[g == 'g5ht'].median() / sd[g == 'gfp'].median() if (g == 'gfp').any() else np.nan
        labels.append(f'{METHOD_LABELS[m]}\ng5ht/gfp = {ratio:.2f}')
    ax.set_yscale('log')
    ax.set_xticks(range(len(METHODS)), labels, fontsize=8)
    ax.set_ylabel('SD of normalised S (log)')
    ax.legend(fontsize=8)
    ax.set_title('spread of the normalised signal per worm (each method in its own units: compare the gap '
                 'between groups, not the level)', fontsize=10)
    fig.tight_layout()
    return fig


def kymo_figure(worms: dict, method: str, pct: float = 98.0, names=None, height_per_worm: float = 2.1):
    """For one method: per worm (sensor left, control right) the normalised 5-HT kymograph (A-P column means,
    anterior at top) with ONE colour limit across all worms, the body-angle kymograph (head at top, own mean
    angle removed), and the normalised S_s on a shared y-axis over the forward/reverse raster."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    Wn = normalise_all(worms, method)
    names = list(names or Wn)
    cols = [[n for n in names if Wn[n]['group'] == g] for g in GROUPS]
    nrow = max(len(c) for c in cols)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        kv = np.concatenate([Wn[n]['kymo'][np.isfinite(Wn[n]['kymo'])] for n in names])
        klim = np.nanpercentile(np.abs(kv), pct)
        angs = {n: Wn[n]['angles'] - np.nanmean(Wn[n]['angles'], 1, keepdims=True) for n in names}
        alim = np.nanpercentile(np.abs(np.concatenate([a[np.isfinite(a)] for a in angs.values()])), pct)
        sv = np.concatenate([Wn[n]['D'].S_s.to_numpy() for n in names])
        slo, shi = np.nanpercentile(sv, [0.5, 99.5])
    tmax = max(_t(Wn[n]).max() for n in names)
    tmin = min(_t(Wn[n]).min() for n in names)
    fig = plt.figure(figsize=(18, height_per_worm * nrow + 1))
    gs = GridSpec(3 * nrow, 2, figure=fig, height_ratios=[1.0, 0.7, 0.55] * nrow, hspace=0.08, wspace=0.08,
                  top=1 - 0.6 / fig.get_figheight(), bottom=0.3 / fig.get_figheight(), left=0.06, right=0.88)
    ims = None
    for c, cn in enumerate(cols):
        for r, n in enumerate(cn):
            W = Wn[n]
            t = _t(W)
            ext = [t[0], t[-1]]
            a0, a1, a2 = (fig.add_subplot(gs[3 * r + i, c]) for i in range(3))
            ims = a0.imshow(W['kymo'].T, aspect='auto', cmap='RdBu_r', vmin=-klim, vmax=klim,
                            extent=[*ext, W['kymo'].shape[1], 0], interpolation='nearest')
            ima = a1.imshow(angs[n].T, aspect='auto', cmap='PuOr', vmin=-alim, vmax=alim,
                            extent=[*ext, angs[n].shape[1], 0], interpolation='nearest')
            _shade_states(a2, W)
            a2.plot(t, W['D'].S_s, c=GROUP_COLORS[W['group']], lw=1)
            a2.set_ylim(slo, shi)
            for a in (a0, a1, a2):
                a.set_xlim(t[0], t[-1])                # each worm fills its own axis
                a.tick_params(labelsize=6)
                if a is not a2 or r < len(cn) - 1:
                    a.set_xticklabels([])
            a0.set_yticks([])
            a1.set_yticks([])
            a0.set_ylabel(n, fontsize=8, rotation=0, ha='right', va='center', color=GROUP_COLORS[W['group']])
    fig.colorbar(ims, ax=fig.axes, fraction=0.012, pad=0.01, label=f'normalised dRR0 ({METHOD_LABELS[method]})')
    fig.colorbar(ima, ax=fig.axes, fraction=0.012, pad=0.04, label='body angle − mean (rad)')
    fig.suptitle(f'{METHOD_LABELS[method]}: 5-HT kymograph (one colour scale, ±{klim:.3g}) | body angle | '
                 f'normalised S    [left: g5ht, right: gfp]', fontsize=11, y=0.995)
    return fig


def trace_grid(worms: dict, methods=METHODS, shade=None, figsize=None, axes_fs=12):
    """Methods (rows) × worms (columns): normalised S_s over the forward/reverse raster, y shared within a row."""
    import matplotlib.pyplot as plt
    names = list(worms)
    figsize = figsize or (1.4 * len(names) + 1.5, 1.3 * len(methods) + 0.8)
    fig, axes = plt.subplots(len(methods), len(names), figsize=figsize, sharex='col', squeeze=False)
    for i, m in enumerate(methods):
        Wn = normalise_all(worms, m)
        sv = np.concatenate([W['D'].S_s.to_numpy() for W in Wn.values()])
        lo, hi = np.nanpercentile(sv, [0.5, 99.5])
        for j, n in enumerate(names):
            ax, W = axes[i, j], Wn[n]
            _shade_states(ax, W, alpha=0.3, shade=shade)
            ax.plot(_t(W), W['D'].S_s, c=GROUP_COLORS[W['group']], lw=1.0)
            ax.set_ylim(lo, hi)
            ax.set_xlim((_t(W)[0],_t(W)[-1]))
            ax.tick_params(labelsize=axes_fs)
            if j:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(n, fontsize=10, color=GROUP_COLORS[W['group']])
            if j == 0:
                ax.set_ylabel(METHOD_LABELS[m], fontsize=axes_fs)
    fig.suptitle('normalised S_s per method (rows share y)', fontsize=10)
    fig.tight_layout(h_pad=0.2, w_pad=0.1)
    return fig


def score_figure(res: pd.DataFrame, targets=TARGETS, figsize=None):
    """Held-out scores: one panel per (target, metric), methods on x, the schemes side by side. Bar = mean over
    test worms; grey box = mean shift-null mean … 95th percentile of that scheme (chance); dots = test worms,
    filled when the worm beats its own null (p < 0.05), open otherwise."""
    import matplotlib.pyplot as plt
    panels = [(t, k) for t in targets for k in PRIMARY[t]]
    fig, axes = plt.subplots(len(panels), 1, figsize=figsize or (16, 3.4 * len(panels)), squeeze=False)
    schemes = list(SCHEME_COLORS)
    w = 0.84 / len(schemes)
    for ax, (target, k) in zip(axes[:, 0], panels):
        R = res[res.target == target]
        for j, m in enumerate(METHODS):
            for s_i, s in enumerate(schemes):
                v = R[(R.method == m) & (R.scheme == s)]
                x0 = j + (s_i - (len(schemes) - 1) / 2) * w
                if v.empty:
                    continue
                ax.bar(x0, v[k].mean(), width=0.9 * w, color=SCHEME_COLORS[s], alpha=0.6,
                       label=s if j == 0 else None)
                lo, hi = v[f'null_mean_{k}'].mean(), v[f'null_95_{k}'].mean()
                ax.add_patch(plt.Rectangle((x0 - 0.45 * w, lo), 0.9 * w, hi - lo, color='0.55', alpha=0.45, lw=0,
                                           zorder=2))
                sig = (v[f'p_{k}'] < 0.05).to_numpy()
                ax.scatter(np.full(sig.sum(), x0), v[k][sig], s=10, c='k', zorder=3)
                ax.scatter(np.full((~sig).sum(), x0), v[k][~sig], s=10, facecolors='w', edgecolors='k', lw=0.6,
                           zorder=3)
        ax.axhline(0.5 if k == 'auc' else 0, c='k', lw=0.6)
        if k == 'r2':
            lo = np.nanpercentile(R[k], 2) if R[k].notna().any() else -1
            ax.set_ylim(max(lo - 0.05, -1.0), None)
        ax.set_xticks(range(len(METHODS)), [METHOD_LABELS[m] for m in METHODS], fontsize=8)
        ax.set_ylabel(f"{TARGET_LABELS.get(target, target)}\n{k}", fontsize=8)
        ax.legend(fontsize=7, ncol=len(schemes), loc='upper right', title='train>test', title_fontsize=7)
    fig.suptitle('decoding from global S (lagged S_s, dS), held-out worms. Grey box = chance (shift-null mean … 95th '
                 'pct); filled dot = worm beats its own null (p < 0.05)', fontsize=10)
    fig.tight_layout()
    return fig


def tau_sweep_figure(res: pd.DataFrame, method: str = 'z_pooled', metric: str = 'r', figsize=(11, 4)):
    """Decoding score vs the integration time of the velocity target (0 = instantaneous): mean ± SEM over test
    worms per scheme, with the mean shift-null 95th percentile dashed."""
    import matplotlib.pyplot as plt
    R = res[(res.method == method) & res.target.str.startswith('vel')].copy()
    R['tau'] = R.target.map(sweep_tau)
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, sch in zip(axes, (('g5ht>g5ht', 'gfp>gfp', 'all>g5ht', 'all>gfp'), ('g5ht>gfp', 'gfp>g5ht'))):
        for s in sch:
            v = R[R.scheme == s].groupby('tau')
            mu, se = v[metric].mean(), v[metric].sem()
            ax.errorbar(mu.index, mu, se, c=SCHEME_COLORS[s], lw=1.6, marker='o', ms=4, capsize=2, label=s)
            ax.plot(mu.index, v[f'null_95_{metric}'].mean(), c=SCHEME_COLORS[s], ls='--', lw=0.9)
        ax.axhline(0, c='k', lw=0.5)
        ax.set_xscale('symlog', linthresh=5)
        ax.set_xticks(sorted(R.tau.unique()), [f'{t:g}' for t in sorted(R.tau.unique())])
        ax.set_xlabel('velocity integration time τ (s); 0 = instantaneous')
        ax.legend(fontsize=7)
    axes[0].set_title('within group and pooled', fontsize=9)
    axes[1].set_title('transfer between groups', fontsize=9)
    axes[0].set_ylabel(f'held-out {metric} (dashed = null 95th pct)')
    fig.suptitle(f'on which timescale does S carry velocity? ({METHOD_LABELS[method]})', fontsize=10)
    fig.tight_layout()
    return fig


def kernel_figure(kernels: dict, method: str, target: str, figsize=(12, 3.6)):
    """Readout kernels (standardised coefficients vs lag) of the whole-group g5ht and gfp fits, with the
    worm-bootstrap 5–95% band. Positive lag = the signal precedes the behaviour."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(FEATURES), figsize=figsize, sharey=True)
    for i, (ax, f) in enumerate(zip(axes, FEATURES)):
        for g in GROUPS:
            k = kernels.get(f'{method}|{target}|{g}')
            if k is None:
                continue
            b = kernels[f'{method}|{target}|{g}|boot'][:, i]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                lo, hi = np.nanpercentile(b, [5, 95], axis=0)
            ax.fill_between(DEC_LAGS_S, lo, hi, color=GROUP_COLORS[g], alpha=0.2, lw=0)
            ax.plot(DEC_LAGS_S, k[i], c=GROUP_COLORS[g], lw=1.6, label=g)
        ax.axhline(0, c='k', lw=0.5)
        ax.axvline(0, c='k', lw=0.5, ls=':')
        ax.set_xlabel('lag (s): ← signal after behaviour | signal before behaviour →')
        ax.set_title(f, fontsize=9)
    axes[0].set_ylabel('standardised coefficient')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'{target} readout kernels, {METHOD_LABELS[method]}', fontsize=10)
    fig.tight_layout()
    return fig


def prediction_figure(worms: dict, preds: dict, method: str, target: str = 'vel_lp', names=None, res=None,
                      shade=None, figsize=None):
    """Actual target (black) and the held-out within-group prediction (solid) on the left axis; the other
    group's model (dashed) on its own right axis, since its scale can be far off and would squash the rest.
    With ``res`` each panel shows the within-group r and its shift-null p."""
    import matplotlib.pyplot as plt
    names = list(names or worms)
    figsize = figsize or (15, 1.8 * len(names) + 0.6)
    fig, axes = plt.subplots(len(names), 1, figsize=figsize, squeeze=False)
    for ax, n in zip(axes[:, 0], names):
        W = worms[n]
        g = W['group']
        o = 'gfp' if g == 'g5ht' else 'g5ht'
        t = _t(W)
        _shade_states(ax, W, alpha=0.25, shade=shade)
        ax.plot(t, W['D'][target], c='k', lw=1, label=f'actual {target}')
        p = preds.get(f'{method}|{target}|{g}>{g}|{n}')
        if p is not None:
            ax.plot(t, p, c=GROUP_COLORS[g], lw=1.4, label=f'{g}-trained (held out)')
        p = preds.get(f'{method}|{target}|{o}>{g}|{n}')
        if p is not None:
            a2 = ax.twinx()
            a2.plot(t, p, c=GROUP_COLORS[o], lw=1.1, ls='--')
            a2.tick_params(labelsize=7, colors=GROUP_COLORS[o])
            a2.set_ylabel(f'{o}-trained', fontsize=7, color=GROUP_COLORS[o])
            ax.plot([], [], c=GROUP_COLORS[o], ls='--', label=f'{o}-trained (right axis)')
        tight_x(ax, t)
        if res is not None:
            r = res[(res.method == method) & (res.target == target) & (res.scheme == f'{g}>{g}') & (res.worm == n)]
            if len(r):
                r = r.iloc[0]
                ax.text(0.005, 0.95, f"within-group r = {r['r']:.2f} (null 95th {r['null_95_r']:.2f}, p = {r['p_r']:.3f})",
                        transform=ax.transAxes, fontsize=7, va='top', bbox=dict(fc='w', ec='none', alpha=0.7))
        ax.set_ylabel(n, fontsize=8, rotation=0, ha='right', va='center', color=GROUP_COLORS[g])
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc='upper right', ncol=3)
    axes[-1, 0].set_xlabel('time from encounter (s)')
    fig.suptitle(f'held-out predictions of {TARGET_LABELS.get(target, target)}, {METHOD_LABELS[method]}', fontsize=10)
    fig.tight_layout(h_pad=0.2)
    return fig


def lowpass_figure(worms: dict, name: str = None, figsize=None):
    """Justify the low-pass cutoffs: top row, Welch PSD of each raw variable (thin = worms, thick = group mean)
    with the cutoff dashed; middle row, raw (grey) and filtered (colour) traces of one worm, each variable on its
    own axis; bottom row, the fraction of each worm's variance the filter removes."""
    import matplotlib.pyplot as plt
    from scipy.signal import welch
    raw = {'vel_lp': 'velocity', 'speed_lp': None, 'head_curv_lp': 'head_curv', 'head_move': None,
           'pump_lp': 'pumping'}
    cut = {'vel_lp': LP_CUTOFF_HZ['velocity'], 'speed_lp': LP_CUTOFF_HZ['velocity'],
           'head_curv_lp': LP_CUTOFF_HZ['head_curv'], 'head_move': LP_CUTOFF_HZ['head_move'],
           'pump_lp': LP_CUTOFF_HZ['pumping']}
    name = name or next(iter(worms))
    V = list(BEHAVIOUR_VARS)
    figsize = figsize or (3.4 * len(V), 9)
    fig, axes = plt.subplots(3, len(V), figsize=figsize, gridspec_kw={'height_ratios': [1.2, 1, 0.9]})

    def raw_of(D, v):
        if v == 'speed_lp':
            return np.abs(D['velocity'].to_numpy(float))
        if v == 'head_move':
            return np.abs(savgol(D['head_curv'].to_numpy(float), 5, D.attrs['dt'], deriv=1))
        return D[raw[v]].to_numpy(float)

    for j, v in enumerate(V):
        ax = axes[0, j]
        for g in GROUPS:
            P = []
            for n in by_group(worms, g):
                D = worms[n]['D']
                x = raw_of(D, v)
                if np.isfinite(x).sum() < 128:     # worm without this variable (e.g. no pumps.csv)
                    continue
                x = np.nan_to_num(x - np.nanmean(x))
                f, p = welch(x, fs=1 / worms[n]['dt'], nperseg=128)      # one frequency grid for every worm
                P.append(p / p.sum())
                ax.semilogy(f, p / p.sum(), c=GROUP_COLORS[g], lw=0.5, alpha=0.4)
            if P:
                ax.semilogy(f, np.mean(P, 0), c=GROUP_COLORS[g], lw=2, label=f'{g} (n = {len(P)})')
        ax.axvline(cut[v], c='k', ls='--', lw=1, label=f'cutoff {cut[v]:g} Hz')
        ax.set_xlim(f[0], f[-1])
        ax.set_xlabel('frequency (Hz)')
        ax.set_title(f'{BEHAVIOUR_VARS[v]}: power spectrum (raw)', fontsize=9)
        ax.legend(fontsize=7)
        W = worms[name]
        D = W['D']
        t = _t(W)
        ax = axes[1, j]
        ax.plot(t, raw_of(D, v), c='0.65', lw=0.6, label='raw')
        ax.plot(t, D[v], c=GROUP_COLORS[W['group']], lw=1.3, label='filtered')
        tight_x(ax, t)
        ax.set_xlabel('time from encounter (s)')
        ax.set_ylabel(BEHAVIOUR_UNITS[v], fontsize=8)
        ax.set_title(f'{name}', fontsize=9)
        ax.legend(fontsize=7)
        ax = axes[2, j]
        for i, g in enumerate(GROUPS):
            fr = []
            for n in by_group(worms, g):
                D = worms[n]['D']
                x, y = raw_of(D, v), D[v].to_numpy(float)
                m = np.isfinite(x) & np.isfinite(y)
                fr.append(np.var(x[m] - y[m]) / np.var(x[m]) if m.sum() > 10 and np.var(x[m]) > 0 else np.nan)
            ax.scatter(np.full(len(fr), i) + np.linspace(-0.12, 0.12, len(fr)), fr, c=GROUP_COLORS[g], s=18)
        ax.set_xticks(range(len(GROUPS)), GROUPS)
        ax.set_xlim(-0.6, len(GROUPS) - 0.4)
        ax.set_ylim(0, 1)
        ax.set_ylabel('variance removed', fontsize=8)
    axes[0, 0].set_ylabel('relative power')
    fig.suptitle('low-pass filtering of the behaviour variables (zero-phase Butterworth, order 4, on the volume clock '
                 f'fs = {1 / worms[name]["dt"]:.2f} Hz)', fontsize=10)
    fig.tight_layout()
    return fig


def fig_trace_grid_subset(worms: dict, names=('worm001', 'worm002', 'worm003', 'worm004', 'worm005', 'ctrl001',
                                              'ctrl002', 'ctrl003', 'ctrl004', 'ctrl005'),
                          methods=('z_pooled',), figsize=(22, 2)):
    """The lab-meeting version of ``trace_grid``: a chosen subset of worms, no raster (notebook 03 section 3)."""
    use = {k: worms[k] for k in names if k in worms}
    return trace_grid(use, methods=methods, shade=False, figsize=figsize)
