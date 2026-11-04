"""Figures for the spatiotemporal-kernel analysis (``kernel_decode.py``). Conventions as in
``spatiotemporal_figures``: sensor green, GFP purple, grey = null, anterior at the top of every kymograph-like map."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import kernel_decode as kd
from . import spatiotemporal as st
from . import spatiotemporal_figures as stf

GC, GLAB, NULL_C = stf.GC, stf.GLAB, stf.NULL_C
MODEL_LABELS = {'L': 'L: level β(x)·m0', 'S': 'S: rank-1 (spatial weighting)', 'F': 'F: full W(x, τ)',
                'PC1': 'PC1: mode 1', 'PC3': 'PC3: modes 1–3', 'PC3s': 'PC3s: modes 2–3 shifted',
                'L+move': 'L + movement', 'L+move_s': 'L + shifted movement', 'F_shuffle': 'F, bins shuffled',
                'F_lagrev': 'F, lags reversed'}
TLAB = dict(st.BEH_LABELS, head_curv_lp='head curvature', head_move='head movement')


def _groups(tab):
    return {n: tab[tab.worm == n].group.iloc[0] for n in tab.worm.unique()}


def _paired(ax, tab, models, key, x0=0, label_models=True):
    """Per-worm values joined across ``models`` (sensor green, GFP purple), group means as black bars."""
    groups = _groups(tab)
    for gi, g in enumerate(st.GROUPS):
        ns = [n for n in groups if groups[n] == g]
        base = x0 + gi * (len(models) + 1)
        M = []
        for n in ns:
            h = tab[tab.worm == n].set_index('model')
            v = [h.loc[m, key] if m in h.index else np.nan for m in models]
            M.append(v)
            ax.plot(base + np.arange(len(models)), v, c=GC[g], lw=0.7, alpha=0.6)
            ax.scatter(base + np.arange(len(models)), v, c=GC[g], s=16, zorder=3)
            if f'null95' in h and key in ('value',):
                ax.scatter(base + np.arange(len(models)), [h.loc[m, 'null95'] if m in h.index else np.nan for m in models],
                           marker='_', c=NULL_C, s=40, zorder=2)
        if M:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                mean = np.nanmean(np.array(M, float), 0)
            ax.hlines(mean, base + np.arange(len(models)) - 0.3, base + np.arange(len(models)) + 0.3, color='k', lw=2, zorder=4)
        ax.text(base + (len(models) - 1) / 2, 1.01, GLAB[g], transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=7, color=GC[g])
    ticks = [x0 + gi * (len(models) + 1) + i for gi in range(2) for i in range(len(models))]
    ax.set_xticks(ticks)
    ax.set_xticklabels([m for _ in range(2) for m in models] if label_models else [''] * len(ticks), fontsize=8)


def fig_models_paired(tab: pd.DataFrame, targets=kd.TARGETS, models=('L', 'S', 'F', 'PC1', 'PC3', 'PC3s'), figsize=None):
    """Top: within-worm held-out score (block-centred R², AUC for reversal) per model, worms joined, grey = shift
    null 95 %. Bottom: the paired difference to L per worm (dots), group mean (bar), the paired-null 95 % of the
    difference (grey tick) and the count of worms above zero."""
    import matplotlib.pyplot as plt
    figsize = figsize or (3.3 * len(targets) + 1, 7)
    fig, ax = plt.subplots(2, len(targets), figsize=figsize, squeeze=False, gridspec_kw=dict(height_ratios=[1.2, 1]))
    for j, t in enumerate(targets):
        h = tab[(tab.target == t) & (tab.model.isin(models))]
        if not len(h):
            continue
        _paired(ax[0, j], h, list(models), 'value')
        ax[0, j].axhline(0.5 if t == 'is_reverse' else 0, c='k', lw=0.5)
        ax[0, j].set_title(TLAB.get(t, t), fontsize=10, pad=14)
        ax[0, j].set_ylabel('held-out ' + ('AUC' if t == 'is_reverse' else 'R² (block-centred)'))
        ax[0, j].tick_params(axis='x', labelrotation=90)
        groups = _groups(h)
        for gi, g in enumerate(st.GROUPS):
            ns = [n for n in groups if groups[n] == g]
            for i, m in enumerate([m for m in models if m != 'L']):
                d = np.array([h[(h.worm == n) & (h.model == m)].delta_vs_L.iloc[0] if ((h.worm == n) & (h.model == m)).any() else np.nan for n in ns], float)
                n95 = np.array([h[(h.worm == n) & (h.model == m)].delta_null95.iloc[0] if ((h.worm == n) & (h.model == m)).any() else np.nan for n in ns], float)
                x0 = gi * (len(models)) + i
                ax[1, j].bar(x0, np.nanmean(d) if d.size else np.nan, 0.6, color=GC[g], alpha=0.4, lw=0)
                ax[1, j].scatter(np.full(d.size, x0) + np.linspace(-0.15, 0.15, d.size), d, c=GC[g], s=14, zorder=3)
                ax[1, j].scatter([x0], [np.nanmean(n95)], marker='_', c='k', s=60, zorder=4)
                if d.size:
                    ax[1, j].text(x0, np.nanmax(d) + 0.01, f'{int(np.nansum(d > 0))}/{int(np.isfinite(d).sum())}', ha='center', fontsize=6)
        ax[1, j].set_xticks([gi * len(models) + i for gi in range(2) for i in range(len(models) - 1)])
        ax[1, j].set_xticklabels([f'{m}−L' for _ in range(2) for m in models if m != 'L'], fontsize=7, rotation=90)
        ax[1, j].axhline(0, c='k', lw=0.5)
        ax[1, j].set_ylabel('Δ vs L (paired per worm)')
    fig.suptitle('within-worm decoding: level alone (L) vs spatial weighting (S) vs full spatiotemporal kernel (F) vs PC modes; '
                 'black tick = paired null 95 %', fontsize=10)
    fig.tight_layout()
    return fig


def fig_controls(tab: pd.DataFrame, targets=kd.TARGETS, figsize=None):
    """F − L next to its controls: bins shuffled (mean over permutations), lags reversed, and L + movement features
    vs L + shifted movement; per worm, sensor vs GFP."""
    import matplotlib.pyplot as plt
    figsize = figsize or (3.3 * len(targets) + 1, 4.6)
    fig, ax = plt.subplots(1, len(targets), figsize=figsize, squeeze=False)
    cols = [('F', 'F'), ('F_shuffle', 'F, bins shuffled'), ('F_lagrev', 'F, lags reversed'), ('L+move', 'L + movement'), ('L+move_s', 'L + shifted movement')]
    for j, t in enumerate(targets):
        a = ax[0, j]
        h = tab[tab.target == t].copy()
        h['model'] = h.model.str.replace(r'F_shuffle\d', 'F_shuffle', regex=True)
        h = h.groupby(['worm', 'group', 'model'], as_index=False)[['delta_vs_L', 'delta_null95']].mean()
        groups = _groups(h)
        for gi, g in enumerate(st.GROUPS):
            ns = [n for n in groups if groups[n] == g]
            for i, (m, lab) in enumerate(cols):
                d = np.array([h[(h.worm == n) & (h.model == m)].delta_vs_L.iloc[0] if ((h.worm == n) & (h.model == m)).any() else np.nan for n in ns], float)
                x0 = gi * (len(cols) + 1) + i
                a.bar(x0, np.nanmean(d) if d.size else np.nan, 0.6, color=GC[g], alpha=0.4, lw=0)
                a.scatter(np.full(d.size, x0) + np.linspace(-0.15, 0.15, d.size), d, c=GC[g], s=14, zorder=3)
        a.set_xticks([gi * (len(cols) + 1) + i for gi in range(2) for i in range(len(cols))])
        a.set_xticklabels([lab for _ in range(2) for _, lab in cols], fontsize=6, rotation=60, ha='right')
        a.text(2, 1.01, GLAB['g5ht'], transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=GC['g5ht'])
        a.text(2 + len(cols) + 1, 1.01, GLAB['gfp'], transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=GC['gfp'])
        a.axhline(0, c='k', lw=0.5)
        a.set_title(TLAB.get(t, t), fontsize=10)
        a.set_ylabel('Δ vs L (held-out R² / AUC)')
    fig.suptitle('controls: does the gain over L need the A-P arrangement (shuffle), the lag order (reversal), or explicit movement features?', fontsize=10)
    fig.tight_layout()
    return fig


def fig_kernels(cached: dict, target='speed_lp', names=None, figsize=None, pct=98):
    """The learned spatiotemporal weight map W(x, τ) of the full model per worm (τ < 0: the signal after the
    behaviour), its rank-1 factors a(x) (right) and b(τ) (bottom) and the level kernel h_L(τ) (dashed)."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    names = names or [n for n in cached if target in cached[n].get('kernels', {}) and 'W_F' in cached[n]['kernels'][target]]
    ncol = min(5, max(1, len(names)))
    nrow = int(np.ceil(len(names) / ncol))
    figsize = figsize or (3.2 * ncol + 1, 3.2 * nrow + 0.6)
    fig = plt.figure(figsize=figsize)
    if not names:
        return fig
    gs = GridSpec(nrow, ncol, figure=fig, hspace=0.6, wspace=0.45)
    lag = kd.LAG_GRID_S
    for k, n in enumerate(names):
        lim = np.nanpercentile(np.abs(cached[n]['kernels'][target]['W_F']), pct) or 1     # each worm on its own scale
        sub = gs[k // ncol, k % ncol].subgridspec(2, 2, width_ratios=[3, 1], height_ratios=[3, 1], wspace=0.08, hspace=0.1)
        kern = cached[n]['kernels'][target]
        x = cached[n]['x'] if 'x' in cached[n] else st.ap_um(np.arange(kern['W_F'].shape[0]) * st.COARSE + 31)
        a = fig.add_subplot(sub[0, 0])
        a.imshow(kern['W_F'], aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim, extent=[lag[0], lag[-1], x[-1], x[0]])
        a.axvline(0, c='k', lw=0.4, ls=':')
        a.set_title(n, fontsize=8, color=GC[cached[n]['decode'].group.iloc[0]])
        a.tick_params(labelbottom=False, labelsize=7)
        a.set_ylabel('A-P (µm)', fontsize=7)
        r = fig.add_subplot(sub[0, 1], sharey=a)
        if 'a_S' in kern:
            r.plot(kern['a_S'], x, c='k', lw=1)
        r.axvline(0, c='k', lw=0.4)
        r.tick_params(labelleft=False, labelsize=6)
        r.set_title('a(x)', fontsize=7)
        b = fig.add_subplot(sub[1, 0], sharex=a)
        if 'b_S' in kern:
            b.plot(lag, kern['b_S'], c='k', lw=1, label='b(τ) of S')
        if 'h_L' in kern:
            b.plot(lag, kern['h_L'], c='0.5', lw=1, ls='--', label='h_L(τ)')
        b.axhline(0, c='k', lw=0.4)
        b.tick_params(labelsize=6)
        b.set_xlabel('lag τ (s); < 0 = signal after behaviour', fontsize=7)
        if k == 0:
            b.legend(fontsize=6, loc='upper left')
    fig.suptitle(f'learned decoding kernels for {TLAB.get(target, target)}: W(x, τ) of F (colour, each worm on its own scale), '
                 f'rank-1 factors of S, level kernel h_L (dashed)', fontsize=10)
    return fig


def fig_encoding_rank(etab: pd.DataFrame, inp: str = 'speed_lp', figsize=(13, 3.9)):
    """Behaviour ``inp`` → kymograph: held-out explained variance summed over bins (pooled SD²) for the rank-1
    kernel, the full kernel, and the full kernel applied to the level kymograph; per worm joined; grey = shift null
    95 %. Middle: full − rank-1 per worm with the paired null (black tick). Right: the same as a fraction."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1.6, 0.9, 1.2]))
    e = etab[etab['input'] == inp].copy()
    e['model'] = e.output + '|' + e.model
    models = ['kymo|rank1', 'kymo|full', 'level|full']
    e['value'] = e.ev_total
    _paired(ax[0], e, models, 'value')
    ax[0].set_xticklabels(['K rank-1', 'K full', 'level full'] * 2, fontsize=7)
    ax[0].set_ylabel('held-out explained variance Σ_x (pooled SD²)')
    ax[0].set_title('how much of the kymograph behaviour explains', fontsize=9)
    groups = _groups(e)
    for gi, g in enumerate(st.GROUPS):
        ns = [n for n in groups if groups[n] == g]
        d = np.array([e[(e.worm == n) & (e.model == 'kymo|full')].delta_vs_rank1.iloc[0] for n in ns], float)
        n95 = np.array([e[(e.worm == n) & (e.model == 'kymo|full')].delta_null95.iloc[0] for n in ns], float)
        ax[1].bar(gi, np.nanmean(d), 0.5, color=GC[g], alpha=0.4, lw=0)
        ax[1].scatter(np.full(d.size, gi) + np.linspace(-0.12, 0.12, d.size), d, c=GC[g], s=16, zorder=3)
        ax[1].scatter([gi], [np.nanmean(n95)], marker='_', c='k', s=60, zorder=4)
        ax[1].text(gi, np.nanmax(d) * 1.05 if d.size and np.nanmax(d) > 0 else 0.01, f'{int(np.nansum(d > 0))}/{d.size} > 0', ha='center', fontsize=7)
        rows_ = [e[(e.worm == n) & (e.model == 'kymo|full')].iloc[0] for n in ns]
        frac = np.array([r.delta_vs_rank1 / r.ev_total if (r.ev_total > r.null95 and r.ev_total > 0) else np.nan for r in rows_], float)
        ax[2].scatter(np.full(frac.size, gi) + np.linspace(-0.12, 0.12, frac.size), np.clip(frac, -1, 1), c=GC[g], s=16, zorder=3)
        if np.isfinite(frac).any():
            ax[2].hlines(np.nanmedian(frac), gi - 0.25, gi + 0.25, color='k', lw=1.6)
            ax[2].text(gi, -0.95, f'{int(np.isfinite(frac).sum())} worms\nabove chance', ha='center', fontsize=7)
    for a in ax[1:]:
        a.set_xticks([0, 1]); a.set_xticklabels(['g5HT', 'GFP']); a.axhline(0, c='k', lw=0.5)
    ax[1].set_ylabel('full − rank-1 (pooled SD²)')
    ax[1].set_title('what lag-dependent spatial structure adds', fontsize=9)
    ax[2].set_ylabel('(full − rank-1) / full')
    ax[2].set_ylim(-1, 1)
    ax[2].set_title('as a fraction of the explained variance\n(worms whose explained variance beats chance)', fontsize=9)
    fig.suptitle(f'encoding {TLAB.get(inp, inp)} → kymograph: one temporal response scaled along the axis (rank-1) vs different timing at different places (full)', fontsize=10)
    fig.tight_layout()
    return fig


def fig_encoding_kernels(cached: dict, inp='speed_lp', names=None, figsize=None, pct=98):
    """H_b(x, τ) of the full encoding kernel per worm: the kymograph change per unit of behaviour τ s earlier."""
    import matplotlib.pyplot as plt
    names = names or [n for n in cached if f'H_{inp}' in cached[n].get('enc_kernels', {})]
    ncol = min(5, max(1, len(names)))
    nrow = int(np.ceil(len(names) / ncol))
    figsize = figsize or (2.6 * ncol + 1.5, 2.4 * nrow + 0.8)
    fig, ax = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)
    if not names:
        return fig
    lag = kd.ENC_LAG_GRID_S
    allH = np.concatenate([cached[n]['enc_kernels'][f'H_{inp}'].ravel() for n in names])
    lim = np.nanpercentile(np.abs(allH), pct) or 1
    im = None
    for k, n in enumerate(names):
        a = ax[k // ncol, k % ncol]
        H = cached[n]['enc_kernels'][f'H_{inp}']
        x = st.ap_um(np.arange(H.shape[0]) * st.COARSE + 31)
        im = a.imshow(H, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim, extent=[lag[0], lag[-1], x[-1], x[0]])
        a.axvline(0, c='k', lw=0.4, ls=':')
        a.set_title(n, fontsize=8, color=GC[cached[n]['decode'].group.iloc[0]])
        a.tick_params(labelsize=7)
    for k in range(len(names), nrow * ncol):
        ax[k // ncol, k % ncol].axis('off')
    for a in ax[-1]:
        a.set_xlabel('τ (s): behaviour before signal →', fontsize=7)
    for a in ax[:, 0]:
        a.set_ylabel('A-P (µm)', fontsize=7)
    if im is not None:
        fig.colorbar(im, ax=ax.ravel().tolist(), fraction=0.02, pad=0.01).set_label(f'ΔK_fluc (pooled SD) per unit {TLAB.get(inp, inp)} per s', fontsize=7)
    fig.suptitle(f'full encoding kernel H(x, τ) for {TLAB.get(inp, inp)}: a flat-in-τ shape across x = separable; tilted = timing differs along the axis', fontsize=10)
    return fig


def fig_transfer(lt: pd.DataFrame, targets=kd.TARGETS, figsize=None):
    """Shared-unit cross-worm scores for L and F: held-out r (scale-free) and cov(ŷ, y) (scale-sensitive: linear
    in the signal amplitude), sensors leave-one-worm-out, GFP with the all-sensor model."""
    import matplotlib.pyplot as plt
    figsize = figsize or (3.3 * len(targets) + 1, 6.5)
    fig, ax = plt.subplots(2, len(targets), figsize=figsize, squeeze=False)
    for j, t in enumerate(targets):
        h = lt[lt.target == t].copy()
        for i, (key, lab) in enumerate((('r', 'held-out r (AUC for reversal)'), ('cov', 'cov(ŷ, y) (behaviour units²)'))):
            hh = h.copy()
            if key == 'r' and t == 'is_reverse':
                hh['value'] = hh['auc']
            else:
                hh['value'] = hh[key]
            _paired(ax[i, j], hh, ['L', 'F'], 'value')
            ax[i, j].axhline(0.5 if (key == 'r' and t == 'is_reverse') else 0, c='k', lw=0.5)
            ax[i, j].set_ylabel(lab, fontsize=8)
        ax[0, j].set_title(TLAB.get(t, t), fontsize=10, pad=14)
    fig.suptitle('fixed-weight transfer in shared pooled-SD units: sensors leave-one-worm-out, GFP scored with the all-sensor model', fontsize=10)
    fig.tight_layout()
    return fig


def fig_power(ps: pd.DataFrame, figsize=(11, 3.8)):
    """Detection of injected spatial coupling vs its size g (in SD of the behaviour): fraction of worms with
    F − L > 0, fraction individually significant, and the mean F − L against the mean paired null."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for (t, f), h in ps.groupby(['target', 'feature']):
        h = h.sort_values('g')
        lab = f'{TLAB.get(t, t)}, z = {f}'
        ax[0].plot(h.g, h.frac_pos, 'o-', ms=4, label=lab)
        ax[1].plot(h.g, h.frac_sig, 'o-', ms=4)
        ax[2].plot(h.g, h.mean_delta, 'o-', ms=4)
        ax[2].plot(h.g, h.mean_null95, ':', c='0.5')
    ax[0].axhline(7 / 9, c='k', lw=0.5, ls='--')
    ax[0].set_ylabel('fraction of sensor worms with F − L > 0')
    ax[1].set_ylabel('fraction with paired p < 0.05')
    ax[2].set_ylabel('mean F − L (held-out R²); dotted = mean null 95 %')
    for a in ax:
        a.set_xscale('log'); a.set_xlabel('injected spatial coupling g (SD of the behaviour)')
    ax[0].legend(fontsize=7)
    fig.suptitle('power: spatial coupling injected into the real behaviour from the real residual R — how small can it be and still be detected?', fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- moved from the notebook
def fig_model_ingredients(P: dict, figsize=(14, 3.4)):
    """The model's ingredients for one worm: the spatial bumps, the temporal lag filters, and the columns of the
    full design (NX bumps × NT filters) over time (was an inline cell of the kernel-decoding notebook)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[0.8, 0.9, 2.2]))
    Bx = kd.spatial_basis(P['x'])
    for i in range(Bx.shape[1]):
        ax[0].plot(P['x'], Bx[:, i], label=f'bump {i + 1}')
    ax[0].set_xlabel('A-P position (µm from nose)'); ax[0].set_ylabel('weight')
    ax[0].set_title(f'spatial basis ({kd.NX} bumps)'); ax[0].legend(fontsize=7)
    for lag, w in kd.temporal_filters(P['dt']):
        ax[1].plot(lag, w / P['dt'], lw=1)
    ax[1].axvline(0, c='k', lw=0.5); ax[1].set_xlabel('lag τ (s); < 0 = signal after the behaviour'); ax[1].set_ylabel('weight per s')
    ax[1].set_title(f'temporal basis ({2 * len(kd.TAU_C_S)} exponential filters)')
    XF = kd.design_full(P)
    t = P['T']['t'].to_numpy()
    lim = np.nanpercentile(np.abs(XF), 98)
    im = ax[2].imshow(XF.T, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim, extent=[t[0], t[-1], XF.shape[1], 0])
    nt = 2 * len(kd.TAU_C_S)
    ax[2].set_yticks(np.arange(0, kd.NX * nt, kd.NX) + kd.NX / 2)
    ax[2].set_yticklabels([f'filter {j + 1}' for j in range(nt)], fontsize=7)
    ax[2].set_xlabel('time (s)')
    ax[2].set_title(f"{P['name']}: the {kd.NX * nt} columns of the full design ({kd.NX} bumps × {nt} filters)", fontsize=9)
    fig.colorbar(im, ax=ax[2], fraction=0.03, pad=0.01).set_label('pooled SD', fontsize=8)
    fig.tight_layout()
    return fig
