"""Tables and figures of the pooled-weighting experiment (used by pooled_weighting.ipynb)."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

ORDER = ('voxel_mean', 'uniform', 'snr', 'cut2', 'valid_only')
LABEL = {'voxel_mean': 'per-voxel mean\n(pipeline, primary)', 'uniform': 'pooled, uniform\n(pipeline)',
         'snr': 'pooled, SNR-weighted', 'cut2': 'pooled, drop\nnoise > 200 %', 'valid_only': 'pooled, valid\nvoxels only'}
COLOR = {'voxel_mean': '#6250d6', 'uniform': '#2a78d6', 'snr': '#eb6834', 'cut2': '#1baf7a', 'valid_only': '#eda100'}
INK, MUTED, GRID = '#0b0b0b', '#898781', '#e1e0d9'


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def summary_table(df, kind=None):
    """Median over recordings of every metric, one row per scheme."""
    d = df if kind is None else df[df['kind'] == kind]
    cols = ['footprint_valid_frac', 'ap_valid_frac', 'kymo_noise_common', 'pixel_noise_common', 'pre_std', 'response',
            'response_over_pre_std', 'corr_with_uniform', 'frac_voxels_used', 'effective_voxel_frac']
    cols = [c for c in cols if c in d.columns]
    t = d.groupby('scheme')[cols].median().reindex([s for s in ORDER if s in set(d['scheme'])])
    t.insert(0, 'n_recordings', d.groupby('scheme')['dataset'].nunique())
    return t


def paired(df, metric, ref='uniform'):
    """Wide table: metric of every scheme divided by the reference scheme, one row per recording."""
    w = df.pivot(index='dataset', columns='scheme', values=metric).astype(float)
    return w.div(w[ref], axis=0)[[s for s in ORDER if s in w.columns and s != ref]]


def paired_summary(df, metric, ref='uniform', lower_is_better=True):
    """Per scheme: median ratio to the reference, range, and in how many recordings it is better."""
    import pandas as pd
    r = paired(df, metric, ref)
    rows = []
    for s in r.columns:
        x = r[s].dropna()
        better = (x < 1) if lower_is_better else (x > 1)
        rows.append({'scheme': s, 'median_ratio': x.median(), 'min': x.min(), 'max': x.max(),
                     'better_in': int(better.sum()), 'of': int(x.size),
                     'better_by_5pct_in': int(((x < 0.95) if lower_is_better else (x > 1.05)).sum())})
    return pd.DataFrame(rows).set_index('scheme')


def fig_ratio(df, metric, ylabel, ref='uniform', title=''):
    """Every recording as a dot: the metric relative to the reference scheme (1 = same). Bar = median."""
    r = paired(df, metric, ref)
    fig, ax = plt.subplots(figsize=(1.9 * len(r.columns) + 1.6, 4.0))
    rng = np.random.default_rng(0)
    for i, s in enumerate(r.columns):
        x = r[s].dropna().to_numpy()
        ax.scatter(i + rng.uniform(-0.16, 0.16, x.size), x, s=22, color=COLOR[s], alpha=0.75, lw=0)
        ax.plot([i - 0.28, i + 0.28], [np.median(x)] * 2, color=INK, lw=2)
        ax.annotate(f'{np.median(x):.2f}', (i + 0.3, np.median(x)), va='center', fontsize=9, color=INK)
    ax.axhline(1, color=MUTED, lw=1, ls='--')
    ax.set_xticks(range(len(r.columns)))
    ax.set_xticklabels([LABEL[s] for s in r.columns], fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title or f'{metric} relative to {LABEL[ref].splitlines()[0]} (dashed line = equal; bar = median)',
                 fontsize=9, loc='left')
    _style(ax)
    fig.tight_layout()
    return fig


def fig_tradeoff(df):
    """Coverage against noise: median over recordings per scheme, with the 25-75 % range as whiskers."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for s in ORDER:
        d = df[df['scheme'] == s]
        if d.empty:
            continue
        x, y = d['footprint_valid_frac'].astype(float) * 100, d['kymo_noise_common'].astype(float)
        ax.errorbar(x.median(), y.median(), xerr=[[x.median() - x.quantile(.25)], [x.quantile(.75) - x.median()]],
                    yerr=[[y.median() - y.quantile(.25)], [y.quantile(.75) - y.median()]], fmt='o', ms=8, color=COLOR[s],
                    ecolor=COLOR[s], elinewidth=1, capsize=0)
        ax.annotate(LABEL[s].replace('\n', ' '), (x.median(), y.median()), xytext=(7, 6), textcoords='offset points',
                    fontsize=8, color=INK)
    ax.set_xlabel('valid 2-D footprint (% of the worm)  ->  more coverage', fontsize=9)
    ax.set_ylabel('A-P profile noise (dR/R0, frame to frame)\nlower is quieter', fontsize=9)
    ax.set_title('Coverage against noise (dot = median over recordings, whiskers = 25-75 %)', fontsize=9, loc='left')
    _style(ax)
    fig.tight_layout()
    return fig


def fig_recording(results_dir, name, schemes=ORDER):
    """A-P kymographs of one recording under every scheme (same linear colour scale, negatives shown as 0)."""
    z = np.load(os.path.join(results_dir, f'{name}.npz'))
    t, ok = z['t_s'], z['frame_ok']
    have = [s for s in schemes if f'kymo__{s}' in z.files]
    K = {s: np.where(ok[:, None], z[f'kymo__{s}'], np.nan) for s in have}
    vmax = float(max(0.2, np.nanpercentile(np.clip(np.concatenate([k.ravel() for k in K.values()]), 0, None), 99)))
    fig, axes = plt.subplots(len(have), 1, figsize=(12, 1.9 * len(have) + 0.6), sharex=True, squeeze=False)
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad('#46464a')
    for ax, s in zip(axes[:, 0], have):
        im = ax.imshow(np.clip(K[s], 0, None).T, aspect='auto', cmap=cmap, vmin=0, vmax=vmax, interpolation='nearest',
                       extent=[t[0], t[-1], K[s].shape[1] * 1.08, 0])
        ax.set_ylabel('A-P (um)', fontsize=8)
        ax.set_title(LABEL[s].replace('\n', ' '), fontsize=9, loc='left')
        ax.tick_params(colors=MUTED, labelsize=8)
        fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01).set_label('dR/R0', fontsize=8)
    axes[-1, 0].set_xlabel('time (s)')
    fig.suptitle(f"{name.replace('date-', '')}   (grey = no value; colour scale 0 to {vmax:.1f}, negatives shown as 0)",
                 fontsize=9, x=0.01, ha='left')
    fig.tight_layout()
    return fig
