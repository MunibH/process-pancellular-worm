"""Figures for ``state_glm.py``: ethograms (measured vs predicted), metric tables as plots, paired added scores."""
from __future__ import annotations

import numpy as np
import pandas as pd

import space_info as si
import state_glm as sg
import spatiotemporal as st
import spatiotemporal_figures as stf

GC, GLAB = stf.GC, stf.GLAB
SC = {1: '#2c7bb6', 0: '#bdbdbd', -1: '#d7191c'}
MLAB = {'mean': 'level (mean)', 'proj': 'best fixed weighting', 'mean+modes3': 'level + 3 modes', 'proj+modes3': 'proj + 3 modes'}


def _raster(ax, t, labels_idx, y0, y1, classes=sg.STATES):
    """labels_idx: class indices (−1 = missing)."""
    for j, c in enumerate(classes):
        m = labels_idx == j
        for a, b in st._runs(m):
            ax.fill_between([t[a], t[min(b, len(t) - 1)]], y0, y1, color=SC[c], lw=0)


def fig_ethograms(cached: dict, window='causal', models=('mean', 'mean+modes3'), figsize=None):
    """Per worm: velocity (black), the measured ethogram (top raster) and the HMM-decoded ethograms (Viterbi path on
    the held-out GLM posteriors) from the level alone and from level + 3 modes; forward blue, pause grey, reverse red;
    white = frames not scored (CV gaps / undefined)."""
    import matplotlib.pyplot as plt
    names = sorted(cached, key=lambda n: (cached[n]['table'].group.iloc[0] != 'g5ht', n))
    figsize = figsize or (15, 1.9 * len(names) + 1)
    fig, ax = plt.subplots(len(names), 1, figsize=figsize, squeeze=False)
    for a, n in zip(ax[:, 0], names):
        d = cached[n]
        t, v, s2 = d['t'], d['velocity'], d['state2']
        key = f'state2|{window}'
        store = d['store'].get(key, {})
        tab = d['table']
        h = tab[(tab.target == 'state2') & (tab.window == window) & (tab.stage == 'hmm')].set_index('model')
        vmax = np.nanpercentile(np.abs(v), 99) or 1
        a.plot(t, v / vmax, c='k', lw=0.5)
        a.axhline(0, c='k', lw=0.3)
        meas = np.array([sg.STATES.index(x) if np.isfinite(x) else -1 for x in s2])
        _raster(a, t, meas, 1.05, 1.35)
        a.text(t[0], 1.2, ' measured', fontsize=7, va='center')
        for i, m in enumerate(models):
            if m in store:
                path = np.where(d['meta'][key]['used'], store[m]['path'], -1)
                y0 = -1.05 - 0.35 * i
                _raster(a, t, path, y0 - 0.3, y0)
                lab = MLAB.get(m, m)
                if m in h.index:
                    lab += f"  (acc {h.loc[m, 'accuracy']:.2f}, bal. acc {h.loc[m, 'balanced_accuracy']:.2f}, macro F1 {h.loc[m, 'f1_macro']:.2f})"
                a.text(t[0], y0 - 0.15, ' predicted: ' + lab, fontsize=7, va='center')
        a.set_ylim(-1.05 - 0.35 * len(models) - 0.05, 1.4)
        a.set_yticks([]); a.set_xlim(t[0], t[-1])
        a.set_title(f"{n} ({GLAB[tab.group.iloc[0]]})", fontsize=8, loc='left', color=GC[tab.group.iloc[0]])
    ax[-1, 0].set_xlabel('time (s)')
    fig.suptitle(f'ethograms: measured (sustained-entry labels) vs decoded from the signal\'s past {si.LAGS[window][-1]:.0f} s (GLM posteriors + HMM, held out); blue forward, grey pause, red reverse', fontsize=10)
    fig.tight_layout()
    return fig


def fig_metrics(tab: pd.DataFrame, target='state2', window='causal', stage='glm', figsize=(15, 3.8)):
    """Per worm, each metric for the four main models (lines join a worm), sensor and GFP side by side."""
    import matplotlib.pyplot as plt
    models = ['mean', 'proj', 'mean+modes3', 'proj+modes3']
    if target == 'state2':
        mets = [('auc_macro', 'macro AUC'), ('pseudo_r2', 'McFadden pseudo-R²'), ('balanced_accuracy', 'balanced accuracy'), ('f1_macro', 'macro F1'), ('logloss', 'log-loss / frame')]
    else:
        mets = [('auc_macro', 'AUC'), ('pseudo_r2', 'McFadden pseudo-R²'), ('balanced_accuracy', 'balanced accuracy'), ('brier', 'Brier score'), ('logloss', 'log-loss / frame')]
    h = tab[(tab.target == target) & (tab.window == window) & (tab.stage == stage)]
    groups = {n: h[h.worm == n].group.iloc[0] for n in h.worm.unique()}
    fig, ax = plt.subplots(1, len(mets), figsize=figsize)
    for a, (key, lab) in zip(ax, mets):
        if key not in h:
            a.axis('off'); continue
        for gi, g in enumerate(st.GROUPS):
            ns = [n for n in groups if groups[n] == g]
            base = gi * (len(models) + 1)
            M = []
            for n in ns:
                hh = h[h.worm == n].set_index('model')
                v = [hh.loc[m, key] if m in hh.index else np.nan for m in models]
                M.append(v)
                a.plot(base + np.arange(len(models)), v, c=GC[g], lw=0.6, alpha=0.6)
                a.scatter(base + np.arange(len(models)), v, c=GC[g], s=12, zorder=3)
            if M:
                a.hlines(np.nanmean(np.array(M, float), 0), base + np.arange(len(models)) - 0.3, base + np.arange(len(models)) + 0.3, color='k', lw=1.8, zorder=4)
        a.set_xticks([gi * (len(models) + 1) + i for gi in range(2) for i in range(len(models))])
        a.set_xticklabels([MLAB[m] for _ in range(2) for m in models], rotation=70, ha='right', fontsize=6)
        if key in ('auc_macro',):
            a.axhline(0.5, c='k', lw=0.5)
        elif key in ('pseudo_r2',):
            a.axhline(0, c='k', lw=0.5)
        elif key == 'balanced_accuracy':
            a.axhline(1 / 3 if target == 'state2' else 0.5, c='k', lw=0.5)
        a.set_title(lab, fontsize=9)
    fig.suptitle(f'{"three-state ethogram" if target == "state2" else "reversal begins within 10 s"} ({window} window, {"GLM" if stage == "glm" else "GLM + HMM"}): held-out metrics per worm (green sensor, purple GFP)', fontsize=10)
    fig.tight_layout()
    return fig


def fig_added(tab: pd.DataFrame, target='state2', window='causal', figsize=(9, 3.8)):
    """Added macro AUC of the three modes over the level and over the best fixed weighting, per worm, with the
    surrogate-null 95 % (black tick) and the count of worms above it."""
    import matplotlib.pyplot as plt
    h = tab[(tab.target == target) & (tab.window == window) & (tab.stage == 'glm')]
    groups = {n: h[h.worm == n].group.iloc[0] for n in h.worm.unique()}
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    for gi, g in enumerate(st.GROUPS):
        ns = [n for n in groups if groups[n] == g]
        for bi, base in enumerate(('mean', 'proj')):
            m = f'{base}+modes3'
            d = np.array([h[(h.worm == n) & (h.model == m)][f'added_vs_{base}'].iloc[0] if ((h.worm == n) & (h.model == m)).any() else np.nan for n in ns], float)
            n95 = np.array([h[(h.worm == n) & (h.model == m)][f'null_surrogate95_vs_{base}'].iloc[0] if ((h.worm == n) & (h.model == m)).any() else np.nan for n in ns], float)
            x0 = gi * 3 + bi
            ax.bar(x0, np.nanmean(d) if d.size else np.nan, 0.6, color=GC[g], alpha=0.4, lw=0)
            ax.scatter(np.full(d.size, x0) + np.linspace(-0.15, 0.15, d.size), d, c=GC[g], s=16, zorder=3)
            ax.scatter([x0], [np.nanmean(n95)], marker='_', c='k', s=90, zorder=4)
            if d.size:
                ax.text(x0, np.nanmax(d) + 0.005, f'{int(np.nansum(d > n95))}/{int(np.isfinite(d).sum())}\nabove null', ha='center', fontsize=6)
    ax.set_xticks([0, 1, 3, 4]); ax.set_xticklabels(['modes\nover level', 'modes over\nbest weighting'] * 2, fontsize=7)
    ax.text(0.5, 1.01, GLAB['g5ht'], transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=GC['g5ht'])
    ax.text(3.5, 1.01, GLAB['gfp'], transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=GC['gfp'])
    ax.axhline(0, c='k', lw=0.5)
    ax.set_ylabel('added macro AUC from 3 modes (paired per worm)' if target == 'state2' else 'added AUC from 3 modes')
    ax.set_title(f'{"three-state ethogram" if target == "state2" else "reversal begins within 10 s"} ({window}): what the changing pattern adds (black tick: surrogate null 95 %)', fontsize=9)
    fig.tight_layout()
    return fig
