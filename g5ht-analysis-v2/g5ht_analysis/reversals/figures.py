"""Presentation figures for the reversal / spatiotemporal-signal story (clean style, one message per figure).
Run by ``g5ht_analysis.make_figures`` (``g5ht-analysis figures --which presentation``); every function returns a
Figure and takes only cached data. The adjustable parameters (colours, windows, threshold) are at the top; colours
come from ``common.style``. The last section holds the original ``rev_glm`` figures, superseded by these but kept.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.signals import fill_short_gaps as _fill_short_gaps, runs as _runs, savgol as _savgol
from ..common.stats import auc
from ..common.style import C_GFP, C_KYMO, C_LEVEL, C_MODES, C_REV, C_SENSOR, GROUP_COLORS as GC, STATE_COLORS_QC
from ..common.style import set_style as _set_style
from ..spatial import space_info as si
from ..spatial import spatiotemporal as st
from . import decay_compare as dc
from . import rev_glm as rg
from .decay_compare import ETA_BASE, REL, triggered  # noqa: F401  (re-exported; they used to live here)

# ----------------------------------------------------------------------------- adjustable parameters
CM = 'RdBu_r'                                    # kymograph colour map (white = 0)
THRESH = 0.5                                     # P(reverse) above which the model's most likely state is 'reversing'
MODELS = ('level', 'kymo')                       # the two models compared everywhere
MLAB = {'level': 'level', 'kymo': 'kymograph'}
RG_MODELS = ('level', 'kymo', 'modes')           # the three models of the superseded rev_glm figures


def set_style():
    """The presentation rcParams preset (= common.style.set_style('presentation'))."""
    _set_style('presentation')


def _rev_shade(ax, t, rev, color=C_REV, alpha=0.22, y0=None, y1=None):
    for a, b in _runs(rev == 1):
        if y0 is None:
            ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=alpha, lw=0)
        else:
            ax.fill_between([t[a], t[min(b, len(t) - 1)]], y0, y1, color=color, lw=0)


def _kymo(ax, K, t, x, lim, cmap=CM):
    # extent without the half-pixel padding of common.plotting.kymo: kept local so the saved figures stay identical
    return ax.imshow(K.T, aspect='auto', cmap=cmap, vmin=-lim, vmax=lim, extent=[t[0], t[-1], x[-1], x[0]])


# ----------------------------------------------------------------------------- 1. input and output
def fig_input_output(P, rev, figsize=(14, 7)):
    """The data: the kymograph (2-D signal), its A-P mean (the level), the velocity and the reversals."""
    import matplotlib.pyplot as plt
    t, x = P['T']['t'].to_numpy(), P['x']
    Kc = P['K_fluc'] - np.nanmean(P['K_fluc'], 0, keepdims=True)
    lim = np.nanpercentile(np.abs(Kc[np.isfinite(Kc)]), 98)
    fig, ax = plt.subplots(3, 1, figsize=figsize, sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1, 1], hspace=0.45))
    im = _kymo(ax[0], Kc, t, x, lim)
    ax[0].set_ylabel('position along head (µm)')
    ax[0].set_title('input: the 5-HT signal along the head over time (K_fluc)', loc='left')
    cb = fig.colorbar(im, ax=ax[0], pad=0.01, fraction=0.03); cb.set_label('pooled SD', fontsize=11)
    m0 = np.nanmean(P['K_fluc'], 1)
    ax[1].plot(t, m0, c=C_LEVEL)
    ax[1].axhline(0, c='k', lw=0.5)
    ax[1].set_ylabel('level (pooled SD)')
    ax[1].set_title('the 1-D summary: the mean over the head (the level, m0)', loc='left')
    v = P['T']['velocity'].to_numpy(float)
    _rev_shade(ax[2], t, rev)
    ax[2].plot(t, v * 1000, c='k', lw=1.2)
    ax[2].axhline(0, c='k', lw=0.5)
    ax[2].set_ylabel('velocity (µm/s)')
    ax[2].set_xlabel('time after encounter (s)')
    ax[2].set_title('output: velocity, with reversals (red)', loc='left')
    ax[2].set_xlim(t[0], t[-1])
    fig.suptitle(P['name'], x=0.01, ha='left', fontsize=13, color='0.4')
    return fig


def fig_level_vs_pattern(P, sep, figsize=(14, 8)):
    """K_fluc = level (one shape, brighter or dimmer) + the changing pattern."""
    import matplotlib.pyplot as plt
    t, x = P['T']['t'].to_numpy(), P['x']
    Kc = P['K_fluc'] - np.nanmean(P['K_fluc'], 0, keepdims=True)
    level = st.level_recon(P, sep)
    R = Kc - level
    lim = np.nanpercentile(np.abs(Kc[np.isfinite(Kc)]), 98)
    fig, ax = plt.subplots(3, 1, figsize=figsize, sharex=True, gridspec_kw=dict(hspace=0.3))
    for a, M, ttl in zip(ax, (Kc, level, R), ('the signal, K_fluc(x, t)', 'the level part: one fixed shape, brighter or dimmer   β(x)·m0(t)',
                                              'the changing pattern: what the level cannot explain   R(x, t) = K_fluc − β(x)·m0(t)')):
        im = _kymo(a, M, t, x, lim)
        a.set_title(ttl, loc='left')
        a.set_ylabel('position (µm)')
    ok = np.isfinite(Kc).all(1) & np.isfinite(R).all(1)
    frac = np.nanvar(R[ok]) / np.nanvar(Kc[ok])
    ax[2].text(0.99, 0.95, f'{frac:.0%} of the variance', transform=ax[2].transAxes, ha='right', va='top', fontsize=12,
               bbox=dict(fc='white', ec='none', alpha=0.85))
    ax[1].text(0.99, 0.95, f'{1 - frac:.0%} of the variance', transform=ax[1].transAxes, ha='right', va='top', fontsize=12,
               bbox=dict(fc='white', ec='none', alpha=0.85))
    ax[2].set_xlabel('time after encounter (s)')
    fig.colorbar(im, ax=ax.tolist(), pad=0.01, fraction=0.025).set_label('pooled SD', fontsize=11)
    fig.suptitle(f'{P["name"]}: the signal is mostly one shape rising and falling', x=0.01, ha='left', fontsize=14)
    return fig


def fig_reversal_labels(preps, revs, names=('worm001', 'worm009', 'worm010'), figsize=(14, 7)):
    import matplotlib.pyplot as plt
    names = [n for n in names if n in revs]
    fig, ax = plt.subplots(len(names), 1, figsize=figsize, squeeze=False, gridspec_kw=dict(hspace=0.45))
    for a, n in zip(ax[:, 0], names):
        P = preps[n]; t = P['T']['t'].to_numpy(); v = P['T']['velocity'].to_numpy(float) * 1000
        _rev_shade(a, t, revs[n])
        a.plot(t, v, c='k', lw=1.1)
        a.axhline(0, c='k', lw=0.5)
        a.axhline(-rg.V_NEG * 1000, c=C_REV, lw=0.8, ls='--')
        a.set_xlim(t[0], t[-1]); a.set_ylabel('velocity (µm/s)')
        B = rg.bout_table(revs[n], P['dt'])
        a.set_title(f'{n}: {len(B)} reversal bouts, median {B.duration_s.median():.1f} s, {np.nanmean(revs[n]):.0%} of the time', loc='left', fontsize=13)
    ax[-1, 0].set_xlabel('time after encounter (s)')
    fig.suptitle(f'reversal = velocity below −{rg.V_NEG * 1000:g} µm/s (dashed), gaps under {rg.MERGE_S:g} s stitched', x=0.01, ha='left', fontsize=14)
    return fig


# ----------------------------------------------------------------------------- 2. reversal-triggered
def fig_triggered_kymographs(preps, revs, figsize=(16, 9), pct=98):
    """Mean K_fluc around reversal onsets per sensor worm (baseline −20…−5 s removed), the sensor mean and the GFP mean."""
    import matplotlib.pyplot as plt
    sens = [n for n in preps if preps[n]['group'] == 'g5ht' and n in revs]
    gfp = [n for n in preps if preps[n]['group'] == 'gfp' and n in revs]
    means, ns = {}, {}
    for n in sens + gfp:
        W, ons = triggered(preps[n], revs[n])
        if len(W) >= 3:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                means[n] = np.nanmean(W, 0)
            ns[n] = len(W)
    sens = [n for n in sens if n in means]; gfp = [n for n in gfp if n in means]
    x = preps[sens[0]]['x']
    allM = np.concatenate([means[n].ravel() for n in sens])
    lim = np.nanpercentile(np.abs(allM[np.isfinite(allM)]), pct)
    ncol = 5
    fig, ax = plt.subplots(2, ncol, figsize=figsize, squeeze=False, gridspec_kw=dict(hspace=0.45, wspace=0.25))
    ext = [REL[0], REL[-1], x[-1], x[0]]
    for i, n in enumerate(sens[:ncol * 2 - 2]):
        a = ax[i // ncol, i % ncol]
        a.imshow(means[n].T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=ext)
        a.axvline(0, c='k', lw=0.8)
        a.set_title(f'{n}  (n = {ns[n]})', fontsize=12, color=C_SENSOR)
        if i % ncol:
            a.tick_params(labelleft=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Ms = np.nanmean([means[n] for n in sens], 0)
        Mg = np.nanmean([means[n] for n in gfp], 0) if gfp else np.full_like(Ms, np.nan)
    a = ax[1, ncol - 2]; im = a.imshow(Ms.T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=ext); a.axvline(0, c='k', lw=0.8)
    a.set_title(f'sensor mean (n = {len(sens)})', fontsize=12, color=C_SENSOR, fontweight='bold'); a.tick_params(labelleft=False)
    a = ax[1, ncol - 1]; a.imshow(Mg.T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=ext); a.axvline(0, c='k', lw=0.8)
    a.set_title(f'GFP mean (n = {len(gfp)})', fontsize=12, color=C_GFP, fontweight='bold'); a.tick_params(labelleft=False)
    fig.supxlabel('time from reversal onset (s)', fontsize=13)
    for a in ax[:, 0]:
        a.set_ylabel('position (µm)')
    fig.colorbar(im, ax=ax.ravel().tolist(), fraction=0.02, pad=0.01).set_label('signal − baseline (pooled SD)', fontsize=11)
    fig.suptitle('the signal around reversal onsets (new labels): it falls along the whole head, most at 60–90 µm', x=0.01, ha='left', fontsize=14)
    return fig


def fig_triggered_level(preps, revs, seps, figsize=(13, 4.5)):
    """The level and its rate of change around reversal onsets: sensor mean ± SEM vs GFP mean ± SEM."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    for g, c in (('g5ht', C_SENSOR), ('gfp', C_GFP)):
        L, D = [], []
        for n in preps:
            if preps[n]['group'] != g or n not in revs:
                continue
            P = preps[n]; dt = P['dt']
            m0 = _fill_short_gaps(seps[n]['m0'], int(round(5 / dt)))
            dm = _savgol(m0, int(round(5.0 / dt)), dt, deriv=1)
            W, _ = triggered(P, revs[n], K=m0[:, None])
            Wd, _ = triggered(P, revs[n], K=dm[:, None], base=(-30, 30))
            if len(W) >= 3:
                L.append(np.nanmean(W[:, :, 0], 0)); D.append(np.nanmean(Wd[:, :, 0], 0) + np.nanmean(dm))
        for a, S, lab in ((ax[0], L, 'level − baseline (pooled SD)'), (ax[1], D, 'd level / dt (pooled SD per s)')):
            S = np.array(S)
            m, e = np.nanmean(S, 0), np.nanstd(S, 0) / np.sqrt(len(S))
            a.plot(REL, m, c=c, lw=2.2, label=f'{"g5HT sensor" if g == "g5ht" else "GFP control"} ({len(S)} worms)')
            a.fill_between(REL, m - e, m + e, color=c, alpha=0.2, lw=0)
            a.set_ylabel(lab)
    for a in ax:
        a.axvline(0, c='k', lw=0.8); a.axhline(0, c='k', lw=0.5); a.set_xlabel('time from reversal onset (s)')
    ax[0].legend(loc='lower left')
    ax[0].set_title('the level falls into a reversal', loc='left')
    ax[1].set_title('it falls fastest just before onset', loc='left')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 3. why weak
def fig_drops_vs_reversals(out, figsize=(15, 4.8)):
    """Counts of signal drops vs reversals per worm; precision of a drop vs chance; AUC of the level as a detector."""
    import matplotlib.pyplot as plt
    names = sorted(out, key=lambda n: (not n.startswith('worm'), n))
    sens = [n for n in names if n.startswith('worm')]
    figsize = (figsize[0] + 2, figsize[1] + 0.6)
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1.5, 1.1, 0.8]))
    xs = np.arange(len(names))
    nd_ = [out[n]['drops']['n_drops'] for n in names]; nr = [out[n]['drops']['n_reversals'] for n in names]
    ax[0].bar(xs - 0.2, nd_, 0.4, color='0.55', label='signal drops')
    ax[0].bar(xs + 0.2, nr, 0.4, color=C_REV, label='reversals')
    ax[0].set_xticks(xs); ax[0].set_xticklabels([n.replace('worm', 'w').replace('ctrl', 'c') for n in names], fontsize=10, rotation=60)
    for i, n in enumerate(names):
        ax[0].get_xticklabels()[i].set_color(C_SENSOR if n.startswith('worm') else C_GFP)
    ax[0].legend(); ax[0].set_ylabel('count per recording'); ax[0].set_title('the level drops about twice as often as the worm reverses', loc='left', fontsize=13)
    for i, n in enumerate(names):
        c = C_SENSOR if n.startswith('worm') else C_GFP
        d = out[n]['drops']
        ax[1].plot([i, i], [d['chance'], d['precision']], c=c, lw=1.5)
        ax[1].scatter([i], [d['chance']], marker='_', c='0.3', s=120, zorder=3)
        ax[1].scatter([i], [d['precision']], c=c, s=40, zorder=4)
    ax[1].set_xticks(xs); ax[1].set_xticklabels([n.replace('worm', 'w').replace('ctrl', 'c') for n in names], fontsize=10, rotation=60)
    for i, n in enumerate(names):
        ax[1].get_xticklabels()[i].set_color(C_SENSOR if n.startswith('worm') else C_GFP)
    ax[1].set_ylim(0, 1); ax[1].set_ylabel('P(reversal within 10 s | drop)')
    ax[1].set_title('a drop is followed by a reversal only slightly\nmore often than chance (grey tick)', loc='left', fontsize=13)
    aucs = {n: rg.auc(out[n]['rev'], -out[n]['m0']) for n in names}
    for gi, (g, c) in enumerate((('g5ht', C_SENSOR), ('gfp', C_GFP))):
        ns = [n for n in names if (n.startswith('worm')) == (g == 'g5ht')]
        v = np.array([aucs[n] for n in ns])
        ax[2].scatter(np.full(len(ns), gi) + np.linspace(-0.15, 0.15, len(ns)), v, c=c, s=45, zorder=3)
        ax[2].hlines(np.nanmean(v), gi - 0.3, gi + 0.3, color='k', lw=2)
    ax[2].axhline(0.5, c='k', lw=0.6, ls='--'); ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(['sensor', 'GFP']); ax[2].set_ylim(0.3, 0.85)
    ax[2].set_ylabel('AUC for "reversing now"'); ax[2].set_title('a low level flags a reversal\nmoderately (no fitting)', loc='left', fontsize=13)
    fig.tight_layout()
    return fig


def fig_hazard(out, figsize=(7, 5)):
    """P(reversal begins within 10 s) vs the level's rate of change: group mean ± SEM over worms."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    edges = np.array([-0.3, -0.12, -0.06, -0.02, 0.02, 0.06, 0.12, 0.3]); cen = 0.5 * (edges[1:] + edges[:-1])
    for g, c, lab in (('g5ht', C_SENSOR, 'g5HT sensor'), ('gfp', C_GFP, 'GFP control')):
        curves = []
        for n, d in out.items():
            if (n.startswith('worm')) != (g == 'g5ht'):
                continue
            dm = d['drops']['dm0']; rev = d['rev']; dt = np.median(np.diff(d['t'])); h = int(round(10 / dt))
            ons = np.array([a for a, b in _runs(rev == 1)]); y = np.zeros(len(rev))
            for o in ons:
                y[max(0, o - h):o] = 1
            y[rev == 1] = np.nan
            ok = np.isfinite(dm) & np.isfinite(y)
            curves.append([y[ok][(dm[ok] >= edges[i]) & (dm[ok] < edges[i + 1])].mean() if ((dm[ok] >= edges[i]) & (dm[ok] < edges[i + 1])).sum() >= 15 else np.nan for i in range(len(cen))])
        C = np.array(curves)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            m, e = np.nanmean(C, 0), np.nanstd(C, 0) / np.sqrt(np.isfinite(C).sum(0))
        ax.plot(cen, m, 'o-', c=c, lw=2, ms=6, label=f'{lab} ({len(C)} worms)')
        ax.fill_between(cen, m - e, m + e, color=c, alpha=0.2, lw=0)
    ax.axvline(0, c='k', lw=0.5); ax.set_xlabel('rate of change of the level (pooled SD per s)'); ax.set_ylabel('P(reversal begins within 10 s)')
    ax.set_title('a falling level raises the chance of a reversal', loc='left'); ax.legend(loc='upper right'); ax.set_ylim(0, 0.8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 4. predictions
def _discrete(p, rev, dt):
    """Predicted reversals: threshold the CV P(reverse) at the quantile matching the observed reversal fraction, then stitch."""
    ok = np.isfinite(p) & np.isfinite(rev)
    if ok.sum() < 20:
        return np.full(len(p), np.nan)
    frac = np.nanmean(rev[ok]); thr = np.nanquantile(p[ok], 1 - frac)
    d = rg.stitched_mask(ok & (p >= thr), dt, rg.MERGE_S, rg.MIN_DUR_S).astype(float)
    d[~ok] = np.nan
    return d


def fig_predictions(out, names, window='around', title='', figsize=None):
    """Per worm: measured reversals, CV P(reverse) from the level (grey) and the kymograph (green), and the discrete
    predicted reversals (rasters below), with CV AUC and the fraction of measured reversal frames hit."""
    import matplotlib.pyplot as plt
    names = [n for n in names if n in out and any(np.isfinite(r.get('auc_cv', np.nan)) for r in out[n]['rows'] if r['window'] == window)]
    figsize = figsize or (15, 2.4 * len(names) + 1.0)
    fig, ax = plt.subplots(len(names), 1, figsize=figsize, squeeze=False, gridspec_kw=dict(hspace=0.55))
    for a, n in zip(ax[:, 0], names):
        d = out[n]; t = d['t']; rev = d['rev']; dt = np.median(np.diff(t))
        pr = d['preds'].get(window, {}); h = {r['model']: r for r in d['rows'] if r['window'] == window}
        _rev_shade(a, t, rev, y0=1.1, y1=1.32)
        ticks, labels, parts = [1.21], ['measured'], []
        for i, (m, c, lab) in enumerate((('level', C_LEVEL, 'level'), ('kymo', C_KYMO, 'kymograph'))):
            if m not in pr:
                continue
            p = pr[m]['cv']
            disc = _discrete(p, rev, dt)
            okk = np.isfinite(disc) & (rev == 1)
            hit = np.nanmean(disc[okk]) if okk.any() else np.nan
            a.plot(t, p, c=c, lw=1.4)
            y0 = -0.14 - 0.3 * i
            _rev_shade(a, t, disc, color=c, alpha=1, y0=y0 - 0.2, y1=y0)
            ticks.append(y0 - 0.1); labels.append(f'pred. {lab[:4]}')
            parts.append(f"{lab}: AUC {h[m]['auc_cv']:.2f}, hits {hit:.0%} of reversal frames")
        a.set_ylim(-0.76, 1.34); a.set_xlim(t[0], t[-1])
        a.set_yticks([0, 0.5, 1] + ticks); a.set_yticklabels(['0', '0.5', '1'] + labels, fontsize=9)
        a.set_ylabel('P(reverse)', fontsize=11)
        a.set_title(f'{n}     ' + '     '.join(parts), loc='left', fontsize=11, color=C_SENSOR if n.startswith('worm') else C_GFP)
    ax[-1, 0].set_xlabel('time after encounter (s)')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], c=C_LEVEL, lw=2, label='from the level'), Line2D([], [], c=C_KYMO, lw=2, label='from the kymograph (all bins)')],
               loc='upper right', ncol=2, fontsize=11, bbox_to_anchor=(0.98, 0.995))
    fig.suptitle(title or f'cross-validated P(reverse) from the signal ({"signal 0–60 s before" if window == "causal" else "signal −28 … +30 s around the frame"})',
                 x=0.01, ha='left', fontsize=14, y=0.995)
    fig.subplots_adjust(top=0.96, bottom=0.04, left=0.1, right=0.98)
    return fig


def fig_auc_summary(tab, figsize=(14, 4.8)):
    """CV AUC per worm for level / kymograph / modes in both windows; in-sample vs CV for the kymograph."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    models = list(MODELS); labs = [MLAB[m] for m in models]
    for a, w, ttl in zip(ax[:2], ('causal', 'around'), ('signal before the frame (0–60 s)', 'signal around the frame (−28 … +30 s)')):
        h = tab[tab.window == w]
        for gi, (g, c) in enumerate((('g5ht', C_SENSOR), ('gfp', C_GFP))):
            ns = sorted(h[(h.group == g) & np.isfinite(h.auc_cv)].worm.unique())
            base = gi * 3
            for n in ns:
                hh = h[h.worm == n].set_index('model')
                v = [hh.loc[m, 'auc_cv'] for m in models]
                a.plot(base + np.arange(len(models)), v, '-', c=c, lw=0.8, alpha=0.5); a.scatter(base + np.arange(len(models)), v, c=c, s=30, zorder=3)
            if ns:
                M = np.array([[h[(h.worm == n) & (h.model == m)].auc_cv.iloc[0] for m in models] for n in ns])
                a.hlines(M.mean(0), base + np.arange(len(models)) - 0.35, base + np.arange(len(models)) + 0.35, color='k', lw=2.5, zorder=4)
        a.axhline(0.5, c='k', lw=0.8, ls='--'); a.set_xticks([0, 1, 3, 4]); a.set_xticklabels(labs * 2, fontsize=10)
        a.text(0.5, 0.97, 'sensor', transform=a.get_xaxis_transform(), ha='center', color=C_SENSOR, fontsize=11)
        a.text(3.5, 0.97, 'GFP', transform=a.get_xaxis_transform(), ha='center', color=C_GFP, fontsize=11)
        a.set_ylim(0.15, 0.95); a.set_ylabel('cross-validated AUC'); a.set_title(ttl, loc='left', fontsize=13)
    a = ax[2]
    h = tab[(tab.window == 'around') & (tab.model == 'kymo')]
    for gi, (g, c) in enumerate((('g5ht', C_SENSOR), ('gfp', C_GFP))):
        hh = h[(h.group == g) & np.isfinite(h.auc_cv)]
        for _, r in hh.iterrows():
            a.plot([gi * 3, gi * 3 + 1], [r.auc_in, r.auc_cv], c=c, lw=0.8, alpha=0.5); a.scatter([gi * 3, gi * 3 + 1], [r.auc_in, r.auc_cv], c=c, s=30, zorder=3)
        a.hlines([hh.auc_in.mean(), hh.auc_cv.mean()], [gi * 3 - 0.35, gi * 3 + 0.65], [gi * 3 + 0.35, gi * 3 + 1.35], color='k', lw=2.5, zorder=4)
    a.axhline(0.5, c='k', lw=0.8, ls='--'); a.set_xticks([0, 1, 3, 4]); a.set_xticklabels(['fitted', 'held out'] * 2, fontsize=10)
    a.text(0.5, 0.97, 'sensor', transform=a.get_xaxis_transform(), ha='center', color=C_SENSOR, fontsize=11)
    a.text(3.5, 0.97, 'GFP', transform=a.get_xaxis_transform(), ha='center', color=C_GFP, fontsize=11)
    a.set_ylim(0.15, 1.0); a.set_ylabel('AUC (kymograph model, around)'); a.set_title('the fit does not survive cross-validation', loc='left', fontsize=13)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 5. discrete state switches
def fig_state_switches(out, name, window='around', thresh=THRESH, figsize=(14, 6.5)):
    """One worm, four axes sharing time: the velocity (reversals shaded), the measured reversal state (0/1), and the
    model's most likely state (1 when the cross-validated P(reverse) exceeds ``thresh``) from the level and from the
    kymograph, each drawn over its probability (faint)."""
    import matplotlib.pyplot as plt
    d = out[name]; t = d['t']; rev = d['rev']; v = d['velocity'] * 1000
    pr = d['preds'].get(window, {}); h = {r['model']: r for r in d['rows'] if r['window'] == window}
    fig, ax = plt.subplots(4, 1, figsize=figsize, sharex=True, gridspec_kw=dict(height_ratios=[1.4, 0.7, 0.7, 0.7], hspace=0.15))
    _rev_shade(ax[0], t, rev)
    ax[0].plot(t, v, c='k', lw=1.1); ax[0].axhline(0, c='k', lw=0.5)
    ax[0].set_ylabel('velocity (µm/s)')
    ax[1].step(t, np.where(np.isfinite(rev), rev, np.nan), where='mid', c=C_REV, lw=1.6)
    ax[1].set_ylabel('measured\nreversing', fontsize=11)
    for a, m, c in ((ax[2], 'level', C_LEVEL), (ax[3], 'kymo', C_KYMO)):
        if m not in pr:
            a.axis('off'); continue
        p = pr[m]['cv']
        state = np.where(np.isfinite(p), (p >= thresh).astype(float), np.nan)
        a.plot(t, p, c=c, lw=0.8, alpha=0.35)
        a.step(t, state, where='mid', c=c, lw=1.6)
        a.axhline(thresh, c=c, lw=0.5, ls=':')
        ok = np.isfinite(state) & np.isfinite(rev)
        acc = np.mean(state[ok] == rev[ok]) if ok.any() else np.nan
        hit = np.mean(state[ok & (rev == 1)] == 1) if (ok & (rev == 1)).any() else np.nan
        fa = np.mean(state[ok & (rev == 0)] == 1) if (ok & (rev == 0)).any() else np.nan
        a.set_ylabel(f'predicted\n({MLAB[m]})', fontsize=11)
        a.text(0.995, 0.92, f"CV AUC {h[m]['auc_cv']:.2f}   accuracy {acc:.2f}   reversal frames detected {hit:.0%}   false alarms {fa:.0%} of non-reversal frames",
               transform=a.transAxes, ha='right', va='top', fontsize=10, color=c)
    for a in ax[1:]:
        a.set_ylim(-0.1, 1.15); a.set_yticks([0, 1])
    ax[-1].set_xlabel('time after encounter (s)'); ax[-1].set_xlim(t[0], t[-1])
    fig.suptitle(f'{name}: measured vs predicted reversal state (most likely state = P(reverse) ≥ {thresh:g}; {"signal −28 … +30 s around the frame" if window == "around" else "signal 0–60 s before the frame"})',
                 x=0.01, ha='left', fontsize=13)
    return fig


# ----------------------------------------------------------------------------- 6. decays: with vs without a reversal
C_DEC1, C_DEC0 = C_REV, '0.45'          # decays followed by a reversal / other decays
DLAB = {1: 'decay → reversal', 0: 'decay, no reversal'}


def fig_decay_timeline(P, sep, rev, r, figsize=(14, 5.5)):
    """One worm: the level with every decay onset marked (red = a reversal follows within 10 s, grey = not), the
    reversals shaded, and the velocity below. This is what the events are."""
    import matplotlib.pyplot as plt
    t = P['T']['t'].to_numpy(); m0 = si.prep_worm(P, sep)['m0']; v = P['T']['velocity'].to_numpy(float) * 1000
    fig, ax = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1], hspace=0.12))
    for a in ax:
        _rev_shade(a, t, rev, alpha=0.18)
    ax[0].plot(t, m0, c='k', lw=1.3)
    D = r['decays']
    for lab, c in ((1, C_DEC1), (0, C_DEC0)):
        fr = D[D.label == lab].frame.to_numpy()
        ax[0].scatter(t[fr], m0[fr], c=c, s=55, zorder=4, edgecolor='white', linewidth=0.8, label=f'{DLAB[lab]} (n = {len(fr)})')
        for f in fr:
            ax[0].axvline(t[f], c=c, lw=0.8, alpha=0.5)
            ax[1].axvline(t[f], c=c, lw=0.8, alpha=0.5)
    ax[0].axhline(0, c='k', lw=0.4); ax[0].set_ylabel('level (pooled SD)'); ax[0].legend(loc='upper right', ncol=2)
    ax[0].set_title(f'{P["name"]}: decays of the level (dots) and reversals (red shading)', loc='left')
    ax[1].plot(t, v, c='k', lw=1); ax[1].axhline(0, c='k', lw=0.4); ax[1].set_ylabel('velocity (µm/s)'); ax[1].set_xlabel('time after encounter (s)')
    ax[1].set_xlim(t[0], t[-1])
    return fig


def _two_maps(ax, M1, M0, x, win, lim, cbar_ax=None, fig=None, label='K_fluc (pooled SD)'):
    ext = [win[0], win[-1], x[-1], x[0]]
    for a, M, lab in zip(ax, (M1, M0), (DLAB[1], DLAB[0])):
        im = a.imshow(M.T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=ext); a.axvline(0, c='k', lw=0.8); a.set_title(lab, fontsize=12)
    if cbar_ax is not None:
        fig.colorbar(im, cax=cbar_ax).set_label(label, fontsize=10)
    return im


def fig_decays_pooled(results, names, figsize=(16, 6.5)):
    """Sensor worms pooled: the full kymograph K_fluc around decays followed by a reversal and around other decays
    (same colour scale), the level and the velocity during both (mean ± SEM over worms)."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    names = [n for n in names if 'mean1_K' in results[n]]
    x, win = results[names[0]]['x'], results[names[0]]['win']
    M1 = np.nanmean([results[n]['mean1_K'] for n in names], 0); M0 = np.nanmean([results[n]['mean0_K'] for n in names], 0)
    lim = np.nanpercentile(np.abs(np.r_[M1.ravel(), M0.ravel()]), 98)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 5, figure=fig, width_ratios=[1, 1, 0.07, 0.45, 1.2], hspace=0.45, wspace=0.12)
    a1, a2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
    _two_maps((a1, a2), M1, M0, x, win, lim, fig.add_subplot(gs[:, 2]), fig)
    a1.set_ylabel('position (µm)'); a2.tick_params(labelleft=False)
    for a in (a1, a2):
        a.set_xlabel('time from decay onset (s)')
    for row, (k1, k0, ylab, scale) in enumerate((('level1', 'level0', 'level − pre-decay (pooled SD)', 1.0), ('vel1', 'vel0', 'velocity (µm/s)', 1000.0))):
        a = fig.add_subplot(gs[row, 4])
        for key, c, lab in ((k1, C_DEC1, DLAB[1]), (k0, C_DEC0, DLAB[0])):
            L = np.array([results[n][key] for n in names]) * scale
            if row == 0:
                L = L - np.nanmean(L[:, win < 0], 1, keepdims=True)
            m, e = np.nanmean(L, 0), np.nanstd(L, 0) / np.sqrt(len(L))
            a.plot(win, m, c=c, lw=2, label=lab); a.fill_between(win, m - e, m + e, color=c, alpha=0.2, lw=0)
        a.axvline(0, c='k', lw=0.8); a.axhline(0, c='k', lw=0.5); a.set_ylabel(ylab, fontsize=11)
        if row == 0:
            a.legend(loc='lower left', fontsize=10); a.tick_params(labelbottom=False)
        else:
            a.set_xlabel('time from decay onset (s)')
    n1 = sum(results[n]['n1'] for n in names); n0 = sum(results[n]['n0'] for n in names)
    fig.suptitle(f'the signal around decays of the level: {n1} decays followed by a reversal vs {n0} not, {len(names)} sensor worms', x=0.01, ha='left', fontsize=13)
    return fig


def fig_decays_worms(results, names, figsize=None, pct=98):
    """Per worm: K_fluc around decays with a reversal (left) and without (right), one colour scale per figure."""
    import matplotlib.pyplot as plt
    names = [n for n in names if 'mean1_K' in results[n]]
    n = len(names); figsize = figsize or (7.5, 2.6 * n + 0.8)
    fig, ax = plt.subplots(n, 2, figsize=figsize, squeeze=False, gridspec_kw=dict(wspace=0.08, hspace=0.45, top=0.96, bottom=0.04))
    lim = np.nanpercentile(np.abs(np.concatenate([np.r_[results[k]['mean1_K'].ravel(), results[k]['mean0_K'].ravel()] for k in names])), pct)
    for i, k in enumerate(names):
        r = results[k]; ext = [r['win'][0], r['win'][-1], r['x'][-1], r['x'][0]]
        for j, (M, nn) in enumerate(((r['mean1_K'], r['n1']), (r['mean0_K'], r['n0']))):
            a = ax[i, j]; im = a.imshow(M.T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=ext); a.axvline(0, c='k', lw=0.8)
            a.set_title(f'{k}: {DLAB[1 - j]} (n = {nn})', fontsize=10, color=C_SENSOR if k.startswith('worm') else C_GFP)
            if j:
                a.tick_params(labelleft=False)
            if i < n - 1:
                a.tick_params(labelbottom=False)
        ax[i, 0].set_ylabel('position (µm)', fontsize=10)
    for a in ax[-1]:
        a.set_xlabel('time from decay onset (s)', fontsize=10)
    fig.colorbar(im, ax=ax.ravel().tolist(), fraction=0.03, pad=0.02).set_label('K_fluc (pooled SD)', fontsize=10)
    fig.suptitle('per worm: the signal around the two kinds of decay', x=0.01, ha='left', fontsize=12, y=0.985)
    return fig


def fig_decay_examples(r, n_each=4, figsize=(15, 6), pct=98):
    """Single decays of one worm: n_each decays followed by a reversal (top row) and n_each other decays (bottom
    row), K_fluc with the velocity below each; events chosen as the deepest of each group."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    D = r['decays']; WK, WV, win, x = r['WK'].astype(float), r['WV'], r['win'], r['x']
    pick = {lab: D[D.label == lab].sort_values('depth').index[:n_each].to_numpy() for lab in (1, 0)}
    lim = np.nanpercentile(np.abs(WK[np.r_[pick[1], pick[0]]]), pct)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(4, n_each + 1, figure=fig, height_ratios=[2, 0.8, 2, 0.8], width_ratios=[1] * n_each + [0.06], hspace=0.5, wspace=0.15)
    for row, lab in enumerate((1, 0)):
        for j, i in enumerate(pick[lab]):
            a = fig.add_subplot(gs[2 * row, j]); im = a.imshow(WK[i].T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=[win[0], win[-1], x[-1], x[0]]); a.axvline(0, c='k', lw=0.8)
            a.set_title(f"{DLAB[lab]}  t = {r['t'][D.loc[i, 'frame']]:.0f} s", fontsize=9, color=C_DEC1 if lab else C_DEC0)
            a.tick_params(labelbottom=False, labelleft=j == 0)
            b = fig.add_subplot(gs[2 * row + 1, j], sharex=a); b.plot(win, WV[i] * 1000, c='k', lw=1); b.axhline(0, c='k', lw=0.4); b.axvline(0, c='k', lw=0.8)
            b.tick_params(labelleft=j == 0, labelsize=8, labelbottom=row == 1)
            if j == 0:
                a.set_ylabel('position (µm)', fontsize=9); b.set_ylabel('µm/s', fontsize=9)
            if row == 1:
                b.set_xlabel('time from decay (s)', fontsize=9)
    fig.colorbar(im, cax=fig.add_subplot(gs[:, n_each])).set_label('K_fluc (pooled SD)', fontsize=10)
    fig.suptitle(f"{r['name']}: single decays, the deepest {n_each} of each kind, with the velocity under each", x=0.01, ha='left', fontsize=12)
    return fig


def fig_decay_features(ev: pd.DataFrame, figsize=(15, 4.2)):
    """Per-event features of all sensor decays, split by whether a reversal followed: depth, fall of the level,
    pre-decay level, duration, position of the deepest fall; AUC of each feature for the label in the title."""
    import matplotlib.pyplot as plt
    feats = [('depth', 'decay rate (pooled SD / s)'), ('delta_level', 'fall of the level (pooled SD)'), ('pre_level', 'level at decay onset (pooled SD)'),
             ('duration_s', 'decay duration (s)'), ('min_pos', 'position of the deepest fall (µm)')]
    fig, ax = plt.subplots(1, len(feats), figsize=figsize)
    rng = np.random.default_rng(0)
    for a, (key, lab) in zip(ax, feats):
        for lab_, c, xpos in ((1, C_DEC1, 0), (0, C_DEC0, 1)):
            v = ev[ev.label == lab_][key].to_numpy(float); v = v[np.isfinite(v)]
            a.scatter(np.full(v.size, xpos) + rng.uniform(-0.18, 0.18, v.size), v, c=c, s=14, alpha=0.6)
            a.hlines(np.median(v), xpos - 0.3, xpos + 0.3, color='k', lw=2.2, zorder=4)
        auc_ = rg.auc(ev.label.to_numpy(float), ev[key].to_numpy(float)); auc_ = max(auc_, 1 - auc_) if np.isfinite(auc_) else np.nan
        a.set_xticks([0, 1]); a.set_xticklabels(['reversal\nfollows', 'no\nreversal'], fontsize=9); a.set_xlim(-0.6, 1.6)
        a.set_title(f'{lab}\nAUC {auc_:.2f}', fontsize=10)
    fig.suptitle('do decays that lead to reversals differ in any simple feature? (all decays of the sensor worms; bars = medians; AUC 0.5 = no)', x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    return fig


def fig_decay_timing(ev: pd.DataFrame, results, names, figsize=(12, 4)):
    """Left: time from decay onset to the reversal onset (reversal decays). Right: per worm, the fraction of decays
    followed by a reversal and the fraction of reversals preceded by a decay."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=figsize, gridspec_kw=dict(width_ratios=[1, 1.4]))
    tt = ev[ev.label == 1].t_to_rev.dropna()
    ax[0].hist(tt, bins=np.arange(0, 10.6, 1.0), color=C_DEC1, edgecolor='white')
    ax[0].set_xlabel('time from decay onset to reversal onset (s)'); ax[0].set_ylabel('decays'); ax[0].set_title(f'when the reversal comes (median {tt.median():.1f} s)', fontsize=11)
    names = [n for n in names if len(results[n]['decays'])]
    xs = np.arange(len(names))
    frac = [results[n]['decays'].label.mean() for n in names]
    ax[1].bar(xs, frac, color=[C_SENSOR if n.startswith('worm') else C_GFP for n in names])
    ax[1].set_xticks(xs); ax[1].set_xticklabels([n.replace('worm', 'w').replace('ctrl', 'c') for n in names], rotation=60, fontsize=9)
    ax[1].set_ylabel('fraction of decays followed by a reversal'); ax[1].set_ylim(0, 1); ax[1].set_title('per worm', fontsize=11)
    fig.tight_layout()
    return fig


def fig_residual_difference(results, pooled, null, names, figsize=(15, 6)):
    """The level-free test: the residual R around both kinds of decay (sensor pooled), the difference as a mean
    z-map with the family-wise 95 % contour, and the per-worm map-RMS p-values."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    names = [n for n in names if 'mean1_R' in results[n]]
    x, win = results[names[0]]['x'], results[names[0]]['win']; ext = [win[0], win[-1], x[-1], x[0]]
    m1 = np.nanmean([results[n]['mean1_R'] for n in names], 0); m0 = np.nanmean([results[n]['mean0_R'] for n in names], 0)
    lim = np.nanpercentile(np.abs(np.r_[m1.ravel(), m0.ravel()]), 98)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(1, 8, figure=fig, width_ratios=[1, 1, 0.07, 0.45, 1.1, 0.07, 0.6, 1.0], wspace=0.12)
    a1, a2, ca, a3, cb, a4 = [fig.add_subplot(gs[0, i]) for i in (0, 1, 2, 4, 5, 7)]
    _two_maps((a1, a2), m1, m0, x, win, lim, ca, fig, label='residual R (pooled SD)')
    a1.set_ylabel('position (µm)'); a2.tick_params(labelleft=False)
    for a in (a1, a2):
        a.set_xlabel('time from decay onset (s)')
    Z = pooled['zmean']; zl = max(1.0, np.nanpercentile(np.abs(Z), 99))
    im2 = a3.imshow(Z.T, aspect='auto', cmap=CM, vmin=-zl, vmax=zl, extent=ext); a3.axvline(0, c='k', lw=0.8)
    if null and np.isfinite(null.get('fwer95', np.nan)):
        a3.contour(win, x, np.abs(Z).T, levels=[null['fwer95']], colors='k', linewidths=1.2)
    a3.set_title(f'difference, mean z over {pooled["n"]} worms\n(contour = family-wise 95 % null)', fontsize=11); a3.set_xlabel('time from decay onset (s)'); a3.tick_params(labelleft=False)
    fig.colorbar(im2, cax=cb).set_label('z', fontsize=10)
    ps = [(n, results[n]['p_rms']) for n in names]
    a4.barh(range(len(ps)), [p for _, p in ps], color=[C_SENSOR if n.startswith('worm') else C_GFP for n, _ in ps])
    a4.axvline(0.05, c='k', lw=0.8, ls='--'); a4.set_yticks(range(len(ps))); a4.set_yticklabels([n for n, _ in ps], fontsize=9); a4.invert_yaxis()
    a4.set_xlabel('permutation p (map RMS)'); a4.set_xlim(0, 1); a4.set_title('per worm', fontsize=11)
    fig.suptitle('the level-free test: the residual pattern around the two kinds of decay and its difference', x=0.01, ha='left', fontsize=13)
    return fig


def fig_triggered_residual(preps, revs, seps, figsize=(16, 7.5), pct=98):
    """Mean residual R around reversal onsets per sensor worm, sensor mean and GFP mean."""
    import matplotlib.pyplot as plt
    means = {n: dc.triggered_residual(preps[n], seps[n], revs[n]) for n in preps if n in revs}
    sens = [n for n in means if preps[n]['group'] == 'g5ht' and means[n] is not None]
    gfp = [n for n in means if preps[n]['group'] == 'gfp' and means[n] is not None]
    x = preps[sens[0]]['x']; ext = [REL[0], REL[-1], x[-1], x[0]]
    lim = np.nanpercentile(np.abs(np.concatenate([means[n].ravel() for n in sens])), pct)
    ncol = 5
    fig, ax = plt.subplots(2, ncol, figsize=figsize, squeeze=False, gridspec_kw=dict(hspace=0.45, wspace=0.25))
    for i, n in enumerate(sens[:ncol * 2 - 2]):
        a = ax[i // ncol, i % ncol]; a.imshow(means[n].T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=ext); a.axvline(0, c='k', lw=0.8)
        a.set_title(n, fontsize=12, color=C_SENSOR)
        if i % ncol:
            a.tick_params(labelleft=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Ms = np.nanmean([means[n] for n in sens], 0); Mg = np.nanmean([means[n] for n in gfp], 0) if gfp else np.full_like(Ms, np.nan)
    a = ax[1, ncol - 2]; im = a.imshow(Ms.T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=ext); a.axvline(0, c='k', lw=0.8)
    a.set_title(f'sensor mean (n = {len(sens)})', fontsize=12, color=C_SENSOR, fontweight='bold'); a.tick_params(labelleft=False)
    a = ax[1, ncol - 1]; a.imshow(Mg.T, aspect='auto', cmap=CM, vmin=-lim, vmax=lim, extent=ext); a.axvline(0, c='k', lw=0.8)
    a.set_title(f'GFP mean (n = {len(gfp)})', fontsize=12, color=C_GFP, fontweight='bold'); a.tick_params(labelleft=False)
    fig.supxlabel('time from reversal onset (s)', fontsize=13)
    for a in ax[:, 0]:
        a.set_ylabel('position (µm)')
    fig.colorbar(im, ax=ax.ravel().tolist(), fraction=0.02, pad=0.01).set_label('residual R around onset (pooled SD)', fontsize=11)
    fig.suptitle("the response beyond the level: residual R around reversal onsets (what remains after the level's own shape)", x=0.01, ha='left', fontsize=14)
    return fig


def fig_latency(preps, revs, figsize=(8, 5)):
    """Per position, the time at which the reversal-triggered signal reaches half of its minimum (thin: worms; thick: median)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    L = []
    for n in preps:
        if preps[n]['group'] != 'g5ht' or n not in revs:
            continue
        lat = dc.latency_map(preps[n], revs[n])
        if np.isfinite(lat).sum() >= 5:
            ax.plot(preps[n]['x'], lat, c=C_SENSOR, lw=0.8, alpha=0.35); L.append(lat)
    if L:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            ax.plot(preps[n]['x'], np.nanmedian(L, 0), c=C_SENSOR, lw=2.6, label=f'median of {len(L)} sensor worms')
    ax.axhline(0, c='k', lw=0.8); ax.set_xlabel('position along head (µm)'); ax.set_ylabel('time of half-maximal fall (s from onset)')
    ax.set_title('does the fall start somewhere first? (flat = no)', loc='left'); ax.legend(loc='upper right')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 7. phase of the fall
def fig_reversal_phase(phases: dict, names_sensor, names_gfp, figsize=(14, 4.4)):
    """Where in a fall of the level do reversals begin? Left: an example fall with the phase defined. Middle: reversal
    onsets per phase bin against the time spent in each bin (sensor worms pooled). Right: onset rate per second of
    occupancy per phase bin, mean ± SEM over worms, with the shift-null band."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    bins = phases[names_sensor[0]]['bins']; cen = 0.5 * (bins[1:] + bins[:-1]); w = bins[1] - bins[0]
    # left: sketch
    t = np.linspace(0, 1, 200); y = 0.5 * (1 + np.cos(np.pi * t))
    ax[0].plot(t, y, c='k', lw=2)
    for ph, lab in ((0.0, 'peak\nphase 0'), (0.5, 'phase 0.5'), (1.0, 'trough\nphase 1')):
        tt = np.arccos(2 * ph - 1) / np.pi if ph not in (0, 1) else ph
        ax[0].scatter([tt], [0.5 * (1 + np.cos(np.pi * tt))], c=C_REV, s=50, zorder=3); ax[0].text(tt, 0.5 * (1 + np.cos(np.pi * tt)) + 0.08, lab, ha='center', fontsize=10)
    ax[0].set_xlabel('time within the fall'); ax[0].set_ylabel('level'); ax[0].set_title('phase = fraction of the fall completed', fontsize=11)
    ax[0].set_yticks([]); ax[0].set_xticks([]); ax[0].set_ylim(-0.1, 1.3)
    # middle: pooled counts vs occupancy (sensor)
    C = np.sum([phases[n]['counts'] for n in names_sensor], 0); O = np.sum([phases[n]['occupancy_s'] for n in names_sensor], 0)
    ax[1].bar(cen - w * 0.2, C / C.sum(), w * 0.38, color=C_REV, label='reversal onsets')
    ax[1].bar(cen + w * 0.2, O / O.sum(), w * 0.38, color='0.6', label='time spent')
    ax[1].set_xlabel('phase of the fall at reversal onset'); ax[1].set_ylabel('fraction'); ax[1].legend(fontsize=10)
    ax[1].set_title(f'{int(C.sum())} onsets inside falls, {len(names_sensor)} sensor worms', fontsize=11)
    # right: rate per occupancy, mean ± SEM over worms, with null
    for names, c, lab in ((names_sensor, C_SENSOR, 'g5HT sensor'), (names_gfp, C_GFP, 'GFP control')):
        R = np.array([phases[n]['rate'] for n in names]) * 60; N = np.array([phases[n]['null_rate_mean'] for n in names]) * 60
        m, e = np.nanmean(R, 0), np.nanstd(R, 0) / np.sqrt(len(R))
        ax[2].plot(cen, m, 'o-', c=c, lw=2, ms=6, label=lab); ax[2].fill_between(cen, m - e, m + e, color=c, alpha=0.2, lw=0)
        ax[2].plot(cen, np.nanmean(N, 0), ls='--', c=c, lw=1.2, label=f'{lab}: shift null' if names is names_sensor else None)
    ax[2].set_xlabel('phase of the fall'); ax[2].set_ylabel('reversal onsets per minute in that phase'); ax[2].legend(fontsize=9)
    ax[2].set_title('onset rate by phase (mean ± SEM; dashed = null)', fontsize=11)
    fig.tight_layout()
    return fig


def fig_decay_phase(ev: pd.DataFrame, bins=None, figsize=(11, 4.2)):
    """The phase of the enclosing fall at decay onset, for decays followed by a reversal vs not (left), and the
    fraction of decays followed by a reversal per phase bin (right)."""
    import matplotlib.pyplot as plt
    bins = np.linspace(0, 1, 6) if bins is None else bins
    e = ev[np.isfinite(ev.phase)]
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    rng = np.random.default_rng(0)
    for lab_, c, xpos in ((1, C_DEC1, 0), (0, C_DEC0, 1)):
        v = e[e.label == lab_].phase.to_numpy(float)
        ax[0].scatter(np.full(v.size, xpos) + rng.uniform(-0.18, 0.18, v.size), v, c=c, s=16, alpha=0.6)
        ax[0].hlines(np.median(v), xpos - 0.3, xpos + 0.3, color='k', lw=2.2, zorder=4)
    auc_ = rg.auc(e.label.to_numpy(float), e.phase.to_numpy(float))
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(['reversal\nfollows', 'no\nreversal']); ax[0].set_xlim(-0.6, 1.6); ax[0].set_ylabel('phase of the fall at decay onset')
    ax[0].set_title(f'decays inside falls ({len(e)} of {len(ev)}); AUC {auc_:.2f}', fontsize=11)
    cen = 0.5 * (bins[1:] + bins[:-1]); frac, ns = [], []
    for i in range(len(bins) - 1):
        m = (e.phase >= bins[i]) & (e.phase < bins[i + 1] + (1e-9 if i == len(bins) - 2 else 0))
        frac.append(e[m].label.mean() if m.sum() >= 5 else np.nan); ns.append(int(m.sum()))
    ax[1].bar(cen, frac, bins[1] - bins[0], color=C_REV, alpha=0.8)
    for x_, f_, n_ in zip(cen, frac, ns):
        ax[1].text(x_, (f_ if np.isfinite(f_) else 0) + 0.02, f'n = {n_}', ha='center', fontsize=9)
    ax[1].axhline(e.label.mean(), c='k', lw=0.8, ls='--'); ax[1].set_ylim(0, 1)
    ax[1].set_xlabel('phase of the fall at decay onset'); ax[1].set_ylabel('fraction followed by a reversal'); ax[1].set_title('late decays end in reversals more often?', fontsize=11)
    fig.tight_layout()
    return fig


def fig_decays_predecay(results, names, figsize=(17, 6.5), pre_s=(-10, 0), fall_s=(0, 10)):
    """Kymograph around decay onset with each event's own pre-decay profile subtracted (K_fluc − mean over the 10 s
    before onset, per position), for decays followed by a reversal vs not, worms pooled on the same colour scale.
    Right: the level − pre-decay and the velocity (mean ± SEM over worms), as in the 1-D figure, and the profiles
    along the body: the absolute pre-decay K_fluc and the fall (mean change over the 10 s after onset)."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    names = [n for n in names if 'WK' in results[n]]
    x, win = results[names[0]]['x'], results[names[0]]['win']
    pre = (win >= pre_s[0]) & (win < pre_s[1]); fall = (win > fall_s[0]) & (win <= fall_s[1])
    rel, absP, fallP = {1: [], 0: []}, {1: [], 0: []}, {1: [], 0: []}
    for n in names:
        WK, lab = results[n]['WK'].astype(float), results[n]['labels']
        base = np.nanmean(WK[:, pre], 1, keepdims=True)          # events × 1 × bins: each event's pre-decay profile
        for l in (1, 0):
            if (lab == l).sum() == 0:
                continue
            rel[l].append(np.nanmean((WK - base)[lab == l], 0)); absP[l].append(np.nanmean(base[lab == l, 0], 0))
            fallP[l].append(np.nanmean(np.nanmean((WK - base)[lab == l][:, fall], 1), 0))
    M1, M0 = np.nanmean(rel[1], 0), np.nanmean(rel[0], 0)
    lim = np.nanpercentile(np.abs(np.r_[M1.ravel(), M0.ravel()]), 98)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 7, figure=fig, width_ratios=[1, 1, 0.07, 0.75, 1.1, 0.45, 0.9], hspace=0.55, wspace=0.12)
    a1, a2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
    _two_maps((a1, a2), M1, M0, x, win, lim, fig.add_subplot(gs[:, 2]), fig, label='K_fluc − pre-decay (pooled SD)')
    a1.set_ylabel('position (µm)'); a2.tick_params(labelleft=False)
    for a in (a1, a2):
        a.set_xlabel('time from decay onset (s)')
    for row, (k1, k0, ylab, scale) in enumerate((('level1', 'level0', 'level − pre-decay (pooled SD)', 1.0), ('vel1', 'vel0', 'velocity (µm/s)', 1000.0))):
        a = fig.add_subplot(gs[row, 4])
        for key, c, lab in ((k1, C_DEC1, DLAB[1]), (k0, C_DEC0, DLAB[0])):
            L = np.array([results[n][key] for n in names]) * scale
            if row == 0:
                L = L - np.nanmean(L[:, pre], 1, keepdims=True)
            m, e = np.nanmean(L, 0), np.nanstd(L, 0) / np.sqrt(len(L))
            a.plot(win, m, c=c, lw=2, label=lab); a.fill_between(win, m - e, m + e, color=c, alpha=0.2, lw=0)
        a.axvline(0, c='k', lw=0.8); a.axhline(0, c='k', lw=0.5); a.set_ylabel(ylab, fontsize=11)
        if row == 0:
            a.legend(loc='lower left', fontsize=10); a.tick_params(labelbottom=False)
        else:
            a.set_xlabel('time from decay onset (s)')
    for row, (prof, ttl, xlab) in enumerate(((absP, 'pre-decay profile (10 s before onset)', 'K_fluc (pooled SD)'),
                                             (fallP, 'the fall itself (10 s after onset)', 'change in K_fluc (pooled SD)'))):
        a = fig.add_subplot(gs[row, 6])
        for l, c in ((1, C_DEC1), (0, C_DEC0)):
            Pm = np.array(prof[l]); m, e = np.nanmean(Pm, 0), np.nanstd(Pm, 0) / np.sqrt(len(Pm))
            a.plot(m, x, c=c, lw=2); a.fill_betweenx(x, m - e, m + e, color=c, alpha=0.2, lw=0)
        a.axvline(0, c='k', lw=0.5); a.invert_yaxis(); a.set_title(ttl, fontsize=11); a.set_xlabel(xlab, fontsize=10)
        if row == 0:
            a.set_ylabel('position (µm)')
    n1 = sum(results[n]['n1'] for n in names); n0 = sum(results[n]['n0'] for n in names)
    fig.suptitle(f'the fall relative to each decay\'s own pre-decay profile: {n1} decays followed by a reversal vs {n0} not, {len(names)} sensor worms',
                 x=0.01, ha='left', fontsize=13)
    return fig


# =============================================================================
# SUPERSEDED: the original ``rev_glm`` figures (replaced by the presentation figures above; kept working).
# =============================================================================
def fig_labels(preps: dict, out: dict, names=('worm001', 'worm002', 'worm010'), figsize=(15, 8)):
    """Velocity with three labellings: the original frame-wise labels, the sustained-entry labels, and the new
    'anything negative, stitched' reversals (plus forward / pause from the same rule)."""
    import matplotlib.pyplot as plt
    SC = STATE_COLORS_QC
    names = [n for n in names if n in out]
    fig, ax = plt.subplots(len(names), 1, figsize=figsize, squeeze=False)
    for a, n in zip(ax[:, 0], names):
        P = preps[n]; T = P['T']; t = T['t'].to_numpy(); v = T['velocity'].to_numpy(float)
        vmax = np.nanpercentile(np.abs(v), 99)
        rows = ((T['state'].to_numpy(float), 1.35, 1.15, 'original (frame-wise, |v| ≤ 0.01 = pause)'),
                (T['state2'].to_numpy(float), 1.12, 0.92, 'sustained entry, persistent'),
                (out[n]['states3'], -0.92, -1.12, f'new: v < −{rg.V_NEG:g} = reverse, gaps < {rg.MERGE_S:g} s stitched'))
        for s_, y0, y1, lab in rows:
            for k, c in SC.items():
                for i0, i1 in _runs(np.where(np.isfinite(s_), s_, 99) == k):
                    a.fill_between([t[i0], t[min(i1, len(t) - 1)]], y0 * vmax, y1 * vmax, color=c, lw=0)
            a.text(t[0], 0.5 * (y0 + y1) * vmax, ' ' + lab, fontsize=7, va='center')
        a.plot(t, v, c='k', lw=0.6); a.axhline(0, c='k', lw=0.4); a.axhline(-rg.V_NEG, c='r', lw=0.4, ls=':')
        a.set_ylim(-1.2 * vmax, 1.45 * vmax); a.set_xlim(t[0], t[-1]); a.set_ylabel('velocity (mm/s)', fontsize=8)
        a.set_title(n, fontsize=9, loc='left')
    ax[-1, 0].set_xlabel('time (s)')
    fig.suptitle('reversal labels: blue forward, grey pause, red reverse', fontsize=10)
    fig.tight_layout()
    return fig


def fig_label_sensitivity(preps: dict, thrs=(0.0, 0.001, 0.002, 0.005), merges=(0.0, 2.0, 5.0, 10.0), figsize=(13, 3.6)):
    """Number of reversal bouts and fraction of time reversing per worm as the threshold and the stitching gap vary."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for n in st.fit_names(preps):
        P = preps[n]; v = P['T']['velocity'].to_numpy(float); dt = P['dt']; c = GC[P['group']]
        ax[0].plot(thrs, [len(rg.bout_table(rg.label_reverse(v, dt, v_neg=th), dt)) for th in thrs], 'o-', c=c, ms=3, lw=0.8, alpha=0.7)
        ax[1].plot(merges, [len(rg.bout_table(rg.label_reverse(v, dt, merge_s=mg), dt)) for mg in merges], 'o-', c=c, ms=3, lw=0.8, alpha=0.7)
        ax[2].plot(thrs, [np.nanmean(rg.label_reverse(v, dt, v_neg=th)) for th in thrs], 'o-', c=c, ms=3, lw=0.8, alpha=0.7)
    ax[0].set_xlabel('negative-velocity threshold (mm/s)'); ax[0].set_ylabel('reversal bouts'); ax[0].axvline(rg.V_NEG, c='k', lw=0.5, ls=':')
    ax[1].set_xlabel('stitching gap (s)'); ax[1].set_ylabel('reversal bouts'); ax[1].axvline(rg.MERGE_S, c='k', lw=0.5, ls=':')
    ax[2].set_xlabel('negative-velocity threshold (mm/s)'); ax[2].set_ylabel('fraction of time reversing'); ax[2].axvline(rg.V_NEG, c='k', lw=0.5, ls=':')
    fig.suptitle('how the labels depend on the two choices (green sensor, purple GFP; dotted = the values used)', fontsize=10)
    fig.tight_layout()
    return fig


def fig_why_weak(out: dict, figsize=(15, 4)):
    """Left: for each worm, the reversal-onset rate within 10 s as a function of dm0/dt (octiles) and the AUC of
    dm0/dt alone. Middle: precision and recall of 'a signal drop is followed by a reversal within 10 s'. Right: the
    AUC of the single feature dm0/dt and of m0 for the reversal state, per worm."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for n, d in out.items():
        g = 'g5ht' if n.startswith('worm') else 'gfp'; c = GC[g]
        dm = d['drops']['dm0']; rev = d['rev']; dt = np.median(np.diff(d['t']))
        ons = np.array([a for a, b in _runs(rev == 1)]); h = int(round(10 / dt))
        y = np.zeros(len(rev)); 
        for o in ons:
            y[max(0, o - h):o] = 1
        y[rev == 1] = np.nan
        ok = np.isfinite(dm) & np.isfinite(y)
        if ok.sum() > 50:
            edges = np.nanpercentile(dm[ok], np.linspace(0, 100, 7)); cen = 0.5 * (edges[1:] + edges[:-1])
            ax[0].plot(cen, [y[ok][(dm[ok] >= edges[i]) & (dm[ok] < edges[i + 1])].mean() for i in range(6)], 'o-', c=c, ms=3, lw=0.8, alpha=0.7)
        ax[1].scatter(d['drops']['recall'], d['drops']['precision'], c=c, s=30, zorder=3)
        ax[1].text(d['drops']['recall'], d['drops']['precision'], n, fontsize=6)
        ax[1].scatter(d['drops']['recall'], d['drops']['chance'], marker='_', c=c, s=60)
        a_dm = auc(rev, -dm); a_m0 = auc(rev, -d['m0'])
        ax[2].scatter([0], [a_m0], c=c, s=20); ax[2].scatter([1], [a_dm], c=c, s=20); ax[2].plot([0, 1], [a_m0, a_dm], c=c, lw=0.6, alpha=0.6)
    ax[0].set_xlabel('dm0/dt (pooled SD / s), sextile bins'); ax[0].set_ylabel('P(reversal begins within 10 s)'); ax[0].set_title('onset rate vs the level\'s rate of change', fontsize=9)
    ax[1].set_xlabel('recall: reversals preceded by a drop (≤ 10 s)'); ax[1].set_ylabel('precision: drops followed by a reversal (≤ 10 s)')
    ax[1].set_title('a signal drop (dm0/dt < −0.05) as a reversal predictor\n(tick = chance precision)', fontsize=9); ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(['−m0 (low level)', '−dm0/dt (falling level)']); ax[2].axhline(0.5, c='k', lw=0.5)
    ax[2].set_ylabel('AUC for "reversing now"'); ax[2].set_title('one number from the signal as a reversal detector', fontsize=9)
    fig.tight_layout()
    return fig


def fig_predictions(out: dict, window='causal', figsize=None):
    """Per worm: the measured reversals (red) and the cross-validated P(reverse) from the level (grey) and from the
    kymograph (green), with their CV AUCs."""
    import matplotlib.pyplot as plt
    names = sorted(out, key=lambda n: (not n.startswith('worm'), n))
    figsize = figsize or (15, 1.6 * len(names) + 1)
    fig, ax = plt.subplots(len(names), 1, figsize=figsize, squeeze=False)
    for a, n in zip(ax[:, 0], names):
        d = out[n]; t = d['t']; rev = d['rev']
        for i0, i1 in _runs(rev == 1):
            a.axvspan(t[i0], t[min(i1, len(t) - 1)], color='#d7191c', alpha=0.25, lw=0)
        pr = d['preds'].get(window, {})
        h = {r['model']: r for r in d['rows'] if r['window'] == window}
        for m, c, lab in (('level', '0.3', 'level'), ('kymo', '#1b9e77', 'kymograph (all bins)'), ('modes', '#7570b3', 'level + 3 modes')):
            if m in pr:
                a.plot(t, pr[m]['cv'], c=c, lw=0.9, label=f"{lab}: CV AUC {h[m]['auc_cv']:.2f} (in-sample {h[m]['auc_in']:.2f})")
        a.set_ylim(0, 1); a.set_xlim(t[0], t[-1]); a.set_ylabel('P(reverse)', fontsize=8)
        a.set_title(n, fontsize=8, loc='left', color=GC['g5ht' if n.startswith('worm') else 'gfp'])
        a.legend(fontsize=6, loc='upper right', ncol=3)
    ax[-1, 0].set_xlabel('time (s)')
    fig.suptitle(f'measured reversals (red) and cross-validated P(reverse) from the signal ({window} window)', fontsize=10)
    fig.tight_layout()
    return fig


def fig_summary(tab: pd.DataFrame, figsize=(14, 4)):
    """Per worm AUC (in-sample and CV) for the three models and two windows, and the pseudo-R²."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=figsize)
    panels = [('causal', 'auc_cv', 'CV AUC, causal'), ('around', 'auc_cv', 'CV AUC, around (−28 … +30 s)'), ('causal', 'auc_in', 'in-sample AUC, causal'), ('causal', 'r2_cv', 'CV pseudo-R², causal')]
    for a, (w, key, ttl) in zip(ax, panels):
        h = tab[tab.window == w]
        for gi, g in enumerate(('g5ht', 'gfp')):
            ns = sorted(h[h.group == g].worm.unique())
            base = gi * 4
            for n in ns:
                hh = h[h.worm == n].set_index('model')
                v = [hh.loc[m, key] if m in hh.index else np.nan for m in RG_MODELS]
                a.plot(base + np.arange(3), v, 'o-', c=GC[g], ms=3, lw=0.7, alpha=0.7)
            if ns:
                M = np.array([[h[(h.worm == n) & (h.model == m)][key].iloc[0] for m in RG_MODELS] for n in ns], float)
                a.hlines(np.nanmean(M, 0), base + np.arange(3) - 0.3, base + np.arange(3) + 0.3, color='k', lw=1.8)
        a.set_xticks([0, 1, 2, 4, 5, 6]); a.set_xticklabels(['level', 'kymo', 'modes'] * 2, fontsize=7)
        a.axhline(0.5 if 'auc' in key else 0, c='k', lw=0.5); a.set_title(ttl, fontsize=9)
        a.text(1, 1.01, 'g5HT', transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=GC['g5ht'])
        a.text(5, 1.01, 'GFP', transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=GC['gfp'])
    fig.tight_layout()
    return fig


def fig_calibration(out: dict, window='causal', model='kymo', figsize=(6, 4)):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    for n, d in out.items():
        pr = d['preds'].get(window, {}).get(model)
        if pr is None:
            continue
        p, y = pr['cv'], d['rev']; ok = np.isfinite(p) & np.isfinite(y)
        edges = np.linspace(0, 1, 9)
        obs = [y[ok][(p[ok] >= edges[i]) & (p[ok] < edges[i + 1])].mean() if ((p[ok] >= edges[i]) & (p[ok] < edges[i + 1])).sum() > 20 else np.nan for i in range(8)]
        ax.plot(0.5 * (edges[1:] + edges[:-1]), obs, 'o-', ms=3, lw=0.8, c=GC['g5ht' if n.startswith('worm') else 'gfp'], alpha=0.7)
    ax.plot([0, 1], [0, 1], c='k', lw=0.5, ls='--'); ax.set_xlabel('predicted P(reverse) (CV)'); ax.set_ylabel('observed fraction reversing')
    ax.set_title(f'reliability of the {model} model ({window})', fontsize=9)
    fig.tight_layout()
    return fig
