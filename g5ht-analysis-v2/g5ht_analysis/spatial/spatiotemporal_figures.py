"""Figures for the 2-D (time × A-P) coupling analysis (``spatiotemporal.py``). Every function returns a Figure.
(``_kymo`` / ``_lims`` stay local: their extent / signature differ from ``common.plotting.kymo`` and ``common.signals.lims``.)

Conventions: A-P position in µm from the nose, anterior at the top of every kymograph; time on x. One colour limit
per figure shared by every worm. K_abs (baseline-relative level) uses a sequential map (magma), K_fluc and every
signed map a diverging one (RdBu_r, white = 0). Sensor worms green, GFP controls purple (norm_decode.GROUP_COLORS);
forward / pause / reverse shading blue / grey / red. Thin per-worm lines, thick group means, null bands in grey.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import spatiotemporal as st
from ..behavior import scale_metrics as sm
from ..common.style import CM_ABS, CM_ANG, CM_FLUC, CM_MAP, GLAB, NULL_C, SCHEME_COLORS, set_style as _set_style  # noqa: F401

GC = st.GROUP_COLORS


def unit(label: str, P_or_scale=None) -> str:
    """Axis / colourbar label for a pooled-SD quantity, with the conversion to ΔR/R0 when the scale is known."""
    if P_or_scale is None:
        return f'{label} (pooled SD)'
    scale = P_or_scale['scale'] if isinstance(P_or_scale, dict) else float(P_or_scale)
    return f'{label} (pooled SD; 1 = {scale:.2f} ΔR/R0)'


def _scale(preps):
    return next(iter(preps.values()))['scale'] if preps else None


def set_style(font: int = 10):
    """The notebook figure style (``common.style.set_style('default', font)``)."""
    _set_style('default', font)


def _t(P):
    return P['T']['t'].to_numpy(float)


def _shade(ax, P, alpha=0.25):
    """Forward / pause / reverse raster behind a trace."""
    t, s = _t(P), P['T']['state'].to_numpy(float)
    dt = P['dt']
    for k, c in st.STATE_COLORS.items():
        if k == 0:
            continue
        for a, b in st._runs(s == k):
            ax.axvspan(t[a] - dt / 2, t[b - 1] + dt / 2, color=c, alpha=alpha, lw=0)


def _kymo(ax, K, t, x, cmap, vmin, vmax):
    return ax.imshow(K.T, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, origin='upper',
                     extent=[t[0], t[-1], x[-1], x[0]])


def colour_lims(preps, keys=('K_abs_native', 'K_fluc_native', 'Ks_abs')) -> dict:
    """One colour scale per quantity for the per-worm figures: {'abs', 'fluc', 'abs_coarse'} (sensor worms set the
    unsigned scales). Was the ``LIMS`` cell of the 2-D coupling notebook."""
    sensors = st.by_group(preps, 'g5ht')
    return {'abs': _lims(preps, keys[0], signed=False, names=sensors),
            'fluc': _lims(preps, keys[1]),
            'abs_coarse': _lims(preps, keys[2], signed=False, names=sensors)}


def _lims(preps, key, pct=98.0, signed=True, names=None):
    v = np.concatenate([preps[n][key][np.isfinite(preps[n][key])] for n in (names or preps)])
    if signed:
        a = np.nanpercentile(np.abs(v), pct)
        return -a, a
    return np.nanpercentile(v, 100 - pct), np.nanpercentile(v, pct)


def _group_mean(ax, x, Y, group, label=True, lw=2.4):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m, s = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(max(1, np.isfinite(Y).sum(0).min()))
    ax.plot(x, m, c=GC[group], lw=lw, label=GLAB[group] if label else None)
    ax.fill_between(x, m - s, m + s, color=GC[group], alpha=0.2, lw=0)


def _lines_by_group(ax, x, series: dict, groups: dict, ylabel='', mean=True, plot_individuals=True):
    for g in st.GROUPS:
        ns = [n for n in series if groups[n] == g]
        if plot_individuals:
            for n in ns:
                ax.plot(x, series[n], c=GC[g], lw=0.7, alpha=0.5)
        if mean and ns:
            _group_mean(ax, x, np.array([series[n] for n in ns]), g)
    ax.axhline(0, c='k', lw=0.5)
    ax.set_xlabel('A-P position (µm from nose)')
    ax.set_ylabel(ylabel)


def _strip(ax, vals: dict, groups: dict, x0=0, null=None, w=0.25):
    """Per-worm dots (two groups side by side) with median bars; optional null level per worm as grey ticks."""
    for i, g in enumerate(st.GROUPS):
        ns = [n for n in vals if groups[n] == g]
        if not ns:
            continue
        xs = x0 + (i - 0.5) * 0.5 + np.linspace(-w / 2, w / 2, len(ns))
        ys = np.array([vals[n] for n in ns], float)
        ax.scatter(xs, ys, c=GC[g], s=22, zorder=3)
        if null is not None:
            ax.scatter(xs, [null[n] for n in ns], marker='_', c=NULL_C, s=70, zorder=2)
        ax.hlines(np.nanmedian(ys), xs.min() - 0.05, xs.max() + 0.05, color='k', lw=1.6, zorder=4)


# ----------------------------------------------------------------------------- 0/1. support, overview, profiles
def fig_support(preps: dict, figsize=(11, 4)):
    import matplotlib.pyplot as plt
    fig, (a0, a1) = plt.subplots(1, 2, figsize=figsize, gridspec_kw=dict(width_ratios=[1.2, 1]))
    names = list(preps)
    for i, n in enumerate(names):
        P = preps[n]
        xs = P['x_native'][P['support']]
        a0.hlines(i, xs.min(), xs.max(), color=GC[P['group']], lw=5)
        fin = np.isfinite(P['K_abs_native']).mean(0)
        a1.plot(P['x_native'], fin, c=GC[P['group']], lw=0.8, alpha=0.7)
    cx = preps[names[0]]['x_native'][preps[names[0]]['common']]
    a0.axvspan(cx.min(), cx.max(), color='0.9', zorder=0)
    a0.axvline(0, c='k', lw=0.6, ls='--')
    a0.set_yticks(range(len(names)))
    a0.set_yticklabels(names, fontsize=8)
    for i, n in enumerate(names):
        a0.get_yticklabels()[i].set_color(GC[preps[n]['group']])
    a0.set_xlabel('A-P position (µm from nose)')
    a0.set_title('valid kymograph extent per worm (grey: common support)')
    a1.axhline(st.SUPPORT_FRAC, c='k', lw=0.6, ls=':')
    a1.axvline(0, c='k', lw=0.6, ls='--')
    a1.set_xlabel('A-P position (µm from nose)')
    a1.set_ylabel('fraction of frames finite')
    a1.set_title('coverage per bin')
    for g in st.GROUPS:
        a1.plot([], [], c=GC[g], label=GLAB[g])
    a1.legend(loc='lower right')
    fig.tight_layout()
    return fig


def fig_overview_worm(P: dict, F: pd.DataFrame = None, lims=None, figsize=(13, 8.5)):
    """One worm: K_abs (level), K_fluc (fluctuation), head angles, velocity over the state raster, m0 and extent."""
    import matplotlib.pyplot as plt
    t, dt = _t(P), P['dt']
    lims = lims or {}
    lo_a, hi_a = lims.get('abs', _lims({P['name']: P}, 'K_abs_native', signed=False))
    la = lims.get('fluc', _lims({P['name']: P}, 'K_fluc_native'))[1]
    fig, ax = plt.subplots(5, 1, figsize=figsize, sharex=True,
                           gridspec_kw=dict(height_ratios=[1.3, 1.3, 0.8, 0.7, 0.7], hspace=0.12))
    xs = P['x_native'][P['support']]
    im0 = _kymo(ax[0], P['K_abs_native'][:, P['support']], t, xs, CM_ABS, lo_a, hi_a)
    im1 = _kymo(ax[1], P['K_fluc_native'][:, P['support']], t, xs, CM_FLUC, -la, la)
    H = st.head_angles(P, 100)
    al = np.nanpercentile(np.abs(H[np.isfinite(H)]), 98) if np.isfinite(H).any() else 1
    im2 = ax[2].imshow(H.T, aspect='auto', cmap=CM_ANG, vmin=-al, vmax=al, extent=[t[0], t[-1], 100, 0])
    for a, im, lab in ((ax[0], im0, unit('K_abs: level vs baseline', P)), (ax[1], im1, unit('K_fluc: fluctuation', P)), (ax[2], im2, 'angle (rad)')):
        cb = fig.colorbar(im, ax=a, pad=0.01, fraction=0.03)
        cb.set_label(lab, fontsize=8)
    ax[0].set_ylabel('A-P (µm)')
    ax[1].set_ylabel('A-P (µm)')
    ax[2].set_ylabel('body segment')
    ax[2].axhline(20, c='w', lw=0.6, ls='--')
    _shade(ax[3], P)
    ax[3].plot(t, P['T']['vel_lp'], c='k', lw=1)
    ax[3].axhline(0, c='k', lw=0.4)
    ax[3].set_ylabel('velocity\n(mm/s)')
    _shade(ax[4], P)
    if F is not None:
        ax[4].plot(t, F['m0'], c=GC[P['group']], lw=1.2, label='m0 (A-P mean of K_fluc)')
        ax4b = ax[4]
        ax4b.set_ylabel('m0 (pooled SD)\n' + st.scale_note(P), fontsize=8)
        ax[4].legend(loc='upper right', fontsize=8)
    ax[4].axhline(0, c='k', lw=0.4)
    ax[4].set_xlabel('time after encounter (s)' if np.isfinite(P.get('t_enc', np.nan)) else 'time (s)')
    ax[4].set_xlim(t[0], t[-1])
    fig.suptitle(f"{P['name']} ({GLAB[P['group']]}): level, fluctuation, posture, locomotion", y=0.995)
    fig.subplots_adjust(top=0.95)
    return fig


def fig_profiles_group(preps: dict, plot_individuals=False, figsize=(13, 3.8)):
    """μ(x) (descriptive), temporal SD of K_fluc per bin and the noise floor n(x), sensor vs GFP, pooled units."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    x = next(iter(preps.values()))['x']
    groups = {n: P['group'] for n, P in preps.items()}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        sc = _scale(preps)
        _lines_by_group(ax[0], x, {n: P['mu'] for n, P in preps.items()}, groups, unit('μ(x): time-mean of K_abs', sc), plot_individuals)
        _lines_by_group(ax[1], x, {n: np.nanstd(P['K_fluc'], 0) for n, P in preps.items()}, groups,
                        unit('SD over time of K_fluc', sc), plot_individuals=plot_individuals)
        _lines_by_group(ax[2], x, {n: P['noise'] for n, P in preps.items()}, groups, unit('noise floor n(x)', sc), plot_individuals=plot_individuals)
    ax[0].set_title('static profile (descriptive only)')
    ax[1].set_title('amplitude of fluctuations per bin')
    ax[2].set_title('frame-to-frame noise per bin')
    ax[1].legend(loc='upper right')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 2. structure
def fig_separability(seps: dict, preps: dict, figsize=(14, 3.8)):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=figsize, gridspec_kw=dict(width_ratios=[1, 1, 1, 0.6]))
    groups = {n: preps[n]['group'] for n in seps}
    x = next(iter(preps.values()))['x']
    for n, S in seps.items():
        g = groups[n]
        ax[0].plot(np.arange(1, 11), S['share'][:10], 'o-', c=GC[g], ms=3, lw=0.8, alpha=0.6)
    ax[0].set_xlabel('component')
    ax[0].set_ylabel('fraction of variance')
    ax[0].set_title('SVD spectrum of K_fluc')
    ax[0].set_ylim(0, 1)
    sp = {n: S['spatial1'] / np.nanmax(np.abs(S['spatial1'])) for n, S in seps.items()}
    _lines_by_group(ax[1], x, sp, groups, 'spatial mode 1 (normalised)')
    ax[1].set_title('dominant spatial pattern')
    _lines_by_group(ax[2], x, {n: S['beta'] for n, S in seps.items()}, groups, 'β(x): slope of bin on m0')
    ax[2].set_title('how each bin follows the A-P mean')
    _strip(ax[3], {n: S['share1'] for n, S in seps.items()}, groups)
    ax[3].set_xticks([-0.25, 0.25])
    ax[3].set_xticklabels(['g5HT', 'GFP'])
    ax[3].set_ylabel('rank-1 share')
    ax[3].set_ylim(0, 1)
    ax[3].set_title('separability')
    ax[1].legend(loc='lower right')
    fig.tight_layout()
    return fig


def fig_features_worm(P: dict, F: pd.DataFrame, lims=None, theta=st.THETA_TEST, theta_hi=4.0, figsize=(13, 9)):
    """One worm: K_abs with the front x_f(θ) and the centre of mass overlaid, then the feature traces over the
    state raster: m0, extent E_θ, front x_f, gradient, pattern decorrelation ρ."""
    import matplotlib.pyplot as plt
    t, x = _t(P), P['x']
    tag = st._th(theta)
    lims = lims or {}
    lo_a, hi_a = lims.get('abs_coarse', _lims({P['name']: P}, 'Ks_abs', signed=False))
    fig, ax = plt.subplots(6, 1, figsize=figsize, sharex=True,
                           gridspec_kw=dict(height_ratios=[1.8, 0.7, 0.7, 0.7, 0.7, 0.7], hspace=0.1))
    im = _kymo(ax[0], P['Ks_abs'], t, x, CM_ABS, lo_a, hi_a)
    xf = F[f'xf_{tag}'].to_numpy(float).copy()
    cens = F[f'cens_{tag}'].to_numpy(bool)
    ax[0].plot(t, np.where(cens, np.nan, xf), c='cyan', lw=1.2, label=f'front x_f (θ={theta:g})')
    ax[0].plot(t, np.where(cens, xf, np.nan), c='cyan', lw=1.2, ls=':', label='front beyond the field (censored)')
    tag_hi = st._th(theta_hi)
    if f'xf_{tag_hi}' in F:
        xf_hi = np.where(F[f'cens_{tag_hi}'].to_numpy(bool), np.nan, F[f'xf_{tag_hi}'].to_numpy(float))
        ax[0].plot(t, xf_hi, c='lime', lw=1.0, label=f'front x_f (θ={theta_hi:g})')
    ax[0].plot(t, F['x_cm'], c='w', lw=1.0, label='centre of mass')
    ax[0].legend(loc='upper right', fontsize=8, ncol=4)
    ax[0].set_ylabel('A-P (µm)')
    cb = fig.colorbar(im, ax=ax[0], pad=0.01, fraction=0.03)
    cb.set_label(unit('K_abs', P), fontsize=8)
    rows = [('m0', 'm0\n(pooled SD)'), (f'E_{tag}', f'extent > θ\n(µm)'), (f'xf_{tag}', 'front x_f\n(µm)'),
            ('grad', 'gradient\n(SD/100 µm)'), ('rho', 'decorrelation\nρ (5 s)')]
    for a, (c, lab) in zip(ax[1:], rows):
        _shade(a, P)
        y = F[c].to_numpy(float)
        if c.startswith('xf_'):
            y = np.where(cens, np.nan, y)
        a.plot(t, y, c=GC[P['group']], lw=1, label=f'θ = {theta:g}' if c.startswith(('xf_', 'E_')) else None)
        if c.startswith(('xf_', 'E_')) and f'xf_{tag_hi}' in F:
            y2 = F[c.replace(tag, tag_hi)].to_numpy(float)
            if c.startswith('xf_'):
                y2 = np.where(F[f'cens_{tag_hi}'].to_numpy(bool), np.nan, y2)
            a.plot(t, y2, c='0.3', lw=0.9, label=f'θ = {theta_hi:g}')
            a.legend(loc='upper right', fontsize=7, ncol=2)
        a.set_ylabel(lab, fontsize=8)
        a.axhline(0, c='k', lw=0.4)
    ax[-1].set_xlabel('time (s)')
    ax[-1].set_xlim(t[0], t[-1])
    fig.suptitle(f"{P['name']} ({GLAB[P['group']]}): spatial features over the forward (blue) / reverse (red) raster", y=0.995)
    fig.subplots_adjust(top=0.95)
    return fig


def fig_feature_distributions(feats: dict, preps: dict, cols=('m0', 'dm0_abs', 'grad', 'E_1', 'xf_1', 'width', 'lam', 'rho'),
                              figsize=(15, 3.6)):
    """Per-worm SD (scale-sensitive features) or median (shape features) of each feature, sensor vs GFP, plus the
    fraction of frames where the shape features are defined."""
    import matplotlib.pyplot as plt
    groups = {n: preps[n]['group'] for n in feats}
    fig, ax = plt.subplots(1, len(cols) + 1, figsize=figsize)
    for a, c in zip(ax, cols):
        sens = st.SCALE_SENSITIVE.get(c.split('_')[0], False)
        vals = {}
        for n, F in feats.items():
            v = F[c].to_numpy(float)
            if c.startswith('xf_'):
                v = np.where(F[c.replace('xf_', 'cens_')].to_numpy(bool), np.nan, v)
            vals[n] = np.nanstd(v) if sens else np.nanmedian(v)
        _strip(a, vals, groups)
        a.set_xticks([-0.25, 0.25])
        a.set_xticklabels(['g5HT', 'GFP'])
        a.set_title(('SD of ' if sens else 'median ') + st.feat_label(c), fontsize=8)
    _strip(ax[-1], {n: F['defined'].mean() for n, F in feats.items()}, groups)
    ax[-1].set_xticks([-0.25, 0.25])
    ax[-1].set_xticklabels(['g5HT', 'GFP'])
    ax[-1].set_title('fraction of frames with\nshape features defined', fontsize=8)
    ax[-1].set_ylim(0, 1.05)
    fig.tight_layout()
    return fig


def fig_timescales(tss: dict, preps: dict, figsize=(13, 3.8)):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1, 1, 0.6]))
    groups = {n: preps[n]['group'] for n in tss}
    x = next(iter(preps.values()))['x']
    _lines_by_group(ax[0], x, {n: S['tau'] for n, S in tss.items()}, groups, 'τ(x): autocorrelation 1/e time (s)')
    ax[0].set_title('time scale of fluctuations per bin')
    _lines_by_group(ax[1], x, {n: S['lag'] for n, S in tss.items()}, groups, 'lag of bin vs m0 (s; > 0 lags)')
    ax[1].set_title('relative timing along the axis')
    sp = {n: S['propagation']['slope'] for n, S in tss.items()}
    _strip(ax[2], sp, groups)
    ax[2].axhline(0, c='k', lw=0.5)
    ax[2].set_xticks([-0.25, 0.25])
    ax[2].set_xticklabels(['g5HT', 'GFP'])
    ax[2].set_ylabel('slope of lag(x) (s per µm)')
    ax[2].set_title('propagation: > 0 = posterior lags')
    ax[0].legend(loc='upper right')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 3. maps
def fig_gain_maps(gains: dict, preps: dict, var='vel_lp', deriv=False, figsize=None, pct=98.0):
    """Per-worm gain maps G(x, lag) (pooled SD of K_fluc per SD of behaviour) with the family-wise null contour
    (black), sensors in the left block, controls right; last row: group means."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    names = list(gains)
    groups = {n: preps[n]['group'] for n in names}
    cols = [[n for n in names if groups[n] == g] for g in st.GROUPS]
    ncol = int(min(5, max(1, max(len(c) for c in cols))))
    nrow = max(int(np.ceil(len(c) / ncol)) for c in cols) + 1
    figsize = figsize or (2.3 * ncol * 2 + 2.5, 2.0 * nrow + 0.8)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(nrow, 2 * ncol + 2, figure=fig, width_ratios=[1] * ncol + [0.25] + [1] * ncol + [0.12], hspace=0.5, wspace=0.25)
    allG = np.concatenate([gains[n]['G'][np.isfinite(gains[n]['G'])] for n in names])
    lim = np.nanpercentile(np.abs(allG), pct)
    g0 = gains[names[0]]
    lags, x = g0['lags_s'], g0['x']
    ext = [lags[0], lags[-1], x[-1], x[0]]
    im = None
    for ci, (g, cn) in enumerate(zip(st.GROUPS, cols)):
        for k, n in enumerate(cn):
            ax = fig.add_subplot(gs[k // ncol, ci * (ncol + 1) + k % ncol])
            G = gains[n]['G']
            im = ax.imshow(G, aspect='auto', cmap=CM_MAP, vmin=-lim, vmax=lim, extent=ext)
            if np.isfinite(gains[n]['fwer_G']):
                ax.contour(lags, x, np.abs(G), levels=[gains[n]['fwer_G']], colors='k', linewidths=0.7)
            ax.axvline(0, c='k', lw=0.4, ls=':')
            ax.set_title(n, fontsize=8, color=GC[g])
            ax.tick_params(labelsize=7)
            if k % ncol:
                ax.set_yticklabels([])
        if cn:
            ax = fig.add_subplot(gs[nrow - 1, ci * (ncol + 1)])
            M = np.nanmean([gains[n]['G'] for n in cn], 0)
            ax.imshow(M, aspect='auto', cmap=CM_MAP, vmin=-lim, vmax=lim, extent=ext)
            ax.axvline(0, c='k', lw=0.4, ls=':')
            ax.set_title(f'{GLAB[g]} mean', fontsize=8, color=GC[g])
            ax.set_xlabel('lag (s): behaviour leads →', fontsize=8)
            ax.set_ylabel('A-P (µm)', fontsize=8)
            ax.tick_params(labelsize=7)
    cax = fig.add_subplot(gs[:, 2 * ncol + 1])
    cb = fig.colorbar(im, cax=cax)
    what = '∂K_fluc/∂t (pooled SD/s)' if deriv else 'K_fluc (pooled SD)'
    cb.set_label(f'gain: {what} per SD of {st.BEH_LABELS[var]}\n{st.scale_note(_scale(preps))}', fontsize=8)
    fig.suptitle(f'gain maps vs {st.BEH_LABELS[var]}: black contour = family-wise 95 % null (shifted kymograph)', fontsize=10)
    return fig


def fig_map_scalars(gains: dict, preps: dict, figsize=(13, 3.6)):
    """Pre-declared scalars of the gain maps per worm with their nulls: peak |G|, A-P position of the peak,
    A-P slope of G(x) at the best lag, anterior − posterior gain."""
    import matplotlib.pyplot as plt
    groups = {n: preps[n]['group'] for n in gains}
    fig, ax = plt.subplots(1, 4, figsize=figsize)
    for a, (k, lab) in zip(ax, (('peak_G', 'peak |gain| (pooled SD per SD beh.)'), ('peak_x', 'A-P position of peak (µm)'),
                                ('slope_G', 'A-P slope of gain (per 100 µm)'), ('ant_minus_post', 'anterior − posterior gain'))):
        vals = {n: (abs(g[k]) if k == 'peak_G' else g[k]) for n, g in gains.items()}
        null = {n: g[f'{k}_null95'] for n, g in gains.items()} if k != 'peak_x' else None
        if k in ('slope_G', 'ant_minus_post'):
            null = None
        _strip(a, vals, groups, null=null)
        a.set_xticks([-0.25, 0.25])
        a.set_xticklabels(['g5HT', 'GFP'])
        a.set_title(lab, fontsize=9)
        if k != 'peak_G':
            a.axhline(0, c='k', lw=0.5)
    fig.tight_layout()
    return fig


def fig_eta_kymo(etas: dict, preps: dict, event='reverse', figsize=None, pct=98.0):
    """Onset-triggered kymographs per worm (K_fluc, baseline −20…−5 s removed) and the group means; right: the
    per-bin amplitude A(x) with the per-worm shift-null bands, and the latency to half amplitude."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    names = [n for n in etas if etas[n]['n_events'] >= 3]
    groups = {n: preps[n]['group'] for n in names}
    cols = [[n for n in names if groups[n] == g] for g in st.GROUPS]
    ncol = int(min(5, max(1, max((len(c) for c in cols), default=1))))
    nrow = max((int(np.ceil(len(c) / ncol)) for c in cols), default=0) + 1
    figsize = figsize or (2.0 * ncol * 2 + 7, 1.9 * nrow + 1)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(nrow, 2 * ncol + 5, figure=fig, width_ratios=[1] * ncol + [0.3] + [1] * ncol + [0.12, 0.7, 1.6, 1.6], hspace=0.55, wspace=0.3)
    allM = np.concatenate([etas[n]['M'][np.isfinite(etas[n]['M'])] for n in names]) if names else np.array([0.0])
    lim = np.nanpercentile(np.abs(allM), pct) if allM.size else 1
    e0 = etas[names[0]] if names else None
    rel, x = (e0['rel'], e0['x']) if e0 else (np.array([0, 1]), np.array([0, 1]))
    ext = [rel[0], rel[-1], x[-1], x[0]]
    im = None
    for ci, (g, cn) in enumerate(zip(st.GROUPS, cols)):
        for k, n in enumerate(cn):
            ax = fig.add_subplot(gs[k // ncol, ci * (ncol + 1) + k % ncol])
            im = ax.imshow(etas[n]['M'], aspect='auto', cmap=CM_FLUC, vmin=-lim, vmax=lim, extent=ext)
            ax.axvline(0, c='k', lw=0.6)
            ax.set_title(f"{n} (n={etas[n]['n_events']})", fontsize=8, color=GC[g])
            ax.tick_params(labelsize=7)
            if k % ncol:
                ax.set_yticklabels([])
        if cn:
            ax = fig.add_subplot(gs[nrow - 1, ci * (ncol + 1)])
            ax.imshow(np.nanmean([etas[n]['M'] for n in cn], 0), aspect='auto', cmap=CM_FLUC, vmin=-lim, vmax=lim, extent=ext)
            ax.axvline(0, c='k', lw=0.6)
            ax.set_title(f'{GLAB[g]} mean', fontsize=8, color=GC[g])
            ax.set_xlabel('time from onset (s)', fontsize=8)
            ax.set_ylabel('A-P (µm)', fontsize=8)
            ax.tick_params(labelsize=7)
    aA = fig.add_subplot(gs[:, 2 * ncol + 3])
    aL = fig.add_subplot(gs[:, 2 * ncol + 4])
    for g in st.GROUPS:
        cn = cols[st.GROUPS.index(g)]
        for n in cn:
            aA.plot(etas[n]['A'], x, c=GC[g], lw=0.7, alpha=0.5)
            aA.fill_betweenx(x, etas[n]['null_lo'], etas[n]['null_hi'], color=NULL_C, alpha=0.08, lw=0)
            aL.plot(etas[n]['latency'], x, 'o', c=GC[g], ms=2.5, alpha=0.5)
        if cn:
            A = np.array([etas[n]['A'] for n in cn])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                aA.plot(np.nanmean(A, 0), x, c=GC[g], lw=2.4, label=GLAB[g])
                aL.plot(np.nanmedian([etas[n]['latency'] for n in cn], 0), x, c=GC[g], lw=2.4)
    aA.axvline(0, c='k', lw=0.5)
    aA.invert_yaxis()
    aL.invert_yaxis()
    aA.set_xlabel(f'amplitude A(x) 0…20 s (pooled SD)\n{st.scale_note(_scale(preps))}', fontsize=8)
    aL.set_xlabel('latency to half A(x) (s)', fontsize=8)
    aA.set_ylabel('A-P (µm)', fontsize=8)
    aA.legend(fontsize=7, loc='lower right')
    aA.set_title('response per bin\n(grey: per-worm null)', fontsize=8)
    aL.set_title('speed of the evoked\nspatial change', fontsize=8)
    if im is not None:
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, 2 * ncol + 1]))
        cb.set_label(unit('K_fluc − baseline', _scale(preps)), fontsize=8)
    fig.suptitle(f'{event}-onset triggered kymographs (onsets ≥ 1 s in state, ≥ 10 s apart)', fontsize=10)
    return fig


# ----------------------------------------------------------------------------- 4. per-bin encoding
def fig_bin_encoding(enc: pd.DataFrame, model='leaky', var='vel_lp', figsize=(14, 3.8), scale=None):
    """gain(x), τ(x) and sd_beh(x) of the per-bin M1 encoder, every worm thin, group means thick; grey = mean null 95 %."""
    import matplotlib.pyplot as plt
    e = enc[(enc.model == model) & (enc['var'] == var)]
    worms = e.worm.unique()
    groups = {n: e[e.worm == n].group.iloc[0] for n in worms}
    x = np.sort(e.x.unique())
    def series(col):
        return {n: e[e.worm == n].set_index('x')[col].reindex(x).to_numpy(float) for n in worms}
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    gcol = 'gain' if model == 'leaky' else 'g_rev'
    _lines_by_group(ax[0], x, series(gcol), groups, f'gain: Δ K_fluc per {sm_gain_unit()} of {st.BEH_LABELS[var]}')
    ax[0].set_title(f'M1 gain per bin ({st.BEH_LABELS[var]})')
    _lines_by_group(ax[1], x, series('tau'), groups, 'τ (s)', mean=False)
    for g in st.GROUPS:
        ns = [n for n in worms if groups[n] == g]
        if ns:
            ax[1].plot(x, np.nanmedian([series('tau')[n] for n in ns], 0), c=GC[g], lw=2.4, label=GLAB[g])
    ax[1].set_yscale('log')
    ax[1].set_title('integration time per bin')
    _lines_by_group(ax[2], x, series('sd_beh'), groups, unit('sd_beh: behaviour-explained SD of the bin', scale))
    null = series('sd_beh_null95')
    for g in st.GROUPS:
        ns = [n for n in worms if groups[n] == g]
        if ns:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                ax[2].plot(x, np.nanmean([null[n] for n in ns], 0), c=GC[g], lw=1.2, ls='--')
    ax[2].set_title('behaviour-explained signal per bin\n(dashed: mean null 95 %)')
    ax[2].legend(loc='upper right')
    fig.tight_layout()
    return fig


def sm_gain_unit():
    return f'{sm.GAIN_UNIT:g} mm/s'


def fig_encoding_pattern(kernels: dict, preps: dict, model='leaky', var='vel_lp', figsize=(12, 3.6)):
    """The spatial pattern of the behaviour-driven signal: rank-1 SVD of the per-bin kernels g(x)·h(lag) per worm."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    groups = {n: preps[n]['group'] for n in kernels}
    x = next(iter(preps.values()))['x']
    L = sm.KERNEL_LAGS_S
    sp, tp = {}, {}
    for n, kd in kernels.items():
        K = kd.get(f'{model}|{var}')
        if K is None or not np.isfinite(K).any():
            continue
        Z = np.where(np.isfinite(K), K, 0.0)
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        u, v = U[:, 0] * s[0], Vt[0]
        if v[(L >= 0) & (L < 20)].mean() < 0:
            u, v = -u, -v
        sp[n], tp[n] = u, v
    _lines_by_group(ax[0], x, sp, groups, f'spatial weight (pooled SD per 0.01 mm/s)\n{st.scale_note(_scale(preps))}')
    ax[0].set_title('where behaviour drives the kymograph')
    _lines_by_group(ax[1], L, tp, groups, 'temporal kernel (normalised)')
    ax[1].set_xlabel('lag (s): behaviour before signal →')
    ax[1].set_title('how it unfolds in time')
    ax[0].legend(loc='upper right')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 5. nested decoding
def fig_decode_sets(res: pd.DataFrame, targets=st.DEC_TARGETS, schemes=('g5ht>g5ht', 'gfp>gfp', 'all>g5ht', 'all>gfp'),
                    sets=st.FEATURE_SETS, base='mean', figsize=None):
    """Top: held-out r (AUC for the classifier) per feature set (bars = mean over test worms, dots = worms, grey =
    mean null 95 %). Cross-worm R² in raw behaviour units is negative for most worms (as in the 1-D analysis), so r
    is the score; the pooled 'all' schemes are scale-sensitive by construction. Bottom: per-worm paired change of
    the score relative to the ``base`` set within each group — space adds information when mean+resid is above
    zero while mean+resid_null is not."""
    import matplotlib.pyplot as plt
    figsize = figsize or (3.6 * len(targets) + 1, 6.8)
    fig, ax = plt.subplots(2, len(targets), figsize=figsize, squeeze=False)
    xs = np.arange(len(sets))
    w = 0.8 / len(schemes)
    for j, t in enumerate(targets):
        key = 'auc' if t == 'is_reverse' else 'r'
        for i, sch in enumerate(schemes):
            r = res[(res.target == t) & (res.scheme == sch)]
            m = [r[r.method == s_][key].mean() for s_ in sets]
            n95 = [r[r.method == s_][f'null_95_{key}'].mean() for s_ in sets]
            off = xs + (i - (len(schemes) - 1) / 2) * w
            ax[0, j].bar(off, m, w * 0.9, color=SCHEME_COLORS[sch], label=sch, lw=0)
            ax[0, j].scatter(off, n95, marker='_', c=NULL_C, s=50, zorder=3)
            for k, s_ in enumerate(sets):
                v = r[r.method == s_][key].to_numpy(float)
                ax[0, j].scatter(np.full(v.size, off[k]) + np.linspace(-w / 4, w / 4, v.size), v, s=6, c='k', alpha=0.6, zorder=4)
        ax[0, j].set_title(st.BEH_LABELS[t])
        ax[0, j].set_ylabel('held-out ' + ('AUC' if key == 'auc' else 'r'))
        ax[0, j].axhline(0.5 if key == 'auc' else 0, c='k', lw=0.5)
        # paired change vs the baseline set, within-group schemes
        for i, g in enumerate(st.GROUPS):
            r = res[(res.target == t) & (res.scheme == f'{g}>{g}')]
            bse = r[r.method == base].set_index('worm')[key]
            for k, s_ in enumerate(sets):
                if s_ == base:
                    continue
                h = r[r.method == s_].set_index('worm')[key]
                common = h.index.intersection(bse.index)
                d = (h.loc[common] - bse.loc[common]).to_numpy(float)
                x0 = xs[k] + (i - 0.5) * 0.36
                ax[1, j].bar(x0, np.nanmean(d) if d.size else np.nan, 0.3, color=GC[g], alpha=0.5, lw=0, label=GLAB[g] if k == 1 else None)
                ax[1, j].scatter(np.full(d.size, x0) + np.linspace(-0.08, 0.08, d.size), d, s=8, c=GC[g], zorder=3)
        ax[1, j].axhline(0, c='k', lw=0.5)
        ax[1, j].set_ylabel(f'Δ {"AUC" if key == "auc" else "r"} vs "{base}" (paired per worm)')
        for a in ax[:, j]:
            a.set_xticks(xs)
            a.set_xticklabels(sets, rotation=35, ha='right', fontsize=8)
    ax[0, 0].legend(fontsize=7, ncol=2)
    ax[1, 0].legend(fontsize=7)
    fig.suptitle('does the spatial pattern add information beyond the A-P mean? (compare mean+resid with mean+resid_null)', fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 6. gating
def fig_gating(gates: dict, preps: dict, var='is_reverse', theta=st.THETA_TEST, figsize=(14, 7.5)):
    """Top: for θ = THETA_TEST, the behaviour difference between frames with K_abs(x*) > θ and the rest, per worm
    (thin) and group mean (thick), plain (left) and stratified within m0 deciles (right); dashed = per-worm
    family-wise null level (mean over worms). Bottom: group-mean effect maps over (θ, x*), plain and stratified,
    and the fraction of frames above θ."""
    import matplotlib.pyplot as plt
    names = list(gates)
    groups = {n: preps[n]['group'] for n in names}
    g0 = gates[names[0]]
    x, thetas = g0['x'], g0['thetas']
    ti = int(np.argmin(np.abs(thetas - theta)))
    fig, ax = plt.subplots(2, 3, figsize=figsize, gridspec_kw=dict(height_ratios=[1.2, 1]))
    for a, key, fk, title in ((ax[0, 0], 'effect', 'fwer', 'plain split'), (ax[0, 1], 'effect_strat', 'fwer_strat', 'stratified within m0 deciles')):
        _lines_by_group(a, x, {n: gates[n][key][var][ti] for n in names}, groups,
                        f'Δ {st.BEH_LABELS[var]}: above − below θ')
        for g in st.GROUPS:
            ns = [n for n in names if groups[n] == g]
            if ns:
                f = np.nanmean([gates[n][fk][var] for n in ns])
                a.axhline(f, c=GC[g], lw=1, ls='--')
                a.axhline(-f, c=GC[g], lw=1, ls='--')
        a.set_title(f'{title} (θ = {theta:g} pooled SD = {theta * _scale(preps):.2f} ΔR/R0)')
    ax[0, 0].legend(loc='upper right')
    frac = {n: gates[n]['frac_above'][ti] for n in names}
    _lines_by_group(ax[0, 2], x, frac, groups, 'fraction of frames above θ')
    ax[0, 2].set_ylim(0, 1)
    ax[0, 2].set_title('how often the signal reaches x* above θ')
    ext = [x[0], x[-1], -0.5, len(thetas) - 0.5]
    sens = [n for n in names if groups[n] == 'g5ht']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        E = np.nanmean([gates[n]['effect'][var] for n in sens], 0)
        Es = np.nanmean([gates[n]['effect_strat'][var] for n in sens], 0)
    lim = np.nanmax(np.abs(np.r_[E.ravel(), Es.ravel()])) if np.isfinite(E).any() else 1
    for a, M, title in ((ax[1, 0], E, 'sensor mean effect (plain)'), (ax[1, 1], Es, 'sensor mean effect (stratified)')):
        im = a.imshow(M, aspect='auto', cmap=CM_MAP, vmin=-lim, vmax=lim, extent=ext, origin='lower')
        a.set_yticks(range(len(thetas)))
        a.set_yticklabels([f'{t:g}' for t in thetas])
        a.set_ylabel('θ (pooled SD)')
        a.set_xlabel('x* (µm from nose)')
        a.set_title(title)
        fig.colorbar(im, ax=a, fraction=0.04, pad=0.02).set_label(f'Δ {st.BEH_LABELS[var]}', fontsize=8)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Fm = np.nanmean([gates[n]['frac_above'] for n in sens], 0)
    im = ax[1, 2].imshow(Fm, aspect='auto', cmap='magma', vmin=0, vmax=1, extent=ext, origin='lower')
    ax[1, 2].set_yticks(range(len(thetas)))
    ax[1, 2].set_yticklabels([f'{t:g}' for t in thetas])
    ax[1, 2].set_xlabel('x* (µm from nose)')
    ax[1, 2].set_title('sensor mean fraction above θ')
    fig.colorbar(im, ax=ax[1, 2], fraction=0.04, pad=0.02)
    fig.suptitle(f'location gating of {st.BEH_LABELS[var]}: is behaviour different when the signal at x* exceeds θ, '
                 f'and does that survive matching the overall level m0?', fontsize=10)
    fig.tight_layout()
    return fig


def fig_crossing(cross: pd.DataFrame, var='is_reverse', figsize=(12, 3.8)):
    """Behaviour change at upward threshold crossings of K_abs(x*) vs x*, per worm and group mean; grey = null band."""
    import matplotlib.pyplot as plt
    c = cross[cross['var'] == var]
    worms = c.worm.unique()
    groups = {n: c[c.worm == n].group.iloc[0] for n in worms}
    x = np.sort(c.x.unique())
    fig, ax = plt.subplots(1, 2, figsize=figsize, gridspec_kw=dict(width_ratios=[1.4, 1]))
    ser = {n: c[c.worm == n].set_index('x')['delta'].reindex(x).to_numpy(float) for n in worms}
    _lines_by_group(ax[0], x, ser, groups, f'Δ {st.BEH_LABELS[var]} (0…20 s − baseline)')
    for n in worms:
        h = c[c.worm == n].set_index('x').reindex(x)
        ax[0].fill_between(x, h['null_lo'], h['null_hi'], color=NULL_C, alpha=0.06, lw=0)
    ax[0].set_title(f'behaviour after the signal crosses θ = {c.theta.iloc[0]:g} at x*')
    ax[0].legend(loc='upper right')
    nev = {n: c[c.worm == n].set_index('x')['n_events'].reindex(x).to_numpy(float) for n in worms}
    _lines_by_group(ax[1], x, nev, groups, 'number of crossings', mean=False)
    ax[1].set_title('event counts per worm')
    fig.tight_layout()
    return fig


def fig_hazard_tuning(hz: dict, tun: dict, figsize=(12, 4)):
    """Left: logistic hazard coefficients (reversal onset within 10 s) for the front position and m0 with
    worm-bootstrap CIs; middle: LOWO AUC with vs without the front; right: pooled P(reverse) over (m0, x_f)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1, 0.8, 1.3]))
    if 'coef_lo' in hz:
        ax[0].bar([0, 1], hz['coef'], color=['#1b9e77', '0.5'], width=0.6)
        ax[0].errorbar([0, 1], hz['coef'], yerr=[hz['coef'] - hz['coef_lo'], hz['coef_hi'] - hz['coef']], fmt='none', c='k', lw=1.2, capsize=3)
        ax[0].set_xticks([0, 1])
        ax[0].set_xticklabels(hz['labels'], fontsize=8)
        ax[0].axhline(0, c='k', lw=0.5)
        ax[0].set_ylabel('log-odds of reversal onset within 10 s')
        ax[0].set_title(f"hazard model (n={hz['n']}, onsets={hz['n_pos']})", fontsize=9)
        names = hz['names']
        a1, a0 = [hz['auc'][n] for n in names], [hz['auc_m0'][n] for n in names]
        for y0, y1 in zip(a0, a1):
            ax[1].plot([0, 1], [y0, y1], c='0.4', lw=0.8)
        ax[1].scatter([0] * len(a0), a0, c='0.5', s=20, zorder=3)
        ax[1].scatter([1] * len(a1), a1, c='#1b9e77', s=20, zorder=3)
        ax[1].set_xticks([0, 1])
        ax[1].set_xticklabels(['m0 only', 'm0 + front'], fontsize=8)
        ax[1].axhline(0.5, c='k', lw=0.5)
        ax[1].set_ylabel('leave-one-worm-out AUC')
        ax[1].set_title('does the front add to m0?', fontsize=9)
    M = tun['M']
    im = ax[2].imshow(M, aspect='auto', cmap='magma', origin='lower')
    ax[2].set_xticks(range(M.shape[1]))
    ax[2].set_xticklabels([f'{v:.0f}' for v in 0.5 * (tun['xf_edges'][:-1] + tun['xf_edges'][1:])], fontsize=7)
    ax[2].set_yticks(range(M.shape[0]))
    ax[2].set_yticklabels([f'{v:.2f}' for v in 0.5 * (tun['m0_edges'][:-1] + tun['m0_edges'][1:])], fontsize=7)
    ax[2].set_xlabel('front x_f (µm, bin centres)')
    ax[2].set_ylabel('m0 (pooled SD, bin centres)')
    ax[2].set_title(f"pooled {st.BEH_LABELS[tun['var']]} (≥ 20 frames per cell)", fontsize=9)
    fig.colorbar(im, ax=ax[2], fraction=0.04, pad=0.02)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 7. dynamics at onsets
def fig_dynamics_onsets(deltas: pd.DataFrame, preps: dict, events=('reverse', 'forward'), figsize=(14, 3.8)):
    """Change of the spatial features at state onsets per worm (dots), group medians (bars), grey = null 95 % band."""
    import matplotlib.pyplot as plt
    feats = list(deltas.feature.unique())
    fig, ax = plt.subplots(1, len(feats), figsize=figsize)
    groups = {n: preps[n]['group'] for n in deltas.worm.unique()}
    for a, f in zip(ax, feats):
        for k, ev in enumerate(events):
            d = deltas[(deltas.feature == f) & (deltas.event == ev)].set_index('worm')
            vals = {n: d.loc[n, 'delta'] for n in d.index}
            hi = {n: d.loc[n, 'null_hi'] for n in d.index}
            _strip(a, vals, groups, x0=k * 1.4, null=hi)
        a.set_xticks([-0.25, 0.25, 1.15, 1.65])
        a.set_xticklabels([f'g5HT\n{events[0]}', f'GFP\n{events[0]}', f'g5HT\n{events[1]}', f'GFP\n{events[1]}'], fontsize=7)
        a.axhline(0, c='k', lw=0.5)
        a.set_title('Δ ' + st.feat_label(f), fontsize=8)
    fig.suptitle('spatial features at state onsets: mean (0…20 s) − mean (−20…−5 s); grey tick = null 97.5 %', fontsize=10)
    fig.tight_layout()
    return fig


def fig_rate_coupling(feats: dict, preps: dict, var='speed_lp', figsize=(10, 3.8)):
    """Which part of the fluctuation speed relates to behaviour: lagged correlation of |dm0/dt| (amplitude rate,
    scale-sensitive) and ρ (pattern rate, scale-free) with the behaviour, per worm (max |r| within ±30 s)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    groups = {n: preps[n]['group'] for n in feats}
    lags = np.arange(-30, 31, 2)
    for a, col, title in ((ax[0], 'dm0_abs', '|dm0/dt|: amplitude rate'), (ax[1], 'rho', 'ρ: pattern reshaping rate')):
        curves = {}
        for n, F in feats.items():
            dt = preps[n]['dt']
            v = preps[n]['T'][var].to_numpy(float)
            y = F[col].to_numpy(float)
            curves[n] = np.array([st._corr_lag(v, y, int(round(L / dt))) for L in lags])
        _lines_by_group(a, lags, curves, groups, f'r with {st.BEH_LABELS[var]}')
        a.set_xlabel('lag (s): behaviour leads →')
        a.set_title(title)
        a.axvline(0, c='k', lw=0.4, ls=':')
    ax[0].legend(loc='upper right')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 8. artifact
def fig_artifact(arts: dict, preps: dict, figsize=(10, 3.8)):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    groups = {n: preps[n]['group'] for n in arts}
    x = next(iter(preps.values()))['x']
    _lines_by_group(ax[0], x, {n: A['sd_artifact'] for n, A in arts.items()}, groups, unit('posture-explained SD', _scale(preps)))
    ax[0].set_title('kymograph predicted from head angles (held out)')
    _lines_by_group(ax[1], x, {n: A['frac'] for n, A in arts.items()}, groups, 'fraction of bin variance')
    ax[1].set_title('relative share')
    ax[0].legend(loc='upper right')
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- 9. summary
def fig_summary(preps: dict, feats: dict, etas: dict, enc: pd.DataFrame, res: pd.DataFrame, gates: dict,
                example='worm001', var='speed_lp', figsize=(16, 9.5)):
    """Talk composite: example kymograph with the front overlay and velocity; pooled reversal-triggered kymograph;
    per-bin explained-SD profile sensor vs GFP; nested decoding bars; sensor-mean gating curve (level-matched)."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.4, 0.55, 1.2], width_ratios=[2.0, 0.05, 0.2, 1.0], hspace=0.45, wspace=0.08)
    P, F = preps[example], feats[example]
    t, x = _t(P), P['x']
    tag = st._th(st.THETA_TEST)
    a = fig.add_subplot(gs[0, 0])
    lo, hi = _lims({example: P}, 'Ks_abs', signed=False)
    im = _kymo(a, P['Ks_abs'], t, x, CM_ABS, lo, hi)
    xf = np.where(F[f'cens_{tag}'].to_numpy(bool), np.nan, F[f'xf_{tag}'])
    a.plot(t, xf, c='cyan', lw=1.2, label=f'front (θ = {st.THETA_TEST:g})')
    a.legend(loc='upper right', fontsize=8)
    a.set_ylabel('A-P (µm from nose)')
    a.set_title(f'{example}: baseline-relative 5-HT level along the head', fontsize=10)
    a.tick_params(labelbottom=False)
    fig.colorbar(im, cax=fig.add_subplot(gs[0, 1])).set_label(unit('K_abs', P), fontsize=8)
    b = fig.add_subplot(gs[1, 0], sharex=a)
    _shade(b, P)
    b.plot(t, P['T']['vel_lp'], c='k', lw=1)
    b.axhline(0, c='k', lw=0.4)
    b.set_ylabel('velocity (mm/s)')
    b.set_xlabel('time (s)')
    b.set_xlim(t[0], t[-1])
    c = fig.add_subplot(gs[0, 3])
    sens = [n for n in etas if preps[n]['group'] == 'g5ht' and etas[n]['n_events'] >= 3]
    if sens:
        e0 = etas[sens[0]]
        M = np.nanmean([etas[n]['M'] for n in sens], 0)
        lim = np.nanpercentile(np.abs(M), 99)
        im = c.imshow(M, aspect='auto', cmap=CM_FLUC, vmin=-lim, vmax=lim, extent=[e0['rel'][0], e0['rel'][-1], x[-1], x[0]])
        c.axvline(0, c='k', lw=0.6)
        fig.colorbar(im, ax=c, fraction=0.04, pad=0.02).set_label(unit('ΔK_fluc', P), fontsize=8)
    c.set_title(f'reversal-triggered kymograph\n(sensor mean, n={len(sens)} worms)', fontsize=9)
    c.set_xlabel('time from reversal onset (s)')
    c.set_ylabel('A-P (µm)')
    sub = gs[2, :].subgridspec(1, 3, wspace=0.35)
    d = fig.add_subplot(sub[0, 0])
    if len(enc):
        e = enc[(enc.model == 'leaky') & (enc['var'] == var)]
        if not len(e):
            var = enc[enc.model == 'leaky']['var'].iloc[0]
            e = enc[(enc.model == 'leaky') & (enc['var'] == var)]
        worms = e.worm.unique()
        groups = {n: e[e.worm == n].group.iloc[0] for n in worms}
        xe = np.sort(e.x.unique())
        _lines_by_group(d, xe, {n: e[e.worm == n].set_index('x')['sd_beh'].reindex(xe).to_numpy(float) for n in worms}, groups,
                        unit(f'{st.BEH_LABELS[var]}-explained SD', P))
        d.legend(fontsize=7)
    d.set_title('behaviour-explained signal per bin', fontsize=9)
    f = fig.add_subplot(sub[0, 1])
    if len(res):
        r = res[(res.target == var) & (res.scheme == 'g5ht>g5ht')]
        sets = [s_ for s_ in st.FEATURE_SETS if s_ in r.method.unique()]
        m = np.array([r[r.method == s_]['r'].mean() for s_ in sets])
        n95 = [r[r.method == s_]['null_95_r'].mean() for s_ in sets]
        f.bar(range(len(sets)), m, color=GC['g5ht'], width=0.6, lw=0)
        f.scatter(range(len(sets)), n95, marker='_', c=NULL_C, s=80, zorder=3)
        f.set_xticks(range(len(sets)))
        f.set_xticklabels(sets, rotation=35, ha='right', fontsize=7)
        f.set_ylabel(f'held-out r ({st.BEH_LABELS[var]}, g5HT → g5HT)')
        f.axhline(0, c='k', lw=0.5)
    f.set_title('does space add to the mean?', fontsize=9)
    g = fig.add_subplot(sub[0, 2])
    sg = [n for n in gates if preps[n]['group'] == 'g5ht']
    if sg:
        g0 = gates[sg[0]]
        ti = int(np.argmin(np.abs(g0['thetas'] - st.THETA_TEST)))
        groups = {n: 'g5ht' for n in sg}
        _lines_by_group(g, g0['x'], {n: gates[n]['effect_strat']['is_reverse'][ti] for n in sg}, groups, 'Δ P(reverse), above − below')
        fw = np.nanmean([gates[n]['fwer_strat']['is_reverse'] for n in sg])
        g.axhline(fw, c='k', ls='--', lw=0.8)
        g.axhline(-fw, c='k', ls='--', lw=0.8)
    g.set_title(f'reversal probability when the signal at x* > {st.THETA_TEST:g}\n(level-matched; dashed = family-wise null)', fontsize=9)
    return fig


# ----------------------------------------------------------------------------- 0. anatomy / setup
def fig_setup_anatomy(P: dict, F: pd.DataFrame, rz: dict, theta: float = st.THETA_TEST, t_example: float = None,
                      figsize=(15, 6.5)):
    """What the A-P axis of the kymograph refers to. Left: the worm's static anatomy (z-max of the RFP reference
    volume, same straightened and binned frame as the kymograph) rotated so the A-P axis is vertical with the nose
    at the top, in µm from the nose; the nose line, the worm's own valid A-P range, the common support shared by
    every worm (grey) and the coarse-bin edges (ticks). Next to it the number of valid voxels under each column (a
    column is kept when >= 5). Middle: this worm's level kymograph Ks_abs on the same vertical axis, so every row of
    the kymograph is a place on the worm. Right: the level profile K_abs(x) of one frame; the bins above θ are
    shaded and their total length is the extent E_θ; the posterior edge of the largest run above θ is the front x_f."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    t, x, dt = _t(P), P['x'], P['dt']
    tag = st._th(theta)
    xn, dv = rz['x_native'], rz['dv_um']
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(1, 5, figure=fig, width_ratios=[0.62, 0.22, 2.3, 0.05, 0.9], wspace=0.08)
    a0 = fig.add_subplot(gs[0, 0])
    a1 = fig.add_subplot(gs[0, 1], sharey=a0)
    a2 = fig.add_subplot(gs[0, 2], sharey=a0)
    a3 = fig.add_subplot(gs[0, 4], sharey=a0)
    # anatomy: rows = A-P (anterior up), columns = D-V
    Z = np.asarray(rz['zmip'], float)
    lo, hi = np.nanpercentile(Z[np.isfinite(Z)], [1, 99.5])
    a0.imshow(Z.T, aspect='equal', cmap='gray', vmin=lo, vmax=hi, extent=[dv[0], dv[-1], xn[-1], xn[0]], origin='upper')
    # own = xn[P['support']]
    # com = xn[P['common']]
    # a0.axhspan(com.min(), com.max(), color='#9ecae1', alpha=0.25, lw=0, zorder=2)
    # a0.axhline(0, c='w', lw=0.8, ls='--')
    # a0.text(0.5 * (dv[0] + dv[-1]), -1.5, 'nose = 0 µm', color='w', fontsize=7, ha='center', va='bottom')
    # a0.plot([dv[0] + 1.5, dv[0] + 1.5], [own.min(), own.max()], c='yellow', lw=2.5, solid_capstyle='butt')
    # a0.text(dv[0] + 4, 0.5 * (own.min() + own.max()), "this worm's valid range", color='yellow', fontsize=7,
            # rotation=90, va='center', ha='left')
    # a0.plot([dv[-1] - 1.5, dv[-1] - 1.5], [com.min(), com.max()], c='#08519c', lw=2.5, solid_capstyle='butt')
    # a0.text(dv[-1] - 4, 0.5 * (com.min() + com.max()), 'common support (all worms)', color='#08519c', fontsize=7,
            # rotation=90, va='center', ha='right')
    # edges = st.ap_um(P['starts'])
    # a0.hlines(edges, dv[-1] - 5, dv[-1], color='w', lw=0.5)
    # a0.text(dv[-1] - 6, edges[1], 'coarse-bin\nedges', color='w', fontsize=6, ha='right', va='center')
    a0.set_xlabel('D-V (µm)')
    a0.set_ylabel('A-P position (µm)')
    # a0.set_title('static RFP (z-max)\nstraightened frame', fontsize=9)
    # valid voxel count per column
    # a1.plot(rz['n_valid_col'], xn, c='k', lw=0.9)
    # a1.axvline(5, c='r', lw=0.6, ls=':')
    # a1.set_xlabel('valid voxels\nper column', fontsize=8)
    # a1.set_title('≥ 5 → kymo\ncolumn kept', fontsize=8)
    a1.tick_params(labelleft=False, labelsize=7)
    a1.set_xlim(0, None)
    # kymograph on the same A-P axis
    lo_a, hi_a = _lims({P['name']: P}, 'Ks_abs', signed=False)
    im = _kymo(a2, P['Ks_abs'], t, x, CM_ABS, lo_a, hi_a)
    xf = F[f'xf_{tag}'].to_numpy(float)
    cens = F[f'cens_{tag}'].to_numpy(bool)
    a2.plot(t, np.where(cens, np.nan, xf), c='cyan', lw=1.0, label=f'front x_f (θ = {theta:g})')
    a2.plot(t, np.where(cens, xf, np.nan), c='cyan', lw=1.0, ls=':', label='front beyond the field (censored)')
    a2.set_xlabel('time (s)')
    a2.set_title(f"{P['name']}: level kymograph Ks_abs on the same A-P axis (each row = one place on the worm)", fontsize=9)
    a2.tick_params(labelleft=False)
    fig.colorbar(im, cax=fig.add_subplot(gs[0, 3])).set_label(unit('K_abs', P), fontsize=8)
    # example frame
    E = F[f'E_{tag}'].to_numpy(float)
    if t_example is None:
        cand = np.flatnonzero(np.isfinite(E) & (E > 0) & ~cens & (F['defined'].to_numpy(bool)))
        if cand.size == 0:
            cand = np.flatnonzero(np.isfinite(E) & (E > 0))
        i = int(cand[np.argsort(E[cand])[cand.size // 2]]) if cand.size else int(np.nanargmax(E))
    else:
        i = int(np.argmin(np.abs(t - t_example)))
    a2.axvline(t[i], c='w', lw=0.8, ls='--')
    a2.legend(loc='upper right', fontsize=7)
    row = P['Ks_abs'][i]
    dx = float(np.median(np.diff(x)))
    a3.plot(row, x, c='k', lw=1.2)
    above = np.isfinite(row) & (row > theta)
    a3.fill_betweenx(x, theta, np.where(above, row, theta), color='#fd8d3c', alpha=0.6, lw=0, step=None)
    a3.axvline(theta, c='r', lw=0.8, ls='--', label=f'θ = {theta:g}')
    a3.axvline(0, c='k', lw=0.4)
    if np.isfinite(xf[i]):
        a3.axhline(xf[i], c='cyan', lw=1.2, label='front x_f' + (' (censored)' if cens[i] else ''))
    a3.set_xlabel(unit('K_abs at t*', None), fontsize=8)
    n_above = int(above.sum())
    a3.set_title(f't* = {t[i]:.0f} s: E_θ = {n_above} bins × {dx:.1f} µm = {n_above * dx:.0f} µm', fontsize=8)
    a3.legend(loc='lower right', fontsize=7)
    a3.tick_params(labelleft=False)
    a0.set_ylim(xn[-1], xn[0])
    fig.suptitle(f"{P['name']}: the A-P axis, the field of view, and what 'extent' and 'front' mean  ({st.scale_note(P)})",
                 fontsize=10, y=0.995)
    return fig


# ----------------------------------------------------------------------------- 2a. residual after the mean
def _recon(K: np.ndarray, sep: dict) -> tuple:
    """(Kc, β(x)·m0(t), R, var fractions) for the explainer figures; m0 centred as in ``st.separability``."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Kc = K - np.nanmean(K, 0, keepdims=True)
        mc = sep['m0'] - np.nanmean(sep['m0'])
        rec = mc[:, None] * sep['beta'][None]
        R = sep['R']
        ok = np.isfinite(Kc) & np.isfinite(R)
        vK, vR = np.nanvar(Kc[ok]), np.nanvar(R[ok])
    return Kc, rec, R, vR / vK if vK > 0 else np.nan


def fig_residual_explainer(P: dict, sep: dict, F: pd.DataFrame = None, figsize=(13, 10)):
    """Why the residual R is 'the part a spatial analysis can add'. Rows (shared time axis): the fluctuation
    kymograph K_fluc; the part rebuilt from the level alone, β(x)·m0(t) (every bin = a scaled copy of the A-P mean);
    what is left, R = K_fluc − β(x)·m0(t), on the same colour scale; the three A-P band means of R (the features the
    'mean+resid' decoder gets on top of m0); velocity over the forward / reverse raster."""
    import matplotlib.pyplot as plt
    t, x = _t(P), P['x']
    Kc, rec, R, frac = _recon(P['K_fluc'], sep)
    la = np.nanpercentile(np.abs(Kc[np.isfinite(Kc)]), 98)
    fig, ax = plt.subplots(5, 1, figsize=figsize, sharex=True,
                           gridspec_kw=dict(height_ratios=[1.3, 1.3, 1.3, 0.9, 0.7], hspace=0.14))
    titles = ['K_fluc(x, t): the fluctuation kymograph (each column minus its own time-mean)',
              'β(x)·m0(t): what the level alone rebuilds — every row is the A-P mean m0(t) scaled by a fixed number β(x)',
              f'R(x, t) = K_fluc − β(x)·m0(t): what is left. R holds {frac:.0%} of the variance of K_fluc; '
              f'SVD components 2+ hold {1 - sep["share1"]:.0%} — the same split']
    for a, M, ttl in zip(ax[:3], (Kc, rec, R), titles):
        im = _kymo(a, M, t, x, CM_FLUC, -la, la)
        a.set_ylabel('A-P (µm)')
        a.set_title(ttl, fontsize=9, loc='left')
        fig.colorbar(im, ax=a, pad=0.01, fraction=0.03).set_label(unit('', P).strip(), fontsize=7)
    rb = st.bands(R)
    names = ['anterior', 'middle', 'posterior']
    cols = ['#1b9e77', '#d95f02', '#7570b3']
    _shade(ax[3], P)
    for i in range(rb.shape[1]):
        ax[3].plot(t, rb[:, i], c=cols[i], lw=1, label=f'{names[i]} third of R')
    ax[3].plot(t, sep['m0'] - np.nanmean(sep['m0']), c='k', lw=0.8, ls='--', label='m0 (for comparison)')
    ax[3].axhline(0, c='k', lw=0.4)
    ax[3].legend(loc='upper right', fontsize=7, ncol=4)
    ax[3].set_ylabel('pooled SD')
    ax[3].set_title("the decoder's extra inputs: band means of R (anterior / middle / posterior third), vs m0", fontsize=9, loc='left')
    _shade(ax[4], P)
    ax[4].plot(t, P['T']['vel_lp'], c='k', lw=1)
    ax[4].axhline(0, c='k', lw=0.4)
    ax[4].set_ylabel('velocity\n(mm/s)')
    ax[4].set_xlabel('time (s)')
    ax[4].set_xlim(t[0], t[-1])
    fig.suptitle(f"{P['name']}: splitting the kymograph into 'level' and 'everything else'  ({st.scale_note(P)})", y=0.995, fontsize=10)
    fig.subplots_adjust(top=0.95)
    return fig


def fig_residual_synthetic(T: int = 900, noise: float = 0.08, seed: int = 0, figsize=(13, 7.5)):
    """Two synthetic kymographs with known structure (tests/synthetic_spatiotemporal.build): one is a single spatial
    shape that rises and falls (separable), the other adds a travelling bump. Rows: K_fluc, β(x)·m0(t), R. The bump
    is invisible to the level and sits entirely in R — that is what 'information beyond the mean' looks like."""
    import matplotlib.pyplot as plt
    from ..testing.synthetic_spatiotemporal import build
    cases = [('separable: one shape × a level that rises and falls', build(T=T, front=False, gated=False, noise=noise, seed=seed)[0]),
             ('the same + a narrow travelling bump',
              build(T=T, front=True, gated=False, noise=noise, seed=seed, front_amp=1.0)[0])]
    fig, ax = plt.subplots(3, 2, figsize=figsize, sharex=True, sharey=True, gridspec_kw=dict(hspace=0.25, wspace=0.08))
    rows = ['K_fluc', 'β(x)·m0(t)  (level only)', 'R = K_fluc − β(x)·m0(t)']
    for j, (name, P) in enumerate(cases):
        sep = st.separability(P['K_fluc'])
        Kc, rec, R, frac = _recon(P['K_fluc'], sep)
        la = np.nanpercentile(np.abs(Kc), 99)
        t = _t(P)
        for i, M in enumerate((Kc, rec, R)):
            im = _kymo(ax[i, j], M, t, P['x'], CM_FLUC, -la, la)
            ax[i, j].set_title(f'{rows[i]}' + (f'   (R holds {frac:.0%} of the variance; rank-1 share {sep["share1"]:.2f})' if i == 2 else ''),
                               fontsize=8, loc='left')
        ax[0, j].set_title(f'{name}\n{rows[0]}', fontsize=9, loc='left')
        ax[2, j].set_xlabel('time (s)')
    for i in range(3):
        ax[i, 0].set_ylabel('A-P (µm)')
    fig.colorbar(im, ax=ax.ravel().tolist(), fraction=0.02, pad=0.01).set_label('signal (synthetic units)', fontsize=8)
    fig.suptitle('synthetic check: a travelling bump cannot be rebuilt from the A-P mean, so it lands in R', fontsize=10)
    return fig


# ----------------------------------------------------------------------------- 5b. K_fluc vs the level alone
def fig_level_vs_kymo_decode(res: pd.DataFrame, targets=st.DEC_TARGETS, schemes=('g5ht>g5ht', 'gfp>gfp'), figsize=None):
    """Decoding behaviour from every bin × lag of K_fluc ('kymo') vs from its level-only part β(x)·m0(t)
    ('level'), same number of predictors. Top: held-out r (AUC for reversal) per worm, the two designs joined by a
    line (sensor green, GFP purple), grey ticks = chance (shift null 95 %). Bottom: the paired difference kymo −
    level per worm with the group mean; > 0 means the part of the pattern that moves independently of the level
    helps the decoder."""
    import matplotlib.pyplot as plt
    figsize = figsize or (3.4 * len(targets) + 1, 6.4)
    fig, ax = plt.subplots(2, len(targets), figsize=figsize, squeeze=False, gridspec_kw=dict(height_ratios=[1.3, 1]))
    for j, t in enumerate(targets):
        key = 'auc' if t == 'is_reverse' else 'r'
        a, b = ax[0, j], ax[1, j]
        for i, sch in enumerate(schemes):
            g = sch.split('>')[1]
            r = res[(res.target == t) & (res.scheme == sch)]
            if not len(r):
                continue
            k = r[r.method == 'kymo'].set_index('worm')
            l = r[r.method == 'level'].set_index('worm')
            common = k.index.intersection(l.index)
            x0 = i * 3
            for n in common:
                a.plot([x0, x0 + 1], [l.loc[n, key], k.loc[n, key]], c=GC[g], lw=0.8, alpha=0.6)
                a.scatter([x0, x0 + 1], [l.loc[n, key], k.loc[n, key]], c=GC[g], s=18, zorder=3)
                a.scatter([x0, x0 + 1], [l.loc[n, f'null_95_{key}'], k.loc[n, f'null_95_{key}']], marker='_', c=NULL_C, s=50, zorder=2)
            a.hlines([l.loc[common, key].mean(), k.loc[common, key].mean()], [x0 - 0.3, x0 + 0.7], [x0 + 0.3, x0 + 1.3], color='k', lw=2, zorder=4)
            d = (k.loc[common, key] - l.loc[common, key]).to_numpy(float)
            b.bar(i, np.nanmean(d), 0.5, color=GC[g], alpha=0.5, lw=0, label=GLAB[g])
            b.scatter(np.full(d.size, i) + np.linspace(-0.15, 0.15, d.size), d, c=GC[g], s=16, zorder=3)
            b.text(i, np.nanmax(d) + 0.02, f'{int((d > 0).sum())}/{d.size} > 0', ha='center', fontsize=7)
        a.set_xticks([0, 1, 3, 4])
        a.set_xticklabels(['level', 'kymo', 'level', 'kymo'], fontsize=8)
        a.axhline(0.5 if key == 'auc' else 0, c='k', lw=0.5)
        a.set_title(st.BEH_LABELS[t], fontsize=10, pad=14)
        a.set_ylabel('held-out ' + ('AUC' if key == 'auc' else 'r'))
        b.set_xticks(range(len(schemes)))
        b.set_xticklabels([f'{GLAB[s.split(">")[1]]}' for s in schemes], fontsize=8)
        b.axhline(0, c='k', lw=0.5)
        b.set_ylabel(f'Δ {"AUC" if key == "auc" else "r"}: kymo − level (paired)')
    for j in range(len(targets)):
        ax[0, j].text(0.5, 1.01, 'g5HT → g5HT', fontsize=7, ha='center', va='bottom', color='0.4', transform=ax[0, j].get_xaxis_transform(), clip_on=False)
        ax[0, j].text(3.5, 1.01, 'GFP → GFP', fontsize=7, ha='center', va='bottom', color='0.4', transform=ax[0, j].get_xaxis_transform(), clip_on=False)
    fig.suptitle('decoding from the full kymograph K_fluc vs from its level-only part β(x)·m0(t) (same number of predictors: every bin × every lag)', fontsize=10)
    fig.tight_layout()
    return fig


def fig_level_vs_kymo_encode(enc: pd.DataFrame, enc_level: pd.DataFrame, var='speed_lp', scale=None, figsize=(14, 3.9)):
    """Per-bin M1 encoding of K_fluc vs of the level-only kymograph. Left: behaviour-explained SD per bin, group
    means (solid = K_fluc, dashed = level; thin lines = sensor worms, K_fluc). Middle: per worm, the total
    behaviour-explained variance summed over bins (level vs K_fluc, joined). Right: the fraction of the
    behaviour-explained kymograph variance that the level accounts for, per worm."""
    import matplotlib.pyplot as plt
    e = enc[(enc.model == 'leaky') & (enc['var'] == var)]
    el = enc_level[(enc_level.model == 'leaky') & (enc_level['var'] == var)]
    worms = [n for n in e.worm.unique() if n in set(el.worm)]
    groups = {n: e[e.worm == n].group.iloc[0] for n in worms}
    x = np.sort(e.x.unique())
    def series(tab, col):
        return {n: tab[tab.worm == n].set_index('x')[col].reindex(x).to_numpy(float) for n in worms}
    sK, sL = series(e, 'sd_beh'), series(el, 'sd_beh')
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1.6, 0.9, 0.7]))
    for g in st.GROUPS:
        ns = [n for n in worms if groups[n] == g]
        if not ns:
            continue
        for n in ns:
            ax[0].plot(x, sK[n], c=GC[g], lw=0.6, alpha=0.35)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            ax[0].plot(x, np.nanmean([sK[n] for n in ns], 0), c=GC[g], lw=2.4, label=f'{GLAB[g]}: K_fluc')
            ax[0].plot(x, np.nanmean([sL[n] for n in ns], 0), c=GC[g], lw=2.0, ls='--', label=f'{GLAB[g]}: level β(x)·m0')
    ax[0].set_xlabel('A-P position (µm from nose)')
    ax[0].set_ylabel(unit('sd_beh', scale))
    ax[0].set_title(f'{st.BEH_LABELS[var]}-explained SD of each bin', fontsize=9)
    ax[0].legend(fontsize=7)
    totK = {n: np.nansum(sK[n] ** 2) for n in worms}
    totL = {n: np.nansum(sL[n] ** 2) for n in worms}
    for i, g in enumerate(st.GROUPS):
        ns = [n for n in worms if groups[n] == g]
        for n in ns:
            ax[1].plot([i * 3, i * 3 + 1], [totL[n], totK[n]], c=GC[g], lw=0.8, alpha=0.6)
            ax[1].scatter([i * 3, i * 3 + 1], [totL[n], totK[n]], c=GC[g], s=18, zorder=3)
    ax[1].set_xticks([0, 1, 3, 4])
    ax[1].set_xticklabels(['level', 'K_fluc', 'level', 'K_fluc'], fontsize=8)
    ax[1].set_ylabel('Σ over bins of sd_beh² (pooled SD²)')
    ax[1].set_title('total behaviour-explained variance\n(g5HT left, GFP right)', fontsize=9)
    frac = {n: totL[n] / totK[n] if totK[n] > 0 else np.nan for n in worms}
    _strip(ax[2], frac, groups)
    ax[2].axhline(1, c='k', lw=0.5, ls='--')
    ax[2].set_xticks([-0.25, 0.25])
    ax[2].set_xticklabels(['g5HT', 'GFP'])
    ax[2].set_ylabel('level / K_fluc')
    ax[2].set_title('share of the explained variance\nthe level accounts for', fontsize=9)
    fig.suptitle(f'encoding {st.BEH_LABELS[var]} → signal: the full kymograph vs its level-only part', fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- moved from the notebook
def fig_direction_split_gain(enc: pd.DataFrame, figsize=(10, 3.6)):
    """M1-split gain per bin: the forward-speed and reverse-speed gains of the direction-split encoder, per worm
    (thin, by group) with group means (was an inline cell of the 2-D coupling notebook)."""
    import matplotlib.pyplot as plt
    e = enc[enc.model == 'split']
    fig, ax = plt.subplots(1, 2, figsize=figsize, sharey=True)
    groups = {n: e[e.worm == n].group.iloc[0] for n in e.worm.unique()}
    x = np.sort(e.x.unique())
    for a, c, lab in zip(ax, ('g_fwd', 'g_rev'), ('forward speed', 'reverse speed')):
        _lines_by_group(a, x, {n: e[e.worm == n].set_index('x')[c].reindex(x).to_numpy(float) for n in groups}, groups,
                        'gain (ΔK per 0.01 mm/s)')
        a.set_title(f'M1-split gain per bin: {lab}')
    ax[0].legend()
    fig.tight_layout()
    return fig
