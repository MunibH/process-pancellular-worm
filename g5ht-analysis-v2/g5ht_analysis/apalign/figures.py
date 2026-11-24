"""Validation figures of notebook 22: does the landmark map put the worms on one A-P axis?

    anatomy(cfg, maps)          -> the RFP bundle used by the anatomy figures (profiles before / after)
    fig_images(A, cfg)          every worm's RFP image with its landmarks, before | after mapping
    fig_landmarks(A, cfg)       landmark positions per worm + stretch of each segment
    fig_rfp_profiles(A, cfg)    worms x A-P heat map of the RFP profiles, before | after, + mean and spread
    fig_leave_one_out(A, cfg)   error of each landmark when it is left out of the map (the accuracy number)
    fig_kymo_grid(S, cfg)       each worm's A-P kymograph before (top) and after (bottom)
    fig_mean_kymo(S, cfg)       across-worm average kymograph before | after | difference | worms per bin
    fig_region_traces(A, S, cfg)  reference RFP image with its points + mean ± s.e.m. time series of each region
    region_traces(S, cfg)       the numbers behind fig_region_traces
    fig_similarity(A, S, cfg)   pairwise similarity between worms before vs after
    similarity_table(A, S)      the numbers behind fig_similarity

``S`` = ``data.stack(cfg)``. "Before" always means each worm's own columns (what every analysis used so far);
"after" means the reference worm's axis. Every function returns the Figure.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..common.style import GROUP_COLORS, savefig, set_style
from . import data as AD
from .config import Config
from .mapping import N_NATIVE, PX_UM, flip_dv, leave_one_out, segment_table, warp_native

GLAB = {'g5ht': '5-HT sensor', 'gfp': 'GFP control', 'adft': 'ADF::TeTx'}


def _gcolor(g):
    return GROUP_COLORS.get(g, '#b35806')


def _save(fig, name, cfg: Config):
    if cfg.style.save:
        savefig(fig, name, AD.STUDY, formats=tuple(cfg.style.formats))
    return fig


def _plt(cfg):
    import matplotlib.pyplot as plt
    set_style(cfg.style.preset, cfg.style.font)
    return plt


def _nan(fn, a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, **kw)


def _norm01(y):
    a, b = np.nanpercentile(y, [1, 99.5])
    return (y - a) / max(b - a, 1e-9)


def _empty(plt, text):
    fig, ax = plt.subplots(figsize=(8, 1.6))
    ax.text(0.5, 0.5, text, ha='center', va='center')
    ax.set_axis_off()
    return fig


def _lm_colors(cfg, plt=None):
    """{point id: colour} for the reference worm's points (continuous colour map, id order)."""
    return AD.point_colors(AD.load_landmarks(cfg.load.reference, cfg) or {}, cfg.style.cmap_points)


def _ref_lines(ax, ref_lm, colors, axis='x', label=False, **kw):
    kw = {'lw': 0.8, 'alpha': 0.9, **kw}
    for n, x in ref_lm.items():
        c = colors.get(n, 'k')
        (ax.axvline if axis == 'x' else ax.axhline)(x * PX_UM, color=c, **kw)
        if label and axis == 'x':
            ax.text(x * PX_UM, 1.01, n, color=c, fontsize=8, ha='center', va='bottom',
                    transform=ax.get_xaxis_transform())


# ----------------------------------------------------------------------------- anatomy bundle
def anatomy(cfg: Config, maps: dict | None = None) -> dict:
    """RFP images and profiles of every labelled worm, before and after mapping.

        names, groups, maps, landmarks {worm: {name: px}}, ref_landmarks
        x_um (500,)            native px centres in µm
        mip {worm: (200, 500)}       before (0-1 stretched)       mip_after {worm: ...} on the reference axis,
                                     D-V flipped where the worm's saved flip is on
        before (W, 500), after (W, 500)   the 1-D RFP A-P profiles, each scaled 0-1"""
    maps = AD.load_maps(cfg) if maps is None else maps
    names = list(maps)
    out = {'names': names, 'groups': [AD.group(w) for w in names], 'maps': maps, 'ref': cfg.load.reference,
           'x_um': (np.arange(N_NATIVE) + 0.5) * PX_UM, 'mip': {}, 'mip_after': {},
           'landmarks': {w: AD.load_landmarks(w, cfg) for w in names},
           'ref_landmarks': AD.load_landmarks(cfg.load.reference, cfg) or {}}
    bef, aft = [], []
    for w in names:
        a = AD.load_anatomy(w, cfg)
        lo, hi = np.percentile(a['mip'], [1, 99.7])
        img = np.clip((a['mip'] - lo) / max(hi - lo, 1e-9), 0, 1) ** 0.6
        out['mip'][w] = img
        out['mip_after'][w] = flip_dv(np.nan_to_num(warp_native(img, maps[w]), nan=0.0), maps[w])
        p = _norm01(a['profile'].astype(float))
        bef.append(p)
        aft.append(warp_native(p, maps[w]))
    out['before'] = np.array(bef).reshape(len(names), N_NATIVE)
    out['after'] = np.array(aft).reshape(len(names), N_NATIVE)
    return out


# ----------------------------------------------------------------------------- anatomy figures
def fig_images(A: dict, cfg: Config):
    """Every labelled worm's RFP z-max projection: left on its own axis with its own landmarks, right after
    mapping with the reference worm's landmarks. Right column: the same structure should sit under the same line
    in every row."""
    plt = _plt(cfg)
    n = len(A['names'])
    if n == 0:
        return _empty(plt, 'no labelled worms yet')
    colors = _lm_colors(cfg, plt)
    ext = (0, N_NATIVE * PX_UM, 200 * PX_UM, 0)
    fig, axs = plt.subplots(n, 2, figsize=(cfg.style.width, 2.0 * n + 0.9), sharex=True, sharey=True, squeeze=False)
    for i, w in enumerate(A['names']):
        for j, (img, lm) in enumerate(((A['mip'][w], A['landmarks'][w]), (A['mip_after'][w], A['ref_landmarks']))):
            ax = axs[i, j]
            ax.imshow(img, extent=ext, aspect='auto', cmap='gray', vmin=0, vmax=1)
            _ref_lines(ax, lm, colors, label=(i == 0), lw=1.3, alpha=1.0)
            ax.set_yticks([])
        axs[i, 0].set_ylabel(w, rotation=0, ha='right', va='center', color=_gcolor(A['groups'][i]))
    axs[0, 0].set_title('before: own A-P axis, own points', pad=26)
    axs[0, 1].set_title(f"after: on the {A['ref']} axis (D-V flipped where saved), {A['ref']} points", pad=26)
    axs[-1, 0].set_xlabel('A-P position on the worm\'s own axis (µm, anterior left)')
    axs[-1, 1].set_xlabel(f"A-P position on the {A['ref']} axis (µm, anterior left)")
    fig.tight_layout()
    return _save(fig, 'images_before_after', cfg)


def fig_landmarks(A: dict, cfg: Config):
    """Left: where each landmark sits in each worm (own axis). Without anatomical differences every row would
    show the same positions. Right: the stretch applied to each segment (1 = same length as the reference)."""
    plt = _plt(cfg)
    names = A['names']
    if len(names) < 2:
        return _empty(plt, 'label at least one worm besides the reference')
    colors = _lm_colors(cfg, plt)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(cfg.style.width, 0.32 * len(names) + 1.8),
                                 gridspec_kw={'width_ratios': [1.5, 1]})
    for n_, c in colors.items():
        xs = [A['landmarks'][w].get(n_, np.nan) * PX_UM for w in names]
        a0.plot(xs, range(len(names)), 'o', color=c, label=f'point {n_}', ms=6)
        if n_ in A['ref_landmarks']:
            a0.axvline(A['ref_landmarks'][n_] * PX_UM, color=c, lw=0.8, alpha=0.5)
    a0.set_yticks(range(len(names)), names)
    for tl, g in zip(a0.get_yticklabels(), A['groups']):
        tl.set_color(_gcolor(g))
    a0.invert_yaxis()
    a0.set_xlabel('point position on the worm\'s own A-P axis (µm, anterior left)')
    a0.set_title(f"points before mapping (thin lines = {A['ref']})", loc='left')
    a0.legend(ncol=min(len(colors), 8), fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.12))
    tab = segment_table({w: m for w, m in A['maps'].items() if w != A['ref']})
    segs = list(dict.fromkeys(tab['segment'])) if len(tab) else []
    for k, s in enumerate(segs):
        v = tab[tab['segment'] == s]
        a1.plot(np.full(len(v), k) + np.linspace(-0.15, 0.15, len(v)), v['stretch'], 'o', color='0.3', ms=5)
    a1.axhline(1, color='k', lw=0.8, ls='--')
    a1.set_xticks(range(len(segs)), segs, rotation=30, ha='right')
    a1.set_ylabel(f"stretch (length in {A['ref']} / length in worm)")
    a1.set_title('stretch between neighbouring points, one dot per worm', loc='left')
    fig.tight_layout()
    return _save(fig, 'landmarks', cfg)


def fig_rfp_profiles(A: dict, cfg: Config):
    """Top: the 1-D RFP A-P profile of every worm as one row of a heat map, before (left) and after (right)
    mapping. Aligned anatomy = vertical stripes. Bottom: mean (line) and spread across worms (band, ± 1 s.d.);
    a narrower band and sharper peaks after mapping = better agreement."""
    plt = _plt(cfg)
    names = A['names']
    if len(names) < 2:
        return _empty(plt, 'label at least one worm besides the reference')
    colors = _lm_colors(cfg, plt)
    x = A['x_um']
    fig, axs = plt.subplots(2, 2, figsize=(cfg.style.width, 0.5 * len(names) + 4.2), sharex=True,
                            gridspec_kw={'height_ratios': [0.5 * len(names) + 0.6, 2.2]})
    for j, (P, lab) in enumerate(((A['before'], 'before: own axes'), (A['after'], f"after: {A['ref']} axis"))):
        ax = axs[0, j]
        im = ax.imshow(P, aspect='auto', cmap=cfg.style.cmap_rfp, vmin=0, vmax=1,
                       extent=(0, N_NATIVE * PX_UM, len(names) - 0.5, -0.5), interpolation='nearest')
        ax.set_yticks(range(len(names)), names if j == 0 else [])
        if j == 0:
            for tl, g in zip(ax.get_yticklabels(), A['groups']):
                tl.set_color(_gcolor(g))
        ax.set_title(lab, pad=26)
        _ref_lines(ax, A['ref_landmarks'], colors, label=True, lw=0.6)
        m, s = _nan(np.nanmean, P, axis=0), _nan(np.nanstd, P, axis=0)
        b = axs[1, j]
        b.fill_between(x, m - s, m + s, color='0.75', lw=0)
        b.plot(x, m, color='k', lw=1.4)
        _ref_lines(b, A['ref_landmarks'], colors, lw=0.6)
        b.set_ylim(-0.1, 1.3)
        b.text(0.99, 0.95, f'mean spread across worms (s.d.) = {np.nanmean(s):.3f}', transform=b.transAxes,
               ha='right', va='top', fontsize=9)
        b.set_xlabel('A-P position (µm, anterior left)')
    axs[1, 0].set_ylabel('RFP (0-1)\nmean ± s.d. across worms')
    fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01, label='RFP (0-1, per worm)')
    return _save(fig, 'rfp_profiles', cfg)


def loo_table(A: dict, cfg: Config):
    """Leave-one-out error (µm) per worm and landmark, plus the shift a landmark had before mapping."""
    import pandas as pd
    rows = []
    ref = A['ref_landmarks']
    for w in A['names']:
        if w == A['ref']:
            continue
        lm = A['landmarks'][w]
        for n, e in leave_one_out(lm, ref, cfg.map.extrapolate).items():
            rows.append({'worm': w, 'point': n, 'before_um': (lm[n] - ref[n]) * PX_UM, 'left_out_um': e})
    return pd.DataFrame(rows, columns=['worm', 'point', 'before_um', 'left_out_um'])


def fig_leave_one_out(A: dict, cfg: Config):
    """How far each landmark is from the reference's: before mapping (grey) and when the map is built WITHOUT
    that landmark and has to predict it (colour). The coloured dots are the honest accuracy of the map between
    landmarks; the first and last landmark are predicted by extrapolation and are expected to be worse."""
    plt = _plt(cfg)
    tab = loo_table(A, cfg)
    if not len(tab):
        return _empty(plt, 'leave-one-out needs worms with at least 3 points shared with the reference')
    colors = _lm_colors(cfg, plt)
    lms = AD.sort_ids(set(tab['point']))
    fig, ax = plt.subplots(figsize=(min(cfg.style.width, 1.5 * len(lms) + 3), 4))
    for k, n in enumerate(lms):
        v = tab[tab['point'] == n]
        j = np.linspace(-0.12, 0.12, len(v))
        ax.plot(k - 0.18 + j, v['before_um'], 'o', color='0.65', ms=5, label='before mapping' if k == 0 else None)
        ax.plot(k + 0.18 + j, v['left_out_um'], 'o', color=colors[n], ms=6,
                label='after, point left out' if k == 0 else None)
        ax.text(k, 1.02, f"|before| {v['before_um'].abs().median():.1f}\n|left out| {v['left_out_um'].abs().median():.1f}",
                transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(range(len(lms)), [f'point {n}' for n in lms])
    ax.set_ylabel(f"distance from the {A['ref']} point (µm)\n+ = posterior")
    ax.set_title('point error: before mapping vs predicted without it (median |µm| above)', loc='left', pad=30)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    return _save(fig, 'leave_one_out', cfg)


# ----------------------------------------------------------------------------- kymograph figures
def _unit(cfg):
    return {'none': 'ΔR/R0', 'worm_sd': 'ΔR/R0 (s.d. of the worm)', 'demean': 'ΔR/R0 − time mean'}[cfg.kymo.scale]


def _vlim(X, cfg):
    v = _nan(np.nanpercentile, np.abs(X), q=cfg.style.pct) if np.isfinite(X).any() else 1.0
    return float(v) or 1.0


def _kymo(ax, K, t, cfg, v):
    """K (T, 166) as an image: time across, A-P down (anterior at the top), µm."""
    from .mapping import COL_UM
    return ax.imshow(K.T, aspect='auto', cmap=cfg.style.cmap_signal, vmin=-v, vmax=v, interpolation='nearest',
                     extent=(t[0], t[-1], K.shape[1] * COL_UM, 0))


def fig_kymo_grid(S: dict, cfg: Config, shared_scale: bool = False):
    """One column per worm. Top: the kymograph on the worm's own A-P axis with its own landmarks. Bottom: after
    mapping, with the reference worm's landmarks (the same in every column). If the map helps, features that
    belong to the same anatomy sit at the same height across the bottom row."""
    plt = _plt(cfg)
    names = S['names']
    if not names:
        return _empty(plt, 'no labelled worms with an encounter label yet')
    colors = _lm_colors(cfg, plt)
    ref_lm = AD.load_landmarks(cfg.load.reference, cfg) or {}
    n = len(names)
    fig, axs = plt.subplots(2, n, figsize=(max(cfg.style.width, 2.3 * n), 6.2), sharex=True, sharey=True,
                            squeeze=False)
    vall = _vlim(S['before'], cfg)
    for i, w in enumerate(names):
        v = vall if shared_scale else _vlim(S['before'][i], cfg)
        _kymo(axs[0, i], S['before'][i], S['t'], cfg, v)
        im = _kymo(axs[1, i], S['after'][i], S['t'], cfg, v)
        _ref_lines(axs[0, i], AD.load_landmarks(w, cfg) or {}, colors, axis='y', lw=0.7)
        _ref_lines(axs[1, i], ref_lm, colors, axis='y', lw=0.7)
        axs[0, i].set_title(f'{w}\n±{v:.2g}', color=_gcolor(S['groups'][i]), fontsize=9)
        axs[1, i].set_xlabel('time from encounter (s)')
        for a in axs[:, i]:
            a.axvline(0, color='k', lw=0.6, ls=':')
    axs[0, 0].set_ylabel('BEFORE\nown A-P axis (µm)\nanterior at top')
    axs[1, 0].set_ylabel(f"AFTER\n{cfg.load.reference} A-P axis (µm)\nanterior at top")
    fig.suptitle(f"A-P kymographs ({_unit(cfg)}; colour limits ± the number under each name"
                 f"{', shared' if shared_scale else ', per worm'}); lines = points", fontsize=10)
    fig.tight_layout()
    return _save(fig, 'kymo_grid', cfg)


def group_mean(S: dict, cfg: Config, grp: str) -> dict | None:
    """Average kymograph of one group before and after mapping: mean_before, mean_after (Tg, 166), n_before,
    n_after (worms per bin), names. None when the group has fewer than ``cfg.kymo.min_worms`` worms."""
    idx = [i for i, g in enumerate(S['groups']) if g == grp]
    if len(idx) < cfg.kymo.min_worms:
        return None
    out = {'names': [S['names'][i] for i in idx]}
    for k in ('before', 'after'):
        X = S[k][idx]
        n = np.isfinite(X).sum(0)
        m = _nan(np.nanmean, X, axis=0)
        m[n < cfg.kymo.min_worms] = np.nan
        out[f'mean_{k}'], out[f'n_{k}'] = m, n
    return out


def fig_mean_kymo(S: dict, cfg: Config):
    """One row per group. Columns: the average across worms before mapping | after mapping | after − before |
    number of worms in each bin after mapping. The averages differ exactly where the worms' anatomies were
    misaligned; sharper bands after mapping mean the misalignment was blurring the average."""
    plt = _plt(cfg)
    colors = _lm_colors(cfg, plt)
    ref_lm = AD.load_landmarks(cfg.load.reference, cfg) or {}
    M = {g: group_mean(S, cfg, g) for g in cfg.kymo.groups}
    M = {g: m for g, m in M.items() if m is not None}
    if not M:
        return _empty(plt, f'an average needs at least {cfg.kymo.min_worms} labelled worms of one group')
    from .mapping import COL_UM
    fig, axs = plt.subplots(len(M), 4, figsize=(cfg.style.width, 3.4 * len(M) + 0.6), sharex=True, sharey=True,
                            squeeze=False)
    for r, (g, m) in enumerate(M.items()):
        v = _vlim(np.stack([m['mean_before'], m['mean_after']]), cfg)
        d = m['mean_after'] - m['mean_before']
        for c, (X, title, vv) in enumerate(((m['mean_before'], 'average BEFORE mapping', v),
                                            (m['mean_after'], 'average AFTER mapping', v),
                                            (d, 'after − before', _vlim(d, cfg)))):
            im = _kymo(axs[r, c], X, S['t'], cfg, vv)
            fig.colorbar(im, ax=axs[r, c], fraction=0.045, pad=0.02, label=_unit(cfg))
            axs[r, c].set_title(title, loc='left', fontsize=10)
        im = axs[r, 3].imshow(m['n_after'].T, aspect='auto', cmap='viridis', vmin=0, vmax=len(m['names']),
                              extent=(S['t'][0], S['t'][-1], m['n_after'].shape[1] * COL_UM, 0),
                              interpolation='nearest')
        fig.colorbar(im, ax=axs[r, 3], fraction=0.045, pad=0.02, label='worms')
        axs[r, 3].set_title('worms per bin (after)', loc='left', fontsize=10)
        for a in axs[r]:
            _ref_lines(a, ref_lm, colors, axis='y', lw=0.6)
            a.axvline(0, color='k', lw=0.6, ls=':')
        axs[r, 0].set_ylabel(f"{GLAB.get(g, g)} (n = {len(m['names'])})\nA-P position (µm), anterior at top",
                             color=_gcolor(g))
    for a in axs[-1]:
        a.set_xlabel('time from encounter (s)')
    fig.tight_layout()
    return _save(fig, 'mean_kymo', cfg)


def fig_mean_profiles(S: dict, cfg: Config, windows=((-60, 0), (0, 120), (120, 480))):
    """The same averages as A-P line profiles in a few time windows (s from encounter): before (dashed) and after
    (solid) mapping, with the across-worm s.e.m. as a band for "after". Easier to read than the maps when the
    question is "did a peak get sharper or move?"."""
    plt = _plt(cfg)
    colors = _lm_colors(cfg, plt)
    ref_lm = AD.load_landmarks(cfg.load.reference, cfg) or {}
    grps = [g for g in cfg.kymo.groups if sum(x == g for x in S['groups']) >= cfg.kymo.min_worms]
    if not grps:
        return _empty(plt, f'an average needs at least {cfg.kymo.min_worms} labelled worms of one group')
    fig, axs = plt.subplots(len(grps), len(windows), figsize=(cfg.style.width, 3.0 * len(grps) + 0.5), sharex=True,
                            sharey='row', squeeze=False)
    x = S['x_um']
    for r, g in enumerate(grps):
        idx = [i for i, gg in enumerate(S['groups']) if gg == g]
        for c, (a, b) in enumerate(windows):
            sel = (S['t'] >= a) & (S['t'] < b)
            ax = axs[r, c]
            for k, ls in (('before', '--'), ('after', '-')):
                P = _nan(np.nanmean, S[k][idx][:, sel], axis=1)                 # (worms, 166)
                n = np.isfinite(P).sum(0)
                m = _nan(np.nanmean, P, axis=0)
                m[n < cfg.kymo.min_worms] = np.nan
                ax.plot(x, m, ls, color=_gcolor(g), lw=1.6, label=f'{k} mapping')
                if k == 'after':
                    se = _nan(np.nanstd, P, axis=0) / np.sqrt(np.maximum(n, 1))
                    ax.fill_between(x, m - se, m + se, color=_gcolor(g), alpha=0.2, lw=0)
            _ref_lines(ax, ref_lm, colors, lw=0.6, label=(r == 0))
            ax.axhline(0, color='k', lw=0.5)
            ax.set_title(f'{a:g} to {b:g} s', loc='left', fontsize=9, pad=22 if r == 0 else 4)
        axs[r, 0].set_ylabel(f"{GLAB.get(g, g)} (n = {len(idx)})\nmean {_unit(cfg)}")
        axs[r, 0].legend(fontsize=8)
    for a in axs[-1]:
        a.set_xlabel('A-P position (µm, anterior left)')
    fig.tight_layout()
    return _save(fig, 'mean_profiles', cfg)


# ----------------------------------------------------------------------------- regions between points
def region_traces(S: dict, cfg: Config, group: str = 'g5ht') -> dict:
    """Time series of every region between two neighbouring reference points, on the reference axis.

    A region "1-2" is the product columns whose centre lies between point 1 and point 2 of the reference worm.
    Each worm's trace is the mean of its mapped kymograph (``S['after']``) over those columns.

        names             worms of ``group`` in S                 t (Tg,)  s from the encounter
        regions           [{'label': '1-2', 'a': '1', 'b': '2', 'lo_um', 'hi_um', 'n_col'}, ...] anterior first
        per_worm (R, W, Tg)   one trace per region and worm
        mean, sem (R, Tg)     across worms (s.e.m. = s.d. with ddof 1 / sqrt(n)); NaN where fewer than
                              ``cfg.kymo.min_worms`` worms have data
        n (R, Tg)             worms contributing"""
    ref_lm = AD.load_landmarks(cfg.load.reference, cfg) or {}
    ids = sorted(ref_lm, key=lambda k: ref_lm[k])
    idx = [i for i, g in enumerate(S['groups']) if g == group]
    X = S['after'][idx] if idx else np.zeros((0, len(S['t']), len(S['x_um'])))
    x = S['x_um']
    regions, per = [], []
    for a, b in zip(ids[:-1], ids[1:]):
        lo, hi = ref_lm[a] * PX_UM, ref_lm[b] * PX_UM
        sel = (x >= lo) & (x < hi)
        regions.append({'label': f'{a}-{b}', 'a': a, 'b': b, 'lo_um': lo, 'hi_um': hi, 'n_col': int(sel.sum())})
        per.append(_nan(np.nanmean, X[:, :, sel], axis=2) if sel.any() else np.full(X.shape[:2], np.nan))
    per = np.array(per).reshape(len(regions), *X.shape[:2])
    n = np.isfinite(per).sum(1)
    mean = _nan(np.nanmean, per, axis=1) if per.size else np.zeros((len(regions), len(S['t'])))
    sem = (_nan(np.nanstd, per, axis=1, ddof=1) / np.sqrt(np.maximum(n, 1)) if per.shape[1] > 1
           else np.full(mean.shape, np.nan))
    mean = np.where(n >= cfg.kymo.min_worms, mean, np.nan)
    sem = np.where(n >= cfg.kymo.min_worms, sem, np.nan)
    return {'names': [S['names'][i] for i in idx], 'group': group, 't': S['t'], 'regions': regions,
            'per_worm': per, 'mean': mean, 'sem': sem, 'n': n}


def _region_colors(regions, colors):
    """One colour per region: halfway between the colours of its two points."""
    return [tuple((np.array(colors.get(r['a'], (0, 0, 0, 1))) + np.array(colors.get(r['b'], (0, 0, 0, 1)))) / 2)
            for r in regions]


def fig_region_traces(A: dict, S: dict, cfg: Config, group: str = 'g5ht', smooth_s: float = 0.0,
                      offset: float = 0.0, zoom_pre_s: float = 20.0, zoom_post_s: float = 60.0):
    """Top: the reference worm's RFP image with its numbered points, and a coloured bar marking each region
    between two neighbouring points. Bottom: for each region, the mean across the worms of ``group`` of the
    region's time series on the reference axis (band = s.e.m. across worms), in the colour of its bar. Third
    panel: the same mean lines zoomed in around the encounter, without the s.e.m. bands. Small last panel: the
    number of worms that contribute to the mean at each time point (one line per region).

    ``zoom_pre_s``, ``zoom_post_s``: the zoomed panel runs from this many seconds before to this many seconds
    after the encounter.

    ``smooth_s``: running mean over this many seconds, applied to each worm's trace before averaging (0 = none).
    ``offset``: vertical shift between successive regions, in signal units (0 = all on one baseline)."""
    plt = _plt(cfg)
    ref = cfg.load.reference
    R = region_traces(S, cfg, group)
    if not R['regions']:
        return _empty(plt, f'{ref} needs at least two points to define a region')
    if len(R['names']) < cfg.kymo.min_worms:
        return _empty(plt, f'an average needs at least {cfg.kymo.min_worms} labelled worms of group {group!r}')
    per = R['per_worm']
    if smooth_s > 0 and len(R['t']) > 1:
        k = max(int(round(smooth_s / (R['t'][1] - R['t'][0]))), 1)
        ker = np.ones(k)
        ok = np.isfinite(per)
        num = np.apply_along_axis(np.convolve, -1, np.where(ok, per, 0.0), ker, 'same')
        den = np.apply_along_axis(np.convolve, -1, ok.astype(float), ker, 'same')
        per = np.where(ok & (den > 0), num / np.maximum(den, 1), np.nan)
    n = np.isfinite(per).sum(1)
    mean = np.where(n >= cfg.kymo.min_worms, _nan(np.nanmean, per, axis=1), np.nan)
    sem = np.where(n >= cfg.kymo.min_worms, _nan(np.nanstd, per, axis=1, ddof=1) / np.sqrt(np.maximum(n, 1)), np.nan)

    colors = _lm_colors(cfg, plt)
    rcol = _region_colors(R['regions'], colors)
    fig, (a0, a1, a2, a3) = plt.subplots(4, 1, figsize=(cfg.style.width, 12.4), height_ratios=(1, 1, 1, 0.4))
    img = A['mip_after'].get(ref) if ref in A['mip_after'] else None
    if img is not None:
        a0.imshow(img, extent=(0, N_NATIVE * PX_UM, 200 * PX_UM, 0), aspect='auto', cmap='gray', vmin=0, vmax=1)
    _ref_lines(a0, A['ref_landmarks'], colors, label=True, lw=1.3, alpha=1.0)
    for r, c in zip(R['regions'], rcol):
        a0.axvspan(r['lo_um'], r['hi_um'], ymin=0.0, ymax=0.07, color=c, lw=0)
    a0.set_xlim(0, N_NATIVE * PX_UM)
    a0.set_yticks([])
    a0.set_ylabel(ref, rotation=0, ha='right', va='center')
    a0.set_xlabel(f'A-P position on the {ref} axis (µm, anterior left)')
    a0.set_title(f'{ref} RFP with its points; coloured bars = the regions between points', loc='left', pad=22)

    for i, (r, c) in enumerate(zip(R['regions'], rcol)):
        y0 = -i * offset
        a1.fill_between(R['t'], mean[i] - sem[i] + y0, mean[i] + sem[i] + y0, color=c, alpha=0.22, lw=0)
        a1.plot(R['t'], mean[i] + y0, color=c, lw=1.5, label=f"{r['label']}  ({r['lo_um']:.0f} to {r['hi_um']:.0f} µm)")
        if offset:
            a1.axhline(y0, color=c, lw=0.4, ls=':')
    if not offset:
        a1.axhline(0, color='k', lw=0.5)
    a1.axvline(0, color='k', lw=0.6, ls=':')
    a1.set_xlim(R['t'][0], R['t'][-1])
    a1.set_xlabel('time from encounter (s)')
    a1.set_ylabel(f'{_unit(cfg)}, mean of the region' + (f'\n(regions shifted by {offset:g})' if offset else ''))
    a1.set_title(f"{GLAB.get(group, group)}: mean ± s.e.m. across worms (n = {len(R['names'])}), one line per region"
                 + (f', {smooth_s:g} s running mean' if smooth_s > 0 else ''), loc='left')
    a1.legend(title='region (between points)', fontsize=8, title_fontsize=8, ncol=max(1, len(rcol) // 6 + 1),
              loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)
    zsel = (R['t'] >= -abs(zoom_pre_s)) & (R['t'] <= abs(zoom_post_s))
    for i, c in enumerate(rcol):
        y0 = -i * offset
        a2.plot(R['t'][zsel], mean[i][zsel] + y0, color=c, lw=1.6)
        if offset:
            a2.axhline(y0, color=c, lw=0.4, ls=':')
    if not offset:
        a2.axhline(0, color='k', lw=0.5)
    a2.axvline(0, color='k', lw=0.6, ls=':')
    a2.set_xlim(-abs(zoom_pre_s), abs(zoom_post_s))
    a2.set_xlabel('time from encounter (s)')
    a2.set_ylabel(a1.get_ylabel())
    a2.set_title(f'zoom around the encounter ({-abs(zoom_pre_s):g} to {abs(zoom_post_s):g} s), means only',
                 loc='left')
    a1.axvspan(-abs(zoom_pre_s), abs(zoom_post_s), color='k', alpha=0.05, lw=0)

    for i, c in enumerate(rcol):
        a3.step(R['t'], n[i], where='mid', color=c, lw=1.0)
    a3.axhline(cfg.kymo.min_worms, color='k', lw=0.5, ls='--')
    a3.axvline(0, color='k', lw=0.6, ls=':')
    a3.set_xlim(R['t'][0], R['t'][-1])
    a3.set_ylim(0, len(R['names']) + 1)
    a3.set_xlabel('time from encounter (s)')
    a3.set_ylabel('worms')
    a3.set_title(f"worms contributing at each time point, per region (of {len(R['names'])}; "
                 f"dashed = minimum for a mean, {cfg.kymo.min_worms})", loc='left')
    fig.tight_layout()
    return _save(fig, f'region_traces_{group}', cfg)


# ----------------------------------------------------------------------------- similarity between worms
def _pair_r(X):
    """Pearson r between every pair of rows of X (W, n), over the entries finite in both (>= 20)."""
    W = len(X)
    out = {}
    for i in range(W):
        for j in range(i + 1, W):
            ok = np.isfinite(X[i]) & np.isfinite(X[j])
            if ok.sum() >= 20 and np.std(X[i][ok]) > 0 and np.std(X[j][ok]) > 0:
                out[(i, j)] = float(np.corrcoef(X[i][ok], X[j][ok])[0, 1])
    return out


def similarity_table(A: dict, S: dict):
    """One row per pair of worms and measure: r before and after mapping.

        RFP profile       1-D RFP A-P profiles (anatomy; the landmarks were placed on these images)
        signal profile    time-mean A-P profile of the signal after the encounter
        signal kymograph  the whole (time, A-P) kymograph, each column minus its time mean
    Signal measures use pairs of the same group only."""
    import pandas as pd
    rows = []

    def add(measure, names, groups, B, Af, same_group):
        rb, ra = _pair_r(B), _pair_r(Af)
        for (i, j) in rb:
            if (i, j) not in ra or (same_group and groups[i] != groups[j]):
                continue
            rows.append({'measure': measure, 'worm_a': names[i], 'worm_b': names[j],
                         'group': groups[i] if groups[i] == groups[j] else 'mixed',
                         'r_before': rb[(i, j)], 'r_after': ra[(i, j)]})

    if len(A['names']) >= 2:
        add('RFP profile', A['names'], A['groups'], A['before'], A['after'], False)
    if len(S['names']) >= 2:
        post = S['t'] >= 0
        add('signal profile', S['names'], S['groups'], _nan(np.nanmean, S['before'][:, post], axis=1),
            _nan(np.nanmean, S['after'][:, post], axis=1), True)
        dm = {k: (S[k] - _nan(np.nanmean, S[k], axis=1, keepdims=True)).reshape(len(S['names']), -1)
              for k in ('before', 'after')}
        add('signal kymograph', S['names'], S['groups'], dm['before'], dm['after'], True)
    return pd.DataFrame(rows, columns=['measure', 'worm_a', 'worm_b', 'group', 'r_before', 'r_after'])


def fig_similarity(A: dict, S: dict, cfg: Config):
    """Each dot = one pair of worms: their correlation before (x) against after (y) mapping. Dots above the
    diagonal = the pair agrees better on the common axis. The RFP panel checks anatomy (not independent of the
    landmarks, which were placed on these images); the signal panels are the independent check, and only improve
    if the signal has structure tied to anatomy."""
    plt = _plt(cfg)
    tab = similarity_table(A, S)
    if not len(tab):
        return _empty(plt, 'needs at least two labelled worms')
    meas = list(dict.fromkeys(tab['measure']))
    fig, axs = plt.subplots(1, len(meas), figsize=(4.4 * len(meas), 4.3), squeeze=False)
    for ax, m in zip(axs[0], meas):
        v = tab[tab['measure'] == m]
        for g, vg in v.groupby('group'):
            ax.plot(vg['r_before'], vg['r_after'], 'o', color=_gcolor(g) if g != 'mixed' else '0.5', ms=5,
                    alpha=0.8, label=f'{GLAB.get(g, g)} ({len(vg)} pairs)')
        lo = min(v['r_before'].min(), v['r_after'].min(), 0) - 0.05
        ax.plot([lo, 1], [lo, 1], 'k--', lw=0.8)
        ax.set_xlim(lo, 1.02), ax.set_ylim(lo, 1.02)
        ax.set_aspect('equal')
        up = int((v['r_after'] > v['r_before']).sum())
        ax.set_title(f"{m}\nmedian r {v['r_before'].median():.2f} → {v['r_after'].median():.2f}; "
                     f"{up}/{len(v)} pairs improved", fontsize=9)
        ax.set_xlabel('r between two worms, before mapping')
        ax.set_ylabel('r between two worms, after mapping')
        ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    return _save(fig, 'similarity', cfg)
