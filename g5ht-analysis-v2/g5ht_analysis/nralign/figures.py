"""Figures of notebook 23: does the ring map put the worms' nerve-ring sections on one frame, and what does the
signal do there before and after the encounter?

    anatomy(cfg, maps)            -> the anatomy bundle A (bands, RFP sections before / after)
    fig_bands(A, cfg)             every worm's z-projection with its A-P band
    fig_sections(A, cfg)          every worm's RFP section, before (own ring) | after (reference ring)
    fig_ring_geometry(A, cfg)     radii per worm + leave-one-out error (the accuracy number); loo_table(A)
    fig_anatomy_mean(A, cfg)      across-worm mean and spread of the RFP section, before | after
    window_maps(S, cfg)           -> pre / post / post - pre maps per worm, before and after
    fig_signal_maps(S, cfg, which)    one of those maps for every worm, before | after
    fig_signal_mean(S, cfg)       across-worm average pre | post | post - pre, before and after, per group
    fig_polar_kymo(S, cfg, axis)  radius x time or angle x time, per worm and averaged
    fig_radial_profiles(S, cfg)   signal vs normalised radius, pre and post, per group
    fig_zone_traces(S, cfg)       inside / ring / outside over time, per group
    similarity_table(A, S, cfg), fig_similarity(A, S, cfg)   pairwise similarity between worms, before vs after

``S`` = ``data.stack(cfg)``. "Before" = each worm's own section as stored (no flip, no alignment); "after" = on the
reference worm's section. Sections are drawn with M-L (imaging depth) horizontal and D-V vertical, in µm.
Every function returns the Figure.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..apalign.mapping import N_NATIVE, PX_UM
from ..common.style import GROUP_COLORS, savefig, set_style
from . import data as ND
from . import ring as R
from .config import Config

GLAB = {'g5ht': '5-HT sensor', 'gfp': 'GFP control', 'adft': 'ADF::TeTx'}
SEC_EXT = (0, R.ML_MAX, R.DV_MAX, 0)                       # native section, displayed [D-V rows, M-L columns]
SIG_EXT = (0, R.ML_MAX, R.N_DVP * R.DVP_UM, 0)             # product-grid section
HLAB = {f'{e}_{s}': f"{'inner' if e == 'in' else 'outer'}\n{s}" for e in R.EDGES for s in R.SIDES}
SIDE_DEG = {'right': 0, 'bottom': 90, 'left': 180, 'top': 270}


def _gcolor(g):
    return GROUP_COLORS.get(g, '#b35806')


def _save(fig, name, cfg: Config):
    if cfg.style.save:
        savefig(fig, name, ND.STUDY, formats=tuple(cfg.style.formats))
    return fig


def _plt(cfg):
    import matplotlib.pyplot as plt
    set_style(cfg.style.preset, cfg.style.font)
    return plt


def _nan(fn, a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, **kw)


def _empty(plt, text):
    fig, ax = plt.subplots(figsize=(8, 1.6))
    ax.text(0.5, 0.5, text, ha='center', va='center')
    ax.set_axis_off()
    return fig


def _stretch(img, gamma=0.6):
    lo, hi = np.nanpercentile(img, [1, 99.7])
    return np.clip((np.nan_to_num(img, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1) ** gamma


def _ring(ax, ring, cfg, lw=1.0, alpha=0.95):
    ax.plot(*ring.curve('in'), color=cfg.style.c_inner, lw=lw, alpha=alpha)
    ax.plot(*ring.curve('out'), color=cfg.style.c_outer, lw=lw, alpha=alpha)


def _sec_axes(ax, ext=SEC_EXT):
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])


def _scalebar(ax, um=10.0):
    x0, y0 = 3.0, SEC_EXT[2] - 4.0
    ax.plot([x0, x0 + um], [y0, y0], color='w', lw=2, solid_capstyle='butt')
    ax.text(x0 + um / 2, y0 - 1.5, f'{um:g} µm', color='w', fontsize=7, ha='center', va='bottom')


def _lim(a, pct):
    v = np.abs(a[np.isfinite(a)])
    return float(np.percentile(v, pct)) if v.size else 1.0


# ----------------------------------------------------------------------------- anatomy bundle
def anatomy(cfg: Config, maps: dict | None = None) -> dict:
    """Anatomy of every worm with a saved band.

        worms, groups         every worm with a saved band      band {worm: (ap0, ap1) px}, mode {worm}
        mip {worm: (200, 500)}   RFP z-projection, 0-1
        names                 the worms with a usable ring (a map), reference first      maps {worm: RingMap}
        sec {worm: (39, 200)}    RFP section [M-L, D-V], RAW frame, 0-1 ("before")
        after {worm: (39, 200)}  the same on the reference worm's section ("after")
        raw_ring {worm: Ring}    the worm's ring in its RAW frame (to draw on ``sec``)       ref_ring (aligned)"""
    maps = ND.load_maps(cfg) if maps is None else maps
    out = {'worms': [], 'groups': {}, 'band': {}, 'mode': {}, 'mip': {}, 'names': [w for w in maps], 'maps': maps,
           'sec': {}, 'after': {}, 'raw_ring': {}, 'ref': cfg.load.reference,
           'ref_ring': maps[cfg.load.reference].reference if cfg.load.reference in maps else None}
    for w in ND.worms(cfg):
        try:
            rec = ND.load_record(w, cfg)
        except ValueError:
            continue
        if rec['band'] is None:
            continue
        vol = ND.load_volume(w, cfg)
        out['worms'].append(w)
        out['groups'][w] = ND.group(w)
        out['band'][w], out['mode'][w] = rec['band'], rec['band_mode']
        out['mip'][w] = _stretch(ND.mip(vol, 'rfp'))
        if w in maps:
            img, d = ND.section(vol, rec['band'], 'rfp')
            out['sec'][w] = _stretch(img)
            out['after'][w] = R.warp_section(out['sec'][w], maps[w], d_in=d)
            out['raw_ring'][w] = maps[w].target.aligned(maps[w].dv_flip)
    return out


# ----------------------------------------------------------------------------- anatomy figures
def fig_bands(A: dict, cfg: Config):
    """Every worm's RFP z-projection (own A-P axis) with its band. Solid lines = band set by hand, dashed = taken
    from the reference band through the worm's A-P map. The band should sit on the same structure in every worm."""
    plt = _plt(cfg)
    names = A['worms']
    if not names:
        return _empty(plt, 'no worm has a saved band yet (use the tool)')
    ncol = 2 if len(names) > 4 else 1
    nrow = int(np.ceil(len(names) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(cfg.style.width, 1.55 * nrow + 0.8), squeeze=False, sharex=True)
    ext = (0, N_NATIVE * PX_UM, R.DV_MAX, 0)
    for ax in axs.ravel():
        ax.set_axis_off()
    for k, w in enumerate(names):
        ax = axs[k % nrow, k // nrow]
        ax.set_axis_on()
        ax.imshow(A['mip'][w], extent=ext, aspect='auto', cmap=cfg.style.cmap_anat, vmin=0, vmax=1)
        a, b = A['band'][w]
        ax.axvspan(a * PX_UM, b * PX_UM, color='#ffe14d', alpha=0.15, lw=0)
        for x in (a, b):
            ax.axvline(x * PX_UM, color='#ffe14d', lw=1.4, ls='-' if A['mode'][w] == 'manual' else (0, (5, 3)))
        ax.set_yticks([])
        ax.set_ylabel(w, rotation=0, ha='right', va='center', color=_gcolor(A['groups'][w]))
        ax.text(0.995, 0.06, f"{(b - a) * PX_UM:.0f} µm wide", color='w', fontsize=8, ha='right',
                transform=ax.transAxes)
    for ax in axs[-1]:
        ax.set_xlabel('A-P position on the worm\'s own axis (µm, anterior left)')
    fig.suptitle('The A-P band of the nerve ring in every worm (solid = set by hand, dashed = from the A-P map)',
                 fontsize=11)
    fig.tight_layout()
    return _save(fig, 'bands', cfg)


def fig_sections(A: dict, cfg: Config):
    """Every worm's RFP section through its band. Top: as stored, with the worm's own ring. Bottom: mapped onto
    the reference worm, with the reference ring. Bottom row: the ring should look the same, in the same place,
    in every column."""
    plt = _plt(cfg)
    names = A['names']
    if not names:
        return _empty(plt, 'no worm has a fitted ring yet (use the tool)')
    n = len(names)
    fig, axs = plt.subplots(2, n, figsize=(max(cfg.style.width, 1.0 * n), 2 * 0.95 * cfg.style.width / max(n, 6) * 1.72 + 0.9),
                            squeeze=False)
    for k, w in enumerate(names):
        for j, (img, ring) in enumerate(((A['sec'][w], A['raw_ring'][w]), (A['after'][w], A['ref_ring']))):
            ax = axs[j, k]
            ax.imshow(np.nan_to_num(img).T, extent=SEC_EXT, aspect='equal', cmap=cfg.style.cmap_anat, vmin=0, vmax=1)
            _ring(ax, ring, cfg)
            _sec_axes(ax)
        axs[0, k].set_title(w + ('\n(flipped after)' if A['maps'][w].dv_flip else '\n '), fontsize=8,
                            color=_gcolor(A['groups'][w]))
    _scalebar(axs[0, 0])
    axs[0, 0].set_ylabel('before\nown frame, own ring')
    axs[1, 0].set_ylabel(f"after\non {A['ref']}, its ring")
    fig.suptitle('RFP section through the nerve-ring band: M-L (imaging depth) horizontal, D-V vertical', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'sections_before_after', cfg)


def loo_table(A: dict):
    """Per worm and handle: the radius (µm), the reference's, and the leave-one-out error (µm)."""
    import pandas as pd
    rows = []
    for w in A['names']:
        m = A['maps'][w]
        loo = R.leave_one_out(m.target, m.reference)
        for h in R.HANDLES[1:]:
            rows.append({'worm': w, 'group': A['groups'][w], 'handle': h, 'radius_um': m.target.r(h),
                         'reference_um': m.reference.r(h), 'loo_error_um': np.nan if w == A['ref'] else loo[h]})
    return pd.DataFrame(rows)


def fig_ring_geometry(A: dict, cfg: Config):
    """Left: the 8 radii of every worm (black = reference). Without anatomical differences all lines would
    coincide. Right: leave-one-out error: each radius predicted from the other three of its edge; this is how far
    off the ring is expected to be between handles."""
    plt = _plt(cfg)
    if len(A['names']) < 2:
        return _empty(plt, 'needs the reference and at least one more worm with a fitted ring')
    df = loo_table(A)
    hs = list(R.HANDLES[1:])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(cfg.style.width, 4.2))
    for wi, w in enumerate(A['names']):
        g = df[df.worm == w].set_index('handle').loc[hs]
        ref = w == A['ref']
        a0.plot(range(8), g.radius_um, '-o', ms=4, lw=2.2 if ref else 1.0, color='k' if ref else _gcolor(A['groups'][w]),
                alpha=1 if ref else 0.7, zorder=3 if ref else 2, label=w if ref else None)
        if not ref:
            a1.plot(np.arange(8) + 0.3 * ((wi * 0.618) % 1 - 0.5),
                    g.loo_error_um, 'o', ms=4, color=_gcolor(A['groups'][w]), alpha=0.75)
    a0.axvline(3.5, color='0.8', lw=0.8)
    a1.axvline(3.5, color='0.8', lw=0.8)
    a1.axhline(0, color='k', lw=0.8)
    for a in (a0, a1):
        a.set_xticks(range(8))
        a.set_xticklabels([HLAB[h] for h in hs], fontsize=8)
    a0.set_ylabel('radius from the ring centre (µm)')
    a0.set_title('Ring size per worm')
    a0.legend(frameon=False, fontsize=8)
    med = float(np.nanmedian(np.abs(df.loo_error_um)))
    a1.set_ylabel('leave-one-out error (µm)\n+ = predicted edge too far out')
    a1.set_title(f'Accuracy between handles: median |error| = {med:.1f} µm (1 pixel = {R.ML_UM} µm)')
    fig.tight_layout()
    return _save(fig, 'ring_geometry', cfg)


def fig_anatomy_mean(A: dict, cfg: Config, group: str | None = None):
    """Across-worm mean (top) and standard deviation (bottom) of the RFP section, before | after. Alignment worked
    if the mean after is sharper (a clear ring) and the s.d. after is lower around the ring."""
    plt = _plt(cfg)
    names = [w for w in A['names'] if group is None or A['groups'][w] == group]
    if len(names) < 2:
        return _empty(plt, 'needs at least two worms with a fitted ring')
    B = np.stack([A['sec'][w] for w in names])
    Af = np.stack([A['after'][w] for w in names])
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 9.2))
    vs = max(_nan(np.nanmax, _nan(np.nanstd, B, axis=0)), _nan(np.nanmax, _nan(np.nanstd, Af, axis=0)))
    for j, (X, lab) in enumerate(((B, 'before'), (Af, 'after'))):
        mu, sd = _nan(np.nanmean, X, axis=0), _nan(np.nanstd, X, axis=0)
        axs[0, j].imshow(mu.T, extent=SEC_EXT, aspect='equal', cmap=cfg.style.cmap_anat, vmin=0, vmax=1)
        im = axs[1, j].imshow(sd.T, extent=SEC_EXT, aspect='equal', cmap='magma', vmin=0, vmax=vs)
        axs[0, j].set_title(f'{lab}: mean of {len(names)} worms')
        axs[1, j].set_title(f'{lab}: s.d. across worms (mean {np.nanmean(sd):.3f})', fontsize=9)
        for a in axs[:, j]:
            _sec_axes(a)
            if j == 1 and A['ref_ring'] is not None:
                _ring(a, A['ref_ring'], cfg, lw=0.8, alpha=0.8)
    _scalebar(axs[0, 0])
    fig.colorbar(im, ax=axs[1, :], shrink=0.7, label='s.d. of RFP (0-1 units)')
    return _save(fig, 'anatomy_mean' + (f'_{group}' if group else ''), cfg)


# ----------------------------------------------------------------------------- signal
def window_maps(S: dict, cfg: Config) -> dict:
    """Time-averaged signal maps per worm: {'pre' | 'post' | 'diff': {'before' | 'after': (W, 39, 66)}} and the
    same for the unrolled ring under 'polar' (W, n_theta, n_rho). diff = post - pre."""
    t = S['t']
    sel = {k: (t >= a) & (t < b) for k, (a, b) in (('pre', cfg.signal.pre_s), ('post', cfg.signal.post_s))}
    out = {}
    for k, m in sel.items():
        out[k] = {x: _nan(np.nanmean, S[x][:, m], axis=1) if m.any() else np.full(S[x][:, 0].shape, np.nan)
                  for x in ('before', 'after', 'polar')}
    out['diff'] = {x: out['post'][x] - out['pre'][x] for x in ('before', 'after', 'polar')}
    return out


WLAB = {'pre': 'pre-encounter', 'post': 'post-encounter', 'diff': 'post − pre'}


def _unit(cfg):
    return 'ΔR/R0' if cfg.signal.scale == 'none' else 'signal (worm s.d.)'


def fig_signal_maps(S: dict, cfg: Config, which: str = 'diff'):
    """One time-averaged signal map per worm (``which`` = 'pre', 'post' or 'diff'). Top: the worm's own section
    with its own ring. Bottom: on the reference worm's section with the reference ring. One colour scale for all."""
    plt = _plt(cfg)
    names = S['names']
    if not names:
        return _empty(plt, 'no worm with a fitted ring and an up-to-date signal cache')
    M = window_maps(S, cfg)[which]
    v = _lim(np.concatenate([M['before'].ravel(), M['after'].ravel()]), cfg.style.pct)
    n = len(names)
    fig, axs = plt.subplots(2, n, figsize=(max(cfg.style.width, 1.0 * n), 2 * 0.95 * cfg.style.width / max(n, 6) * 1.72 + 1.2),
                            squeeze=False)
    ref_ring = S['maps'][names[0]].reference
    for k, w in enumerate(names):
        m = S['maps'][w]
        for j, (img, ring) in enumerate(((M['before'][k], m.target.aligned(m.dv_flip)), (M['after'][k], ref_ring))):
            ax = axs[j, k]
            ax.set_facecolor('0.85')
            im = ax.imshow(img.T, extent=SIG_EXT, aspect='equal', cmap=cfg.style.cmap_signal, vmin=-v, vmax=v)
            _ring(ax, ring, cfg, lw=0.9)
            _sec_axes(ax)
            ax.plot([3, 13], [68, 68], color='k', lw=2) if (j == 0 and k == 0) else None
        axs[0, k].set_title(w, fontsize=8, color=_gcolor(S['groups'][k]))
    axs[0, 0].set_ylabel('before\nown frame, own ring')
    axs[1, 0].set_ylabel(f"after\non {S['ref']}, its ring")
    fig.suptitle(f'{WLAB[which]} signal in the nerve-ring section (grey = no valid voxels; bar = 10 µm)', fontsize=11)
    fig.tight_layout()
    fig.colorbar(im, ax=axs, shrink=0.6, pad=0.01, label=_unit(cfg))
    return _save(fig, f'signal_maps_{which}', cfg)


def group_mean(X, groups, g, min_worms: int = 2):
    """(mean over the worms of group ``g`` along axis 0, number of worms with data per element); elements with
    fewer than ``min_worms`` worms are NaN."""
    X = X[[i for i, x in enumerate(groups) if x == g]]
    n = np.isfinite(X).sum(axis=0)
    if len(X) == 0:
        return np.full(X.shape[1:], np.nan), n
    mu = _nan(np.nanmean, X, axis=0)
    return np.where(n >= min(min_worms, max(len(X), 1)), mu, np.nan), n


def fig_signal_mean(S: dict, cfg: Config):
    """Across-worm average signal map: pre | post | post − pre | worms per pixel. For each group: top row before
    alignment (each worm's own pixels averaged), bottom row after (reference ring drawn). Alignment matters where
    the two rows differ; a pattern that follows the ring only after alignment is anatomical."""
    plt = _plt(cfg)
    if not S['names']:
        return _empty(plt, 'no worm with a fitted ring and an up-to-date signal cache')
    M = window_maps(S, cfg)
    groups = [g for g in cfg.signal.groups if g in S['groups']]
    ref_ring = S['maps'][S['names'][0]].reference
    fig, axs = plt.subplots(2 * len(groups), 4, figsize=(9.6, 4.3 * 2 * len(groups) * 0.62 + 0.8), squeeze=False)
    for gi, g in enumerate(groups):
        mus = {(x, k): group_mean(M[k][x], S['groups'], g, cfg.signal.min_worms) for x in ('before', 'after')
               for k in ('pre', 'post', 'diff')}
        v = _lim(np.concatenate([m[0].ravel() for m in mus.values()]), 99.5)
        for j, x in enumerate(('before', 'after')):
            r = 2 * gi + j
            for c, k in enumerate(('pre', 'post', 'diff')):
                ax = axs[r, c]
                ax.set_facecolor('0.85')
                im = ax.imshow(mus[(x, k)][0].T, extent=SIG_EXT, aspect='equal', cmap=cfg.style.cmap_signal,
                               vmin=-v, vmax=v)
                if x == 'after':
                    _ring(ax, ref_ring, cfg, lw=0.9)
                _sec_axes(ax)
                if r == 0:
                    ax.set_title(WLAB[k])
            ax = axs[r, 3]
            nim = ax.imshow(mus[(x, 'post')][1].T, extent=SIG_EXT, aspect='equal', cmap='viridis', vmin=0,
                            vmax=max(1, S['groups'].count(g)))
            _sec_axes(ax)
            if r == 0:
                ax.set_title('worms per pixel')
            axs[r, 0].set_ylabel(f"{GLAB.get(g, g)} (n={S['groups'].count(g)})\n{x}", color=_gcolor(g))
            fig.colorbar(nim, ax=ax, shrink=0.8)
        fig.colorbar(im, ax=axs[2 * gi:2 * gi + 2, :3], shrink=0.7, pad=0.02, label=_unit(cfg))
    fig.suptitle('Across-worm average signal in the nerve-ring section', fontsize=11)
    return _save(fig, 'signal_mean', cfg)


def polar_kymos(S: dict, axis: str = 'radial') -> np.ndarray:
    """(W, Tg, n_rho): mean over all angles ('radial'), or (W, Tg, n_theta): mean over the ring, rho 1-2
    ('angular')."""
    if axis == 'radial':
        return _nan(np.nanmean, S['polar'], axis=2)
    if axis == 'angular':
        return _nan(np.nanmean, S['polar'][..., (S['rho'] >= 1) & (S['rho'] < 2)], axis=3)
    raise ValueError("axis must be 'radial' or 'angular'")


def fig_polar_kymo(S: dict, cfg: Config, axis: str = 'radial'):
    """Signal over time in ring coordinates, one panel per worm, then the group averages (thick frame).

    axis='radial': y = normalised radius (0 centre, 1 inner edge, 2 outer edge; lines), averaged over all angles.
    Spread outward or inward shows as a band that tilts or widens in y after the encounter (t = 0).
    axis='angular': y = angle around the ring (0 = right, 90 = bottom, 180 = left, 270 = top), averaged over the
    ring thickness. Spread around the ring shows as a band that widens in y."""
    plt = _plt(cfg)
    names = S['names']
    if not names:
        return _empty(plt, 'no worm with a fitted ring and an up-to-date signal cache')
    K = polar_kymos(S, axis)
    groups = [g for g in cfg.signal.groups if g in S['groups']]
    panels = [(w, K[i], _gcolor(S['groups'][i]), False) for i, w in enumerate(names)]
    panels += [(f"mean {GLAB.get(g, g)} (n={S['groups'].count(g)})",
                group_mean(K, S['groups'], g, cfg.signal.min_worms)[0], _gcolor(g), True) for g in groups]
    ncol = min(5, len(panels))
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(cfg.style.width, 2.2 * nrow + 0.9), squeeze=False, sharex=True,
                            sharey=True)
    v = _lim(K, cfg.style.pct)
    t = S['t']
    if axis == 'radial':
        y0, y1, ylab = 0.0, float(cfg.ring.rho_max), 'normalised radius ρ'
    else:
        y0, y1, ylab = 0.0, 360.0, 'angle around the ring (°)'
    for ax in axs.ravel():
        ax.set_axis_off()
    for k, (name, img, col, thick) in enumerate(panels):
        ax = axs[k // ncol, k % ncol]
        ax.set_axis_on()
        ax.set_facecolor('0.85')
        im = ax.imshow(img.T, extent=(t[0], t[-1], y1, y0), aspect='auto', cmap=cfg.style.cmap_signal, vmin=-v,
                       vmax=v, interpolation='nearest')
        ax.axvline(0, color='k', lw=0.8, ls=':')
        if axis == 'radial':
            ax.axhline(1, color=cfg.style.c_inner, lw=1.3)
            ax.axhline(2, color=cfg.style.c_outer, lw=1.3)
        else:
            ax.set_yticks([0, 90, 180, 270, 360])
        ax.set_title(name, fontsize=9, color=col, fontweight='bold' if thick else 'normal')
        if thick:
            for sp in ax.spines.values():
                sp.set_linewidth(2.2)
        if k % ncol == 0:
            ax.set_ylabel(ylab)
        if k // ncol == nrow - 1 or k + ncol >= len(panels):
            ax.set_xlabel('time from encounter (s)')
            ax.tick_params(labelbottom=True)
    fig.suptitle(('Radial' if axis == 'radial' else 'Angular') + ' kymographs of the nerve-ring section '
                 '(dotted = encounter' + ('; cyan / orange = inner / outer edge)' if axis == 'radial' else ')'),
                 fontsize=11)
    fig.tight_layout()
    fig.colorbar(im, ax=axs, shrink=0.6, pad=0.01, label=_unit(cfg))
    return _save(fig, f'kymo_{axis}', cfg)


def fig_radial_profiles(S: dict, cfg: Config):
    """Signal against normalised radius, averaged over angle and over the pre (grey) and post (colour) windows:
    mean ± s.e.m. across worms, one panel per group, and post − pre on the right. If serotonin signal spreads
    beyond the ring after the encounter, the post curve rises outside ρ = 2 (or inside ρ = 1) as well."""
    plt = _plt(cfg)
    if not S['names']:
        return _empty(plt, 'no worm with a fitted ring and an up-to-date signal cache')
    M = window_maps(S, cfg)
    groups = [g for g in cfg.signal.groups if g in S['groups']]
    rho = S['rho']
    fig, axs = plt.subplots(1, len(groups) + 1, figsize=(4.6 * (len(groups) + 1), 3.9), squeeze=False)
    axs = axs[0]

    def band(ax, P, color, label, ls='-'):
        n = np.isfinite(P).sum(0)
        mu = _nan(np.nanmean, P, axis=0)
        se = _nan(np.nanstd, P, axis=0) / np.sqrt(np.maximum(n, 1))
        ax.plot(rho, mu, color=color, lw=1.8, ls=ls, label=label)
        ax.fill_between(rho, mu - se, mu + se, color=color, alpha=0.2, lw=0)

    for gi, g in enumerate(groups):
        idx = [i for i, x in enumerate(S['groups']) if x == g]
        prof = {k: _nan(np.nanmean, M[k]['polar'][idx], axis=1) for k in ('pre', 'post', 'diff')}   # (W, n_rho)
        band(axs[gi], prof['pre'], '0.45', 'pre-encounter')
        band(axs[gi], prof['post'], _gcolor(g), 'post-encounter')
        band(axs[-1], prof['diff'], _gcolor(g), f'{GLAB.get(g, g)} (n={len(idx)})')
        axs[gi].set_title(f'{GLAB.get(g, g)} (n={len(idx)})', color=_gcolor(g))
    axs[-1].set_title('post − pre')
    for ax in axs:
        ax.axhline(0, color='k', lw=0.6)
        ax.axvspan(1, 2, color='0.9', lw=0, zorder=0)
        ax.axvline(1, color=cfg.style.c_inner, lw=1)
        ax.axvline(2, color=cfg.style.c_outer, lw=1)
        ax.set_xlabel('normalised radius ρ (0 centre · 1 inner edge · 2 outer edge)')
        ax.legend(frameon=False, fontsize=8)
    axs[0].set_ylabel(f'{_unit(cfg)}, mean ± s.e.m. across worms')
    fig.suptitle('Radial profile of the signal (grey band = the ring)', fontsize=11)
    fig.tight_layout()
    return _save(fig, 'radial_profiles', cfg)


def fig_zone_traces(S: dict, cfg: Config):
    """Signal over time in three zones of each worm's own section: inside the inner edge, in the ring, and just
    outside the outer edge (mean ± s.e.m. across worms; thin lines = single worms). Needs the ring but no
    resampling. Spread = the outside (or inside) zone following the ring with a delay."""
    plt = _plt(cfg)
    if not S['names']:
        return _empty(plt, 'no worm with a fitted ring and an up-to-date signal cache')
    groups = [g for g in cfg.signal.groups if g in S['groups']]
    cols = {'inside': cfg.style.c_inner, 'ring': 'k', 'outside': '#d98200'}
    fig, axs = plt.subplots(len(groups), 3, figsize=(cfg.style.width, 3.0 * len(groups) + 0.7), squeeze=False,
                            sharex=True, sharey='row')
    t = S['t']
    for gi, g in enumerate(groups):
        Z = S['zones'][[i for i, x in enumerate(S['groups']) if x == g]]            # (W, T, 3)
        for zi, z in enumerate(R.ZONES):
            ax = axs[gi, zi]
            ax.plot(t, Z[:, :, zi].T, color=cols[z], lw=0.5, alpha=0.35)
            n = np.isfinite(Z[:, :, zi]).sum(0)
            mu = _nan(np.nanmean, Z[:, :, zi], axis=0)
            se = _nan(np.nanstd, Z[:, :, zi], axis=0) / np.sqrt(np.maximum(n, 1))
            ax.plot(t, mu, color=cols[z], lw=2)
            ax.fill_between(t, mu - se, mu + se, color=cols[z], alpha=0.25, lw=0)
            ax.axvline(0, color='k', lw=0.8, ls=':')
            ax.axhline(0, color='k', lw=0.5)
            if gi == 0:
                ax.set_title({'inside': 'inside the inner edge (ρ < 1)', 'ring': 'in the ring (1 ≤ ρ < 2)',
                              'outside': 'just outside (2 ≤ ρ < 2.5)'}[z])
            if gi == len(groups) - 1:
                ax.set_xlabel('time from encounter (s)')
        axs[gi, 0].set_ylabel(f"{GLAB.get(g, g)} (n={len(Z)})\n{_unit(cfg)}", color=_gcolor(g))
    fig.tight_layout()
    return _save(fig, 'zone_traces', cfg)


# ----------------------------------------------------------------------------- similarity
def _pair_corr(X) -> np.ndarray:
    """Correlation of every pair of rows of X (W, n) over their shared finite elements; NaN under 20 shared."""
    W = len(X)
    out = np.full((W, W), np.nan)
    for i in range(W):
        for j in range(i + 1, W):
            ok = np.isfinite(X[i]) & np.isfinite(X[j])
            if ok.sum() >= 20 and X[i][ok].std() > 0 and X[j][ok].std() > 0:
                out[i, j] = out[j, i] = np.corrcoef(X[i][ok], X[j][ok])[0, 1]
    return out


def similarity_table(A: dict, S: dict, cfg: Config):
    """One row per pair of worms of the same group and per measure ('RFP section', 'post − pre signal'): their
    correlation before and after alignment."""
    import pandas as pd
    rows = []
    names = A['names']
    if len(names) >= 2:
        cb = _pair_corr(np.stack([A['sec'][w].ravel() for w in names]))
        ca = _pair_corr(np.stack([A['after'][w].ravel() for w in names]))
        for i, a in enumerate(names):
            for j in range(i + 1, len(names)):
                if A['groups'][a] == A['groups'][names[j]]:
                    rows.append({'measure': 'RFP section', 'group': A['groups'][a], 'a': a, 'b': names[j],
                                 'before': cb[i, j], 'after': ca[i, j]})
    if len(S['names']) >= 2:
        D = window_maps(S, cfg)['diff']
        cb = _pair_corr(D['before'].reshape(len(S['names']), -1))
        ca = _pair_corr(D['after'].reshape(len(S['names']), -1))
        for i, a in enumerate(S['names']):
            for j in range(i + 1, len(S['names'])):
                if S['groups'][i] == S['groups'][j]:
                    rows.append({'measure': 'post − pre signal', 'group': S['groups'][i], 'a': a, 'b': S['names'][j],
                                 'before': cb[i, j], 'after': ca[i, j]})
    return pd.DataFrame(rows, columns=['measure', 'group', 'a', 'b', 'before', 'after'])


def fig_similarity(A: dict, S: dict, cfg: Config):
    """Each dot = one pair of worms of the same group: how alike their maps are (correlation over pixels) before
    (x) and after (y) alignment. Dots above the diagonal = alignment made that pair more alike. The RFP panel
    tests the anatomy; the signal panel only improves if the signal pattern is tied to the anatomy."""
    plt = _plt(cfg)
    df = similarity_table(A, S, cfg).dropna(subset=['before', 'after'])
    if df.empty:
        return _empty(plt, 'needs at least two worms of one group with fitted rings')
    meas = [m for m in ('RFP section', 'post − pre signal') if (df.measure == m).any()]
    fig, axs = plt.subplots(1, len(meas), figsize=(4.6 * len(meas), 4.4), squeeze=False)
    for ax, m in zip(axs[0], meas):
        d = df[df.measure == m]
        for g, dg in d.groupby('group'):
            ax.plot(dg.before, dg.after, 'o', ms=4, alpha=0.7, color=_gcolor(g), label=f'{GLAB.get(g, g)} ({len(dg)} pairs)')
        lo, hi = min(d.before.min(), d.after.min(), 0) - 0.05, 1.0
        ax.plot([lo, hi], [lo, hi], color='k', lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect('equal')
        ax.set_xlabel('correlation before alignment')
        ax.set_ylabel('correlation after alignment')
        ax.set_title(f"{m}\nmedian {d.before.median():.2f} → {d.after.median():.2f}; "
                     f"{(d.after > d.before).mean() * 100:.0f} % of pairs improved", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    return _save(fig, 'similarity', cfg)
