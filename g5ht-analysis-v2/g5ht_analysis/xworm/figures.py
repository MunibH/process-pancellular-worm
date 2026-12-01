"""Figures of notebook 26. ``D`` = ``data.load(cfg)``; ``A`` = ``latency.run(D, what)``.

Every function returns the Figure and takes the same optional arguments where they make sense:
    worms=('worm001', ...)   only these worms            t=(-120, 300)   time range shown, s from the encounter
    vmax=0.8                 colour limit (default: the ``style.pct`` percentile of |signal|)
    scale='worm_amp'         divide each worm by its own response size for this figure only

Who and baseline
    fig_coverage(D)                    recorded time of every worm around the encounter, quiet windows
    fig_filter(D)                      core traces without / with the extra low-pass
    fig_absolute(D), absolute_table(D) core ratio over a reference region, no baseline in time: which worms
                                       are already active when the recording starts
    fig_baseline(D)                    whole-head traces before / after re-basing, quiet windows
Kymographs and traces (what = 'ap' | 'ang' | 'rad')
    fig_kymo(D, worm, what)            one worm                    fig_kymo_grid(D, what)   every worm
    fig_kymo_mean(D, what)             the across-worm mean, with the number of worms at each time
    fig_traces(D, what)                time series, every worm + mean +- s.e.m.; what = 'g' | 'regions' |
                                       'zones' | 'sect'
Maps in time windows (what = 'apdv' | 'sec' | 'polar')
    fig_windows(D, what)               across-worm mean in each window     fig_windows_grid(D, what)  every worm
Latency
    fig_latency_demo(cfg)              the method on made-up traces with a known answer
    fig_latency_check(D, A)            every worm's kymograph with its detected times on top
    fig_onset_gallery(D)               whole pre-encounter traces of every worm with their detected times
    fig_latency_profiles(D, A)         pooled 1-D profiles (A of 'ap' | 'ang' | 'rad')
    fig_latency_maps(D, A)             pooled 2-D maps (A of 'apdv' | 'sec' | 'polar')
    fig_latency_worms(D, A, key)       one quantity, every worm
    fig_realigned(D, shift, what)      mean kymograph aligned to the encounter | to each worm's own onset
    fig_relative(D, A, shift)          each pixel's first-active time minus its worm's own onset, pooled
"""
from __future__ import annotations

import warnings

import numpy as np

from ..common.style import GROUP_COLORS, savefig, set_style
from . import baseline as B
from . import data as XD
from . import latency as LT
from .config import Config

C_MEAN = '#1b7837'
C_WORM = '0.55'
C_ENC = 'k'
KYMO_Y = {'ap': ('x_um', 'A-P position on worm001 (µm)\nanterior at top'),
          'ang': ('theta_deg', 'angle around the ring (deg)\n0 right, 90 bottom, 180 left, 270 top'),
          'rad': ('rho', 'normalised radius\n1 inner edge, 2 outer edge')}
TITLES = {'ap': 'A-P kymograph', 'ang': 'nerve ring, angle x time', 'rad': 'nerve ring, radius x time',
          'apdv': 'A-P x D-V map', 'sec': 'nerve-ring section', 'polar': 'nerve ring, unrolled',
          'g': 'whole head', 'regions': 'A-P regions (between reference points)', 'zones': 'nerve-ring zones',
          'sect': 'nerve-ring sectors'}
LAT_LABEL = {'t50': 'main rise, t50 (s from encounter)', 't_on': 'first active (s from encounter)',
             'rise': 'rise time t90 - t10 (s)', 'frac_resp': 'fraction of worms responding',
             'a_pre': 'level at the encounter', 'pre_ratio': 'level at encounter / response size',
             'occ': 'fraction of pre-encounter time active', 'frac_pre': 'fraction of worms active before',
             'frac_on': 'fraction of worms active at the encounter', 'amp': 'response size'}


# ----------------------------------------------------------------------------- helpers
def _q(fn, a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, **kw)


def _plt(cfg):
    import matplotlib.pyplot as plt
    set_style(cfg.style.preset, cfg.style.font)
    return plt


def _save(fig, name, cfg: Config):
    if cfg.style.save:
        savefig(fig, name, XD.STUDY, formats=tuple(cfg.style.formats))
    return fig


def _empty(plt, text):
    fig, ax = plt.subplots(figsize=(8, 1.4))
    ax.text(0.5, 0.5, text, ha='center', va='center')
    ax.set_axis_off()
    return fig


def _pick(D, worms):
    """Indices of the worms shown (all, or the named ones in the bundle's order)."""
    if worms is None:
        return list(range(len(D['names'])))
    worms = [worms] if isinstance(worms, str) else list(worms)
    missing = [w for w in worms if w not in D['names']]
    if missing:
        raise KeyError(f"not in the bundle: {missing}; it holds {D['names']}")
    return [i for i, w in enumerate(D['names']) if w in worms]


def _signal(D, what, idx, scale=None):
    """(X (len(idx), Tg, ...), unit label) of one signal, optionally divided by each worm's response size."""
    X = XD.regions(D)['X'] if what == 'regions' else D[what]
    X = X[idx]
    scaled = D.get('scaled', False)
    if scale == 'worm_amp' and not scaled:
        X = X / D['amp'][idx].reshape((-1,) + (1,) * (X.ndim - 1))
        scaled = True
    elif scale not in (None, 'none', 'worm_amp'):
        raise ValueError("scale must be None, 'none' or 'worm_amp'")
    return X, _unit(D, scaled)


def _unit(D, scaled=None):
    scaled = D.get('scaled', False) if scaled is None else scaled
    sym = {'ratio': 'R', 'gfp': 'G', 'rfp': 'RFP'}.get(D['cfg'].load.signal, 'R')
    base = {'quiet': f'Δ{sym}/{sym} (quiet baseline)', 'first': f'Δ{sym}/{sym} (start baseline)',
            'product': f'Δ{sym}/{sym}0 (product)'}
    u = base.get(D['cfg'].baseline.method, f'Δ{sym}/{sym}')
    return f'signal / response size' if scaled else u


def _cm(cfg):
    """Colour map of the signal: from 0 up (default) or symmetric about 0 (``style.signed``)."""
    return cfg.style.cmap_div if cfg.style.signed else cfg.style.cmap_signal


def _lo(cfg, v):
    return -v if cfg.style.signed else 0.0


def _rng(cfg, v) -> str:
    return f'±{v:.2g}' if cfg.style.signed else f'0 to {v:.2g}'


def _how(cfg) -> str:
    return 'red up, blue down' if cfg.style.signed else 'dark = quiet level or below, bright = up'


def _tsel(t, lim):
    if lim is None:
        return np.ones(len(t), bool)
    return (t >= lim[0]) & (t <= lim[1])


def _vmax(X, cfg, vmax=None):
    if vmax is not None:
        return float(vmax)
    a = np.abs(np.asarray(X))
    a = a[np.isfinite(a)]
    return float(np.percentile(a, cfg.style.pct)) if a.size else 1.0


def _yaxis(D, what):
    key, lab = KYMO_Y[what]
    return (np.degrees(D['theta']) if key == 'theta_deg' else np.asarray(D[key])), lab


def _kymo(ax, K, t, y, cmap, vmax, vmin=None):
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    dy = y[1] - y[0] if len(y) > 1 else 1.0
    return ax.imshow(np.asarray(K).T, aspect='auto', cmap=cmap, vmin=-vmax if vmin is None else vmin, vmax=vmax,
                     extent=(t[0] - dt / 2, t[-1] + dt / 2, y[-1] + dy / 2, y[0] - dy / 2), interpolation='nearest')


def _enc(ax, lw=0.8):
    ax.axvline(0, color=C_ENC, lw=lw, ls='--')


def _ref_ticks(ax, D, what):
    """Reference points of notebook 22 (A-P) or the ring edges (radius) as small marks on the right edge."""
    if what == 'ap':
        try:
            ref = XD.regions(D)['ref_um']
        except Exception:  # noqa: BLE001  (no landmark file: no marks)
            return
        for k, um in ref.items():
            ax.annotate(str(k), xy=(1.0, um), xycoords=('axes fraction', 'data'), xytext=(3, 0),
                        textcoords='offset points', fontsize=6, va='center', color='0.3', annotation_clip=False)
            ax.plot([0.985, 1.0], [um, um], transform=ax.get_yaxis_transform(), color='0.3', lw=0.8, clip_on=False)
    elif what == 'rad':
        for r in (1, 2):
            ax.axhline(r, color='0.3', lw=0.5, ls=':')
    elif what == 'ang':
        ax.set_yticks([0, 90, 180, 270, 360])


def mean_sem(X, avg, min_worms: int):
    """Across-worm mean, s.e.m. and number of worms of X (W, ...), using the worms of ``avg`` (bool); NaN where
    fewer than ``min_worms`` have data."""
    X = np.asarray(X)[np.asarray(avg, bool)]
    n = np.isfinite(X).sum(0)
    m = _q(np.nanmean, X, axis=0) if len(X) else np.full(X.shape[1:], np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        s = _q(np.nanstd, X, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)) if len(X) > 1 else np.full(m.shape, np.nan)
    ok = n >= min_worms
    return np.where(ok, m, np.nan), np.where(ok, s, np.nan), n


def _grid(n, ncol):
    ncol = max(1, min(ncol, n))
    return int(np.ceil(n / ncol)), ncol


def _flag_note(fig, D, idx):
    fl = sorted({D['flag'][D['names'][i]] for i in idx if D['flag'].get(D['names'][i])})
    if fl:
        fig.text(0.005, 0.002, '* ' + ' / '.join(fl), fontsize=7, color='0.35', ha='left', va='bottom')


# ----------------------------------------------------------------------------- who, baseline
def fig_coverage(D: dict):
    """One bar per worm: the time it was recorded, on the clock of the encounter (t = 0). Orange = its quiet
    window (the reference of its signal). Worms recorded only briefly before the encounter cannot show an early
    activation: read every pre-encounter average against this picture."""
    cfg = D['cfg']
    plt = _plt(cfg)
    W = len(D['names'])
    if not W:
        return _empty(plt, 'no worm')
    fig, ax = plt.subplots(figsize=(cfg.style.width * 0.7, 0.26 * W + 1.2))
    for i in range(W):
        a, z = D['cover'][i]
        ax.barh(i, z - a, left=a, height=0.6, color=C_MEAN if D['avg'][i] else '0.7', alpha=0.55)
        w = D['win'][i]
        if np.isfinite(w['t0']):
            ax.barh(i, w['t1'] - w['t0'], left=w['t0'], height=0.6, color='#ff8c00')
    ax.set_yticks(range(W))
    ax.set_yticklabels([XD.label(D, i) for i in range(W)])
    ax.invert_yaxis()
    _enc(ax)
    ax.set_xlabel('time from encounter (s)')
    ax.set_title('Recorded time per worm (green: in the averages; orange: quiet window)', loc='left')
    _flag_note(fig, D, range(W))
    fig.tight_layout()
    return _save(fig, 'coverage', cfg)


def fig_baseline(D: dict, worms=None, t=None, ncol: int = 4):
    """Whole-head trace of every worm before the encounter. Grey = the product's ΔR/R0 (R0 = median of the whole
    pre-encounter period). Green = re-based to the quiet window (orange): the trace is ~0 inside the window by
    construction, and anything above 0 elsewhere is signal relative to the worm's quiet state. If a window sits
    on a dip or on an already active stretch, set it by hand with ``baseline.windows``."""
    cfg = D['cfg']
    plt = _plt(cfg)
    idx = _pick(D, worms)
    if not idx:
        return _empty(plt, 'no worm')
    nr, nc = _grid(len(idx), ncol)
    fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, 2.0 * nr + 0.4), squeeze=False)
    tt = D['t']
    for ax, i in zip(axs.flat, idx):
        lim = (D['cover'][i, 0], 60.0) if t is None else t
        s = _tsel(tt, lim)
        ax.plot(tt[s], D['g_raw'][i][s], color='0.6', lw=0.8, label='product ΔR/R0')
        ax.plot(tt[s], D['g'][i][s] * (D['amp'][i] if D.get('scaled') else 1.0), color=C_MEAN, lw=0.9,
                label='re-based')
        w = D['win'][i]
        if np.isfinite(w['t0']):
            ax.axvspan(w['t0'], w['t1'], color='#ff8c00', alpha=0.3, lw=0)
        ax.axhline(0, color='k', lw=0.4)
        _enc(ax)
        pre = D['g_raw'][i][s & (tt < 0)]
        if np.isfinite(pre).any():
            lo, hi = np.nanmin(pre), np.nanmax(pre)
            ax.set_ylim(lo - 0.35 * (hi - lo) - 0.05, hi + 0.8 * (hi - lo) + 0.05)
        ax.set_xlim(*lim)
        ax.set_title(f"{XD.label(D, i)}  ({w['how']})", fontsize=8, loc='left')
    for ax in axs.flat[len(idx):]:
        ax.set_axis_off()
    axs.flat[0].legend(fontsize=7, loc='upper left')
    fig.supxlabel('time from encounter (s)', fontsize=cfg.style.font)
    fig.supylabel('whole-head signal', fontsize=cfg.style.font)
    _flag_note(fig, D, idx)
    fig.tight_layout()
    return _save(fig, 'baseline', cfg)


# ----------------------------------------------------------------------------- kymographs
def fig_kymo(D: dict, worm: str, what: str = 'ap', t=None, vmax=None, scale=None):
    """One worm: its kymograph (time across, space down) under the trace of its spatial mean. Dashed line = the
    encounter; orange = the quiet window. Numbers on the right edge of an A-P kymograph = notebook 22's
    reference points."""
    cfg = D['cfg']
    plt = _plt(cfg)
    i = _pick(D, worm)[0]
    X, unit = _signal(D, what, [i], scale)
    y, ylab = _yaxis(D, what)
    tt = D['t']
    s = _tsel(tt, t if t is not None else (D['cover'][i, 0], min(D['cover'][i, 1], tt[-1])))
    K = X[0][s]
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(cfg.style.width * 0.75, 5.2), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 2.6]), constrained_layout=True)
    a0.plot(tt[s], _q(np.nanmean, K, axis=1), color=C_MEAN, lw=1)
    a0.axhline(0, color='k', lw=0.4)
    w = D['win'][i]
    if np.isfinite(w['t0']):
        a0.axvspan(w['t0'], w['t1'], color='#ff8c00', alpha=0.3, lw=0)
    _enc(a0)
    a0.set_ylabel(f'mean\n{unit}')
    a0.set_title(f'{XD.label(D, i)}: {TITLES[what]}', loc='left')
    v = _vmax(K, cfg, vmax)
    im = _kymo(a1, K, tt[s], y, _cm(cfg), v, _lo(cfg, v))
    _enc(a1)
    _ref_ticks(a1, D, what)
    a1.set_ylabel(ylab)
    a1.set_xlabel('time from encounter (s)')
    fig.colorbar(im, ax=a1, pad=0.03, shrink=0.9, label=unit)
    _flag_note(fig, D, [i])
    return _save(fig, f'kymo_{what}_{D["names"][i]}', cfg)


def fig_kymo_grid(D: dict, what: str = 'ap', worms=None, t=(-120.0, 240.0), vmax=None, scale=None,
                  sort: str | None = None, ncol: int = 4):
    """Every worm's kymograph on the common axes. ``vmax=None``: each panel has its own colour limit (worms
    differ several-fold in response size; the limit is printed in the title). A number = the same limit for all.
    ``sort``: None (worms.csv order) | 'amp' (largest response first) | 'pre' (longest pre-encounter first)."""
    cfg = D['cfg']
    plt = _plt(cfg)
    idx = _pick(D, worms)
    if what in ('ang', 'rad'):
        idx = [i for i in idx if D['has_ring'][i]]
    if not idx:
        return _empty(plt, 'no worm')
    if sort == 'amp':
        idx = sorted(idx, key=lambda i: -np.nan_to_num(D['amp'][i]))
    elif sort == 'pre':
        idx = sorted(idx, key=lambda i: D['cover'][i, 0])
    X, unit = _signal(D, what, idx, scale)
    y, ylab = _yaxis(D, what)
    tt = D['t']
    s = _tsel(tt, t)
    nr, nc = _grid(len(idx), ncol)
    fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, 2.1 * nr + 0.7), squeeze=False, sharex=True,
                            sharey=True, constrained_layout=True)
    im = None
    for ax, k in zip(axs.flat, range(len(idx))):
        K = X[k][s]
        v = _vmax(K, cfg, vmax)
        im = _kymo(ax, K, tt[s], y, _cm(cfg), v, _lo(cfg, v))
        _enc(ax)
        ax.set_title(XD.label(D, idx[k]) + ('' if vmax is not None else f'   {_rng(cfg, v)}'), fontsize=8, loc='left')
    for ax in axs.flat[len(idx):]:
        ax.set_axis_off()
    fig.supxlabel('time from encounter (s)', fontsize=cfg.style.font)
    fig.supylabel(ylab, fontsize=cfg.style.font)
    if vmax is not None and im is not None:
        fig.colorbar(im, ax=axs, shrink=0.5, pad=0.01, label=unit)
    else:
        fig.suptitle(f'{TITLES[what]}, every worm ({unit}; {_how(cfg)}; colour limit per panel)',
                     fontsize=cfg.style.font)
    _flag_note(fig, D, idx)
    return _save(fig, f'kymo_grid_{what}', cfg)


def fig_kymo_mean(D: dict, what: str = 'ap', worms=None, t=(-120.0, 240.0), vmax=None, scale=None):
    """Across-worm mean kymograph. Top: number of worms with data at each time (the mean of the far
    pre-encounter period rests on the few worms recorded that long; bins with fewer than ``time.min_worms`` worms
    are blank). Middle: the mean of the spatial mean, +- s.e.m. across worms. Bottom: the mean kymograph."""
    cfg = D['cfg']
    plt = _plt(cfg)
    idx = _pick(D, worms)
    X, unit = _signal(D, what, idx, scale)
    avg = D['avg'][idx] & (D['has_ring'][idx] if what in ('ang', 'rad') else True)
    if not avg.any():
        return _empty(plt, 'no worm to average')
    y, ylab = _yaxis(D, what)
    tt = D['t']
    s = _tsel(tt, t)
    m, _, n = mean_sem(X[:, s], avg, cfg.time.min_worms)
    gm, gs, gn = mean_sem(_q(np.nanmean, X[:, s], axis=2), avg, cfg.time.min_worms)
    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(cfg.style.width * 0.75, 6.4), sharex=True,
                                     gridspec_kw=dict(height_ratios=[0.5, 1, 2.6]), constrained_layout=True)
    a0.fill_between(tt[s], gn, step='mid', color='0.75')
    a0.axhline(cfg.time.min_worms, color='k', lw=0.5, ls=':')
    a0.set_ylabel('worms')
    a0.set_ylim(0, int(avg.sum()) + 0.5)
    a0.set_title(f'{TITLES[what]}: mean of {int(avg.sum())} worms', loc='left')
    a1.fill_between(tt[s], gm - gs, gm + gs, color=C_MEAN, alpha=0.25, lw=0)
    a1.plot(tt[s], gm, color=C_MEAN, lw=1.2)
    a1.axhline(0, color='k', lw=0.4)
    a1.set_ylabel(f'mean ± s.e.m.\n{unit}')
    v = _vmax(m, cfg, vmax)
    im = _kymo(a2, m, tt[s], y, _cm(cfg), v, _lo(cfg, v))
    _ref_ticks(a2, D, what)
    for a in (a0, a1, a2):
        _enc(a)
    a2.set_ylabel(ylab)
    a2.set_xlabel('time from encounter (s)')
    fig.colorbar(im, ax=a2, pad=0.03, shrink=0.9, label=unit)
    return _save(fig, f'kymo_mean_{what}', cfg)


def fig_traces(D: dict, what: str = 'zones', worms=None, t=(-120.0, 240.0), scale=None, show_worms: bool = True,
               sharey: bool = True):
    """Time series: one panel per series (zone, sector, A-P region, or the whole head). Thin grey = every worm;
    green = mean +- s.e.m. over the worms of the averages, drawn where at least ``time.min_worms`` have data."""
    cfg = D['cfg']
    plt = _plt(cfg)
    idx = _pick(D, worms)
    X, unit = _signal(D, what, idx, scale)
    if what == 'g':
        X, names = X[..., None], ['whole head']
    elif what == 'regions':
        names = [f"points {r['label']}\n{r['lo_um']:.0f}-{r['hi_um']:.0f} µm" for r in XD.regions(D)['regions']]
    else:
        names = list(D[{'zones': 'zone_names', 'sect': 'sect_names'}[what]])
    avg = D['avg'][idx] & (D['has_ring'][idx] if what in ('zones', 'sect') else True)
    S = X.shape[-1]
    if not S or not len(idx):
        return _empty(plt, 'nothing to draw')
    tt = D['t']
    s = _tsel(tt, t)
    nr, nc = _grid(S, 4 if S > 4 else S)
    fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, 2.6 * nr + 0.5), squeeze=False, sharex=True,
                            sharey=sharey)
    for k, ax in enumerate(axs.flat[:S]):
        if show_worms:
            for j in range(len(idx)):
                ax.plot(tt[s], X[j][s, k], color=C_WORM, lw=0.5, alpha=0.6)
        m, se, n = mean_sem(X[:, s, k], avg, cfg.time.min_worms)
        ax.fill_between(tt[s], m - se, m + se, color=C_MEAN, alpha=0.3, lw=0)
        ax.plot(tt[s], m, color=C_MEAN, lw=1.6)
        ax.axhline(0, color='k', lw=0.4)
        _enc(ax)
        ax.set_title(names[k], fontsize=9, loc='left')
    for ax in axs.flat[S:]:
        ax.set_axis_off()
    fig.supxlabel('time from encounter (s)', fontsize=cfg.style.font)
    fig.supylabel(unit, fontsize=cfg.style.font)
    fig.suptitle(f'{TITLES[what]}: every worm (grey) and mean ± s.e.m. of {int(avg.sum())} worms (green)',
                 fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, f'traces_{what}', cfg)

import numpy as np


def fig_traces_1axis(
    D: dict,
    what: str = "zones",
    worms=None,
    t=(-120.0, 240.0),
    scale=None,
    show_worms: bool = False,
    sharey: bool = True,
    cmap: str = "turbo",
    figwidth=6,
    figheight=6
):
    """Time series: all series (zone, sector, A-P region, or whole head) on one axis.
    Colored lines = mean +- s.e.m. over the worms of the averages, drawn where at least
    ``time.min_worms`` have data. Individual worm traces are omitted on the combined axis."""
    cfg = D["cfg"]
    plt = _plt(cfg)
    idx = _pick(D, worms)
    X, unit = _signal(D, what, idx, scale)
    if what == "g":
        X, names = X[..., None], ["whole head"]
    elif what == "regions":
        names = [
            f"points {r['label']} {r['lo_um']:.0f}-{r['hi_um']:.0f} µm"
            for r in XD.regions(D)["regions"]
        ]
    else:
        names = list(D[{"zones": "zone_names", "sect": "sect_names"}[what]])
    avg = D["avg"][idx] & (D["has_ring"][idx] if what in ("zones", "sect") else True)
    S = X.shape[-1]
    if not S or not len(idx):
        return _empty(plt, "nothing to draw")

    tt = D["t"]
    s = _tsel(tt, t)
    colors = plt.get_cmap(cmap)(np.linspace(0.08, 0.92, S) if S > 1 else [0.5])

    fig, ax = plt.subplots(figsize=(figwidth, figheight))
    for k in range(S):
        m, se, n = mean_sem(X[:, s, k], avg, cfg.time.min_worms)
        c = colors[k]
        m = m - np.nanmean(m[0:10])
        ax.fill_between(tt[s], m - se, m + se, color=c, alpha=0.22, lw=0)
        ax.plot(tt[s], m, color=c, lw=1.6, label=names[k])

    ax.axhline(0, color="k", lw=0.4)
    _enc(ax)
    ax.set_xlabel("time from encounter (s)", fontsize=cfg.style.font)
    ax.set_ylabel(unit, fontsize=cfg.style.font)
    ax.legend(frameon=False, fontsize=8, ncol=min(S, 4))
    fig.suptitle(
        f"{TITLES[what]}: mean ± s.e.m. of {int(avg.sum())} worms",
        fontsize=cfg.style.font,
    )
    fig.tight_layout()
    return _save(fig, f"traces_{what}", cfg)


# ----------------------------------------------------------------------------- maps in time windows
WINDOWS = ((-90.0, -60.0), (-30.0, -10.0), (-10.0, 0.0), (0.0, 30.0), (30.0, 120.0))


def window_means(D: dict, what: str, windows=WINDOWS, idx=None, scale=None) -> tuple:
    """(maps (W, n_windows, ...), unit): each worm's time mean of ``D[what]`` in each window (s from the
    encounter); NaN where the worm has less than half of the window."""
    idx = list(range(len(D['names']))) if idx is None else idx
    X, unit = _signal(D, what, idx, scale)
    tt = D['t']
    out = []
    for a, z in windows:
        s = (tt >= a) & (tt < z)
        seg = X[:, s]
        m = _q(np.nanmean, seg, axis=1)
        out.append(np.where(np.isfinite(seg).mean(1) >= 0.5, m, np.nan))
    return np.stack(out, axis=1), unit


def _draw_map(ax, M, D, what, cmap, vmin, vmax):
    """One 2-D map of ``what`` in its natural layout. Returns the image / mesh."""
    if what == 'apdv':
        x, y = D['x_um'], D['y_um']
        im = ax.imshow(M, aspect='equal', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest',
                       extent=(x[0] - 0.54, x[-1] + 0.54, y[-1] + 0.54, y[0] - 0.54))
    elif what == 'sec':
        ml, dv = D['ml_um'], D['dv_um']
        im = ax.imshow(np.asarray(M).T, aspect='equal', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest',
                       extent=(ml[0] - 0.54, ml[-1] + 0.54, dv[-1] + 0.54, dv[0] - 0.54))
        ring = D.get('ref_ring')
        if ring is not None:
            for e in ('in', 'out'):
                ax.plot(*ring.curve(e), color='k', lw=0.6, alpha=0.7)
    elif what == 'polar':                                   # ax is a polar axis
        th, rho = D['theta'], D['rho']
        te = np.linspace(0, 2 * np.pi, len(th) + 1)
        re = np.linspace(0, rho[-1] + (rho[1] - rho[0]) / 2, len(rho) + 1)
        im = ax.pcolormesh(te, re, np.asarray(M).T, cmap=cmap, vmin=vmin, vmax=vmax, shading='flat')
        for r in (1, 2):
            ax.plot(np.linspace(0, 2 * np.pi, 100), np.full(100, r), color='k', lw=0.6, alpha=0.7)
        ax.set_theta_direction(-1)                          # 90 deg (= +D-V row = "bottom") points down
        ax.set_yticks([])
        ax.set_xticks(np.radians([0, 90, 180, 270]))
        ax.set_xticklabels(['right', 'bottom', 'left', 'top'], fontsize=6)
        ax.tick_params(pad=-3)
        ax.grid(False)
    else:
        raise ValueError(f'no map layout for {what!r}')
    return im


def _map_axes(plt, nr, nc, what, cfg, panel=None):
    w, h = panel or {'apdv': (3.6, 1.6), 'sec': (2.0, 2.8), 'polar': (2.3, 2.3)}[what]
    w = min(w, cfg.style.width / nc)
    kw = dict(subplot_kw=dict(projection='polar')) if what == 'polar' else {}
    return plt.subplots(nr, nc, figsize=(w * nc + 0.9, h * nr + 0.7), squeeze=False, constrained_layout=True, **kw)


def _map_labels(axs, what):
    if what == 'apdv':
        for a in axs[-1]:
            a.set_xlabel('A-P (µm)')
        for a in axs[:, 0]:
            a.set_ylabel('D-V (µm)')
    elif what == 'sec':
        for a in axs[-1]:
            a.set_xlabel('M-L, depth (µm)')
        for a in axs[:, 0]:
            a.set_ylabel('D-V (µm)')


def _limits(Wm, windows, cfg, vmax):
    """One colour limit per window: the windows before the encounter share one, those after it another (the
    response after the encounter is several times larger and would wash out everything before it). A number
    ``vmax`` = that limit everywhere."""
    pre = np.array([z <= 0 for _, z in windows])
    out = np.zeros(len(windows))
    for grp in (pre, ~pre):
        if grp.any():
            out[grp] = _vmax(np.asarray(Wm)[grp], cfg, vmax)
    return out


def fig_windows(D: dict, what: str = 'apdv', windows=WINDOWS, worms=None, vmax=None, scale=None):
    """Across-worm mean map in each time window (top) and the number of worms behind every pixel (bottom).
    The windows before the encounter share one colour limit and those after it another (printed above each
    panel), unless ``vmax`` is given.
    'apdv': worm001's A-P axis across, D-V down. 'sec': the nerve-ring section, depth across, D-V down, black =
    worm001's ring. 'polar': the ring unrolled and drawn as a disc (inner circle = inner edge, outer circle =
    outer edge of the ring). A pixel needs ``time.min_worms`` worms."""
    cfg = D['cfg']
    plt = _plt(cfg)
    idx = _pick(D, worms)
    Wm, unit = window_means(D, what, windows, idx, scale)
    avg = D['avg'][idx] & (D['has_ring'][idx] if what in ('sec', 'polar') else True)
    if not avg.any():
        return _empty(plt, 'no worm to average')
    m, _, n = mean_sem(Wm, avg, cfg.time.min_worms)
    v = _limits(m, windows, cfg, vmax)
    fig, axs = _map_axes(plt, 2, len(windows), what, cfg)
    for k, (a, z) in enumerate(windows):
        _draw_map(axs[0, k], m[k], D, what, _cm(cfg), _lo(cfg, v[k]), v[k])
        axs[0, k].set_title(f'{a:g} to {z:g} s\ncolour {_rng(cfg, v[k])}', fontsize=9)
        nim = _draw_map(axs[1, k], np.where(n[k] > 0, n[k], np.nan), D, what, 'Greys', 0, int(avg.sum()))
    _map_labels(axs, what)
    fig.colorbar(nim, ax=axs[1], shrink=0.85, pad=0.01, label='worms')
    fig.suptitle(f'{TITLES[what]}: mean of {int(avg.sum())} worms in time windows (s from the encounter); '
                 f'{unit}; {_how(cfg)}', fontsize=cfg.style.font)
    return _save(fig, f'windows_{what}', cfg)


def fig_windows_grid(D: dict, what: str = 'apdv', windows=WINDOWS, worms=None, vmax=None, scale=None):
    """The same windows for every worm (one row per worm). Per row, the windows before the encounter share one
    colour limit and those after it another (both printed at the left: before | after), unless ``vmax`` is given.
    Blank = the worm was not recorded in that window."""
    cfg = D['cfg']
    plt = _plt(cfg)
    idx = _pick(D, worms)
    if what in ('sec', 'polar'):
        idx = [i for i in idx if D['has_ring'][i]]
    if not idx:
        return _empty(plt, 'no worm')
    Wm, unit = window_means(D, what, windows, idx, scale)
    panel = {'apdv': (3.0, 1.15), 'sec': (1.2, 1.45), 'polar': (1.4, 1.4)}[what]
    fig, axs = _map_axes(plt, len(idx), len(windows), what, cfg, panel)
    for r, i in enumerate(idx):
        v = _limits(Wm[r], windows, cfg, vmax)
        for k, (a, z) in enumerate(windows):
            ax = axs[r, k]
            _draw_map(ax, Wm[r, k], D, what, _cm(cfg), _lo(cfg, v[k]), v[k])
            if r == 0:
                ax.set_title(f'{a:g} to {z:g} s', fontsize=9)
            if what != 'polar':
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.set_xticklabels([])
        axs[r, 0].annotate(f'{XD.label(D, i)}\n{_rng(cfg, v[0])} | {_rng(cfg, v[-1])}', xy=(-0.08, 0.5), xycoords='axes fraction', ha='right',
                           va='center', fontsize=7)
    fig.suptitle(f'{TITLES[what]}, every worm, in time windows ({unit}; {_how(cfg)})', fontsize=cfg.style.font)
    _flag_note(fig, D, idx)
    return _save(fig, f'windows_grid_{what}', cfg)


# ----------------------------------------------------------------------------- latency
def demo_traces(cfg: Config, seed: int = 0) -> dict:
    """Made-up traces with a known answer, on the notebook's time step: a step at the encounter, a slow ramp that
    starts 40 s before it, a step 90 s before it followed by a second step at the encounter, and no response."""
    rng = np.random.default_rng(seed)
    t = 0.53 * np.arange(-340, 230)

    def sig(x, tau=2.0):
        return 1.0 / (1.0 + np.exp(-x / tau))
    clean = {'step at the encounter': sig(t - 4.0),
             'ramp from -40 s': np.clip((t + 40.0) / 50.0, 0, 1),
             'early step (-90 s) + step': 0.35 * sig(t + 90.0) + 0.65 * sig(t - 4.0),
             'no response': np.zeros_like(t)}
    truth = {'step at the encounter': dict(t50=4.0, t_on=4.0 - 2.0 * np.log(9), pre=0.0),
             'ramp from -40 s': dict(t50=-15.0, t_on=-35.0, pre=0.7),
             'early step (-90 s) + step': dict(t50=1.6, t_on=-92.0, pre=0.38),
             'no response': dict(t50=np.nan, t_on=np.nan, pre=np.nan)}
    noise = rng.normal(0, 0.06, (len(clean), len(t)))
    k = np.ones(5) / 5
    noise = np.array([np.convolve(n, k, mode='same') for n in noise]) * 2.0
    names = list(clean)
    X = np.stack([clean[n] for n in names], axis=1) + noise.T
    return {'t': t, 'X': X, 'clean': np.stack([clean[n] for n in names], axis=1), 'names': names, 'truth': truth}


def fig_latency_demo(cfg: Config | None = None, seed: int = 0):
    """The timing method on made-up traces whose answer is known (grey = the clean trace, green = with noise).
    Purple line = main rise t50; black triangle = first active (first time above the dotted "active" level for
    ``hold_s``); blue bar = level at the encounter. The early-step trace shows why two times are needed: its main
    rise is at the encounter, but it is first active 90 s earlier."""
    cfg = cfg or Config()
    plt = _plt(cfg)
    d = demo_traces(cfg, seed)
    r = LT.times(d['X'], d['t'], cfg)
    n = len(d['names'])
    fig, axs = plt.subplots(1, n, figsize=(cfg.style.width, 2.9), sharey=True)
    for k, ax in enumerate(axs):
        ax.plot(d['t'], d['clean'][:, k], color='0.6', lw=1)
        ax.plot(d['t'], d['X'][:, k], color=C_MEAN, lw=0.7)
        _marks(ax, {q: r[q][k] for q in LT.KEYS}, cfg)
        _enc(ax)
        tr = d['truth'][d['names'][k]]
        txt = (f"t50 {r['t50'][k]:.1f} s (true {tr['t50']:.1f})\nfirst active {r['t_on'][k]:.0f} s (true about "
               f"{tr['t_on']:.0f})\nlevel at encounter {r['pre_ratio'][k]:.2f} of response (true {tr['pre']:.2f})"
               if r['responds'][k] else 'does not respond')
        ax.set_title(f"{d['names'][k]}\n{txt}", fontsize=8, loc='left')
        ax.set_xlabel('time from encounter (s)')
    axs[0].set_ylabel('signal')
    fig.tight_layout()
    return _save(fig, 'latency_demo', cfg)


def _marks(ax, r: dict, cfg, y0=None):
    """Draw one trace's detected quantities on its axis."""
    if not bool(r['responds']):
        return
    ax.axhline(r['level'], color='k', lw=0.6, ls=':')
    if np.isfinite(r['t50']):
        ax.axvline(r['t50'], color='#7b3294', lw=1.0)
    if np.isfinite(r['t_on']):
        ax.plot([r['t_on']], [r['level']], marker='v', color='k', ms=6, zorder=5)
    a, z = cfg.latency.pre_s
    if np.isfinite(r['a_pre']):
        ax.plot([a, z], [r['a_pre']] * 2, color='#2166ac', lw=2.5, solid_capstyle='butt')


def core(D: dict, frac: float = 0.5) -> dict:
    """The "core" trace of every worm: the mean of its A-P kymograph over the columns where the across-worm mean
    response (0 to ``latency.post_s[1]`` s) is at least ``frac`` of its maximum. Returns {'X' (W, Tg), 'cols'
    (166,) bool, 'lo_um', 'hi_um'}. One fixed place for all worms, chosen from the average, so that worms can be
    compared without picking each worm's own best pixels."""
    cfg = D['cfg']
    tt = D['t']
    post = (tt >= cfg.latency.post_s[0]) & (tt <= cfg.latency.post_s[1])
    prof = _q(np.nanmean, _q(np.nanmean, D['ap'][D['avg']][:, post], axis=1), axis=0)
    if not np.isfinite(prof).any():
        cols = np.isfinite(prof)
    else:
        cols = np.nan_to_num(prof, nan=-np.inf) >= frac * np.nanmax(prof)
    x = D['x_um']
    X = _q(np.nanmean, D['ap'][:, :, cols], axis=2) if cols.any() else np.full(D['ap'].shape[:2], np.nan)
    return {'X': X, 'cols': cols, 'lo_um': float(x[cols].min()) if cols.any() else np.nan,
            'hi_um': float(x[cols].max()) if cols.any() else np.nan}


def onset_table(D: dict, trace: str = 'core'):
    """Per worm, the timing of one trace ('core' = ``core(D)``, 'g' = whole head): every quantity of
    ``latency.KEYS`` plus the recorded time before the encounter. A DataFrame indexed by worm."""
    import pandas as pd
    X = core(D)['X'] if trace == 'core' else D['g']
    M = LT.maps(X[..., None], D)
    df = pd.DataFrame({k: M[k][:, 0] for k in LT.KEYS}, index=pd.Index(D['names'], name='worm'))
    df.insert(0, 'recorded_before_s', -D['cover'][:, 0])
    df.insert(1, 'flag', [D['flag'][w] for w in D['names']])
    return df


def fig_onset_gallery(D: dict, worms=None, trace: str = 'core', t_after: float = 60.0, ncol: int = 4):
    """Every worm's whole pre-encounter period for one trace (default the "core": the A-P band that responds most
    on average), smoothed as the timing analysis sees it. Marks as in the demo: purple = main rise t50, black
    triangle on the dotted "active" level = first active, blue bar = level at the encounter. The y axis is cut at
    the top of the response to keep the pre-encounter part readable."""
    cfg = D['cfg']
    plt = _plt(cfg)
    idx = _pick(D, worms)
    if not idx:
        return _empty(plt, 'no worm')
    c = core(D)
    X = c['X'] if trace == 'core' else D['g']
    M = LT.maps(X[..., None], D)
    tt = D['t']
    dt = D['dt']
    nr, nc = _grid(len(idx), ncol)
    fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, 2.1 * nr + 0.6), squeeze=False)
    for ax, i in zip(axs.flat, idx):
        s = _tsel(tt, (D['cover'][i, 0], t_after))
        ys = B.smooth(X[i], int(round(cfg.latency.smooth_s / dt)) if cfg.latency.smooth_s else 1)
        ax.plot(tt[s], X[i][s], color='0.7', lw=0.5)
        ax.plot(tt[s], ys[s], color=C_MEAN, lw=1.0)
        ax.axhline(0, color='k', lw=0.4)
        _enc(ax)
        r = {k: M[k][i, 0] for k in LT.KEYS}
        _marks(ax, r, cfg)
        amp = r['amp'] if np.isfinite(r['amp']) else np.nanmax(ys[s])
        lo = np.nanmin(ys[s & (tt < 0)]) if np.isfinite(ys[s & (tt < 0)]).any() else 0.0
        ax.set_ylim(min(lo, 0) - 0.08 * abs(amp), 1.15 * amp if amp > 0 else None)
        ax.set_xlim(D['cover'][i, 0], t_after)
        note = (f"first active {r['t_on']:.0f} s, t50 {r['t50']:.1f} s, at enc. {r['pre_ratio']:.2f}"
                if r['responds'] else 'does not respond')
        ax.set_title(f'{XD.label(D, i)}: {note}', fontsize=7.5, loc='left')
    for ax in axs.flat[len(idx):]:
        ax.set_axis_off()
    where = f"A-P {c['lo_um']:.0f}-{c['hi_um']:.0f} µm" if trace == 'core' else 'whole head'
    fig.supxlabel('time from encounter (s)', fontsize=cfg.style.font)
    fig.supylabel(_unit(D), fontsize=cfg.style.font)
    fig.suptitle(f'Pre-encounter period of every worm, {where}', fontsize=cfg.style.font)
    _flag_note(fig, D, idx)
    fig.tight_layout()
    return _save(fig, f'onset_gallery_{trace}', cfg)


def fig_onset_summary(D: dict, trace: str = 'core'):
    """One dot per worm for the trace of ``fig_onset_gallery``. Left: first-active time against the recorded time
    before the encounter (dots on the diagonal would mean "active as far back as we can see"; worms above the
    dashed zero line are first active only after the encounter). Middle: level at the encounter as a fraction of
    the response, against first-active time. Right: main-rise t50 against rise time (steps at the bottom, ramps
    higher)."""
    cfg = D['cfg']
    plt = _plt(cfg)
    df = onset_table(D, trace)
    ok = df['responds'].to_numpy(bool)
    if not ok.any():
        return _empty(plt, 'no responding worm')
    fig, axs = plt.subplots(1, 3, figsize=(cfg.style.width, 3.6))
    col = [C_MEAN if a else '0.6' for a in D['avg']]

    def dots(ax, x, y):
        ax.scatter(x[ok], y[ok], c=[c for c, o in zip(col, ok) if o], s=28, zorder=3)
        for w, a, b, o in zip(df.index, x, y, ok):
            if o and np.isfinite(a) and np.isfinite(b):
                ax.annotate(w.replace('worm', ''), (a, b), xytext=(3, 3), textcoords='offset points', fontsize=6)
    a = axs[0]
    dots(a, -df['recorded_before_s'].to_numpy(), df['t_on'].to_numpy())
    lim = -float(np.nanmax(df['recorded_before_s']))
    a.plot([lim, 0], [lim, 0], color='0.6', lw=0.8)
    a.axhline(0, color='k', lw=0.6, ls='--')
    a.set_xlabel('start of the recording (s from encounter)')
    a.set_ylabel('first active (s from encounter)')
    a = axs[1]
    dots(a, df['t_on'].to_numpy(), df['pre_ratio'].to_numpy())
    a.axvline(0, color='k', lw=0.6, ls='--')
    a.axhline(0, color='k', lw=0.4)
    a.set_xlabel('first active (s from encounter)')
    a.set_ylabel('level at encounter / response size')
    a = axs[2]
    dots(a, df['t50'].to_numpy(), df['rise'].to_numpy())
    a.axvline(0, color='k', lw=0.6, ls='--')
    a.set_xlabel('main rise t50 (s from encounter)')
    a.set_ylabel('rise time t90 - t10 (s)')
    fig.suptitle(f"How each worm's {'core' if trace == 'core' else 'whole-head'} trace turns on "
                 f'({int(ok.sum())} of {len(ok)} worms respond)', fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, f'onset_summary_{trace}', cfg)


def fig_latency_check(D: dict, A: dict, worms=None, t=(-120.0, 60.0), ncol: int = 4):
    """Check of the timing on the real kymographs (A of 'ap', 'ang' or 'rad'): every worm's kymograph with, per
    row of pixels, its first-active time (black) and its main-rise t50 (purple). Rows without dots do not
    respond. Dots should sit on the edges you see by eye."""
    cfg = D['cfg']
    plt = _plt(cfg)
    what = A['what']
    if what not in KYMO_Y:
        raise ValueError("fig_latency_check draws 1-D signals: run latency on 'ap', 'ang' or 'rad'")
    idx = _pick(D, worms)
    if what in ('ang', 'rad'):
        idx = [i for i in idx if D['has_ring'][i]]
    if not idx:
        return _empty(plt, 'no worm')
    y = A['axes'][0][0]
    tt = D['t']
    s = _tsel(tt, t)
    nr, nc = _grid(len(idx), ncol)
    fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, 2.1 * nr + 0.7), squeeze=False, sharex=True,
                            sharey=True, constrained_layout=True)
    for ax, i in zip(axs.flat, idx):
        K = A['X'][i][s]
        v = _vmax(K, cfg)
        _kymo(ax, K, tt[s], y, _cm(cfg), v, _lo(cfg, v))
        ax.plot(A['M']['t_on'][i], y, '.', color='white', ms=3)
        ax.plot(A['M']['t50'][i], y, '.', color='cyan', ms=3)
        _enc(ax)
        ax.set_xlim(*t)
        ax.set_title(f"{XD.label(D, i)}   {int(A['M']['responds'][i].sum())}/{len(y)} respond", fontsize=8,
                     loc='left')
    for ax in axs.flat[len(idx):]:
        ax.set_axis_off()
    fig.supxlabel('time from encounter (s)', fontsize=cfg.style.font)
    fig.supylabel(KYMO_Y[what][1], fontsize=cfg.style.font)
    fig.suptitle('Detected times on every kymograph: black = first active, purple = main rise t50',
                 fontsize=cfg.style.font)
    _flag_note(fig, D, idx)
    return _save(fig, f'latency_check_{what}', cfg)


def fig_latency_profiles(D: dict, A: dict, t_lim=(-60.0, 40.0)):
    """Pooled timing along one spatial axis (A of 'ap', 'ang' or 'rad'). Grey dots = single worms; line = across
    worms (median for times, mean for levels), drawn where at least ``time.min_worms`` worms contribute.

    Top row, WHEN: main-rise t50; first-active time; rise time.
    Bottom row, WHERE BEFORE THE ENCOUNTER (none of these depends on when a worm activates): level at the
    encounter; fraction of the pre-encounter time spent active; fraction of worms active before the encounter."""
    cfg = D['cfg']
    plt = _plt(cfg)
    if len(A['axes']) != 1:
        raise ValueError("fig_latency_profiles draws 1-D signals: run latency on 'ap', 'ang' or 'rad'")
    x, xlab = A['axes'][0]
    M, P = A['M'], A['P']
    sel = np.asarray(D['avg'], bool)
    fig, axs = plt.subplots(2, 3, figsize=(cfg.style.width, 6.2), sharex=True)
    for ax, k in zip(axs.flat, ('t50', 't_on', 'rise', 'a_pre', 'occ', 'frac_pre')):
        if k in M:
            for i in np.flatnonzero(sel):
                ax.plot(x, M[k][i], '.', color=C_WORM, ms=2.5, alpha=0.7)
        ax.plot(x, P[k], color=C_MEAN, lw=1.8)
        if k in ('t50', 't_on'):
            ax.axhline(0, color='k', lw=0.6, ls='--')
            ax.set_ylim(*t_lim)
        elif k == 'frac_pre':
            ax.plot(x, P['frac_resp'], color='0.5', lw=1, ls=':', label='respond at all')
            ax.set_ylim(0, 1.02)
            ax.legend(fontsize=7)
        else:
            ax.axhline(0, color='k', lw=0.4)
        if k == 'rise':
            ax.set_ylim(0, None)
        ax.set_title(LAT_LABEL[k], fontsize=9, loc='left')
    for a in axs[-1]:
        a.set_xlabel(xlab.split('\n')[0])
    fig.suptitle(f"{TITLES[A['what']]}: timing across {int(sel.sum())} worms", fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, f"latency_profiles_{A['what']}", cfg)


def _lat_style(k, cfg, t_lim):
    if k in ('t50', 't_on'):                              # times: 0 (the encounter) in the middle of the map
        T = float(np.max(np.abs(t_lim)))
        return cfg.style.cmap_time, -T, T
    if k in ('frac_resp', 'frac_pre', 'frac_on'):
        return cfg.style.cmap_frac, 0.0, 1.0
    if k in ('rise',):
        return cfg.style.cmap_seq, 0.0, None
    if k == 'occ':
        return cfg.style.cmap_frac, 0.0, None
    return _cm(cfg), None, None                           # a_pre, pre_ratio, amp: like the signal


def _lat_D(D, A):
    """A copy of the bundle's axes at the latency binning, for ``_draw_map``."""
    what = A['what']
    d = dict(D)
    if what == 'apdv':
        d['y_um'], d['x_um'] = A['axes'][0][0], A['axes'][1][0]
    elif what == 'sec':
        d['ml_um'], d['dv_um'] = A['axes'][0][0], A['axes'][1][0]
    return d


def _draw_lat(ax, Z, D, A, k, cfg, t_lim, vmax=None):
    cmap, lo, hi = _lat_style(k, cfg, t_lim)
    if lo is None:
        v = _vmax(Z, cfg, vmax)
        lo, hi = _lo(cfg, v), v
    elif hi is None:
        hi = _vmax(Z, cfg, vmax)
    d = _lat_D(D, A)
    what = A['what']
    if what == 'apdv':                                    # binned pixels are bigger than 1.08 µm: own extent
        y, x = d['y_um'], d['x_um']
        dy, dx = (y[1] - y[0]) / 2, (x[1] - x[0]) / 2
        return ax.imshow(Z, aspect='equal', cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest',
                         extent=(x[0] - dx, x[-1] + dx, y[-1] + dy, y[0] - dy))
    if what == 'sec':
        ml, dv = d['ml_um'], d['dv_um']
        dm, dd = (ml[1] - ml[0]) / 2, (dv[1] - dv[0]) / 2
        im = ax.imshow(np.asarray(Z).T, aspect='equal', cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest',
                       extent=(ml[0] - dm, ml[-1] + dm, dv[-1] + dd, dv[0] - dd))
        if D.get('ref_ring') is not None:
            for e in ('in', 'out'):
                ax.plot(*D['ref_ring'].curve(e), color='w', lw=0.9)
                ax.plot(*D['ref_ring'].curve(e), color='k', lw=0.4)
        return im
    return _draw_map(ax, Z, d, what, cmap, lo, hi)


def fig_latency_maps(D: dict, A: dict, keys=('t50', 't_on', 'frac_resp', 'a_pre', 'occ', 'frac_pre'),
                     t_lim=(-30.0, 30.0)):
    """Pooled timing as 2-D maps (A of 'apdv', 'sec' or 'polar'); one panel per quantity, blank where fewer than
    ``time.min_worms`` worms contribute. Times in s from the encounter on a two-sided colour map with the
    encounter in the middle (blue = before, white = at, red = after; limits = the larger of ``t_lim``); levels
    like the signal; fractions bright = many worms."""
    cfg = D['cfg']
    plt = _plt(cfg)
    what = A['what']
    if what not in ('apdv', 'sec', 'polar'):
        raise ValueError("fig_latency_maps draws 2-D signals: run latency on 'apdv', 'sec' or 'polar'")
    nc = 3 if what != 'apdv' else 2
    nr = int(np.ceil(len(keys) / nc))
    panel = {'apdv': (5.6, 2.3), 'sec': (2.6, 3.4), 'polar': (2.9, 2.9)}[what]
    fig, axs = _map_axes(plt, nr, nc, what, cfg, panel)
    for ax, k in zip(axs.flat, keys):
        im = _draw_lat(ax, A['P'][k], D, A, k, cfg, t_lim)
        ax.set_title(LAT_LABEL[k], fontsize=8.5)
        fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    for ax in axs.flat[len(keys):]:
        ax.set_axis_off()
    _map_labels(axs, what)
    fig.suptitle(f"{TITLES[what]}: timing across {A['P']['n_worms']} worms", fontsize=cfg.style.font)
    return _save(fig, f'latency_maps_{what}', cfg)


def fig_latency_worms(D: dict, A: dict, key: str = 't50', worms=None, t_lim=(-30.0, 30.0), ncol: int = 4,
                      vmax=None):
    """One timing quantity for every worm (any A). 1-D signals: one line per worm in small panels; 2-D signals:
    one map per worm. Pixels that do not respond are blank for times."""
    cfg = D['cfg']
    plt = _plt(cfg)
    what = A['what']
    idx = _pick(D, worms)
    if what in ('sec', 'polar', 'ang', 'rad'):
        idx = [i for i in idx if D['has_ring'][i]]
    if not idx:
        return _empty(plt, 'no worm')
    Z = np.asarray(A['M'][key], float)
    nr, nc = _grid(len(idx), ncol)
    if len(A['axes']) == 1:
        x, xlab = A['axes'][0]
        fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, 1.9 * nr + 0.6), squeeze=False, sharex=True,
                                sharey=True)
        for ax, i in zip(axs.flat, idx):
            ax.plot(x, Z[i], '.-', color=C_MEAN, ms=3, lw=0.6)
            if key in ('t50', 't_on'):
                ax.axhline(0, color='k', lw=0.6, ls='--')
                ax.set_ylim(*t_lim)
            ax.set_title(XD.label(D, i), fontsize=8, loc='left')
        fig.supxlabel(xlab.split('\n')[0], fontsize=cfg.style.font)
        fig.supylabel(LAT_LABEL.get(key, key), fontsize=cfg.style.font)
        fig.tight_layout()
    else:
        panel = {'apdv': (3.6, 1.5), 'sec': (1.7, 2.2), 'polar': (2.0, 2.0)}[what]
        fig, axs = _map_axes(plt, nr, nc, what, cfg, panel)
        im = None
        for ax, i in zip(axs.flat, idx):
            im = _draw_lat(ax, Z[i], D, A, key, cfg, t_lim, vmax)
            ax.set_title(XD.label(D, i), fontsize=8)
            if what != 'polar':
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.set_xticklabels([])
        if im is not None and (key in ('t50', 't_on') or vmax is not None):
            fig.colorbar(im, ax=axs, shrink=0.5, pad=0.01, label=LAT_LABEL.get(key, key))
        fig.suptitle(f'{TITLES[what]}: {LAT_LABEL.get(key, key)}, every worm', fontsize=cfg.style.font)
    for ax in axs.flat[len(idx):]:
        ax.set_axis_off()
    _flag_note(fig, D, idx)
    return _save(fig, f'latency_worms_{what}_{key}', cfg)


# ----------------------------------------------------------------------------- averaging despite different timing
def fig_realigned(D: dict, shift, what: str = 'ap', span=(-60.0, 30.0), before: float = -10.0, vmax=None,
                  scale='worm_amp', label: str = "each worm's own first-active time"):
    """The same worms averaged on two clocks. Left: time from the encounter. Right: time from ``shift`` (one time
    per worm, s from the encounter; e.g. the first-active time of its core trace), so that worms that activate at
    different moments line up. Only worms whose ``shift`` is earlier than ``before`` (s from the encounter; default
    -10: the worms that are active before the encounter) enter, the same worms in both panels; their names are in
    the title. Each worm is divided by its own response size by default, so that one bright worm does not make
    the average, and the colour limit is set by the right panel before its time zero + 20 s, i.e. by the early
    activation and not by the much larger response at the encounter. Top strips: worms per time."""
    cfg = D['cfg']
    plt = _plt(cfg)
    shift = np.asarray(shift, float)
    with np.errstate(invalid='ignore'):
        avg = D['avg'] & np.isfinite(shift) & (shift < before) & (D['has_ring'] if what in ('ang', 'rad') else True)
    if avg.sum() < cfg.time.min_worms:
        return _empty(plt, f'only {int(avg.sum())} worm(s) with a time earlier than {before:g} s to align on '
                           f'(need {cfg.time.min_worms})')
    idx = list(range(len(D['names'])))
    X, unit = _signal(D, what, idx, scale)
    y, ylab = _yaxis(D, what)
    Xe, te = LT.realign(X, D['t'], np.zeros(len(X)), span)
    Xo, to = LT.realign(X, D['t'], shift, span)
    me, _, ne = mean_sem(Xe, avg, cfg.time.min_worms)
    mo, _, no = mean_sem(Xo, avg, cfg.time.min_worms)
    v = _vmax(mo[to <= 20.0], cfg, vmax)
    fig, axs = plt.subplots(2, 2, figsize=(cfg.style.width, 4.8), sharex='col', sharey='row',
                            gridspec_kw=dict(height_ratios=[0.4, 2.6]), constrained_layout=True)
    for c, (m, n, tt, lab) in enumerate(((me, ne, te, 'time from encounter (s)'),
                                         (mo, no, to, f'time from {label} (s)'))):
        axs[0, c].fill_between(tt, n.max(axis=1), step='mid', color='0.75')
        axs[0, c].set_ylim(0, int(avg.sum()) + 0.5)
        im = _kymo(axs[1, c], m, tt, y, _cm(cfg), v, _lo(cfg, v))
        axs[1, c].axvline(0, color='k', lw=0.8, ls='--')
        axs[0, c].axvline(0, color='k', lw=0.8, ls='--')
        axs[1, c].set_xlabel(lab)
        _ref_ticks(axs[1, c], D, what)
    axs[0, 0].set_ylabel('worms')
    axs[1, 0].set_ylabel(ylab)
    who = ', '.join(w.replace('worm', '') for w, a in zip(D['names'], avg) if a)
    axs[0, 0].set_title(f'aligned to the encounter ({int(avg.sum())} worms: {who})', loc='left', fontsize=8)
    axs[0, 1].set_title('the same worms, aligned to each worm\'s own time', loc='left', fontsize=8)
    fig.colorbar(im, ax=axs[1], pad=0.02, shrink=0.9, label=unit)
    return _save(fig, f'realigned_{what}', cfg)


def relative(A: dict, shift, key: str = 't_on') -> np.ndarray:
    """(W, ...) each pixel's time minus its worm's own reference time ``shift`` (W,)."""
    Z = np.asarray(A['M'][key], float)
    return Z - np.asarray(shift, float).reshape((-1,) + (1,) * (Z.ndim - 1))


def fig_relative(D: dict, A: dict, shift, key: str = 't_on', lim=(-20.0, 40.0),
                 label: str = "the worm's own first-active time"):
    """Spatial order of activation, whatever the moment: each pixel's first-active time minus its worm's own
    reference time (``shift``), then the median across worms (pixels with at least ``time.min_worms`` worms).
    Negative (dark) = this place leads the worm's reference, positive = it follows. Works on any A; 1-D signals
    give a profile with the single worms as dots, 2-D signals a map."""
    cfg = D['cfg']
    plt = _plt(cfg)
    Z = relative(A, shift, key)
    sel = np.asarray(D['avg'], bool)
    n = np.isfinite(Z[sel]).sum(0)
    med = np.where(n >= cfg.time.min_worms, _q(np.nanmedian, Z[sel], axis=0), np.nan)
    what = A['what']
    if len(A['axes']) == 1:
        x, xlab = A['axes'][0]
        fig, (a0, a1) = plt.subplots(2, 1, figsize=(cfg.style.width * 0.6, 4.6), sharex=True,
                                     gridspec_kw=dict(height_ratios=[2.4, 1]))
        for i in np.flatnonzero(sel):
            a0.plot(x, Z[i], '.', color=C_WORM, ms=2.5, alpha=0.7)
        a0.plot(x, med, color=C_MEAN, lw=1.8)
        a0.axhline(0, color='k', lw=0.6, ls='--')
        a0.set_ylim(*lim)
        a0.set_ylabel(f'{LAT_LABEL[key].split(" (")[0]}\nminus {label} (s)')
        a1.fill_between(x, n, step='mid', color='0.75')
        a1.axhline(cfg.time.min_worms, color='k', lw=0.5, ls=':')
        a1.set_ylabel('worms')
        a1.set_xlabel(xlab.split('\n')[0])
        fig.tight_layout()
    else:
        panel = {'apdv': (6.0, 2.4), 'sec': (2.8, 3.6), 'polar': (3.0, 3.0)}[what]
        fig, axs = _map_axes(plt, 1, 2, what, cfg, panel)
        im = _draw_lat(axs[0, 0], med, D, A, 't50', cfg, lim)
        axs[0, 0].set_title(f'median, s relative to {label}', fontsize=8.5)
        fig.colorbar(im, ax=axs[0, 0], shrink=0.8, pad=0.02)
        im = _draw_lat(axs[0, 1], np.where(n > 0, n, np.nan) / max(int(sel.sum()), 1), D, A, 'frac_resp', cfg, lim)
        axs[0, 1].set_title('fraction of worms with a time here', fontsize=8.5)
        fig.colorbar(im, ax=axs[0, 1], shrink=0.8, pad=0.02)
        _map_labels(axs, what)
    return _save(fig, f'relative_{what}_{key}', cfg)


# ----------------------------------------------------------------------------- already active at the start?
def absolute(D: dict, ref_um=(40.0, 80.0)) -> dict:
    """The ratio itself, with no baseline in time: per worm, the mean absolute green / red ratio of the core
    region divided by that of a reference region of the same worm at the same moment.

        rel (W, Tg)        core ratio / reference ratio        core_um, ref_um   the two A-P ranges (worm001 axis)
        start, pre, peak (W,)   its median in the first 30 s recorded, its mean in the last 10 s before the
                           encounter, and its 90th percentile in ``latency.post_s``

    The absolute ratio of a pixel is (1 + dR/R) x (1 + level removed) x R0 (``D['apdv']``, ``apdv_b``, ``r0``).
    Dividing by a reference region of the same worm removes what differs between worms for reasons other than
    serotonin (expression, optics) and what moves the whole head together. It does NOT need a quiet stretch in
    time, so a worm that is already active when the recording starts shows as a high value from the start.
    The reference is the A-P range ``ref_um`` (default 40 - 80 um: in front of the nerve ring, where the
    pre-encounter level of section 7 is about zero). It does respond after the encounter, later and less than the
    core, so the peak values are compressed; the comparison meant here is between worms BEFORE the encounter.
    Only for the ratio signal with the A-P x D-V maps loaded."""
    cfg = D['cfg']
    if cfg.load.signal != 'ratio' or 'apdv' not in D or D.get('r0') is None or not np.isfinite(D['r0']).any():
        return {}
    x, tt = D['x_um'], D['t']
    c = core(D)
    ref = (x >= ref_um[0]) & (x <= ref_um[1])
    W = len(D['names'])
    rel = np.full((W, len(tt)), np.nan)
    for i in range(W):
        f = (1.0 + D['apdv_b'][i]) * D['r0'][i]                          # (66, 166) quiet-level absolute ratio
        X = D['apdv'][i] * (D['amp'][i] if D.get('scaled') else 1.0)
        a = _q(np.nanmean, ((1.0 + X[:, :, c['cols']]) * f[None][:, :, c['cols']]).reshape(len(tt), -1), axis=1)
        b = _q(np.nanmean, ((1.0 + X[:, :, ref]) * f[None][:, :, ref]).reshape(len(tt), -1), axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            rel[i] = np.where(b > 0, a / b, np.nan)
    start, pre, peak = np.full(W, np.nan), np.full(W, np.nan), np.full(W, np.nan)
    L = cfg.latency
    for i in range(W):
        t0 = D['cover'][i, 0] + cfg.baseline.skip_start_s
        s0 = (tt >= t0) & (tt < min(t0 + 30.0, 0.0))
        if np.isfinite(rel[i][s0]).any():
            start[i] = np.nanmedian(rel[i][s0])
        s1 = (tt >= L.pre_s[0]) & (tt < L.pre_s[1])
        if np.isfinite(rel[i][s1]).any():
            pre[i] = np.nanmean(rel[i][s1])
        s2 = (tt >= L.post_s[0]) & (tt <= L.post_s[1])
        if np.isfinite(rel[i][s2]).any():
            peak[i] = np.nanpercentile(rel[i][s2][np.isfinite(rel[i][s2])], 90)
    return {'rel': rel, 'start': start, 'pre': pre, 'peak': peak, 'core_um': (c['lo_um'], c['hi_um']),
            'ref_um': tuple(ref_um)}


def fig_absolute(D: dict, ref_um=(40.0, 80.0), t=(-200.0, 120.0)):
    """Is a worm already active when its recording starts? A view that needs no quiet baseline.

    Left: every worm's core ratio divided by its reference-region ratio (see ``absolute``), on one axis; no
    baseline in time is subtracted, so the curves keep their height. Right: per worm, three numbers on that same
    scale: at the start of the recording (open circle), in the last 10 s before the encounter (filled), and at
    the peak after it (bar top), worms sorted by their start value. Worms whose start value is high compared with
    the other worms' start values, and close to their own peak, were probably already active when the recording
    started: their signal cannot show a pre-encounter rise because there was no quiet stretch to measure from."""
    cfg = D['cfg']
    plt = _plt(cfg)
    A = absolute(D, ref_um)
    if not A:
        return _empty(plt, "needs the ratio signal with the A-P x D-V maps (load.signal='ratio', what includes 'apdv')")
    tt = D['t']
    s = _tsel(tt, t)
    W = len(D['names'])
    order = np.argsort(np.where(np.isfinite(A['start']), A['start'], np.inf))
    cm = plt.get_cmap('viridis')
    col = {int(i): cm(0.05 + 0.9 * k / max(W - 1, 1)) for k, i in enumerate(order)}
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(cfg.style.width, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    n = int(round(5.0 / D['dt']))
    for i in range(W):
        a0.plot(tt[s], B.smooth(A['rel'][i], n)[s], color=col[i], lw=0.9)
    _enc(a0)
    fin = A['peak'][np.isfinite(A['peak'])]
    lo = np.nanmin(A['start']) if np.isfinite(A['start']).any() else 0.0
    if len(fin):
        a0.set_ylim(max(0.0, 0.8 * lo), np.percentile(fin, 90) * 1.15)
    a0.set_xlim(*t)
    a0.set_xlabel('time from encounter (s)')
    a0.set_ylabel(f"core ratio / reference ratio\n(A-P {A['core_um'][0]:.0f}-{A['core_um'][1]:.0f} µm over "
                  f"{A['ref_um'][0]:.0f}-{A['ref_um'][1]:.0f} µm)")
    a0.set_title('no baseline in time (5 s smoothing; colour = rank of the start value)', loc='left', fontsize=9)
    for k, i in enumerate(order):
        a1.plot([k, k], [A['start'][i], A['peak'][i]], color=col[int(i)], lw=1.2)
        a1.plot([k - 0.25, k + 0.25], [A['peak'][i]] * 2, color=col[int(i)], lw=1.5)
        a1.plot(k, A['start'][i], 'o', mfc='w', mec=col[int(i)], ms=6)
        a1.plot(k, A['pre'][i], 'o', color=col[int(i)], ms=5)
    a1.set_xticks(range(W))
    a1.set_xticklabels([XD.label(D, int(i)).replace('worm', '') for i in order], rotation=90, fontsize=7)
    a1.set_ylim(a0.get_ylim())
    a1.set_xlabel('worm (sorted by start value)')
    a1.set_title('open: start of recording   filled: last 10 s before encounter   bar top: peak after',
                 loc='left', fontsize=8)
    fig.tight_layout()
    return _save(fig, 'absolute', cfg)


def absolute_table(D: dict, ref_um=(40.0, 80.0)):
    """``absolute`` as a table, one row per worm: start, pre, peak, and ``start_of_peak`` = start / peak."""
    import pandas as pd
    A = absolute(D, ref_um)
    if not A:
        return pd.DataFrame()
    df = pd.DataFrame({'recorded_before_s': -D['cover'][:, 0], 'start': A['start'], 'pre': A['pre'],
                       'peak': A['peak']}, index=pd.Index(D['names'], name='worm'))
    df['start_of_peak'] = df['start'] / df['peak']
    return df.sort_values('start')


# ----------------------------------------------------------------------------- the extra low-pass
def fig_filter(D: dict, worms=None, ncol: int = 4, t_after: float = 30.0):
    """What the extra low-pass (``cfg.filter``) does to every worm's core trace before the encounter. Grey: the
    signal as the product gives it (already low-passed at 0.3 Hz), re-based with the same rule. Green: with the
    extra low-pass, as used everywhere in this notebook. With ``filter.where='pre'`` the two coincide after the
    encounter. The fast wiggles that go are mostly movement; a real change that takes less than about
    1 / (2 x cutoff) seconds is rounded off too."""
    cfg = D['cfg']
    plt = _plt(cfg)
    idx = _pick(D, worms)
    if not idx:
        return _empty(plt, 'no worm')
    if not cfg.filter.lowpass_hz:
        return _empty(plt, 'filter.lowpass_hz is 0: no extra low-pass')
    c = core(D)
    off = cfg.with_(filter=dict(lowpass_hz=0.0), scale=dict(how='none'))
    D0 = XD.load(off, what=('ap',), names=[D['names'][i] for i in idx], raw_fn=D.get('raw_fn'), verbose=False)
    tt = D['t']
    nr, nc = _grid(len(idx), ncol)
    fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, 2.0 * nr + 0.6), squeeze=False)
    for ax, i in zip(axs.flat, idx):
        w = D['names'][i]
        s = _tsel(tt, (D['cover'][i, 0], t_after))
        if w in D0['names']:
            j = D0['names'].index(w)
            ax.plot(D0['t'], _q(np.nanmean, D0['ap'][j][:, c['cols']], axis=1), color='0.6', lw=0.6)
        y = c['X'][i] * (D['amp'][i] if D.get('scaled') else 1.0)
        ax.plot(tt[s], y[s], color=C_MEAN, lw=1.1)
        ax.axhline(0, color='k', lw=0.4)
        _enc(ax)
        pre = y[s & (tt < 0)]
        if np.isfinite(pre).any():
            lo, hi = np.nanmin(pre), np.nanmax(pre)
            ax.set_ylim(lo - 0.6 * (hi - lo) - 0.03, hi + 1.0 * (hi - lo) + 0.03)
        ax.set_xlim(D['cover'][i, 0], t_after)
        ax.set_title(XD.label(D, i), fontsize=8, loc='left')
    for ax in axs.flat[len(idx):]:
        ax.set_axis_off()
    fig.supxlabel('time from encounter (s)', fontsize=cfg.style.font)
    fig.supylabel(_unit(D, False), fontsize=cfg.style.font)
    fig.suptitle(f"Core trace (A-P {c['lo_um']:.0f}-{c['hi_um']:.0f} µm) without (grey) and with (green) the extra "
                 f"low-pass at {cfg.filter.lowpass_hz:g} Hz, filter.where='{cfg.filter.where}'", fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, 'filter', cfg)
