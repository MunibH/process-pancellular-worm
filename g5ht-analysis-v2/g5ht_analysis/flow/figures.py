"""Figures for the 2-D flow analysis (notebooks/flow.py caches). Every function returns a matplotlib Figure.

Conventions: images are in µm (x = A-P from the nose, anterior left; y = across the body), kymographs have time
along x and the A-P axis along y (anterior at the top, as in spatiotemporal_figures), state shading forward = blue,
reverse = red (norm_decode.STATE_COLORS), signals keep one fixed colour each (flow.SIGNAL_COLORS). Colormaps:
sequential one-hue maps for magnitudes (signal, speed), diverging maps with a grey midpoint for signed fields
(divergence, curl, flux), a cyclic map for flow direction (cmocean.phase) in the HSV flow images.
Arrows: unless a figure says "instantaneous", every arrow / streamline / HSV image shows the time-integrated field —
the WINDOW_S vector mean of the reliable lag-k flow — and arrows are drawn only where the directional coherence
C ≥ COH_MIN; they are light with a dark outline so they read on bright and dark pixels, and their length scale
(display_scale) comes from the coherent window-mean speed, not from the noisy per-frame speed.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patheffects import withStroke

from ..common import style as _style
from ..common.signals import lims as _lims, runs as _runs  # noqa: F401  (same bodies as the former locals)
from ..common.stats import shift_idx as _shift_idx
from ..common.style import GLAB_FLOW as GLAB, set_style  # noqa: F401
from ..spatial import spatiotemporal as st
from ..spatial import spatiotemporal_figures as stf  # noqa: F401
from . import flow as fl

GC, SC, SIGC = fl.GROUP_COLORS, fl.STATE_COLORS, fl.SIGNAL_COLORS
ARROW, ARROW_RFP, ARROW_FRONT, ARROW_DARK = '#b9f5c9', '#ffb3b3', '#ffe08a', '#1a1a1a'   # arrow colours (outlined); pastel green reads on the red signal and keeps its luminance contrast for red-green colour blindness
ARROW_WIDTH, ARROW_HEAD, ARROW_OUTLINE = 0.0022, (2.6, 3.0), 0.9                      # thin shafts, small heads
ARROW_UM_PER_VMAX = 5.0                                                                # arrow length at the reference speed (µm)
ARROW_CLIP = 2.0                                                                       # drawn length clipped at this × the reference


def _cmaps() -> dict:
    cm = {'signal': 'magma', 'speed': 'inferno', 'div': 'RdBu_r', 'curl': 'PRGn', 'phase': 'twilight', 'fluc': 'RdBu_r',
          'rel': 'cividis', 'time': 'viridis'}
    try:
        import cmcrameri.cm as cc
        cm.update(signal=cc.lipari, fluc=cc.vik, rel=cc.davos, time=cc.batlow)
    except Exception:  # noqa: BLE001
        pass
    try:
        import cmocean.cm as co
        cm.update(speed=co.thermal, div=co.balance, curl=co.curl, phase=co.phase)
    except Exception:  # noqa: BLE001
        pass
    return cm


CM = _cmaps()


# ----------------------------------------------------------------------------- helpers
def x_um(W: int) -> np.ndarray:
    return st.ap_um(np.arange(W))


def extent_um(H: int, W: int) -> list:
    x = x_um(W)
    return [x[0] - fl.PX_UM / 2, x[-1] + fl.PX_UM / 2, H * fl.PX_UM, 0.0]


def _im(ax, F, cmap, vmin=None, vmax=None, title='', cbar=True, label='', extent=None):
    H, W = F.shape
    im = ax.imshow(F, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent or extent_um(H, W), interpolation='nearest')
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


def flow_rgb(u_x, u_y, vmax, bg='white', cmap=None):
    """HSV-style flow image: hue = direction (cyclic map, 0 = posterior-ward), saturation = speed / vmax."""
    cmap = cmap or CM['phase']
    ang = (np.arctan2(u_y, u_x) + np.pi) / (2 * np.pi)
    s = np.clip(np.hypot(u_x, u_y) / vmax, 0, 1)
    ok = np.isfinite(u_x) & np.isfinite(u_y)
    rgb = mpl.colormaps[cmap](np.nan_to_num(ang))[..., :3] if isinstance(cmap, str) else cmap(np.nan_to_num(ang))[..., :3]
    base = np.ones(3) if bg == 'white' else np.zeros(3)
    out = base + (rgb - base) * np.nan_to_num(s)[..., None]
    out[~ok] = base if bg == 'white' else 0.08
    return np.clip(out, 0, 1)


def draw_wheel(ax, vmax, bg='white', cmap=None, label='µm/s'):
    """Colour-wheel legend for flow_rgb: angle = direction, radius = speed."""
    n = 64
    r = np.linspace(0, 1, 32)
    th = np.linspace(-np.pi, np.pi, n)
    R, TH = np.meshgrid(r, th)
    ux, uy = R * np.cos(TH) * vmax, R * np.sin(TH) * vmax
    rgb = flow_rgb(ux, uy, vmax, bg, cmap)
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(-1)        # image y points down: positive u_y is 'down' = clockwise from posterior
    ax.pcolormesh(TH, R, np.zeros_like(R), color=rgb.reshape(-1, 3), shading='auto')
    ax.set_yticks([])
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(['post.', 'down', 'ant.', 'up'], fontsize=7)
    ax.set_title(f'|u| ≤ {vmax:.2g} {label}', fontsize=8)
    ax.grid(False)
    ax.spines['polar'].set_visible(False)


def quiver_sub(ax, u_x, u_y, mask=None, step=4, scale=1.0, color=ARROW, width=ARROW_WIDTH, alpha=0.95, min_speed=0.0,
               coh=None, coh_min=fl.COH_MIN, outline=True, max_speed=None, headwidth=ARROW_HEAD[0], headlength=ARROW_HEAD[1]):
    """Sub-sampled arrows in µm (scale = µm of arrow per µm/s), only where ``mask`` and (if ``coh`` is given) the
    directional coherence ≥ ``coh_min``; thin light arrows with a faint dark outline by default; ``max_speed`` clips
    the drawn length (direction kept)."""
    H, W = u_x.shape
    ys, xs = np.arange(step // 2, H, step), np.arange(step // 2, W, step)
    Y, X = np.meshgrid(ys, xs, indexing='ij')
    U, V = u_x[Y, X], u_y[Y, X]
    if max_speed is not None:
        sp = np.hypot(U, V)
        with np.errstate(invalid='ignore', divide='ignore'):
            f = np.where(sp > max_speed, max_speed / sp, 1.0)
        U, V = U * f, V * f
    ok = np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) >= min_speed)
    if mask is not None:
        ok &= mask[Y, X]
    if coh is not None:
        c = coh[Y, X]
        ok &= np.isfinite(c) & (c >= coh_min)
    xx, yy = x_um(W)[X[ok]], (Y[ok] + 0.5) * fl.PX_UM
    q = ax.quiver(xx, yy, U[ok] * scale, V[ok] * scale, angles='xy', scale_units='xy', scale=1, color=color,
                  width=width, alpha=alpha, headwidth=headwidth, headlength=headlength, headaxislength=headlength * 0.85, minlength=0.3)
    if outline:
        q.set_path_effects([withStroke(linewidth=ARROW_OUTLINE, foreground=ARROW_DARK if color != ARROW_DARK else 'w', alpha=0.7)])
    return q


def display_scale(L: dict, pct: float = 95.0, coh_min: float = fl.COH_MIN) -> float:
    """Arrow / HSV speed scale (µm/s): the ``pct`` percentile of the window-mean speed on coherent pixels (falls
    back to the per-frame speed when no coherent pixel exists)."""
    if 'speed_w' in L and 'coh' in L:
        v = L['speed_w'][np.isfinite(L['coh']) & (L['coh'] >= coh_min)]
        if v.size > 50:
            return float(max(np.nanpercentile(v, pct), 1e-6))
    return float(max(_lims(L['speed'], pct)[1], 1e-6))


def arrow_legend(ax, vmax, scale, color=ARROW, label=None, loc=(0.02, 0.06)):
    """A reference arrow of length vmax in the axes' lower-left corner."""
    xl, yl = ax.get_xlim(), ax.get_ylim()
    x0, xr = min(xl), abs(xl[1] - xl[0])
    yb, yr = max(yl), abs(yl[1] - yl[0])          # image axes are inverted: the bottom of the axes is max(ylim)
    inv = yl[0] > yl[1]
    x = x0 + loc[0] * xr
    y = (yb - loc[1] * yr) if inv else (min(yl) + loc[1] * yr)
    q = ax.quiver([x], [y], [vmax * scale], [0], angles='xy', scale_units='xy', scale=1, color=color, width=ARROW_WIDTH * 1.5,
                  headwidth=ARROW_HEAD[0], headlength=ARROW_HEAD[1], headaxislength=ARROW_HEAD[1] * 0.85)
    q.set_path_effects([withStroke(linewidth=ARROW_OUTLINE, foreground=ARROW_DARK, alpha=0.7)])
    ax.text(x + vmax * scale + 0.015 * xr, y, label or f'{vmax:.2g} µm/s', color=color, fontsize=7, ha='left', va='center',
            path_effects=[withStroke(linewidth=2, foreground=ARROW_DARK)])


def _shade(ax, D, alpha=0.22):
    t, s = D['t'].to_numpy(float), D['state'].to_numpy(float)
    dt = float(np.nanmedian(np.diff(t)))
    for k, c in SC.items():
        if k == 0:
            continue
        for a, b in _runs(s == k):
            ax.axvspan(t[a] - dt / 2, t[b - 1] + dt / 2, color=c, alpha=alpha, lw=0)


def _events(ax, E, kinds=('encounter', 'rise', 'fall', 'reverse_on'), t=None):
    mk = {'encounter': ('k', '|'), 'rise': ('#1b7837', '^'), 'fall': ('#762a83', 'v'), 'reverse_on': (SC[-1], 'o')}
    y = ax.get_ylim()[1]
    for kd in kinds:
        ons = E['events'].get(kd, np.array([], int))
        if ons.size and t is not None:
            c, m = mk.get(kd, ('0.4', '.'))
            ax.plot(t[ons], np.full(ons.size, y), m, color=c, ms=5, clip_on=False, label=fl.EVENT_LABELS.get(kd, kd))


def _kymo(ax, K, t, x, cmap, vmin, vmax):
    return ax.imshow(np.asarray(K).T, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, origin='upper',
                     extent=[t[0], t[-1], x[-1], x[0]], interpolation='nearest')


def _ms(F, k):
    return F['lags'][f'k{k}']


# ----------------------------------------------------------------------------- 1 preprocessing
def fig_prep(F: dict, t_show=None, figsize=(15, 8.5)):
    """Input frames and the normalisation: smoothed physical frame and its normalised version, support / eroded
    support, finite fraction, and the per-frame mean, SD, low-passed scale with its floor and the ok flag."""
    set_style()
    P, D = F['prep'], F['D']
    t, Ss = F['t'], F['Ss']
    g = fl.global_trace(Ss, F['support_er'])
    if t_show is None:
        t_show = int(np.nanargmax(np.where(P['ok_frame'], g, -np.inf)))
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1, 1], hspace=0.45, wspace=0.15)
    ax = fig.add_subplot(gs[0, 0])
    lo, hi = _lims(Ss[P['ok_frame']], 99)
    _im(ax, Ss[t_show], CM['signal'], lo, hi, f'{fl.SIGNAL_LABELS[F["signal"]]}: smoothed frame, t = {t[t_show]:.0f} s', label='signal')
    ax = fig.add_subplot(gs[0, 1])
    Sp = (Ss[t_show] - P['mu'][t_show]) / P['scale'][t_show]
    _im(ax, Sp, CM['fluc'], -3, 3, 'normalised frame (solver input)', label='(S − mean) / scale')
    ax = fig.add_subplot(gs[0, 2])
    m = F['support'].astype(float) + F['support_er'].astype(float)
    _im(ax, np.where(m > 0, m, np.nan), 'Blues', 0, 2.5, f'support {F["support"].mean():.0%} of pixels, eroded {F["support_er"].mean():.0%}', cbar=False)
    ax.set_xlabel('anterior ← A-P → posterior')
    ax = fig.add_subplot(gs[1, :])
    _shade(ax, D)
    ax.plot(t, g, c=SIGC[F['signal']], lw=1.2, label='global mean (support)')
    ax.plot(t, P['mu'], c='0.3', lw=0.8, ls='--', label='per-frame mean')
    ax.axvline(t[t_show], c='k', lw=0.8, ls=':')
    ax.set_ylabel('signal')
    ax.legend(loc='upper left', ncol=2)
    ax.set_xlim(t[0], t[-1])
    ax = fig.add_subplot(gs[2, :], sharex=ax)
    _shade(ax, D)
    ax.plot(t, P['sd'], c='0.6', lw=0.8, label='per-frame SD')
    ax.plot(t, P['scale'], c='k', lw=1.4, label=f'scale (SD low-passed {fl.SCALE_LP_HZ} Hz, floored)')
    ax.axhline(P['floor'], c='0.4', lw=0.8, ls='--', label=f'floor = {fl.SCALE_FLOOR_MULT:g} × noise ({P["noise"]:.3f})')
    bad = ~P['ok_frame']
    ax.fill_between(t, 0, 1, where=bad, transform=ax.get_xaxis_transform(), color='0.85', step='mid', lw=0,
                    label=f'not ok ({bad.mean():.0%})')
    ax.set_ylabel('scale')
    ax.set_xlabel('t (s from encounter)')
    ax.legend(loc='upper left', ncol=4)
    fig.suptitle(f'{F["name"]} ({GLAB[F["group"]]}) — preprocessing for flow', x=0.01, ha='left')
    return fig


def fig_mean_vs_max(Fmax: dict, Fmean: dict, k: int = fl.LAG_PRIMARY, figsize=(15, 6)):
    """Max- vs mean-over-z projections: a frame of each, per-frame median speed from each, and their coherence."""
    set_style()
    t = Fmax['t']
    i = int(np.nanargmax(np.where(Fmax['prep']['ok_frame'], fl.global_trace(Fmax['Ss'], Fmax['support_er']), -np.inf)))
    fig, axs = plt.subplots(2, 2, figsize=figsize, gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.4))
    _im(axs[0, 0], Fmax['Ss'][i], CM['signal'], *_lims(Fmax['Ss'][Fmax['prep']['ok_frame']], 99), f'max over z, t = {t[i]:.0f} s', label='ΔR/R₀')
    _im(axs[0, 1], Fmean['Ss'][i], CM['signal'], *_lims(Fmean['Ss'][Fmean['prep']['ok_frame']], 99), 'mean over valid z', label='ΔR/R₀')
    ax = axs[1, 0]
    _shade(ax, Fmax['D'])
    for F, lab, c in ((Fmax, 'max', SIGC['dRR0']), (Fmean, 'mean', SIGC['dRR0_mean'])):
        ax.plot(t, _ms(F, k)['series']['speed'], c=c, lw=1, label=lab)
    for F, lab, c in ((Fmax, 'max', SIGC['dRR0']),):
        ax.axhline(F['noise'][f'k{k}']['q50'], c='0.5', ls='--', lw=0.8, label='noise control')
    ax.set_ylabel('median speed (µm/s)')
    ax.set_xlabel('t (s)')
    ax.legend(ncol=3)
    ax.set_xlim(t[0], t[-1])
    ax = axs[1, 1]
    a, b = _ms(Fmax, k), _ms(Fmean, k)
    c = fl.coherence(a['u_x'], a['u_y'], b['u_x'], b['u_y'], Fmax['support_er'] & Fmean['support_er'])
    ax.hist(c[np.isfinite(c)], bins=40, color='0.5')
    ax.set_xlabel('per-frame cosine(max flow, mean flow)')
    ax.set_ylabel('frames')
    ax.set_title(f'median {np.nanmedian(c):.2f}', loc='left')
    fig.suptitle(f'{Fmax["name"]}: projection choice (k = {k})', x=0.01, ha='left')
    return fig


# ----------------------------------------------------------------------------- 2 overview, snapshots
def fig_overview_worm(F: dict, Frfp: dict | None = None, k: int = fl.LAG_PRIMARY, figsize=(16, 6.5)):
    """Time-mean maps at lag k: mean signal, mean speed with the mean vector field, mean |u_x|, mean divergence,
    reliability fraction — one row for the sensor signal and one for the RFP flow."""
    set_style()
    rows = [(F, fl.SIGNAL_LABELS[F['signal']])] + ([(Frfp, 'RFP (registration null)')] if Frfp is not None else [])
    fig, axs = plt.subplots(len(rows), 6, figsize=(figsize[0], 2.3 * len(rows) + 0.7), squeeze=False,
                            gridspec_kw=dict(wspace=0.25, hspace=0.35))
    sp_max = max(_lims(_ms(G, k)['mean_maps']['speed'], 99)[1] for G, _ in rows)
    dv = max(_lims(_ms(G, k)['mean_maps']['div'], 98, True)[1] for G, _ in rows)
    wm_max = max(_lims(_ms(G, k)['wm']['mean_maps']['speed'], 99)[1] for G, _ in rows if 'wm' in _ms(G, k)) or sp_max
    for r, (G, lab) in enumerate(rows):
        L = _ms(G, k)
        M = L['mean_maps']
        _im(axs[r, 0], M['S'], CM['signal'], *_lims(M['S'], 99), f'{lab}\nmean signal', label='signal')
        _im(axs[r, 1], M['speed'], CM['speed'], 0, sp_max, f'mean per-pair speed\n(median {L["speed"]["q50"]:.2f} µm/s)', label='µm/s')
        if 'wm' in L:
            Mw = L['wm']['mean_maps']
            _im(axs[r, 2], Mw['speed'], CM['speed'], 0, wm_max, f'mean {L["wm"]["window_s"]:.0f}-s window-mean speed + mean field\n'
                f'(median {L["wm"]["speed"]["q50"]:.2f} µm/s)', label='µm/s')
            quiver_sub(axs[r, 2], Mw['u_x'], Mw['u_y'], G['support_er'], step=5, scale=12 / max(wm_max, 1e-6))
            _im(axs[r, 3], Mw['coh'], CM['rel'], 0, 1, f'mean coherence C\n({L["wm"]["coh_frac"]:.0%} of samples ≥ {L["wm"]["coh_min"]:g})', label='')
        else:
            quiver_sub(axs[r, 1], M['u_x'], M['u_y'], G['support_er'], step=5, scale=12 / max(sp_max, 1e-6))
        _im(axs[r, 4], M['div'], CM['div'], -dv, dv, 'mean divergence\n(red = expansion)', label='1/s')
        _im(axs[r, 5], M['rel'], CM['rel'], 0, 1, f'reliable fraction\n(fb-consistent; {L["rel_frac"]:.0%})', label='')
    fig.suptitle(f'{F["name"]} ({GLAB[F["group"]]}) — time-mean flow at k = {k} ({k * F["dt"]:.1f} s, W = {_ms(F, k).get("w", 1)} frames)', x=0.01, ha='left')
    return fig


def _pick_times(F, E, n):
    T = F['T']
    picks = []
    if E is not None:
        ev = E['events']
        if ev['encounter'].size:
            picks += [('encounter', int(ev['encounter'][0]))]
        for kd, m in (('rise', 3), ('fall', 3), ('reverse_on', 3)):
            picks += [(kd, int(i)) for i in ev[kd][:m]]
    ok = np.flatnonzero(F['prep']['ok_frame'])
    extra = np.linspace(ok[0] if ok.size else 0, ok[-1] if ok.size else T - 1, max(2, n - len(picks)) + 2)[1:-1].astype(int)
    picks += [('', int(i)) for i in extra]
    return sorted(picks[:n], key=lambda p: p[1])


def fig_snapshots(F: dict, E: dict | None = None, k: int = fl.LAG_PRIMARY, n: int = 12, ncol: int = 6, figsize=None,
                  instant: bool = False):
    """Gallery: signal + arrows (top) and the HSV flow image (bottom) at ``n`` times (events first, then spread).
    Default: the window-mean field, arrows only where C ≥ COH_MIN; ``instant`` shows the per-pair field."""
    set_style()
    L = fl.lag_fields(F, k, continuity=False)
    picks = _pick_times(F, E, n)
    nrow = int(np.ceil(len(picks) / ncol))
    fig = plt.figure(figsize=figsize or (2.6 * ncol, 2.4 * nrow + 1))
    gs = fig.add_gridspec(2 * nrow, ncol + 1, width_ratios=[1] * ncol + [0.35], hspace=0.25, wspace=0.05)
    lo, hi = _lims(F['Ss'][F['prep']['ok_frame']], 99)
    ux, uy, coh = (L['u_x'], L['u_y'], None) if instant else (L['u_x_w'], L['u_y_w'], L['coh'])
    vmax = _lims(L['speed'], 95)[1] if instant else display_scale(L)
    for j, (lab, i) in enumerate(picks):
        r, c = divmod(j, ncol)
        ax = fig.add_subplot(gs[2 * r, c])
        _im(ax, F['Ss'][i], CM['signal'], lo, hi, f'{lab} t = {F["t"][i]:.0f} s'.strip(), cbar=False)
        quiver_sub(ax, ux[i], uy[i], L['mask'], step=5, scale=16 / max(vmax, 1e-6), width=0.007,
                   coh=None if coh is None else coh[i])
        if j == 0:
            arrow_legend(ax, vmax, 16 / max(vmax, 1e-6))
        ax = fig.add_subplot(gs[2 * r + 1, c])
        ax.imshow(flow_rgb(ux[i], uy[i], vmax), extent=extent_um(*L['mask'].shape), interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    draw_wheel(fig.add_subplot(gs[0:2, ncol], projection='polar'), vmax)
    what = f'per-pair field (instantaneous)' if instant else f'{L["window_s"]:.0f}-s window-mean field, arrows where C ≥ {fl.COH_MIN:g}'
    fig.suptitle(f'{F["name"]}: signal with flow arrows (top) and direction/speed image (bottom), k = {k} ({k * F["dt"]:.1f} s); {what}', x=0.01, ha='left')
    return fig


# ----------------------------------------------------------------------------- 3 speed statistics
def _k_labels(tab, ks):
    w = tab.groupby('k')['w'].first() if 'w' in tab else None
    return [f'{k}\n(W={int(w[k])})' if w is not None and k in w.index else str(k) for k in ks]


def fig_speed_vs_lag(tab: pd.DataFrame, figsize=(16, 5)):
    """Headline: median per-pair speed vs lag per signal (thin: worms, thick: group mean), the noise band (grey:
    lower … upper bound of the integrated-frame noise control), the noise-sequence control (dotted) and a 1/k
    reference. Flat = real motion; ∝ 1/k = noise. Each lag k compares two W = k/2-frame means (x labels). Last
    panels: the per-worm speed at the primary lag, and the coherent fraction of the window-mean field vs lag
    (solid) against its noise-sequence null (dotted)."""
    set_style()
    sigs = [s for s in fl.SIGNALS if s in set(tab['signal'])]
    groups = [g for g in ('g5ht', 'gfp') if g in set(tab['group'])]
    fig, axs = plt.subplots(1, len(groups) + 2, figsize=figsize, squeeze=False)
    ks = sorted(tab['k'].unique())
    for j, g in enumerate(groups):
        ax = axs[0, j]
        sub = tab[tab['group'] == g]
        for s in sigs:
            ss = sub[sub['signal'] == s]
            for w, ww in ss.groupby('worm'):
                ww = ww.sort_values('k')
                ax.plot(ww['k'], ww['q50'], c=SIGC[s], lw=0.7, alpha=0.5)
            m = ss.groupby('k')['q50'].mean()
            ax.plot(m.index, m.values, c=SIGC[s], lw=2.4, marker='o', label=fl.SIGNAL_LABELS[s])
        nz = sub[sub['signal'] == 'dRR0'].groupby('k')['noise_q50'].mean()
        if len(nz):
            lo = sub[sub['signal'] == 'dRR0'].groupby('k')['noise_q50_lo'].mean() if 'noise_q50_lo' in sub else nz
            ax.fill_between(nz.index, lo.values, nz.values, color=SIGC['noise'], alpha=0.2, lw=0, label='noise control band (lower … upper bound)')
            ax.plot(nz.index, nz.values, c=SIGC['noise'], lw=1.5, ls='--', marker='s')
            ax.plot(lo.index, lo.values, c=SIGC['noise'], lw=1.5, ls='--', marker='s')
            if 'seq_q50' in sub:
                sq = sub[sub['signal'] == 'dRR0'].groupby('k')['seq_q50'].mean()
                ax.plot(sq.index, sq.values, c=SIGC['noise'], lw=1.5, ls=':', marker='D', ms=4, label='noise sequence (data-like correlation)')
            ax.plot(ks, lo.values[0] * ks[0] / np.array(ks), c='0.75', lw=1, ls=':', label='∝ 1/k')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks(ks)
        ax.set_xticklabels(_k_labels(sub, ks), fontsize=7)
        ax.set_xlabel('lag k (frames; W = frames averaged per end)')
        ax.set_ylabel('median per-pair speed (µm/s)')
        ax.set_title(f'{GLAB[g]} ({sub["worm"].nunique()} worms)', loc='left')
        if j == 0:
            ax.legend(fontsize=6.5)
    ax = axs[0, -1]
    if 'coh_frac' in tab:
        for g in groups:
            sub = tab[tab['group'] == g]
            for s_ in sigs:
                m = sub[sub['signal'] == s_].groupby('k')['coh_frac'].mean()
                ax.plot(m.index, m.values, c=SIGC[s_], lw=2 if g == 'g5ht' else 1.2, ls='-' if g == 'g5ht' else '--', marker='o', ms=4,
                        label=f'{s_}' + ('' if g == 'g5ht' else f' ({GLAB[g]})'))
            sq = sub[sub['signal'] == 'dRR0'].groupby('k')['seq_coh_frac'].mean()
            ax.plot(sq.index, sq.values, c=SIGC['noise'], lw=1.5, ls=':', marker='D', ms=4, label='noise sequence' if g == groups[0] else None)
        ax.set_xscale('log')
        ax.set_xticks(ks)
        ax.set_xticklabels(_k_labels(tab, ks), fontsize=7)
        ax.set_xlabel('lag k (frames)')
        ax.set_ylabel(f'fraction of samples with C ≥ {fl.COH_MIN:g}')
        ax.set_ylim(0, 1)
        ax.set_title(f'coherent fraction of the window-mean field', loc='left')
        ax.legend(fontsize=6.5)
    fig.subplots_adjust(bottom=0.24, top=0.9, wspace=0.3)
    ax = axs[0, -2]
    sub = tab[tab['k'] == fl.LAG_PRIMARY]
    for i, s in enumerate(sigs):
        ss = sub[sub['signal'] == s]
        ax.scatter(np.full(len(ss), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(ss)), ss['q50'],
                   c=[GC[g] for g in ss['group']], s=22, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [ss['q50'].mean()] * 2, c=SIGC[s], lw=2)
    nz = sub[sub['signal'] == 'dRR0']
    ax.scatter(np.full(len(nz), len(sigs)), nz['noise_q50'], c='0.5', s=22, zorder=3, marker='v')
    if 'noise_q50_lo' in nz:
        ax.scatter(np.full(len(nz), len(sigs)), nz['noise_q50_lo'], c='0.5', s=22, zorder=3, marker='^')
    ax.set_xticks(range(len(sigs) + 1))
    ax.set_xticklabels([s for s in sigs] + ['noise'], rotation=30, ha='right')
    ax.set_ylabel(f'median speed at k = {fl.LAG_PRIMARY} (µm/s)')
    ax.set_title('per worm (green = sensor, purple = GFP control)', loc='left')
    return fig


def fig_speed_by_state_and_region(F: dict, k: int = fl.LAG_PRIMARY, figsize=(15, 4)):
    """Speed distribution per locomotor state (per-frame medians) and per A-P region, with the noise control."""
    set_style()
    L = _ms(F, k)
    D = F['D']
    sp = L['series']['speed']
    state = D['state'].to_numpy(float)
    fig, axs = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1, 1, 1.4]))
    ax = axs[0]
    data = [sp[np.isfinite(sp) & (state == s)] for s in (1, 0, -1)]
    bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True, medianprops=dict(color='k'))
    for b, s in zip(bp['boxes'], (1, 0, -1)):
        b.set(facecolor=SC[s], alpha=0.6, edgecolor='none')
    ax.axhline(F['noise'][f'k{k}']['q50'], c='0.5', ls='--', lw=0.8, label='noise control')
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([f'forward\n(n={len(data[0])})', f'pause\n(n={len(data[1])})', f'reverse\n(n={len(data[2])})'])
    ax.set_ylabel('per-frame median speed (µm/s)')
    ax.legend()
    ax = axs[1]
    reg = L.get('region_speed', {})
    ax.bar(range(len(reg)), list(reg.values()), color=SIGC[F['signal']], width=0.6)
    ax.axhline(F['noise'][f'k{k}']['q50'], c='0.5', ls='--', lw=0.8)
    ax.set_xticks(range(len(reg)))
    ax.set_xticklabels(list(reg))
    ax.set_ylabel('median speed (µm/s)')
    ax.set_title('A-P thirds of the support', loc='left')
    ax = axs[2]
    _shade(ax, D)
    ax.plot(F['t'], sp, c=SIGC[F['signal']], lw=0.9, label='median speed')
    ax.plot(F['t'], L['series']['abs_div'], c=CM_DIV_LINE if (CM_DIV_LINE := '#b35806') else None, lw=0.8, label='mean |div| (1/s)')
    ax.axhline(F['noise'][f'k{k}']['q50'], c='0.5', ls='--', lw=0.8)
    ax.set_xlim(F['t'][0], F['t'][-1])
    ax.set_xlabel('t (s from encounter)')
    ax.legend(ncol=2)
    fig.suptitle(f'{F["name"]}: speed by state and region, k = {k}', x=0.01, ha='left')
    return fig


def fig_direction_roses(F: dict, k: int = fl.LAG_PRIMARY, figsize=(15, 4)):
    """Speed-weighted direction histograms (0 = posterior-ward): all frames, per state, per A-P region."""
    set_style()
    L = _ms(F, k)
    th = fl.dir_bin_centres()
    items = [('all', L['dir_hist']['all'], '0.3')] + [(nm, L['dir_hist'][nm], SC[s]) for s, nm in fl.STATES.items()]
    items += [(nm, h, SIGC[F['signal']]) for nm, h in L.get('region_dir_hist', {}).items()]
    fig, axs = plt.subplots(1, len(items), figsize=figsize, subplot_kw=dict(projection='polar'))
    for ax, (nm, h, c) in zip(axs, items):
        h = h / max(h.sum(), 1e-12)
        ax.bar(th, h, width=2 * np.pi / th.size, color=c, alpha=0.8, edgecolor='w', lw=0.5)
        ax.set_theta_zero_location('E')
        ax.set_theta_direction(-1)
        ax.set_xticks(np.radians([0, 90, 180, 270]))
        ax.set_xticklabels(['post.', 'down', 'ant.', 'up'], fontsize=7)
        ax.set_yticks([])
        ap = (h * np.cos(th)).sum() / max(h.sum(), 1e-12)
        ax.set_title(f'{nm}\nA-P bias {ap:+.2f}', fontsize=9)
    fig.suptitle(f'{F["name"]}: flow direction (speed-weighted), k = {k}; A-P bias = mean cos(direction), + = posterior', x=0.01, ha='left')
    return fig


# ----------------------------------------------------------------------------- 4 kymographs, state fields
def fig_kymos_worm(F: dict, k: int = fl.LAG_PRIMARY, Frfp: dict | None = None, E: dict | None = None, figsize=(15, 11)):
    """A-P kymographs: signal, u_x (+ posterior), speed, flux J_x, divergence, curl (and the RFP u_x), with state
    shading and event markers."""
    set_style()
    L = _ms(F, k)
    K = L['kymo']
    t, x = F['t'], x_um(K['S'].shape[1])
    if 'wm' in L:
        K = dict(K, u_x_w=L['wm']['kymo']['u_x'], coh=L['wm']['kymo']['coh'])
    panels = [('S', 'signal', CM['signal'], False), ('u_x', 'per-pair u_x (µm/s, + = posterior)', CM['fluc'], True),
              ('u_x_w', f'{L.get("wm", {}).get("window_s", 10):.0f}-s window-mean u_x (µm/s)', CM['fluc'], True),
              ('coh', 'directional coherence C (0 random … 1 steady)', CM['rel'], False),
              ('speed', 'speed (µm/s)', CM['speed'], False), ('J_x', 'flux J_x = S·u_x', CM['fluc'], True),
              ('div', 'divergence (1/s)', CM['div'], True), ('curl', 'curl (1/s)', CM['curl'], True)]
    panels = [p for p in panels if p[0] in K]
    if Frfp is not None:
        panels.append(('rfp_u_x', 'RFP u_x (registration null)', CM['fluc'], True))
        if 'wm' in _ms(Frfp, k):
            panels.append(('rfp_u_x_w', 'RFP window-mean u_x', CM['fluc'], True))
    fig, axs = plt.subplots(len(panels) + 1, 1, figsize=(figsize[0], 1.6 * len(panels) + 1.8), sharex=True,
                            gridspec_kw=dict(height_ratios=[0.7] + [1] * len(panels), hspace=0.42))
    ax = axs[0]
    _shade(ax, F['D'])
    ax.plot(t, F['D']['vel_lp'], c='k', lw=0.9)
    ax.axhline(0, c='0.5', lw=0.5)
    ax.set_ylabel('velocity\n(mm/s)')
    if E is not None:
        _events(ax, E, t=t)
        ax.legend(loc='upper right', ncol=4, fontsize=7)
    for ax, (key, lab, cmap, signed) in zip(axs[1:], panels):
        if key == 'rfp_u_x':
            Km, ref = _ms(Frfp, k)['kymo']['u_x'], K['u_x']
        elif key == 'rfp_u_x_w':
            Km, ref = _ms(Frfp, k)['wm']['kymo']['u_x'], K['u_x_w']
        else:
            Km = ref = K[key]
        vmin, vmax = (0, 1) if key == 'coh' else _lims(ref, 98, signed)
        im = _kymo(ax, Km, t, x, cmap, vmin, vmax)
        c = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
        c.outline.set_visible(False)
        ax.set_ylabel('A-P (µm)')
        ax.set_title(lab, loc='left', fontsize=9, pad=2)
    axs[-1].set_xlabel('t (s from encounter)')
    axs[-1].set_xlim(t[0], t[-1])
    fig.suptitle(f'{F["name"]} ({GLAB[F["group"]]}): A-P kymographs of the flow, k = {k}', x=0.01, ha='left')
    return fig


def fig_state_fields(F: dict, k: int = fl.LAG_PRIMARY, Frfp: dict | None = None, figsize=(15, 7)):
    """Mean vector field over speed, and mean divergence, per locomotor state (sensor row(s) and RFP row(s))."""
    set_style()
    rows = [(F, fl.SIGNAL_LABELS[F['signal']])] + ([(Frfp, 'RFP')] if Frfp is not None else [])
    fig, axs = plt.subplots(2 * len(rows), 3, figsize=(figsize[0], figsize[1] * len(rows)), squeeze=False)
    vmax = max(_lims(_ms(G, k)['state_fields'][nm]['speed'], 99)[1] for G, _ in rows for nm in fl.STATES.values())
    dv = max(_lims(_ms(G, k)['state_fields'][nm]['div'], 98, True)[1] for G, _ in rows for nm in fl.STATES.values())
    for r, (G, lab) in enumerate(rows):
        L = _ms(G, k)
        SF = L['state_fields']
        SW = L['wm']['state_fields'] if 'wm' in L else SF
        for c, (s, nm) in enumerate(fl.STATES.items()):
            f = SF[nm]
            _im(axs[2 * r, c], f['speed'], CM['speed'], 0, vmax, f'{lab}: {nm} (n = {f["n"]}) speed + mean window-mean field', label='µm/s')
            quiver_sub(axs[2 * r, c], SW[nm]['u_x'], SW[nm]['u_y'], G['support_er'], step=5, scale=12 / max(vmax, 1e-6),
                       coh=SW[nm].get('coh'), coh_min=0.0)
            _im(axs[2 * r + 1, c], f['div'], CM['div'], -dv, dv, f'{nm} divergence', label='1/s')
    fig.suptitle(f'{F["name"]}: mean fields per state, k = {k} (arrows: mean of the window-mean field)', x=0.01, ha='left')
    return fig


# ----------------------------------------------------------------------------- 5 continuity, coherence
def fig_continuity(E: dict, F: dict | None = None, k: int = fl.LAG_PRIMARY, pooled: dict | None = None, figsize=(15, 8)):
    """Continuity budget on the mean projection: R²_adv for u_sensor / u_rfp / 0 (this worm and, if pooled, every
    worm), the per-frame variance budget (transport, compression, residual vs dS/dt) and the source map / kymograph."""
    set_style()
    C = (E.get('continuity', {}) or {}).get(f'k{k}', {})
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    names = list(C)
    ax.bar(range(len(names)), [C[n]['r2_adv'] for n in names], color=[SIGC['dRR0_mean'], SIGC['rfp'], SIGC['dRR0'], '0.6'][:len(names)])
    if pooled is not None and len(pooled['continuity']):
        P = pooled['continuity']
        P = P[P['k'] == k]
        for i, n in enumerate(names):
            v = P[P['field'] == n]
            ax.scatter(np.full(len(v), i) + 0.3, v['r2_adv'], c=[GC[g] for g in v['group']], s=18, zorder=3)
    ax.axhline(0, c='0.5', lw=0.6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha='right')
    ax.set_ylabel('R²_adv = 1 − ⟨(∂S/∂t + ∇·(S u))²⟩ / ⟨(∂S/∂t)²⟩')
    ax.set_title('how much of ∂S/∂t is advection?', loc='left')
    if F is not None and 'var_dSdt' in _ms(F, k)['series']:
        ax = fig.add_subplot(gs[0, 1:])
        S = _ms(F, k)['series']
        _shade(ax, F['D'])
        for key, lab, c in (('var_dSdt', '⟨(∂S/∂t)²⟩', 'k'), ('var_resid', 'residual (local source/sink)', '#b35806'),
                            ('var_transport', 'transport −u·∇S', '#1b7837'), ('var_compress', 'compression −S∇·u', '#542788')):
            ax.plot(F['t'], S[key], c=c, lw=1, label=lab)
        ax.set_yscale('log')
        ax.set_xlim(F['t'][0], F['t'][-1])
        ax.set_ylabel('variance over support')
        ax.set_xlabel('t (s)')
        ax.legend(ncol=4, fontsize=7)
        ax.set_title(f'{F["signal"]} flow applied to the smoothed signal', loc='left')
    if 'u_sensor' in C:
        ax = fig.add_subplot(gs[1, 0])
        v = C['u_sensor']['source_map']
        _im(ax, v, CM['fluc'], *_lims(v, 98, True), 'time-mean source σ = ∂S/∂t + ∇·(S u)', label='signal/s')
        ax = fig.add_subplot(gs[1, 1:])
        Kk = C['u_sensor']['source_kymo']
        _kymo(ax, Kk, E['t'], x_um(Kk.shape[1]), CM['fluc'], *_lims(Kk, 98, True))
        ax.set_ylabel('A-P (µm)')
        ax.set_xlabel('t (s)')
        ax.set_title('source/sink kymograph (what the flow cannot explain)', loc='left')
    fig.suptitle(f'{E["name"]}: continuity budget, k = {k}', x=0.01, ha='left')
    return fig


def fig_coherence(E: dict, F: dict | None = None, k: int = fl.LAG_PRIMARY, figsize=(15, 4)):
    """Per-frame cosine similarity of the sensor flow with the RFP / GFP / raw / mean flows, by state, and vs
    speed_lp; the TV-L1 vs ILK agreement."""
    set_style()
    D = E['D']
    state = D['state'].to_numpy(float)
    coh = E.get('coherence', {}) or {}
    keys = [kk for kk in coh if kk.endswith(f'|k{k}')]
    fig, axs = plt.subplots(1, 3, figsize=figsize)
    ax = axs[0]
    for kk in keys:
        c = np.asarray(coh[kk], float)
        ax.hist(c[np.isfinite(c)], bins=40, range=(-1, 1), histtype='step', lw=1.5, color=SIGC[kk.split('|')[0]],
                label=f'{kk.split("|")[0]} (median {np.nanmedian(c):.2f})')
    ax.set_xlabel('cosine(sensor flow, other flow)')
    ax.set_ylabel('frames')
    ax.legend(fontsize=7)
    ax = axs[1]
    if f'rfp|k{k}' in coh:
        c = np.asarray(coh[f'rfp|k{k}'], float)
        for s, nm in fl.STATES.items():
            sel = np.isfinite(c) & (state == s)
            ax.hist(c[sel], bins=30, range=(-1, 1), histtype='step', lw=1.5, color=SC[s], label=f'{nm} ({np.nanmedian(c[sel]):.2f})')
        ax.set_xlabel('cosine(sensor, RFP) by state')
        ax.legend(fontsize=7)
        ax = axs[2]
        v = D['speed_lp'].to_numpy(float)
        ok = np.isfinite(c) & np.isfinite(v)
        ax.scatter(v[ok] * 1e3, c[ok], s=4, c='0.4', alpha=0.4)
        ax.set_xlabel('speed_lp (µm/s, locomotion)')
        ax.set_ylabel('cosine(sensor, RFP)')
        if F is not None and 'ilk' in F:
            ax.set_title(f'TV-L1 vs ILK median cos {np.nanmedian(F["ilk"]["cos"]):.2f}', loc='left')
    fig.suptitle(f'{E["name"]}: is the sensor flow the registration flow?  k = {k}', x=0.01, ha='left')
    return fig


# ----------------------------------------------------------------------------- 6 event-triggered
def _eta_get(src, group, key):
    if 'eta' in src and group is None:
        return src['eta'].get(key)
    return src['eta'].get(group, {}).get(key)


def fig_eta(src: dict, event: str, signals=('dRR0', 'rfp'), k: int = fl.LAG_PRIMARY, group: str | None = None,
            figsize=(15, 9)):
    """Event-triggered u_x and divergence kymographs (A-P × time from onset) and the mean traces (u_x, speed,
    div, S) with the shift-null bands, one column per signal. ``src`` is an events cache (group=None) or a pooled
    cache with ``group``."""
    set_style()
    cols = [s for s in signals if _eta_get(src, group, f'{s}|k{k}|{event}') is not None]
    if not cols:
        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.text(0.5, 0.5, f'no {event} ETA for {signals} at k={k}', ha='center')
        ax.axis('off')
        return fig
    has_coh = any('coh' in _eta_get(src, group, f'{s}|k{k}|{event}')['fields'] for s in cols)
    has_vn = any('v_n' in _eta_get(src, group, f'{s}|k{k}|{event}')['fields'] for s in cols)
    extra = [('coh', '#6a3d9a', f'coherent? C (0 … 1)')] * has_coh + [('v_n', '#e08214', 'front velocity v_n (µm/s, + = spreading)')] * has_vn
    nrow = 5 + len(extra)
    fig, axs = plt.subplots(nrow, len(cols), figsize=(figsize[0], figsize[1] + 1.5 + 1.2 * len(extra)), squeeze=False,
                            gridspec_kw=dict(height_ratios=[1.2, 1.2, 1, 0.7, 0.7] + [0.7] * len(extra), hspace=0.45))
    for j, s in enumerate(cols):
        R = _eta_get(src, group, f'{s}|k{k}|{event}')
        rel = R['rel']
        W = R['fields']['u_x']['kymo'].shape[0]
        x = x_um(W)
        for r, (fn, cmap, lab) in enumerate((('u_x', CM['fluc'], 'u_x (+ posterior)'), ('div', CM['div'], 'divergence'))):
            ax = axs[r, j]
            Kk = R['fields'][fn]['kymo']
            vmin, vmax = _lims(Kk, 98, True)
            im = ax.imshow(Kk, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, extent=[rel[0], rel[-1], x[-1], x[0]], interpolation='nearest')
            if 'null_kymo_lo' in R['fields'][fn]:
                sig = (Kk < R['fields'][fn]['null_kymo_lo']) | (Kk > R['fields'][fn]['null_kymo_hi'])
                ax.contour(rel, x, sig.astype(float), levels=[0.5], colors='k', linewidths=0.6)
            ax.axvline(0, c='k', lw=0.6, ls=':')
            ax.set_ylabel('A-P (µm)')
            ax.set_title(f'{s}: {lab} ({R["n_events"]} events)', loc='left', fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).outline.set_visible(False)
        ax = axs[2, j]
        for fn, c, lab, ls in (('u_x', SIGC[s], 'u_x', '-'), ('u_x_w', SIGC[s], 'u_x (window mean)', '--'),
                               ('speed', '0.3', 'speed', '-'), ('J_x', '#4575b4', 'J_x', '-')):
            if fn in R['fields']:
                f = R['fields'][fn]
                if 'null_trace_lo' in f and ls == '-':
                    ax.fill_between(rel, f['null_trace_lo'], f['null_trace_hi'], color=c, alpha=0.15, lw=0)
                ax.plot(rel, f['trace'], c=c, lw=1.4, ls=ls, label=lab)
        ax.axvline(0, c='k', lw=0.6, ls=':')
        ax.axhline(0, c='0.6', lw=0.5)
        ax.set_ylabel('µm/s')
        ax.legend(ncol=3, fontsize=7)
        for r_, (fn, c, lab) in enumerate([('div', '#b35806', 'mean divergence (1/s)'), ('S', 'k', 'signal (Δ from baseline)')] + extra):
            ax = axs[3 + r_, j]
            f = R['fields'].get(fn)
            if f is None:
                ax.axis('off')
                continue
            y = f['trace'] - (np.nanmean(f['trace'][(rel >= -10) & (rel <= -2)]) if fn == 'S' else 0)
            if 'null_trace_lo' in f and fn in ('div', 'coh', 'v_n'):
                ax.fill_between(rel, f['null_trace_lo'], f['null_trace_hi'], color=c, alpha=0.15, lw=0)
            ax.plot(rel, y, c=c, lw=1.4)
            ax.axvline(0, c='k', lw=0.6, ls=':')
            ax.axhline(0, c='0.6', lw=0.5)
            ax.set_ylabel(lab, fontsize=8)
        axs[nrow - 1, j].set_xlabel(f'time from {fl.EVENT_LABELS.get(event, event)} (s)')
    title = src.get('name', '') or f'pooled {GLAB.get(group, group)}'
    fig.suptitle(f'{title}: {fl.EVENT_LABELS.get(event, event)}-triggered flow, k = {k} (bands: 95 % shift null)', x=0.01, ha='left')
    return fig


def fig_eta_maps(src: dict, event: str, signal: str = 'dRR0', k: int = fl.LAG_PRIMARY, group: str | None = None,
                 taus=(-5.0, 0.0, 5.0, 10.0, 20.0), half_s: float = 2.5, figsize=(16, 5.5)):
    """Mean 2-D vector field (arrows) over the mean divergence at several times from onset, plus the
    response-window map with the shift-null threshold (hatched = |map| < FWER threshold)."""
    set_style()
    R = _eta_get(src, group, f'{signal}|k{k}|{event}')
    if R is None or 'maps' not in R['fields']['u_x']:
        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.text(0.5, 0.5, f'no maps for {signal} {event}', ha='center')
        ax.axis('off')
        return fig
    rel = R['rel']
    kx, ky = ('u_x_w', 'u_y_w') if 'u_x_w' in R['fields'] and 'maps' in R['fields']['u_x_w'] else ('u_x', 'u_y')
    Mx, My, Md, Ms = (R['fields'][f]['maps'] for f in (kx, ky, 'div', 'S'))
    fig, axs = plt.subplots(2, len(taus) + 1, figsize=figsize, squeeze=False)
    dv = _lims(Md, 98, True)[1]
    vmax = max(np.nanpercentile(np.hypot(Mx, My), 99), 1e-6)
    lo, hi = _lims(Ms, 99)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for j, tau in enumerate(taus):
            sel = (rel >= tau - half_s) & (rel <= tau + half_s)
            ux, uy, dvv, ss = (np.nanmean(M[sel], 0) for M in (Mx, My, Md, Ms))
            _im(axs[0, j], ss, CM['signal'], lo, hi, f'τ = {tau:+.0f} s: signal + flow', cbar=j == len(taus) - 1, label='signal')
            quiver_sub(axs[0, j], ux, uy, None, step=5, scale=10 / vmax, width=0.006)
            _im(axs[1, j], dvv, CM['div'], -dv, dv, 'divergence + flow', cbar=j == len(taus) - 1, label='1/s')
            quiver_sub(axs[1, j], ux, uy, None, step=5, scale=10 / vmax, color=ARROW_DARK, width=0.005)
            if j == 0:
                arrow_legend(axs[0, j], vmax, 10 / vmax)
    f = R['fields']['u_x']
    _im(axs[0, -1], f['resp_map'], CM['fluc'], *_lims(f['resp_map'], 98, True), 'u_x, response window mean', label='µm/s')
    if 'null_map_fwer' in f:
        sig = np.abs(f['resp_map']) > f['null_map_fwer']
        axs[0, -1].contour(x_um(sig.shape[1]), (np.arange(sig.shape[0]) + 0.5) * fl.PX_UM, sig.astype(float), levels=[0.5], colors='k', linewidths=0.6)
        axs[0, -1].set_title(f'u_x response (contour: |·| > FWER {f["null_map_fwer"]:.2f})', loc='left', fontsize=9)
    f = R['fields']['div']
    _im(axs[1, -1], f['resp_map'], CM['div'], *_lims(f['resp_map'], 98, True), 'divergence, response window', label='1/s')
    if 'null_map_fwer' in f:
        sig = np.abs(f['resp_map']) > f['null_map_fwer']
        axs[1, -1].contour(x_um(sig.shape[1]), (np.arange(sig.shape[0]) + 0.5) * fl.PX_UM, sig.astype(float), levels=[0.5], colors='k', linewidths=0.6)
    title = src.get('name', '') or f'pooled {GLAB.get(group, group)}'
    fig.suptitle(f'{title}: {fl.EVENT_LABELS.get(event, event)}-triggered fields ({signal}, k = {k}, {R["n_events"]} events; '
                 f'arrows = {"window-mean" if kx == "u_x_w" else "per-pair"} field)', x=0.01, ha='left')
    return fig


# ----------------------------------------------------------------------------- 7 tracers, streamlines
def fig_tracers(E: dict, F: dict, key: str = 'encounter_0', figsize=(15, 5)):
    """Tracer trajectories (seeded on a grid, advected 60 s through the primary flow) over the mean signal,
    coloured by time; net A-P displacement vs the time-shuffled null and the RFP-flow tracers."""
    set_style()
    tr = (E.get('tracers', {}) or {}).get(key)
    if tr is None:
        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.text(0.5, 0.5, f'no tracers {key} (available: {list(E["tracers"])})', ha='center')
        ax.axis('off')
        return fig
    pos = tr.get('pos_w', tr['pos'])
    t0 = int(tr['t0'])
    T = pos.shape[1]
    fig, axs = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    ax = axs[0]
    _im(ax, np.nanmean(F['Ss'][t0:t0 + T], 0), CM['signal'], *_lims(F['Ss'][F['prep']['ok_frame']], 99),
        f'tracers from t = {F["t"][t0]:.0f} s for {T * F["dt"]:.0f} s through the {"window-mean" if "pos_w" in tr else "per-pair"} field (colour = time)', label='signal')
    cmap = CM['time'] if not isinstance(CM['time'], str) else mpl.colormaps[CM['time']]
    for p in pos:
        xs, ys = x_um(F['Ss'].shape[2])[0] + p[:, 1] * fl.PX_UM, (p[:, 0] + 0.5) * fl.PX_UM
        pts = np.stack([xs, ys], 1)
        segs = np.stack([pts[:-1], pts[1:]], 1)
        lc = mpl.collections.LineCollection(segs, cmap=cmap, norm=Normalize(0, T), lw=0.9, alpha=0.9)
        lc.set_array(np.arange(T - 1))
        ax.add_collection(lc)
    ax = axs[1]
    dx = tr['disp'][:, 1] * fl.PX_UM
    nul = tr['null'][:, :, 1].ravel() * fl.PX_UM
    ax.hist(nul, bins=40, color='0.75', density=True, label=f'time-shuffled null ({np.median(nul):+.1f})')
    ax.hist(dx, bins=30, histtype='step', lw=1.8, color=SIGC['dRR0'], density=True, label=f'sensor per-pair flow ({np.median(dx):+.1f})')
    if 'disp_w' in tr:
        dw = tr['disp_w'][:, 1] * fl.PX_UM
        ax.hist(dw, bins=30, histtype='step', lw=1.8, ls='--', color=SIGC['dRR0'], density=True, label=f'sensor window-mean flow ({np.median(dw):+.1f})')
    if 'disp_rfp' in tr:
        dr = tr['disp_rfp'][:, 1] * fl.PX_UM
        ax.hist(dr, bins=30, histtype='step', lw=1.8, color=SIGC['rfp'], density=True, label=f'RFP flow ({np.median(dr):+.1f})')
    ax.set_xlabel('net A-P displacement (µm, + = posterior)')
    ax.set_ylabel('density')
    ax.legend(fontsize=7)
    ax = axs[2]
    mag = np.hypot(*(tr['disp'].T)) * fl.PX_UM
    ax.scatter(x_um(F['Ss'].shape[2])[0] + tr['seeds'][:, 1] * fl.PX_UM, mag, s=10, c=SIGC['dRR0'], label='sensor')
    if 'disp_rfp' in tr:
        ax.scatter(x_um(F['Ss'].shape[2])[0] + tr['seeds'][:, 1] * fl.PX_UM, np.hypot(*(tr['disp_rfp'].T)) * fl.PX_UM, s=10, c=SIGC['rfp'], label='RFP')
    ax.set_xlabel('seed A-P position (µm)')
    ax.set_ylabel('|displacement| (µm)')
    ax.legend(fontsize=7)
    fig.suptitle(f'{E["name"]}: where does the pattern go? tracer advection ({key})', x=0.01, ha='left')
    return fig


def fig_streamlines(F: dict, k: int = fl.LAG_PRIMARY, epochs=None, window_s: float = 10.0, ncol: int = 3, figsize=None):
    """Streamlines of the flow averaged over ``window_s`` around each epoch (s from encounter), over the mean
    signal of the window. Per-frame streamlines of sub-pixel fields are noise art; averaged ones are not."""
    set_style()
    L = fl.lag_fields(F, k, continuity=False)
    t = F['t']
    window_s = L.get('window_s', window_s)
    if epochs is None:
        ok = np.flatnonzero(F['prep']['ok_frame'])
        epochs = np.linspace(t[ok[0]] + window_s, t[ok[-1]] - window_s, 6)
    nrow = int(np.ceil(len(epochs) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=figsize or (5 * ncol, 2.6 * nrow + 0.6), squeeze=False)
    H, W = L['mask'].shape
    X, Y = x_um(W), (np.arange(H) + 0.5) * fl.PX_UM
    lo, hi = _lims(F['Ss'][F['prep']['ok_frame']], 99)
    vmax = display_scale(L)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for ax, e in zip(axs.ravel(), epochs):
            i = int(np.argmin(np.abs(t - e)))
            sel = (t >= e - window_s / 2) & (t <= e + window_s / 2)
            ux, uy, coh, ss = L['u_x_w'][i], L['u_y_w'][i], L['coh'][i], np.nanmean(F['Ss'][sel], 0)
            keep = np.isfinite(coh) & (coh >= fl.COH_MIN)
            _im(ax, ss, CM['signal'], lo, hi, f't = {e:.0f} ± {window_s / 2:.0f} s ({keep[L["mask"]].mean():.0%} coherent)', cbar=False)
            sp = np.hypot(ux, uy)
            ax.streamplot(X, Y, np.where(keep, np.nan_to_num(ux), 0.0), np.where(keep, np.nan_to_num(uy), 0.0), color=np.nan_to_num(sp),
                          cmap=CM['speed'], density=1.2, linewidth=0.8, arrowsize=0.7, norm=Normalize(0, vmax))
        for ax in axs.ravel()[len(epochs):]:
            ax.axis('off')
    fig.suptitle(f'{F["name"]}: streamlines of the {window_s:.0f}-s window-mean flow where C ≥ {fl.COH_MIN:g} (colour = speed, ≤ {vmax:.2g} µm/s), k = {k}', x=0.01, ha='left')
    return fig


# ----------------------------------------------------------------------------- 8 sweep, ROIs, summary
def fig_sweep(SW: dict, figsize=(16, 4.6)):
    """Lag × frame-integration sweep (σ_xy = 2): per-pair median speed with the noise band and the noise-sequence
    control, the window-mean speed vs its null, the coherent fraction vs its null, and the cosine with the default
    configuration; one line per integration rule (W = 1, k/4, k/2). The σ_xy variants at the primary (k, W) are
    the separate markers in the first panel."""
    set_style()
    tab = SW['table'].copy()
    if 'sigma_t' in tab and 'w' not in tab:            # old-format cache
        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.text(0.5, 0.5, 'old sweep cache (σ_xy × σ_t); rerun --stage sweep', ha='center')
        ax.axis('off')
        return fig
    main = tab[tab['sigma_xy'] == fl.SIGMA_XY].copy()
    main['rule'] = ['W = 1' if w == 1 else ('W = k/2' if w == max(1, k // 2) else 'W = k/4') for k, w in zip(main['k'], main['w'])]
    rules = ['W = 1', 'W = k/4', 'W = k/2']
    cols = {'W = 1': '0.75', 'W = k/4': '0.45', 'W = k/2': SIGC['dRR0']}
    fig, axs = plt.subplots(1, 4, figsize=figsize)
    for rule in rules:
        sub = main[main['rule'] == rule].sort_values('k')
        if not len(sub):
            continue
        c = cols[rule]
        axs[0].plot(sub['k'], sub['q50'], 'o-', c=c, lw=2, label=rule)
        axs[0].fill_between(sub['k'], sub['noise_q50_lo'], sub['noise_q50'], color=c, alpha=0.15, lw=0)
        axs[0].plot(sub['k'], sub['seq_q50'], 'D:', c=c, ms=4, lw=1)
        axs[1].plot(sub['k'], sub['wm_q50'], 'o-', c=c, lw=2, label=rule)
        axs[1].plot(sub['k'], sub['seq_wm_q50'], 'D:', c=c, ms=4, lw=1)
        axs[2].plot(sub['k'], sub['coh_frac'], 'o-', c=c, lw=2, label=rule)
        axs[2].plot(sub['k'], sub['seq_coh_frac'], 'D:', c=c, ms=4, lw=1)
        axs[3].plot(sub['k'], sub['cos_default'], 'o-', c=c, lw=2, label=rule)
    other = tab[tab['sigma_xy'] != fl.SIGMA_XY]
    for _, r in other.iterrows():
        axs[0].plot([r['k']], [r['q50']], marker='*', ms=9, c='#e08214', ls='none', label=f'σ_xy = {r["sigma_xy"]:g}')
        axs[2].plot([r['k']], [r['coh_frac']], marker='*', ms=9, c='#e08214', ls='none')
    ks = sorted(tab['k'].unique())
    for ax, lab in zip(axs, ('per-pair speed (µm/s)\nband: noise control; dotted: noise seq.',
                             f'{SW.get("window_s", 10):.0f}-s window-mean speed (µm/s)\ndotted: noise sequence',
                             f'fraction with C ≥ {fl.COH_MIN:g}\ndotted: noise sequence',
                             f'cos with the default\n({SW.get("ref_key", "")})')):
        ax.set_xscale('log')
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel('lag k (frames)')
        ax.set_title(lab, loc='left', fontsize=9)
    axs[0].set_yscale('log')
    axs[2].set_ylim(0, 1)
    axs[0].legend(fontsize=7)
    fig.subplots_adjust(top=0.78, bottom=0.17, wspace=0.3)
    fig.suptitle(f'{SW["name"]}: lag × frame-integration sweep ({SW["signal"]}, σ_xy = {fl.SIGMA_XY:g} px unless marked)', x=0.01, ha='left', y=0.98)
    return fig


def fig_rois(F: dict, k: int = fl.LAG_PRIMARY, figsize=(15, 7)):
    """Per-ROI (roi.tif) time series of u_x, speed and divergence with state shading."""
    set_style()
    L = _ms(F, k)
    if 'roi' not in L or not len(L['roi'].columns):
        fig, ax = plt.subplots(figsize=(6, 1.5))
        ax.text(0.5, 0.5, f'{F["name"]}: no roi.tif', ha='center')
        ax.axis('off')
        return fig
    R = L['roi']
    rois = sorted({c.split(':')[0] for c in R.columns})
    fig, axs = plt.subplots(3, 1, figsize=figsize, sharex=True)
    cols = plt.get_cmap('Dark2')(np.linspace(0, 1, 8))
    for ax, fn, lab in zip(axs, ('u_x', 'speed', 'div'), ('u_x (µm/s, + posterior)', 'speed (µm/s)', 'divergence (1/s)')):
        _shade(ax, F['D'])
        for i, r in enumerate(rois):
            if f'{r}:{fn}' in R:
                ax.plot(F['t'], R[f'{r}:{fn}'], c=cols[i % 8], lw=0.9, label=r)
        ax.set_ylabel(lab)
        ax.axhline(0, c='0.6', lw=0.5)
    axs[0].legend(ncol=len(rois), fontsize=7)
    axs[-1].set_xlabel('t (s from encounter)')
    axs[-1].set_xlim(F['t'][0], F['t'][-1])
    fig.suptitle(f'{F["name"]}: flow per anatomical ROI, k = {k}', x=0.01, ha='left')
    return fig


def fig_summary(pooled: dict, E: dict | None = None, k: int = fl.LAG_PRIMARY, figsize=(16, 9)):
    """One page: speed-vs-lag by signal, R²_adv by counterfactual, coherence with RFP by state, and the pooled
    encounter- and reverse-onset-triggered u_x traces (sensor vs RFP)."""
    set_style()
    tab = pooled['speed']
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    for s in [s for s in fl.SIGNALS if s in set(tab['signal'])]:
        m = tab[tab['signal'] == s].groupby('k')['q50'].mean()
        ax.plot(m.index, m.values, 'o-', c=SIGC[s], lw=2, label=fl.SIGNAL_LABELS[s])
    nz = tab[tab['signal'] == 'dRR0'].groupby('k')['noise_q50'].mean()
    lo = tab[tab['signal'] == 'dRR0'].groupby('k')['noise_q50_lo'].mean() if 'noise_q50_lo' in tab else nz
    ax.fill_between(nz.index, lo.values, nz.values, color='0.5', alpha=0.2, lw=0, label='noise control')
    ax.plot(nz.index, nz.values, 's--', c='0.5', lw=1.5)
    if 'seq_q50' in tab:
        sq = tab[tab['signal'] == 'dRR0'].groupby('k')['seq_q50'].mean()
        ax.plot(sq.index, sq.values, 'D:', c='0.5', ms=4, lw=1.2, label='noise sequence')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(sorted(tab['k'].unique()))
    ax.set_xticklabels(_k_labels(tab, sorted(tab['k'].unique())), fontsize=7)
    ax.set_xlabel('lag k (frames)')
    ax.set_ylabel('median speed (µm/s)')
    ax.legend(fontsize=7)
    ax.set_title('speed vs lag (flat = motion, 1/k = noise)', loc='left')
    ax = fig.add_subplot(gs[0, 1])
    C = pooled['continuity']
    if len(C):
        C = C[C['k'] == k]
        fields = list(dict.fromkeys(C['field']))
        for i, f in enumerate(fields):
            v = C[C['field'] == f]
            ax.scatter(np.full(len(v), i) + np.random.default_rng(1).uniform(-0.15, 0.15, len(v)), v['r2_adv'], c=[GC[g] for g in v['group']], s=22)
            ax.plot([i - 0.3, i + 0.3], [v['r2_adv'].mean()] * 2, c='k', lw=2)
        ax.set_xticks(range(len(fields)))
        ax.set_xticklabels(fields, rotation=20, ha='right')
        ax.axhline(0, c='0.5', lw=0.6)
    ax.set_ylabel('R²_adv')
    ax.set_title('continuity: advection by which flow?', loc='left')
    ax = fig.add_subplot(gs[0, 2])
    Co = pooled['coherence']
    if len(Co):
        Co = Co[(Co['k'] == k) & (Co['signal'] == 'rfp')]
        for i, nm in enumerate(('cos_all', 'cos_forward', 'cos_pause', 'cos_reverse')):
            ax.scatter(np.full(len(Co), i), Co[nm], c=[GC[g] for g in Co['group']], s=22)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['all', 'forward', 'pause', 'reverse'])
        ax.axhline(0, c='0.5', lw=0.6)
    ax.set_ylabel('median cos(sensor, RFP)')
    ax.set_title('registration-flow coherence', loc='left')
    for j, ev in enumerate(('encounter', 'rise', 'reverse_on')):
        ax = fig.add_subplot(gs[1, j])
        for s in ('dRR0', 'rfp'):
            for g in pooled['eta']:
                R = pooled['eta'][g].get(f'{s}|k{k}|{ev}')
                if R is None:
                    continue
                f = R['fields']['u_x']
                c = SIGC[s] if g == 'g5ht' else GC['gfp']
                if 'null_trace_lo' in f:
                    ax.fill_between(R['rel'], f['null_trace_lo'], f['null_trace_hi'], color=c, alpha=0.12, lw=0)
                ax.plot(R['rel'], f['trace'], c=c, lw=1.6, label=f'{s} {GLAB[g]} ({R["n_events"]} ev, {len(R["worms"])} worms)')
        ax.axvline(0, c='k', lw=0.6, ls=':')
        ax.axhline(0, c='0.6', lw=0.5)
        ax.set_xlabel(f'time from {fl.EVENT_LABELS[ev]} (s)')
        ax.set_ylabel('u_x (µm/s, + posterior)')
        ax.legend(fontsize=6)
    fig.suptitle('2-D flow of the g5HT pattern: summary', x=0.01, ha='left')
    return fig


# ----------------------------------------------------------------------------- 9 behaviour coupling
def lagged_corr(y: np.ndarray, v: np.ndarray, dt: float, lags_s=np.arange(-30.0, 30.1, 1.0), n_shift: int = 200, seed: int = 0):
    """r(L) = corr(y(t), v(t − L)) (L > 0: behaviour precedes the flow statistic) and the 95 % circular-shift band."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    L = np.round(lags_s / dt).astype(int)

    def corr(yy, vv):
        out = np.full(L.size, np.nan)
        for j, l in enumerate(L):
            vs = np.roll(vv, l)
            if l > 0:
                vs[:l] = np.nan
            elif l < 0:
                vs[l:] = np.nan
            ok = np.isfinite(yy) & np.isfinite(vs)
            if ok.sum() > 20:
                out[j] = np.corrcoef(yy[ok], vs[ok])[0, 1]
        return out
    r = corr(y, v)
    rng = np.random.default_rng(seed)
    null = np.array([corr(y, np.roll(v, s)) for s in _shift_idx(y.size, dt, n_shift, rng)])
    return lags_s, r, np.nanpercentile(null, 2.5, 0), np.nanpercentile(null, 97.5, 0)


def fig_behaviour_coupling(F: dict, Frfp: dict | None = None, k: int = fl.LAG_PRIMARY, n_shift: int = 200, figsize=(15, 7)):
    """Lagged correlation of the per-frame flow statistics (median speed, mean u_x, mean divergence, mean |div|)
    with the behaviour variables (vel_lp, speed_lp, head_curv_lp, head_move), sensor (solid) and RFP (dashed),
    with the sensor's 95 % shift-null band. L > 0: behaviour leads."""
    set_style()
    D, dt = F['D'], F['dt']
    stats = (('speed', 'median speed'), ('u_x', 'mean u_x'), ('div', 'mean div'), ('abs_div', 'mean |div|'))
    bvars = (('vel_lp', 'velocity'), ('speed_lp', 'locomotion speed'), ('head_curv_lp', 'head curvature'), ('head_move', 'head movement'))
    fig, axs = plt.subplots(len(stats), len(bvars), figsize=figsize, sharex=True, sharey=True, squeeze=False)
    for i, (sk, sl) in enumerate(stats):
        for j, (bk, bl) in enumerate(bvars):
            ax = axs[i, j]
            y = _ms(F, k)['series'][sk]
            lags, r, lo, hi = lagged_corr(y, D[bk].to_numpy(float), dt, n_shift=n_shift)
            ax.fill_between(lags, lo, hi, color=SIGC[F['signal']], alpha=0.15, lw=0)
            ax.plot(lags, r, c=SIGC[F['signal']], lw=1.5, label='sensor flow')
            if Frfp is not None:
                _, rr, _, _ = lagged_corr(_ms(Frfp, k)['series'][sk], D[bk].to_numpy(float), dt, n_shift=0) if False else \
                    (lags, *lagged_corr(_ms(Frfp, k)['series'][sk], D[bk].to_numpy(float), dt, n_shift=10)[1:])
                ax.plot(lags, rr, c=SIGC['rfp'], lw=1.2, ls='--', label='RFP flow')
            ax.axvline(0, c='0.6', lw=0.5)
            ax.axhline(0, c='0.6', lw=0.5)
            if i == 0:
                ax.set_title(bl, loc='left')
            if j == 0:
                ax.set_ylabel(f'{sl}\nr')
            if i == len(stats) - 1:
                ax.set_xlabel('lag L (s), L > 0: behaviour leads')
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f'{F["name"]}: lagged coupling of flow statistics to behaviour, k = {k} (band: 95 % shift null)', x=0.01, ha='left')
    return fig


# ----------------------------------------------------------------------------- 10 integration, coherence, front velocity
def _t_index(F, t_center):
    t = F['t']
    return int(np.argmin(np.abs(t - t_center)))


def fig_integration_demo(F: dict, Frfp: dict | None = None, E: dict | None = None, t_center: float | None = None,
                         k_fast: int = 2, k: int = fl.LAG_PRIMARY, span_s: float = 60.0, figsize=(16, 7.5)):
    """Before / after: the same moment seen through (a) the per-pair lag-``k_fast`` field (≈ 1 s, the first-run
    look), (b) the per-pair integrated lag-``k`` field, (c) the window-mean lag-``k`` field with arrows only where
    C ≥ COH_MIN, (d) the coherence map — sensor row and RFP row — and, below, ±span_s/2 around that time: the
    per-frame coherent fraction (sensor, RFP, noise-sequence null) and the median speed (per pair vs window mean).
    ``t_center`` defaults to the largest rise in the events cache."""
    set_style()
    if t_center is None:
        if E is not None and E['events'].get('rise', np.array([])).size:
            t_center = float(F['t'][int(E['events']['rise'][0])])
        else:
            ok = np.flatnonzero(F['prep']['ok_frame'])
            t_center = float(F['t'][ok[len(ok) // 2]])
    i = _t_index(F, t_center)
    rows = [(F, fl.SIGNAL_LABELS[F['signal']], SIGC['dRR0'])] + ([(Frfp, 'RFP (registration null)', SIGC['rfp'])] if Frfp is not None else [])
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(len(rows) + 1, 4, height_ratios=[1.0] * len(rows) + [1.1], hspace=0.35, wspace=0.12)
    lo, hi = _lims(F['Ss'][F['prep']['ok_frame']], 99)
    for r, (G, lab, col) in enumerate(rows):
        Lf = fl.lag_fields(G, k_fast, continuity=False) if f'k{k_fast}' in G['lags'] and 'u_x' in G['lags'][f'k{k_fast}'] else None
        L = fl.lag_fields(G, k, continuity=False)
        vmax = display_scale(L)
        img = G['Ss'][i]
        glo, ghi = (lo, hi) if r == 0 else _lims(G['Ss'][G['prep']['ok_frame']], 99)
        panels = []
        if Lf is not None:
            panels.append((Lf['u_x'][i], Lf['u_y'][i], None, f'per-pair field, k = {k_fast} ({k_fast * G["dt"]:.1f} s, W = {G["lags"][f"k{k_fast}"].get("w", 1)})'))
        panels.append((L['u_x'][i], L['u_y'][i], None, f'per-pair field, k = {k} ({k * G["dt"]:.1f} s, W = {G["lags"][f"k{k}"].get("w", 1)})'))
        panels.append((L['u_x_w'][i], L['u_y_w'][i], L['coh'][i], f'{L["window_s"]:.0f}-s window mean, arrows where C ≥ {fl.COH_MIN:g}'))
        for c, (ux, uy, coh, title) in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            _im(ax, img, CM['signal'] if r == 0 else 'gray', glo, ghi, f'{lab}\n{title}' if c == 0 else title, cbar=False)
            quiver_sub(ax, ux, uy, L['mask'], step=4, scale=12 / vmax, width=0.006, coh=coh)
            if c == 0:
                arrow_legend(ax, vmax, 12 / vmax)
        ax = fig.add_subplot(gs[r, 3])
        _im(ax, L['coh'][i], CM['rel'], 0, 1, f'coherence C of the window mean\n({np.nanmean(L["coh"][i][L["mask"]] >= fl.COH_MIN):.0%} of pixels ≥ {fl.COH_MIN:g})', label='C')
    ax = fig.add_subplot(gs[-1, :2])
    t = F['t']
    sel = (t >= t_center - span_s / 2) & (t <= t_center + span_s / 2)
    _shade(ax, F['D'])
    for G, lab, col in rows:
        L = _ms(G, k)
        if 'wm' in L:
            ax.plot(t[sel], L['wm']['series']['coh_frac'][sel], c=col, lw=1.5, label=lab.split(' (')[0])
        N = G['noise'][f'k{k}']
        if 'seq' in N and G is F:
            ax.axhline(N['seq']['coh_frac'], c=SIGC['noise'], lw=1, ls=':', label='noise-sequence null')
    ax.axvline(t_center, c='k', lw=0.8, ls=':')
    ax.set_xlim(t_center - span_s / 2, t_center + span_s / 2)
    ax.set_ylim(0, 1)
    ax.set_ylabel(f'fraction of pixels with C ≥ {fl.COH_MIN:g}')
    ax.set_xlabel('t (s from encounter)')
    ax.set_title('coherent fraction over time (shading: forward blue / reverse red)', loc='left')
    ax.legend(fontsize=7, ncol=3, loc='upper left')
    ax = fig.add_subplot(gs[-1, 2:])
    _shade(ax, F['D'])
    L = _ms(F, k)
    ax.plot(t[sel], L['series']['speed'][sel], c=SIGC['dRR0'], lw=0.9, alpha=0.6, label=f'per pair, k = {k}')
    if 'wm' in L:
        ax.plot(t[sel], L['wm']['series']['speed'][sel], c=SIGC['dRR0'], lw=1.8, label=f'{L["wm"]["window_s"]:.0f}-s window mean')
    if f'k{k_fast}' in F['lags']:
        ax.plot(t[sel], F['lags'][f'k{k_fast}']['series']['speed'][sel], c='0.4', lw=0.9, alpha=0.7, label=f'per pair, k = {k_fast}')
    N = F['noise'][f'k{k}']
    ax.axhline(N['q50'], c=SIGC['noise'], lw=1, ls='--', label='noise control (upper)')
    if 'seq' in N:
        ax.axhline(N['seq']['wm_q50'], c=SIGC['noise'], lw=1, ls=':', label='noise sequence, window mean')
    ax.axvline(t_center, c='k', lw=0.8, ls=':')
    ax.set_xlim(t_center - span_s / 2, t_center + span_s / 2)
    ax.set_ylabel('median speed (µm/s)')
    ax.set_xlabel('t (s from encounter)')
    ax.set_title('median flow speed over time', loc='left')
    ax.legend(fontsize=7, ncol=2, loc='upper left')
    fig.suptitle(f'{F["name"]}: why the per-frame field flickers and what integrating frames does (t = {t_center:.0f} s)', x=0.01, ha='left')
    return fig


def fig_coherence_map(F: dict, Frfp: dict | None = None, k: int = fl.LAG_PRIMARY, figsize=(16, 7)):
    """Is there a steadily directed flow anywhere? Time-mean coherence maps (sensor | RFP), coherent fraction over
    time with state shading and the noise-sequence null, coherent fraction per state and per A-P region (sensor vs
    RFP vs null), and the mean window-mean field over the mean coherence."""
    set_style()
    rows = [(F, fl.SIGNAL_LABELS[F['signal']], SIGC['dRR0'])] + ([(Frfp, 'RFP', SIGC['rfp'])] if Frfp is not None else [])
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1], hspace=0.45, wspace=0.4)
    t = F['t']
    for r, (G, lab, col) in enumerate(rows):
        L = _ms(G, k)
        if 'wm' not in L:
            continue
        ax = fig.add_subplot(gs[0, r])
        _im(ax, L['wm']['mean_maps']['coh'], CM['rel'], 0, 1, f'{"sensor" if r == 0 else "RFP"}: time-mean C\n+ mean window-mean field', label='C')
        vmax = max(_lims(L['wm']['mean_maps']['speed'], 99)[1], 1e-6)
        quiver_sub(ax, L['wm']['mean_maps']['u_x'], L['wm']['mean_maps']['u_y'], G['support_er'], step=5, scale=12 / vmax)
        arrow_legend(ax, vmax, 12 / vmax)
    ax = fig.add_subplot(gs[0, 2:])
    _shade(ax, F['D'])
    for G, lab, col in rows:
        L = _ms(G, k)
        if 'wm' in L:
            ax.plot(t, L['wm']['series']['coh_frac'], c=col, lw=1.2, label=lab.split(' (')[0])
    N = F['noise'][f'k{k}']
    if 'seq' in N:
        ax.axhline(N['seq']['coh_frac'], c=SIGC['noise'], lw=1, ls=':', label='noise-sequence null')
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, 1)
    ax.set_ylabel(f'fraction with C ≥ {fl.COH_MIN:g}')
    ax.set_xlabel('t (s from encounter)')
    ax.set_title('coherent fraction over time', loc='left')
    ax.legend(fontsize=7, ncol=3)
    ax = fig.add_subplot(gs[1, 0])
    names = list(fl.STATES.values())
    xw = 0.8 / len(rows)
    for j, (G, lab, col) in enumerate(rows):
        W = _ms(G, k).get('wm', {})
        ax.bar(np.arange(len(names)) + j * xw, [W.get(f'coh_frac_{nm}', np.nan) for nm in names], width=xw, color=col, label=lab.split(' (')[0])
    if 'seq' in N:
        ax.axhline(N['seq']['coh_frac'], c=SIGC['noise'], lw=1, ls=':')
    ax.set_xticks(np.arange(len(names)) + xw * (len(rows) - 1) / 2)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1)
    ax.set_ylabel(f'fraction with C ≥ {fl.COH_MIN:g}')
    ax.set_title('by locomotor state', loc='left')
    ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[1, 1])
    reg = _ms(F, k).get('wm', {}).get('region_coh_frac', {})
    for j, (G, lab, col) in enumerate(rows):
        rg = _ms(G, k).get('wm', {}).get('region_coh_frac', {})
        ax.bar(np.arange(len(reg)) + j * xw, [rg.get(nm, np.nan) for nm in reg], width=xw, color=col)
    if 'seq' in N:
        ax.axhline(N['seq']['coh_frac'], c=SIGC['noise'], lw=1, ls=':')
    ax.set_xticks(np.arange(len(reg)) + xw * (len(rows) - 1) / 2)
    ax.set_xticklabels(list(reg))
    ax.set_ylim(0, 1)
    ax.set_title('by A-P third', loc='left')
    ax = fig.add_subplot(gs[1, 2:])
    for G, lab, col in rows:
        L = _ms(G, k)
        if 'wm' in L:
            ax.plot(t, L['wm']['series']['speed'], c=col, lw=1.2, label=f'{lab.split(" (")[0]} window-mean speed')
    if 'seq' in N:
        ax.axhline(N['seq']['wm_q50'], c=SIGC['noise'], lw=1, ls=':', label='noise sequence (window mean)')
    _shade(ax, F['D'])
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel('median |⟨u⟩| (µm/s)')
    ax.set_xlabel('t (s from encounter)')
    ax.set_title('window-mean speed over time', loc='left')
    ax.legend(fontsize=7, ncol=3)
    fig.suptitle(f'{F["name"]}: directional coherence of the {_ms(F, k).get("wm", {}).get("window_s", 10):.0f}-s window-mean flow, k = {k}', x=0.01, ha='left')
    return fig


def fig_front_velocity(Fraw: dict, E: dict | None = None, Frfp: dict | None = None, t_center: float | None = None,
                       synthetic: bool = True, figsize=(16, 10)):
    """Where does a release go? Top: the raw signal at a rise (default: the first rise) with the window-mean front
    velocity arrows, the v_n map (red = contours moving outward = spreading, blue = receding), and the same for RFP;
    middle: the A-P kymograph of v_n with state shading and event markers, and the mean v_n / global dS/dt traces;
    bottom (``synthetic``): known-truth panels computed live — a widening blob (outward), a brightening fixed blob
    (outward on the raw signal, ≈ 0 when normalised) and a translating blob (+ on the leading edge, − behind)."""
    set_style()
    fr = Fraw['front']
    t = Fraw['t']
    if t_center is None:
        t_center = float(t[int(E['events']['rise'][0])]) if (E is not None and E['events'].get('rise', np.array([])).size) else float(t[len(t) // 2])
    i = _t_index(Fraw, t_center)
    n = max(3, int(round(fr.get('window_s', fl.WINDOW_S) / Fraw['dt']))) if 'window_s' in fr else max(3, int(round(fl.WINDOW_S / Fraw['dt'])))
    fx_w, fy_w = fl.running_mean(fr['fx'][max(0, i - n):i + n + 1], n)[min(i, n)], fl.running_mean(fr['fy'][max(0, i - n):i + n + 1], n)[min(i, n)]
    v_w = fl.running_mean(fr['v_n'][max(0, i - n):i + n + 1], n)[min(i, n)]
    nrow = 3 if synthetic else 2
    fig = plt.figure(figsize=(figsize[0], figsize[1] if synthetic else figsize[1] * 0.65))
    gs = fig.add_gridspec(nrow, 4, height_ratios=[1.2, 1] + ([1] if synthetic else []), hspace=0.55, wspace=0.3)
    lo, hi = _lims(Fraw['Ss'][Fraw['prep']['ok_frame']], 99)
    vmax = float(max(np.nanpercentile(np.hypot(fx_w, fy_w)[np.isfinite(fx_w)], 95), 1e-6)) if np.isfinite(fx_w).any() else 1.0
    vn = _lims(v_w, 98, True)[1]
    ax = fig.add_subplot(gs[0, 0])
    _im(ax, Fraw['Ss'][i], CM['signal'], lo, hi, f'raw ΔR/R₀ at t = {t[i]:.0f} s\n+ front velocity (window mean)', cbar=False)
    quiver_sub(ax, fx_w, fy_w, Fraw['support_er'], step=4, scale=12 / vmax, color=ARROW_FRONT, width=0.006)
    arrow_legend(ax, vmax, 12 / vmax, color=ARROW_FRONT)
    ax = fig.add_subplot(gs[0, 1])
    _im(ax, v_w, CM['div'], -vn, vn, 'v_n (window mean)\nred = contours move outward (spreading)', label='µm/s')
    ax = fig.add_subplot(gs[0, 2])
    _im(ax, fr['mean_maps']['v_n'], CM['div'], *_lims(fr['mean_maps']['v_n'], 98, True), 'time-mean v_n\n', label='µm/s')
    ax = fig.add_subplot(gs[0, 3])
    if Frfp is not None and 'front' in Frfp:
        fR = Frfp['front']
        vr = fl.running_mean(fR['v_n'][max(0, i - n):i + n + 1], n)[min(i, n)]
        _im(ax, vr, CM['div'], -vn, vn, f'RFP v_n at t = {t[i]:.0f} s\n(registration null)', label='µm/s')
    else:
        _im(ax, fr['mean_maps']['defined'], CM['rel'], 0, 1, 'fraction of frames with\n|∇S| above noise', label='')
    ax = fig.add_subplot(gs[1, :3])
    K = fr['kymo']['v_n']
    x = x_um(K.shape[1])
    im = _kymo(ax, K, t, x, CM['div'], *_lims(K, 98, True))
    fig.colorbar(im, ax=ax, fraction=0.012, pad=0.005).set_label('v_n (µm/s)')
    if E is not None:
        _events(ax, E, t=t)
    ax.set_ylabel('A-P (µm)')
    ax.set_xlabel('t (s from encounter)')
    ax.set_title('A-P kymograph of the front velocity (red = spreading)', loc='left', fontsize=9)
    ax = fig.add_subplot(gs[1, 3])
    _shade(ax, Fraw['D'])
    ax.plot(t, fr['series']['v_n_w'], c='#e08214', lw=1.4, label='mean v_n (window mean)')
    if Frfp is not None and 'front' in Frfp:
        ax.plot(t, Frfp['front']['series']['v_n_w'], c=SIGC['rfp'], lw=1.0, label='RFP')
    ax.axhline(0, c='0.5', lw=0.5)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel('µm/s')
    ax.set_xlabel('t (s)')
    ax.legend(fontsize=7)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    ax.set_title('mean front velocity over the support', loc='left', fontsize=9)
    if synthetic:
        from ..testing.synthetic_flow import build, DT
        cases = [('widen', dict(T=60, noise=0.03, seed=13, bad_frac=0), False, 'widening blob\n→ outward (red)'),
                 ('separable_rise', dict(T=60, noise=0.03, seed=14, bad_frac=0, rise_tau_s=8.0), False, 'brightening fixed blob, raw\n→ outward'),
                 ('separable_rise', dict(T=60, noise=0.03, seed=14, bad_frac=0, rise_tau_s=8.0), True, 'same blob, normalised\n→ ≈ 0'),
                 ('translate', dict(T=60, v_px=0.6, direction=0.0, noise=0.03, seed=15, bad_frac=0), False, 'translating blob\n→ + ahead, − behind')]
        for c, (kind, kw, norm, title) in enumerate(cases):
            S, truth = build(kind, **kw)
            sup = fl.support_mask(S)
            prep = fl.prep_frames(S, sup, DT, truth['frame_ok'], normalise=norm)
            r = fl.front_velocity(prep['Sp'], sup, DT, prep['ok_frame'], sigma_t_s=1.0)
            j = 30
            ax = fig.add_subplot(gs[2, c])
            vv = _lims(r['v_n'][j], 98, True)[1] if np.isfinite(r['v_n'][j]).any() else 1
            vv = max(vv, 0.3)
            _im(ax, r['v_n'][j], CM['div'], -vv, vv, f'synthetic: {title}', label='µm/s')
            fm = float(max(np.nanpercentile(np.hypot(r['fx'][j], r['fy'][j])[np.isfinite(r['fx'][j])], 95), 1e-6)) if np.isfinite(r['fx'][j]).any() else 1
            quiver_sub(ax, r['fx'][j], r['fy'][j], None, step=5, scale=10 / fm, color=ARROW_DARK, width=0.005, outline=False)
    fig.suptitle(f'{Fraw["name"]}: front (normal) velocity of the raw ΔR/R₀ iso-contours — the motion a brightness change does define', x=0.01, ha='left')
    return fig


# ============================================================================= flow-method bench (flow_methods.py)
METHOD_COLORS = {'stlk_bc': '#1b7837', 'tvl1_gated': '#2166ac', 'farneback': '#b2182b', 'kymo1d': '#e08214'}
BENCH_ORDER = ('stlk_bc', 'tvl1_gated', 'farneback', 'kymo1d')


def _xerr(v, lo, hi):
    """errorbar xerr from a CI that may not bracket the point estimate (few bootstrap blocks)."""
    return [[max(v - lo, 0.0) if np.isfinite(lo) else 0.0], [max(hi - v, 0.0) if np.isfinite(hi) else 0.0]]


def _short(label: str, n: int = 34) -> str:
    import textwrap
    return '\n'.join(textwrap.wrap(label.split(' (')[0], n)[:2])


def bench_field(d: dict, causal: bool = True) -> dict:
    """The field a figure / movie draws: the causal (past-only, lagging) estimate by default, the centred one on
    request. Returns dict(u_x, u_y, cls)."""
    if causal and 'causal' in d:
        c = d['causal']
        return dict(u_x=c['u_x'], u_y=c['u_y'], cls=c['cls'])
    return dict(u_x=d['u_x'], u_y=d['u_y'], cls=d['cls'])


def bench_scale(B: dict, keys, pct: float = 85.0, causal: bool = True) -> float:
    """One arrow scale (µm/s) for all methods: the ``pct`` percentile of their defined speeds."""
    v = []
    for k in keys:
        F = bench_field(B[k], causal)
        sp = np.hypot(F['u_x'], F['u_y'])
        v.append(sp[np.isfinite(sp) & (F['cls'] > 0)][::7])
    v = np.concatenate(v) if v else np.array([1.0])
    return float(max(np.nanpercentile(v, pct), 1e-6)) if v.size else 1.0


def fig_bench_facts(P: dict, figsize=(16, 4.2)):
    """Section 0 of the bench: what the data constrain. (a) singular values of the (T × px) matrix with the noise
    edge (the rank where the signal subspace ends), (b) SD of the change S(t + k) − S(t) vs lag against the noise,
    (c) the numbers."""
    set_style()
    f = P['facts']
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1.2, 1.0, 1.1]))
    a = ax[0]
    sv = np.asarray(f['sv'])
    a.semilogy(np.arange(1, sv.size + 1), sv, c=SIGC['dRR0'], lw=1.4, label='singular values')
    a.axhline(f['sv_edge'], c='0.4', ls='--', lw=0.9, label='noise edge (lag-1 difference)')
    r = int(np.sum(sv > f['sv_edge']))
    a.axvline(r, c='0.6', lw=0.7, ls=':')
    a.text(r + 2, sv[0] * 0.5, f'rank {r}', fontsize=8)
    a.set_xlabel('component'); a.set_ylabel('singular value (ΔR/R₀ · px)'); a.legend(fontsize=8)
    a.set_title('(T × px) spectrum: how many modes are signal', loc='left', fontsize=9)
    b = ax[1]
    lags, ch = np.asarray(f['lags']), np.asarray(f['change_sd'])
    b.plot(lags * f['dt'], ch, 'o-', c=SIGC['dRR0'], lw=1.4, label='SD of S(t+k) − S(t)')
    b.axhline(f['noise'] * np.sqrt(2), c='0.4', ls='--', lw=0.9, label='noise (√2 × frame noise SD)')
    b.set_xscale('log'); b.set_xlabel('lag (s)'); b.set_ylabel('ΔR/R₀'); b.legend(fontsize=8)
    b.set_title('how much the frames change vs the noise', loc='left', fontsize=9)
    c = ax[2]
    c.axis('off')
    txt = (f"support {f['n_support']} px, {f['T']} volumes, dt {f['dt']:.3f} s\n"
           f"frame noise SD (smoothed) {f['noise']:.3f}; signal median {f['median']:.2f}\n"
           f"typical frame SD {f['frame_sd_q50']:.2f}; pixel temporal SD {f['px_sd_q50']:.2f}\n"
           f"pixels with temporal SD > 3× noise: {f['frac_px_sd_gt3']:.0%}\n"
           f"pixels with |∇S| > 2× / 4× the noise gradient: {f['frac_grad_gt2']:.0%} / {f['frac_grad_gt4']:.0%}\n"
           f"noise derivative RMS: {f['noise_gx']:.4f} per px, {f['noise_gt']:.4f} per frame\n"
           f"energy in rank 1 / 10 / 50: {np.asarray(f['energy_cum'])[0]:.0%} / {np.asarray(f['energy_cum'])[9]:.0%} / {np.asarray(f['energy_cum'])[49]:.0%}")
    c.text(0, 1, txt, va='top', ha='left', fontsize=9, family='monospace', transform=c.transAxes)
    c.set_title('worm001 numbers', loc='left', fontsize=9)
    fig.suptitle('What the data constrain (raw z-max ΔR/R₀, σ = 2 px)', x=0.01, ha='left', fontsize=11)
    fig.subplots_adjust(top=0.82, bottom=0.18, wspace=0.3)
    return fig


def fig_bench_gate(P: dict, B: dict | None = None, figsize=(16, 4.0)):
    """What is being estimated: the signal gate. Left: the display colour scale with the gate ramp marked (blue =
    no signal → weight 0; red = signal → weight 1). Middle: the time-mean gate over the worm. Right: the fraction of
    the support that is open (gate ≥ 0.5) per frame with the global signal."""
    set_style()
    g = P['gate']
    lo, hi = float(g['s_lo']), float(g['s_hi'])
    lv = np.asarray(g['levels'], float)
    t = np.asarray(P['t'])
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[0.9, 1.3, 1.4]))
    a = ax[0]
    xs = np.linspace(lo, hi, 256)
    a.imshow(xs[None, :], aspect='auto', cmap=CM['signal'], extent=[lo, hi, 0, 1])
    a.set_yticks([])
    z = np.clip((xs - lv[0]) / max(lv[1] - lv[0], 1e-9), 0, 1)
    a.plot(xs, z * z * (3 - 2 * z), c='w', lw=2, path_effects=[withStroke(linewidth=3.5, foreground='k')], label='gate weight')
    for v in lv:
        a.axvline(v, c='k', lw=0.8, ls='--')
    a.set_xlabel('ΔR/R₀ (display range p1 … p99.7)')
    a.set_title(f'gate: 0 below {lv[0]:.2f}, 1 above {lv[1]:.2f}', loc='left', fontsize=9)
    a.legend(fontsize=7, loc='upper left', labelcolor='w', frameon=False)
    m = B[next(iter(B))]['mask'] if B else None
    gm = np.asarray(g['gate_mean'], np.float32)
    _im(ax[1], np.where(m, gm, np.nan) if m is not None else gm, CM['rel'], 0, 1, title='time-mean gate (1 = always signal)', label='')
    c = ax[2]
    c.plot(t, np.asarray(g['gate_open'], np.float32), c='0.3', lw=1.0, label='fraction of support open (gate ≥ 0.5)')
    c.set_ylim(0, 1); c.set_xlabel('t (s from encounter)'); c.set_ylabel('fraction')
    c.set_title('how much of the worm is in the signal range', loc='left', fontsize=9)
    c.legend(fontsize=7)
    fig.suptitle('What is estimated: only the red (signal) part of the colour scale drives the flow; the gate is feathered over 3 px',
                 x=0.01, ha='left', fontsize=10)
    fig.subplots_adjust(bottom=0.2, top=0.78, wspace=0.25)
    return fig


def _panel_field(ax, d: dict, i: int, X, lo, hi, vmax, step=4, causal=True):
    _im(ax, X[i], CM['signal'], lo, hi, cbar=False)
    F = bench_field(d, causal)
    col = METHOD_COLORS.get(d['key'], ARROW)
    quiver_sub(ax, F['u_x'][i], F['u_y'][i], F['cls'][i] > 0, step=step, scale=ARROW_UM_PER_VMAX / vmax, color=ARROW, max_speed=ARROW_CLIP * vmax)
    return col


def fig_bench_montage(B: dict, P: dict, keys=None, moments=None, step: int = 4, causal: bool = True, figsize=None):
    """Rows = moments (3 rises, a fall, a reverse onset, a quiet epoch), columns = methods: the raw signal with the
    method's arrows (the past-only field by default: arrows follow the change, never precede it) where it reports
    a vector. One arrow scale for all methods (reference arrow in the last row); each panel prints the method's fit
    R² and its coverage."""
    set_style()
    keys = [k for k in (keys or BENCH_ORDER) if k in B]
    mom = P['moments']
    if moments is None:
        moments = list(zip(mom['kind'], mom['frame'])) if len(mom) else [('mid', int(B[keys[0]]['X'].shape[0] // 2))]
    X = B[keys[0]]['X']
    ok = B[keys[0]]['ok']
    lo, hi = _lims(X[ok], 99.5)
    vmax = bench_scale(B, keys, causal=causal)
    tab = P['scoreboard'].set_index('key')
    n_r, n_c = len(moments), len(keys)
    figsize = figsize or (3.4 * n_c + 0.8, 1.45 * n_r + 1.6)
    fig, axes = plt.subplots(n_r, n_c, figsize=figsize, squeeze=False)
    t = np.asarray(P['t'])
    for r, (kind, i) in enumerate(moments):
        i = int(np.clip(i, 0, X.shape[0] - 1))
        for ccol, k in enumerate(keys):
            ax = axes[r, ccol]
            d = B[k]
            _panel_field(ax, d, i, X, lo, hi, vmax, step, causal)
            if r == 0:
                ax.set_title(f"{k}: {_short(d['label'])}", fontsize=7.5, loc='left', pad=2)
            if r == n_r - 1:
                arrow_legend(ax, vmax, ARROW_UM_PER_VMAX / vmax, color=ARROW)
            r2 = tab.loc[k, 'r2fit_u_k8'] if 'r2fit_u_k8' in tab else np.nan
            F = bench_field(d, causal)
            cov = (F['cls'][i] > 0)[d['mask']].mean()
            ax.text(0.99, 0.02, f"fit R² {r2:+.3f}  cov {cov:.0%}", transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5,
                    color='w', path_effects=[withStroke(linewidth=2, foreground='k')])
            if ccol == 0:
                ax.text(-0.02, 0.5, f'{kind}\nt = {t[i]:.0f} s', transform=ax.transAxes, ha='right', va='center', fontsize=8)
    what = 'past-only field (arrows lag the change by ≈ 2–3 s)' if causal else 'centred field'
    fig.suptitle(f"{P['name']}: the same moments through every estimator — raw ΔR/R₀ with the {what}, arrows only where the gate is open",
                 x=0.01, ha='left', fontsize=10)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.9, bottom=0.02, wspace=0.04, hspace=0.12)
    return fig


def fig_bench_scoreboard(P: dict, figsize=(14, 4.2)):
    """The ranking. Left: warp R² at k = 8 (4.2 s) per method — ● the in-sample fit (how well the field explains
    the change it describes) with the block-bootstrap CI, ○ the causal forecast (does the field at t predict the next
    4.2 s: a persistence test), ■ the noise-sequence null's fit (± 3 SD) and ◆ the RFP channel's fit: a field whose
    fit does not beat the null is noise, one that does not beat the RFP is registration. Right: stability (median
    angular change between consecutive volumes) and coverage."""
    set_style()
    tab = P['scoreboard'].copy().sort_values('primary').reset_index(drop=True)
    y = np.arange(len(tab))
    fig, ax = plt.subplots(1, 2, figsize=figsize, gridspec_kw=dict(width_ratios=[1.6, 1.0]))
    a = ax[0]
    for i, row in tab.iterrows():
        col = METHOD_COLORS.get(row['key'], '0.3')
        a.errorbar(row['r2fit_u_k8'], i, xerr=_xerr(row['r2fit_u_k8'], row['r2fit_u_k8_lo'], row['r2fit_u_k8_hi']),
                   fmt='o', color=col, ms=7, capsize=2, lw=1)
        if np.isfinite(row['r2_u_k8']):
            a.plot(max(row['r2_u_k8'], -0.3), i, 'o', mfc='none', mec=col, ms=7)
        if np.isfinite(row['null_r2fit']):
            a.plot(row['null_r2fit'], i, 's', color='0.55', ms=6)
            a.plot([row['null_r2fit'] - 3 * row['null_r2fit_sd'], row['null_r2fit'] + 3 * row['null_r2fit_sd']], [i, i], c='0.55', lw=4, alpha=0.4, solid_capstyle='butt')
        if np.isfinite(row['rfp_r2fit']):
            a.plot(row['rfp_r2fit'], i, 'd', color=SIGC['rfp'], ms=7)
    a.axvline(0, c='k', lw=0.8)
    a.set_xlim(left=-0.32)
    a.set_yticks(y); a.set_yticklabels([f"{r['key']}" + ('  ✓' if r['qualifies'] else '') for _, r in tab.iterrows()], fontsize=9)
    a.set_xlabel('warp R² vs "nothing moves" (k = 8 → 4.2 s; ● fit, ○ causal forecast, clipped at −0.3)')
    a.set_title('does the field explain / predict the change?\n● fit   ○ causal forecast   ■ noise-null fit (±3 SD)   ◆ RFP fit', loc='left', fontsize=9)
    c = ax[1]
    c.barh(y - 0.2, tab['ang_change'], height=0.38, color='0.6', label='median angular change (°) between volumes')
    c2 = c.twiny()
    c2.barh(y + 0.2, 100 * (tab['cov_full'] + tab['cov_normal']), height=0.38, color='#7570b3', alpha=0.6, label='coverage (% of support with a vector)')
    c.set_yticks(y); c.set_yticklabels([]); c.set_ylim(a.get_ylim())
    c.set_xlabel('angular change (°)'); c2.set_xlabel('coverage (%)'); c2.set_xlim(0, 100)
    h1, l1 = c.get_legend_handles_labels(); h2, l2 = c2.get_legend_handles_labels()
    c.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=1)
    c.set_title('stability and coverage\n(only meaningful next to the R²)', loc='left', fontsize=9)
    fig.suptitle(f"{P['name']}: scoreboard (✓ = fit beats the noise null's fit by 3 SD; ranked by fit R²)", x=0.01, ha='left', fontsize=10)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.76, bottom=0.26, wspace=0.08)
    return fig


def fig_bench_kymos(P: dict, E: dict | None = None, keys=None, causal: bool = True, figsize=(16, 9)):
    """The A-P (x-direction) projection of every method's field: rows = dorsal / middle / ventral third of the worm,
    columns = the signal kymograph K(t, x) and, per method, the NaN-mean over the strip of u_x(t, x) where the method
    reports a vector (red = posterior-ward, blue = anterior-ward; white = none). Past-only fields by default (they lag
    the signal by ≈ 2–3 s). The same colour scale for every method."""
    set_style()
    t = np.asarray(P['t'])
    ky = P['kymos']
    keys = [k for k in (keys or BENCH_ORDER) if k in ky and ky[k] is not None]
    K = np.asarray(ky['K'], np.float32)
    n_s = K.shape[0]
    xs = x_um(K.shape[2])
    U = {k: np.asarray(ky[k]['u_c' if (causal and ky[k].get('u_c') is not None) else 'u'], np.float32) for k in keys}
    allv = np.concatenate([u[np.isfinite(u)] for u in U.values()]) if U else np.array([1.0])
    ul = float(np.nanpercentile(np.abs(allv), 98)) if allv.size else 1.0
    fig, ax = plt.subplots(n_s, 1 + len(keys), figsize=figsize, sharex=True, sharey=True, squeeze=False)
    lo, hi = _lims(K[np.isfinite(K)], 99)
    names = ['dorsal third', 'middle third', 'ventral third'] if n_s == 3 else [f'strip {s}' for s in range(n_s)]
    for s_ in range(n_s):
        im = _kymo(ax[s_, 0], K[s_], t, xs, CM['signal'], lo, hi)
        ax[s_, 0].set_ylabel(f'{names[s_]}\nA-P (µm)')
        if s_ == 0:
            ax[s_, 0].set_title('signal K(t, x)', loc='left', fontsize=9)
        if E is not None:
            _events(ax[s_, 0], E, t=t)
        for j, k in enumerate(keys):
            im2 = _kymo(ax[s_, 1 + j], U[k][s_], t, xs, CM['fluc'], -ul, ul)
            if s_ == 0:
                ax[s_, 1 + j].set_title(f'{k}: u_x(t, x)', loc='left', fontsize=9)
    for a in ax[-1]:
        a.set_xlabel('t (s from encounter)')
    fig.colorbar(im, ax=ax[:, 0], fraction=0.03, pad=0.01, label='ΔR/R₀')
    fig.colorbar(im2, ax=ax[:, 1:], fraction=0.012, pad=0.01, label='u_x (µm/s), red = posterior-ward')
    what = 'past-only fields' if causal else 'centred fields'
    fig.suptitle(f"{P['name']}: A-P projection of every field ({what}; strip means of u_x where a vector is reported)", x=0.01, ha='left', fontsize=10)
    return fig


def fig_bench_stability(B: dict, P: dict, keys=None, figsize=(16, 4.5)):
    """How steady is each field? Left: median angular change between consecutive volumes over time (10-s running
    mean; lower = steadier; the zero field would be perfectly steady, so read with the R²). Middle: autocorrelation
    of u_x vs lag. Right: spatial roughness ⟨|∇u|⟩ / ⟨|u|⟩ per px."""
    set_style()
    keys = [k for k in (keys or BENCH_ORDER) if k in B]
    t = np.asarray(P['t'])
    n = max(3, int(round(10.0 / P['dt'])))
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[2, 1, 1]))
    for j, k in enumerate(keys):
        st_ = B[k]['scores']['stab']
        col = METHOD_COLORS.get(k, '0.3')
        ax[0].plot(t, fl.running_mean(np.asarray(st_['ang_series'], np.float32), n), c=col, lw=1.1, label=k)
        ax[1].plot(np.asarray(st_['ac_lags_s']), np.asarray(st_['ac']), 'o-', c=col, lw=1.0, ms=3, label=k)
        ax[2].barh(j, st_['roughness'], color=col)
    ax[0].set_xlabel('t (s from encounter)'); ax[0].set_ylabel('angular change (°), 10-s mean'); ax[0].set_ylim(0, 120)
    ax[0].legend(fontsize=7, ncol=4); ax[0].set_title('frame-to-frame direction change', loc='left', fontsize=9)
    ax[1].set_xscale('log'); ax[1].set_xlabel('lag (s)'); ax[1].set_ylabel('autocorrelation of u_x'); ax[1].axhline(0, c='k', lw=0.6)
    ax[1].set_title('temporal autocorrelation', loc='left', fontsize=9)
    ax[2].set_yticks(range(len(keys))); ax[2].set_yticklabels(keys, fontsize=8); ax[2].set_xlabel('⟨|∇u|⟩ / ⟨|u|⟩ (per px)')
    ax[2].set_title('spatial roughness', loc='left', fontsize=9)
    fig.subplots_adjust(wspace=0.35, bottom=0.18, top=0.88)
    return fig


def fig_bench_agreement(P: dict, figsize=(5.5, 4.5)):
    """Pooled cosine similarity between methods on jointly defined samples (1 = same field, 0 = unrelated)."""
    set_style()
    A = P['agreement']
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(A.to_numpy(float), cmap=CM['fluc'], vmin=-1, vmax=1)
    ax.set_xticks(range(len(A))); ax.set_xticklabels(A.columns, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(A))); ax.set_yticklabels(A.index, fontsize=8)
    for i in range(len(A)):
        for j in range(len(A)):
            v = A.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color='k' if abs(v) < 0.6 else 'w')
    fig.colorbar(im, ax=ax, fraction=0.04, label='cosine similarity')
    ax.set_title('agreement between estimators (centred fields)', loc='left', fontsize=9)
    return fig


# ============================================================================= group / event figures (flow_group.py)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SPEED_CMAP = _style.cmaps()['speed']   # = plt.colormaps['cool'], user choice (keep); not LinearSegmentedColormap.from_list('flowspeed', ['#b9f5c9', '#2bb673', '#00b4d8', '#1d3fa8'])   # pastel green → green → azure → deep blue (no white: stays visible on the bright signal)
EVENT_COLORS = {'encounter': '#222222', 'rise': '#1b7837', 'fall': '#762a83', 'forward_on': '#2166ac', 'reverse_on': '#b2182b'}
EVENT_NAMES = {'encounter': 'food encounter', 'rise': '5-HT rise', 'fall': '5-HT fall', 'forward_on': 'forward onset', 'reverse_on': 'reverse onset'}
WORM_COLORS = {'worm001': '#1b7837', 'worm002': '#2166ac', 'worm004': '#e08214'}


def quiver_speed(ax, u_x, u_y, mask, vmax, step=4, scale=None, cmap=SPEED_CMAP, max_speed=None, width=ARROW_WIDTH):
    """Arrows coloured by their speed (0 … vmax on ``cmap``), dark outline; returns the quiver (use for a colorbar)."""
    H, W = u_x.shape
    ys, xs = np.arange(step // 2, H, step), np.arange(step // 2, W, step)
    Y, X = np.meshgrid(ys, xs, indexing='ij')
    U, V = u_x[Y, X], u_y[Y, X]
    sp = np.hypot(U, V)
    ok = np.isfinite(U) & np.isfinite(V) & mask[Y, X]
    scale = ARROW_UM_PER_VMAX / max(vmax, 1e-6) if scale is None else scale
    ms = ARROW_CLIP * vmax if max_speed is None else max_speed
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(sp > ms, ms / sp, 1.0)
    q = ax.quiver(x_um(W)[X[ok]], (Y[ok] + 0.5) * fl.PX_UM, (U * f)[ok] * scale, (V * f)[ok] * scale, sp[ok], angles='xy', scale_units='xy', scale=1,
                  cmap=cmap, clim=(0, vmax), width=width, headwidth=ARROW_HEAD[0], headlength=ARROW_HEAD[1], headaxislength=ARROW_HEAD[1] * 0.85, minlength=0.3)
    q.set_path_effects([withStroke(linewidth=ARROW_OUTLINE, foreground=ARROW_DARK, alpha=0.7)])
    return q


def _dv_extent(H):
    return [0.0, H * fl.PX_UM]


def fig_projections_1d(w: dict, E: dict | None = None, figsize=(17, 9.5)):
    """One worm, the chosen estimator: left block — the A-P kymographs: the signal K(t, x) and u_x(t, x) (red =
    posterior-ward) per dorsal / middle / ventral strip; right block — the D-V kymographs: the signal K(t, y) and
    u_y(t, y) (red = ventral-ward / down the image) per anterior / middle / posterior third. Past-only field, active
    pixels only (white = no vector)."""
    set_style(11)
    pr, t = w['proj'], np.asarray(w['t'])
    K, UX, KD, UY = (np.asarray(pr[k], np.float32) for k in ('K', 'ux_ap', 'K_dv', 'uy_dv'))
    n = K.shape[0]
    xs = x_um(K.shape[2])
    ys = (np.arange(KD.shape[2]) + 0.5) * fl.PX_UM
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(n + 1, 2, hspace=0.25, wspace=0.12, width_ratios=[1.15, 1.0])
    lo, hi = _lims(K[np.isfinite(K)], 99)
    ul = float(np.nanpercentile(np.abs(np.concatenate([UX[np.isfinite(UX)], UY[np.isfinite(UY)]])), 98)) if np.isfinite(UX).any() else 1.0
    names_dv = ['dorsal third', 'middle third', 'ventral third']
    names_ap = ['anterior third', 'middle third', 'posterior third']
    a0 = fig.add_subplot(gs[0, 0])
    im = _kymo(a0, K.mean(0), t, xs, CM['signal'], lo, hi)
    a0.set_title('signal K(t, x) — mean over the body width', loc='left')
    a0.set_ylabel('A-P (µm)')
    if E is not None:
        _events(a0, E, t=t)
    fig.colorbar(im, ax=a0, fraction=0.03, pad=0.01, label='ΔR/R₀')
    for i in range(n):
        a = fig.add_subplot(gs[i + 1, 0], sharex=a0)
        im2 = _kymo(a, UX[i], t, xs, CM['fluc'], -ul, ul)
        a.set_ylabel(f'{names_dv[i]}\nA-P (µm)')
        a.set_title(f'A-P velocity u_x(t, x) of the {names_dv[i]}  (red = posterior-ward)', loc='left')
        if i == n - 1:
            a.set_xlabel('t (s from encounter)')
        else:
            a.tick_params(labelbottom=False)
        fig.colorbar(im2, ax=a, fraction=0.03, pad=0.01, label='u_x (µm/s)')
    b0 = fig.add_subplot(gs[0, 1], sharex=a0)
    im = b0.imshow(KD.mean(0).T, aspect='auto', cmap=CM['signal'], vmin=lo, vmax=hi, origin='upper', extent=[t[0], t[-1], ys[-1], ys[0]], interpolation='nearest')
    b0.set_title('signal K(t, y) — mean along the body', loc='left')
    b0.set_ylabel('D-V (µm, dorsal at top)')
    fig.colorbar(im, ax=b0, fraction=0.03, pad=0.01, label='ΔR/R₀')
    for i in range(n):
        b = fig.add_subplot(gs[i + 1, 1], sharex=a0)
        im2 = b.imshow(UY[i].T, aspect='auto', cmap=CM['fluc'], vmin=-ul, vmax=ul, origin='upper', extent=[t[0], t[-1], ys[-1], ys[0]], interpolation='nearest')
        b.set_ylabel('D-V (µm)')
        b.set_title(f'D-V velocity u_y(t, y) of the {names_ap[i]}  (red = ventral-ward)', loc='left')
        if i == n - 1:
            b.set_xlabel('t (s from encounter)')
        else:
            b.tick_params(labelbottom=False)
        fig.colorbar(im2, ax=b, fraction=0.03, pad=0.01, label='u_y (µm/s)')
    fig.suptitle(f"{w['name']}: 1-D projections of the flow ({w['method']}, past-only field, lag ≈ {w['lag_s']:.1f} s)", x=0.01, ha='left', fontsize=13)
    fig.subplots_adjust(top=0.93, bottom=0.06, left=0.06, right=0.97)
    return fig


def fig_group_kymos(G: dict, figsize=(17, 10)):
    """All worms: the signal K(t, x), the A-P velocity u_x(t, x) and the D-V velocity u_y(t, y) (whole support),
    past-only field, one colour scale per quantity."""
    set_style(11)
    names = list(G['names'])
    fig, ax = plt.subplots(len(names), 3, figsize=figsize, squeeze=False, gridspec_kw=dict(width_ratios=[1, 1, 0.9], hspace=0.4, wspace=0.18))
    ul = float(np.nanpercentile(np.abs(np.concatenate([np.asarray(G['worms'][n]['proj']['ux_all'], np.float32).ravel() for n in names])), 98))
    for r, n in enumerate(names):
        w = G['worms'][n]
        pr, t = w['proj'], np.asarray(w['t'])
        K = np.asarray(pr['K'], np.float32).mean(0)
        xs = x_um(K.shape[1])
        lo, hi = _lims(K[np.isfinite(K)], 99)
        im0 = _kymo(ax[r, 0], K, t, xs, CM['signal'], lo, hi)
        ax[r, 0].set_ylabel(f'{n}\nA-P (µm)')
        im1 = _kymo(ax[r, 1], np.asarray(pr['ux_all'], np.float32), t, xs, CM['fluc'], -ul, ul)
        UY = np.asarray(pr['uy_all'], np.float32)
        ys = (np.arange(UY.shape[1]) + 0.5) * fl.PX_UM
        im2 = ax[r, 2].imshow(UY.T, aspect='auto', cmap=CM['fluc'], vmin=-ul, vmax=ul, origin='upper', extent=[t[0], t[-1], ys[-1], ys[0]], interpolation='nearest')
        ax[r, 2].set_ylabel('D-V (µm)')
        if r == 0:
            ax[r, 0].set_title('signal K(t, x)', loc='left'); ax[r, 1].set_title('A-P velocity u_x(t, x)  (red = posterior-ward)', loc='left')
            ax[r, 2].set_title('D-V velocity u_y(t, y)  (red = ventral-ward)', loc='left')
        if 'events' in w:
            _events(ax[r, 0], {'events': w['events']}, t=t)
        fig.colorbar(im0, ax=ax[r, 0], fraction=0.03, pad=0.01, label='ΔR/R₀')
        fig.colorbar(im1, ax=ax[r, 1], fraction=0.03, pad=0.01, label='µm/s')
        fig.colorbar(im2, ax=ax[r, 2], fraction=0.03, pad=0.01, label='µm/s')
    for a in ax[-1]:
        a.set_xlabel('t (s from encounter)')
    fig.suptitle(f"All worms: 1-D projections of the {G['method']} flow (past-only field, active pixels)", x=0.01, ha='left', fontsize=13)
    fig.subplots_adjust(top=0.93, bottom=0.06, left=0.06, right=0.97)
    return fig


def fig_group_summary(G: dict, figsize=(16, 4.6)):
    """Per worm: the fit R² of the field against its noise null and RFP, the median flow speed by locomotor state,
    the mean outward A-P / D-V velocity (spreading > 0) and the net A-P drift."""
    set_style(11)
    tab = G['table']
    names = list(tab['worm'])
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1, 1.2, 1]))
    a = ax[0]
    for i, r in tab.iterrows():
        col = WORM_COLORS.get(r['worm'], '0.3')
        a.errorbar(i, r['r2fit_k8'], yerr=[[max(r['r2fit_k8'] - r['r2fit_k8_lo'], 0)], [max(r['r2fit_k8_hi'] - r['r2fit_k8'], 0)]], fmt='o', color=col, ms=8, capsize=3)
        if np.isfinite(r['null_r2fit']):
            a.plot([i - 0.2, i + 0.2], [r['null_r2fit']] * 2, c='0.5', lw=3)
            a.fill_between([i - 0.2, i + 0.2], r['null_r2fit'] - 3 * r['null_r2fit_sd'], r['null_r2fit'] + 3 * r['null_r2fit_sd'], color='0.5', alpha=0.25, lw=0)
        if np.isfinite(r['rfp_r2fit']):
            a.plot(i, r['rfp_r2fit'], 'd', color=SIGC['rfp'], ms=8)
    a.axhline(0, c='k', lw=0.8)
    a.set_xticks(x); a.set_xticklabels(names); a.set_ylabel('warp-fit R² (k = 8)')
    a.set_title('does the field explain the change?\n● sensor  ▬ noise null (±3 SD)  ◆ RFP channel', loc='left')
    b = ax[1]
    wdt = 0.26
    for j, (nm, col) in enumerate((('forward', SC[1]), ('pause', '0.5'), ('reverse', SC[-1]))):
        b.bar(x + (j - 1) * wdt, tab[f'speed_{nm}'], wdt, color=col, label=nm)
    b.plot(x, tab['rfp_speed'], 'd', color=SIGC['rfp'], ms=8, label='RFP channel (all)')
    b.set_xticks(x); b.set_xticklabels(names); b.set_ylabel('median flow speed (µm/s)'); b.legend(fontsize=9)
    b.set_title('how fast does the signal move, by locomotor state', loc='left')
    c = ax[2]
    c.bar(x - 0.27, tab['out_ap'], 0.25, color='#1b7837', label='outward A-P (spreading > 0)')
    c.bar(x, tab['out_dv'], 0.25, color='#7570b3', label='outward D-V')
    c.bar(x + 0.27, tab['net_ux'], 0.25, color='0.4', label='net A-P drift (posterior > 0)')
    c.axhline(0, c='k', lw=0.8)
    c.set_xticks(x); c.set_xticklabels(names); c.set_ylabel('mean velocity (µm/s)'); c.legend(fontsize=8)
    c.set_title('spreading vs drifting (whole recording)', loc='left')
    fig.suptitle(f"Group summary ({G['method']}, past-only field; worms: {', '.join(names)})", x=0.01, ha='left', fontsize=13)
    fig.subplots_adjust(bottom=0.14, top=0.8, wspace=0.3)
    return fig


def _trace(ax, P_, col, label=None, lw=2.0, worms=True):
    tau = np.asarray(P_['tau'])
    if worms and 'worms' in P_:
        for wmean in np.asarray(P_['worms']):
            ax.plot(tau, wmean, c=col, lw=0.8, alpha=0.4)
    ax.fill_between(tau, np.asarray(P_['null_lo']), np.asarray(P_['null_hi']), color='0.6', alpha=0.3, lw=0, label='shift null (95 %)' if label else None)
    ax.plot(tau, np.asarray(P_['mean']), c=col, lw=lw, label=label)
    ax.axvline(0, c='k', lw=0.8, ls='--')


def fig_group_eta(G: dict, kinds=None, figsize=(17, 11)):
    """Event-triggered 1-D velocity across worms: rows = event kinds, columns = the median flow speed, the outward
    A-P velocity (spreading > 0 / contracting < 0 along the body), the outward D-V velocity, the net A-P drift
    (posterior-ward > 0) and the net D-V drift. Thick = mean over worms, thin = each worm, grey = 95 % band of the
    circular-shift null (pooled); the signal change is dotted in the first column for reference."""
    set_style(11)
    kinds = [k for k in (kinds or EVENT_COLORS) if k in G['pooled']]
    cols = [('speed_q50', 'flow speed (µm/s)', 'median |u| on active pixels'), ('out_ap', 'outward A-P (µm/s)', 'spreading > 0, contracting < 0'),
            ('out_dv', 'outward D-V (µm/s)', 'spreading > 0'), ('net_ux', 'net A-P (µm/s)', 'posterior-ward > 0'), ('net_uy', 'net D-V (µm/s)', 'ventral-ward > 0')]
    fig, ax = plt.subplots(len(kinds), len(cols), figsize=figsize, squeeze=False, sharex=True)
    for r, kd in enumerate(kinds):
        Pk = G['pooled'][kd]
        col = EVENT_COLORS.get(kd, '0.3')
        for c, (key, ylab, sub) in enumerate(cols):
            a = ax[r, c]
            if Pk.get(key) is None:
                a.axis('off'); continue
            _trace(a, Pk[key], col, label=f'{EVENT_NAMES.get(kd, kd)} (n = {Pk["n_events"]}, {len(Pk["worms"])} worms)' if c == 0 else None)
            if c == 0 and Pk.get('signal') is not None:
                a2 = a.twinx()
                a2.plot(np.asarray(Pk['signal']['tau']), np.asarray(Pk['signal']['mean']), c='0.2', lw=1.0, ls=':')
                a2.set_yticks([]); a2.set_ylabel('signal (dotted)', fontsize=7, color='0.3')
            if key != 'speed_q50':
                a.axhline(0, c='k', lw=0.6)
            if r == 0:
                a.set_title(f'{ylab}\n{sub}', loc='left', fontsize=10)
            if c == 0:
                a.set_ylabel(EVENT_NAMES.get(kd, kd), fontsize=11, color=col)
                a.legend(fontsize=7.5, loc='upper right', frameon=True, framealpha=0.85, borderpad=0.3)
            if r == len(kinds) - 1:
                a.set_xlabel('time from onset (s)')
    fig.suptitle(f"1-D velocity around events, all worms ({G['method']}, past-only field — the flow lags the signal by ≈ 2.5 s)", x=0.01, ha='left', fontsize=13)
    fig.subplots_adjust(top=0.9, bottom=0.06, left=0.06, right=0.97, hspace=0.25, wspace=0.3)
    return fig


def fig_eta_kymo_worm(w: dict, kinds=None, style=None, figsize=(17, 9)):
    """One worm: event-triggered A-P and D-V velocity profiles — for each event kind the mean signal change
    K(τ, x) (baseline-subtracted), the mean u_x(τ, x) along the body (red = posterior-ward) and the mean u_y(τ, y)
    across the body (red = ventral-ward), averaged over that worm's events. Per worm because the A-P axis is not
    registered across animals."""
    st = _st(style)
    set_style(st['font'])
    kinds = [k for k in (kinds or st['event_colors']) if k in w.get('eta', {})]
    fig, ax = plt.subplots(len(kinds), 3, figsize=figsize, squeeze=False, sharex=True)
    W = np.asarray(w['eta'][kinds[0]]['ux_ap']['mean']).shape[1]
    xs = x_um(W)
    ul = float(np.nanpercentile(np.abs(np.concatenate([np.asarray(w['eta'][k]['ux_ap']['mean']).ravel() for k in kinds])), 99))
    kl = float(np.nanpercentile(np.abs(np.concatenate([np.asarray(w['eta'][k]['K_ap']['mean']).ravel() for k in kinds])), 99))
    for r, kd in enumerate(kinds):
        Ek = w['eta'][kd]
        tau = np.asarray(Ek['ux_ap']['tau'])
        im0 = _kymo(ax[r, 0], np.asarray(Ek['K_ap']['mean']), tau, xs, st['vel_cmap'], -kl, kl)
        im1 = _kymo(ax[r, 1], np.asarray(Ek['ux_ap']['mean']), tau, xs, st['vel_cmap'], -ul, ul)
        UY = np.asarray(Ek['uy_dv']['mean'])
        ys = (np.arange(UY.shape[1]) + 0.5) * fl.PX_UM
        im2 = ax[r, 2].imshow(UY.T, aspect='auto', cmap=st['vel_cmap'], vmin=-ul, vmax=ul, origin='upper', extent=[tau[0], tau[-1], ys[-1], ys[0]], interpolation='nearest')
        for a in ax[r]:
            a.axvline(0, c='k', lw=0.8, ls='--')
        ax[r, 0].set_ylabel(f"{st['event_names'].get(kd, kd)}\n(n = {Ek['n_events']})\nA-P (µm)", color=st['event_colors'].get(kd, '0.3'))
        ax[r, 2].set_ylabel('D-V (µm)')
        if r == 0:
            ax[r, 0].set_title('signal change K(τ, x) − baseline', loc='left'); ax[r, 1].set_title('A-P velocity u_x(τ, x)   red = posterior-ward', loc='left')
            ax[r, 2].set_title('D-V velocity u_y(τ, y)   red = ventral-ward', loc='left')
    for a in ax[-1]:
        a.set_xlabel('time from onset (s)')
    fig.colorbar(im0, ax=ax[:, 0], fraction=0.02, pad=0.01, label='ΔR/R₀')
    fig.colorbar(im1, ax=ax[:, 1], fraction=0.02, pad=0.01, label='u_x (µm/s)')
    fig.colorbar(im2, ax=ax[:, 2], fraction=0.02, pad=0.01, label='u_y (µm/s)')
    fig.suptitle(f"{w['name']}: where along / across the body the signal moves after each event (mean over this worm's events)", x=0.01, ha='left', fontsize=st['font'] + 2)
    return fig


def _pick_events(w: dict, kinds=('rise', 'fall', 'encounter'), n_per=2, after_enc: bool = True):
    """The first ``n_per`` events of each kind (after the encounter when ``after_enc``), as (kind, index, onset)."""
    out = []
    ev = w.get('events', {})
    enc = int(np.asarray(ev.get('encounter', [0]))[0]) if np.asarray(ev.get('encounter', [])).size else 0
    for kd in kinds:
        ons = np.asarray(ev.get(kd, np.array([], int)), int)
        sel = [(j, int(o)) for j, o in enumerate(ons) if (o >= enc or not after_enc or kd == 'encounter')][:n_per]
        for j, o in sel:
            out.append((kd, j, o))
    return out


def fig_event_timeline(d: dict, w: dict, events=None, taus=(-5, 0, 5, 10, 20, 30), vmax=None, figsize=None, causal=True, step=3, width_sc=1.3):
    """Time evolution of the flow around chosen events of one worm: rows = events (rises, falls, the encounter),
    columns = time from onset; the raw signal with the past-only field, arrows coloured by their speed (colour bar
    on the right), one scale throughout."""
    set_style(10)
    events = events or _pick_events(w)
    F = bench_field(d, causal)
    X, mask, t, dt = d['X'], d['mask'], np.asarray(d['t']), float(d['dt'])
    lo, hi = _lims(X[d['ok']], 99.5)
    vmax = vmax or bench_scale({'m': d}, ['m'], causal=causal)
    n_r, n_c = len(events), len(taus)
    figsize = figsize or (2.9 * n_c + 1.6, 1.2 * n_r + 1.2)
    fig, axes = plt.subplots(n_r, n_c, figsize=figsize, squeeze=False)
    q = None
    for r, (kd, j, on) in enumerate(events):
        for c, tau in enumerate(taus):
            ax = axes[r, c]
            i = int(np.clip(on + round(tau / dt), 0, X.shape[0] - 1))
            _im(ax, X[i], CM['signal'], lo, hi, cbar=False)
            q = quiver_speed(ax, F['u_x'][i], F['u_y'][i], (F['cls'][i] > 0) & mask, vmax, step=step, width=ARROW_WIDTH * width_sc)
            if r == 0:
                ax.set_title(f'{tau:+d} s', fontsize=11)
            if c == 0:
                ax.text(-0.03, 0.5, f'{EVENT_NAMES.get(kd, kd)} #{j + 1}\nonset t = {t[on]:.0f} s', transform=ax.transAxes, ha='right', va='center', fontsize=9,
                        color=EVENT_COLORS.get(kd, '0.2'))
    cax = fig.add_axes([0.955, 0.25, 0.01, 0.5])
    cb = fig.colorbar(q, cax=cax)
    cb.set_label('flow speed (µm/s)')
    arrow_legend(axes[-1, 0], vmax, ARROW_UM_PER_VMAX / vmax, color=ARROW)
    fig.suptitle(f"{d['name']}: the flow field through events ({d['key']}, past-only field — the arrows lag the signal by ≈ 2.5 s; colour = speed, length clipped at {ARROW_CLIP:g}× the reference)",
                 x=0.01, ha='left', fontsize=12)
    fig.subplots_adjust(left=0.09, right=0.94, top=0.9, bottom=0.03, wspace=0.03, hspace=0.05)
    return fig


def fig_flow_extent(G: dict, kinds=('rise', 'fall', 'encounter'), figsize=(17, 5)):
    """How far and how fast the flow reaches after an event. Left: extent of the flowing region (90th percentile
    distance from its origin) vs time from onset — thin: single events, thick: mean per kind. Middle: the time at
    which the flowing region first reaches 10 … 60 µm from its origin (dots: events; bars: median) — the inverse
    reading of the left panel. Right: the area of the flowing region vs time."""
    set_style(11)
    ext, tto = G['extent'], G['time_to']
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    a, b, c = ax
    for kd in kinds:
        g = ext[ext['kind'] == kd]
        if not len(g):
            continue
        col = EVENT_COLORS.get(kd, '0.3')
        for (wm, ev), gg in g.groupby(['worm', 'event']):
            a.plot(gg['tau'], gg['extent_um'], c=col, lw=0.6, alpha=0.3)
            c.plot(gg['tau'], gg['area_um2'], c=col, lw=0.6, alpha=0.3)
        m = g.groupby('tau')[['extent_um', 'area_um2']].median()
        a.plot(m.index, m['extent_um'], c=col, lw=2.5, label=f'{EVENT_NAMES.get(kd, kd)} (n = {g.groupby(["worm", "event"]).ngroups})')
        c.plot(m.index, m['area_um2'], c=col, lw=2.5)
        tt = tto[tto['kind'] == kd]
        if len(tt):
            jit = (np.random.default_rng(0).uniform(-1.5, 1.5, len(tt)))
            b.scatter(tt['extent_um'] + jit + {'rise': -3, 'fall': 0, 'encounter': 3}.get(kd, 0), tt['tau_s'], s=14, color=col, alpha=0.5, lw=0)
            med = tt.groupby('extent_um')['tau_s'].median()
            b.plot(med.index + {'rise': -3, 'fall': 0, 'encounter': 3}.get(kd, 0), med.values, 's-', c=col, lw=2, ms=7, label=EVENT_NAMES.get(kd, kd))
    for ax_ in (a, c):
        ax_.axvline(0, c='k', lw=0.8, ls='--'); ax_.set_xlabel('time from onset (s)')
    a.set_ylabel('extent of the flowing region (µm from origin)'); a.legend(fontsize=9)
    a.set_title(f'how far the flow reaches\n(flowing region: |u| > {G["params"]["active_speed"]:g} µm/s)', loc='left')
    b.set_xlabel('extent reached (µm from origin)'); b.set_ylabel('time from onset (s)'); b.legend(fontsize=9)
    b.set_title('time to reach a given extent\n(dots: events, squares: median)', loc='left')
    c.set_ylabel('area of the flowing region (µm²)'); c.set_title('how much of the worm is flowing\n(median per kind)', loc='left')
    fig.suptitle(f"Spread of the flow after events — all worms, {G['method']} (past-only field, lag ≈ 2.5 s)", x=0.01, ha='left', fontsize=13)
    fig.subplots_adjust(bottom=0.15, top=0.82, wspace=0.28)
    return fig


def fig_flow_speed(G: dict, d: dict | None = None, kinds=('rise', 'fall', 'encounter'), taus=(3, 8, 15), figsize=(17, 7)):
    """How fast the flow moves. Top: the median speed inside the flowing region vs time from onset (thin: events,
    thick: median per kind) and its distribution over events in early (0–5 s) / mid (5–15 s) / late (15–30 s) phases.
    Bottom (if a worm's cache is given): the first rise of that worm at three times, arrows coloured by speed."""
    set_style(11)
    ext = G['extent']
    fig = plt.figure(figsize=figsize)
    n_bot = len(taus) if d is not None else 0
    gs = fig.add_gridspec(2 if d is not None else 1, max(3, n_bot), height_ratios=[1.0, 0.95] if d is not None else [1], hspace=0.45, wspace=0.3)
    a = fig.add_subplot(gs[0, 0:2])
    b = fig.add_subplot(gs[0, 2])
    phases = [('early 0–5 s', 0, 5), ('mid 5–15 s', 5, 15), ('late 15–30 s', 15, 30)]
    for ki, kd in enumerate(kinds):
        g = ext[ext['kind'] == kd]
        if not len(g):
            continue
        col = EVENT_COLORS.get(kd, '0.3')
        # for (wm, ev), gg in g.groupby(['worm', 'event']):
        #     a.plot(gg['tau'], gg['speed_q50'], c=col, lw=0.6, alpha=0.3)
        m = g.groupby('tau')['speed_q50'].median()
        a.plot(m.index, m.values, c=col, lw=2.5, label=f'{EVENT_NAMES.get(kd, kd)} (n = {g.groupby(["worm", "event"]).ngroups})')
        vals = [g[(g['tau'] >= t0) & (g['tau'] < t1)].groupby(['worm', 'event'])['speed_q50'].median().dropna().to_numpy() for _, t0, t1 in phases]
        pos = np.arange(len(phases)) + (ki - 1) * 0.25
        bp = b.boxplot(vals, positions=pos, widths=0.2, patch_artist=True, showfliers=False)
        for patch in bp['boxes']:
            patch.set_facecolor(col); patch.set_alpha(0.5)
        for med in bp['medians']:
            med.set_color('k')
    a.axvline(0, c='k', lw=0.8, ls='--'); a.set_xlabel('time from onset (s)'); a.set_ylabel('median speed in the flowing region (µm/s)')
    a.set_ylim(0, float(np.nanpercentile(ext['speed_q50'].dropna(), 100)) * 1.05 if ext['speed_q50'].notna().any() else 1)
    a.set_title('speed of the flow after events (thin: events, thick: median per kind; y clipped at the 97th percentile)', loc='left'); a.legend(fontsize=9)
    b.set_xticks(range(len(phases))); b.set_xticklabels([p[0] for p in phases]); b.set_ylabel('speed (µm/s)')
    b.set_title('by phase (one value per event)', loc='left')
    if d is not None:
        w = G['worms'][d['name']]
        ons = np.asarray(w.get('events', {}).get('rise', np.array([], int)), int)
        if ons.size:
            F = bench_field(d, True)
            X, mask, dt = d['X'], d['mask'], float(d['dt'])
            lo, hi = _lims(X[d['ok']], 99.5)
            vmax = bench_scale({'m': d}, ['m'])
            on = int(ons[0])
            for c_, tau in enumerate(taus):
                ax = fig.add_subplot(gs[1, c_])
                i = int(np.clip(on + round(tau / dt), 0, X.shape[0] - 1))
                _im(ax, X[i], CM['signal'], lo, hi, cbar=False, title=f"{d['name']} rise #1, {tau:+d} s")
                q = quiver_speed(ax, F['u_x'][i], F['u_y'][i], (F['cls'][i] > 0) & mask, vmax)
            cax = fig.add_axes([0.955, 0.1, 0.01, 0.3])
            cb = fig.colorbar(q, cax=cax)
            cb.set_label('flow speed (µm/s)')
    fig.suptitle(f"How fast the flow moves — all worms, {G['method']} (past-only field)", x=0.01, ha='left', fontsize=13)
    fig.subplots_adjust(top=0.9, bottom=0.08, left=0.06, right=0.94)
    return fig


def fig_speed_quiver(d: dict, w: dict, n: int = 6, figsize=(17, 6), causal=True, vmax=None):
    """The field at the moments of the largest flow speed of one worm, arrows coloured by speed."""
    set_style(10)
    F = bench_field(d, causal)
    X, mask, t = d['X'], d['mask'], np.asarray(d['t'])
    ser = w['series']
    sp = np.array(ser['speed_q50'], float, copy=True)
    sp[~d['ok']] = np.nan
    idx = []
    order = np.argsort(-np.nan_to_num(sp, nan=-1))
    for i in order:
        if all(abs(i - j) > int(20 / d['dt']) for j in idx):
            idx.append(int(i))
        if len(idx) >= n:
            break
    idx = sorted(idx)
    lo, hi = _lims(X[d['ok']], 99.5)
    vmax_ = bench_scale({'m': d}, ['m'], causal=causal)
    if vmax:
        vmax_ = vmax
    fig, axes = plt.subplots(2, int(np.ceil(len(idx) / 2)), figsize=figsize, squeeze=False)
    for ax, i in zip(axes.ravel(), idx):
        _im(ax, X[i], CM['signal'], lo, hi, cbar=False, title=f't = {t[i]:.0f} s, median speed {sp[i]:.2f} µm/s')
        q = quiver_speed(ax, F['u_x'][i], F['u_y'][i], (F['cls'][i] > 0) & mask, vmax_)
    for ax in axes.ravel()[len(idx):]:
        ax.axis('off')
    cb = fig.colorbar(q, ax=axes, fraction=0.015, pad=0.01); cb.set_label('flow speed (µm/s)')
    fig.suptitle(f"{d['name']}: the fastest moments ({d['key']}, past-only field; arrows coloured by speed)", x=0.01, ha='left', fontsize=12)
    return fig


# ============================================================================= presentation figures (one style dict)
PRES = dict(
    font=12,                       # base font size
    signal_cmap=CM['signal'],      # the ΔR/R₀ image / kymograph
    bg_cmap='Greys',               # faded signal behind the velocity kymographs
    bg_alpha=0.6,
    vel_cmap=CM['fluc'],           # signed velocity (red = posterior-ward / ventral-ward)
    speed_cmap=SPEED_CMAP,         # arrows coloured by speed
    arrow_color=ARROW,             # plain arrows
    arrow_width=ARROW_WIDTH * 1.4,
    arrow_step=3,                  # px between arrows
    arrow_um=ARROW_UM_PER_VMAX,    # arrow length (µm) at the reference speed
    arrow_clip=ARROW_CLIP,         # drawn length clipped at this × the reference
    speed_pct=85,                  # reference speed = this percentile of the defined speeds
    event_colors=EVENT_COLORS,
    event_names=EVENT_NAMES,
    worm_colors=WORM_COLORS,
    null_color='0.75',
    null_alpha=0.35,
    sem_alpha=0.25,
    lw=2.6,
    state_colors=SC,
    dpi=110,
)


def _st(style):
    d = dict(PRES)
    if style:
        d.update(style)
    return d


def _bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)


def _event_field_scale(fields: dict, kinds, stats, st, pct=None):
    v = []
    for kd in kinds:
        f = fields.get(kd)
        if f is None:
            continue
        for stt in stats:
            ux, uy = np.asarray(f[f'{stt}_x'], np.float32), np.asarray(f[f'{stt}_y'], np.float32)
            sp = np.hypot(ux, uy)
            v.append(sp[np.isfinite(sp)])
    v = np.concatenate(v) if v else np.array([1.0])
    return float(max(np.percentile(v, pct or st['speed_pct']), 1e-6)) if v.size else 1.0


def fig_event_quivers(w: dict, kinds=('encounter', 'rise', 'fall', 'forward_on', 'reverse_on'), stats=('mean', 'median', 'max'),
                      style=None, figsize=None, show_n=True):
    """One worm: the flow field over the 0–20 s after each kind of event, averaged over that worm's events and
    summarised per pixel — vector mean, component-wise median and the vector of largest speed — drawn as
    speed-coloured arrows over the mean signal of the same frames. Nothing else is drawn: row labels, column headers,
    one speed colour bar per column and a reference arrow. (Never averaged across worms: the A-P axis is not
    registered between animals.)"""
    st = _st(style)
    set_style(st['font'])
    fields = w['fields']
    kinds = [k for k in kinds if k in fields]
    # one speed scale for the mean / median columns, a separate one for the 'max' column (its speeds are larger)
    vscale = {stt: _event_field_scale(fields, kinds, [s_ for s_ in stats if (s_ == 'max') == (stt == 'max')], st) for stt in stats}
    n_r, n_c = len(kinds), len(stats)
    figsize = figsize or (4.2 * n_c + 1.4, 1.55 * n_r + 0.8)
    fig, axes = plt.subplots(n_r, n_c, figsize=figsize, squeeze=False)
    lo = hi = None
    sigs = [np.asarray(fields[k]['signal'], np.float32) for k in kinds]
    allsig = np.concatenate([s_[np.isfinite(s_)] for s_ in sigs])
    lo, hi = np.percentile(allsig, 1), np.percentile(allsig, 99.5)
    qs = {}
    H, W = sigs[0].shape
    for r, kd in enumerate(kinds):
        f = fields[kd]
        sig = np.asarray(f['signal'], np.float32)
        for c, stt in enumerate(stats):
            ax = axes[r, c]
            vmax = vscale[stt]
            ax.imshow(sig, cmap=st['signal_cmap'], vmin=lo, vmax=hi, extent=extent_um(H, W), interpolation='nearest')
            _bare(ax)
            ux, uy = np.asarray(f[f'{stt}_x'], np.float32), np.asarray(f[f'{stt}_y'], np.float32)
            qs[stt] = quiver_speed(ax, ux, uy, np.isfinite(ux), vmax, step=st['arrow_step'], scale=st['arrow_um'] / vmax, cmap=st['speed_cmap'],
                                   max_speed=st['arrow_clip'] * vmax, width=st['arrow_width'])
            if r == n_r - 1:
                arrow_legend(ax, vmax, st['arrow_um'] / vmax, color=st['arrow_color'])
            if r == 0:
                ax.set_title({'mean': 'mean field', 'median': 'median field', 'max': 'fastest vector per pixel'}.get(stt, stt), fontsize=st['font'] + 1)
            if c == 0:
                lab = st['event_names'].get(kd, kd)
                if show_n:
                    lab += f"\n(n = {f['n_events']})"
                ax.text(-0.02, 0.5, lab, transform=ax.transAxes, ha='right', va='center', fontsize=st['font'], color=st['event_colors'].get(kd, '0.2'))
    fig.suptitle(f"{w['name']}: the flow field over events (0–20 s after onset, {w['method']}, past-only field)", x=0.01, ha='left', fontsize=st['font'] + 1)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.9, bottom=0.1, wspace=0.03, hspace=0.06)
    for c, stt in enumerate(stats):                      # one colour bar per column (the max column has its own scale)
        pos = axes[-1, c].get_position()
        cax = fig.add_axes([pos.x0 + 0.1 * pos.width, 0.045, 0.8 * pos.width, 0.012])
        cb = fig.colorbar(qs[stt], cax=cax, orientation='horizontal')
        cb.set_label('flow speed (µm/s)', fontsize=st['font'] - 2)
        cb.outline.set_visible(False)
    return fig


def fig_event_timeline_clean(d: dict, w: dict, events=None, taus=(0, 5, 10, 20, 30), style=None, figsize=None):
    """The timeline of fig_event_timeline with nothing but the images and speed-coloured arrows (row labels, time
    headers, one colour bar, one reference arrow)."""
    st = _st(style)
    set_style(st['font'])
    events = events or _pick_events(w)
    F = bench_field(d, True)
    X, mask, t, dt = d['X'], d['mask'], np.asarray(d['t']), float(d['dt'])
    lo, hi = _lims(X[d['ok']], 99.5)
    vmax = bench_scale({'m': d}, ['m'], pct=st['speed_pct'])
    n_r, n_c = len(events), len(taus)
    figsize = figsize or (3.0 * n_c + 1.6, 1.25 * n_r + 0.8)
    fig, axes = plt.subplots(n_r, n_c, figsize=figsize, squeeze=False)
    q = None
    for r, (kd, j, on) in enumerate(events):
        for c, tau in enumerate(taus):
            ax = axes[r, c]
            i = int(np.clip(on + round(tau / dt), 0, X.shape[0] - 1))
            ax.imshow(X[i], cmap=st['signal_cmap'], vmin=lo, vmax=hi, extent=extent_um(*X.shape[1:]), interpolation='nearest')
            _bare(ax)
            q = quiver_speed(ax, F['u_x'][i], F['u_y'][i], (F['cls'][i] > 0) & mask, vmax, step=st['arrow_step'], scale=st['arrow_um'] / vmax,
                             cmap=st['speed_cmap'], max_speed=st['arrow_clip'] * vmax, width=st['arrow_width'])
            if r == 0:
                ax.set_title(f'{tau:+d} s', fontsize=st['font'] + 1)
            if c == 0:
                ax.text(-0.02, 0.5, f"{st['event_names'].get(kd, kd)} #{j + 1}", transform=ax.transAxes, ha='right', va='center', fontsize=st['font'],
                        color=st['event_colors'].get(kd, '0.2'))
    cax = fig.add_axes([0.93, 0.3, 0.012, 0.4])
    cb = fig.colorbar(q, cax=cax); cb.set_label('flow speed (µm/s)', fontsize=st['font']); cb.outline.set_visible(False)
    arrow_legend(axes[-1, 0], vmax, st['arrow_um'] / vmax, color=st['arrow_color'])
    fig.subplots_adjust(left=0.1, right=0.91, top=0.93, bottom=0.03, wspace=0.03, hspace=0.06)
    return fig


def fig_eta_clean(G: dict, keys=('speed_q50', 'out_ap', 'out_dv'), kinds=('encounter', 'rise', 'fall', 'forward_on', 'reverse_on'),
                  style=None, figsize=None, sem: bool = True, null: bool = False):
    """Directional speed of the flow around events, pooled over all events of all worms: the mean (thick line) with
    its SEM over events (shaded) and the 95 % band of the circular-shift null (grey). One panel per quantity, one
    line per event kind. No individual traces."""
    st = _st(style)
    set_style(st['font'])
    labels = {'speed_q50': ('flow speed', 'median speed (µm/s)'), 'out_ap': ('outward A-P velocity', 'spreading > 0, contracting < 0 (µm/s)'),
              'out_dv': ('outward D-V velocity', 'spreading > 0 (µm/s)'), 'net_ux': ('net A-P drift', 'posterior-ward > 0 (µm/s)'),
              'net_uy': ('net D-V drift', 'ventral-ward > 0 (µm/s)'), 'frac_active': ('active fraction', 'of the support')}
    kinds = [k for k in kinds if k in G['pooled']]
    figsize = figsize or (5.2 * len(keys), 4.2)
    fig, ax = plt.subplots(1, len(keys), figsize=figsize, squeeze=False)
    ax = ax[0]
    for c, key in enumerate(keys):
        a = ax[c]
        for kd in kinds:
            Pk = G['pooled'][kd].get(key)
            if Pk is None:
                continue
            tau = np.asarray(Pk['tau'])
            m = np.asarray(Pk.get('ev_mean', Pk['mean']))
            col = st['event_colors'].get(kd, '0.3')
            if null:
                a.fill_between(tau, np.asarray(Pk['null_lo']), np.asarray(Pk['null_hi']), color=col, alpha=st['null_alpha'] * 0.35, lw=0)
            if sem and 'ev_sem' in Pk:
                a.fill_between(tau, m - np.asarray(Pk['ev_sem']), m + np.asarray(Pk['ev_sem']), color=col, alpha=st['sem_alpha'], lw=0)
            a.plot(tau, m, c=col, lw=st['lw'], label=f"{st['event_names'].get(kd, kd)} (n = {Pk.get('ev_n', G['pooled'][kd]['n_events'])})")
        a.axvline(0, c='k', lw=0.8, ls='--')
        if key != 'speed_q50':
            a.axhline(0, c='k', lw=0.6)
        a.set_title(labels.get(key, (key, ''))[0], loc='left', fontsize=st['font'] + 1)
        a.set_ylabel(labels.get(key, (key, ''))[1]); a.set_xlabel('time from onset (s)')
        if c == 0:
            a.legend(fontsize=st['font'] - 3, frameon=False)
    fig.suptitle('Flow around events — mean ± SEM over events, all worms' + (' (light band = 95 % of the circular-shift null)' if null else ''), x=0.01, ha='left', fontsize=st['font'] + 1)
    fig.subplots_adjust(bottom=0.17, top=0.82, wspace=0.3, left=0.06, right=0.98)
    return fig


def fig_eta_clean_grid(G: dict, keys=('speed_q50', 'out_ap', 'out_dv', 'net_ux', 'net_uy'), kinds=('encounter', 'rise', 'fall', 'forward_on', 'reverse_on'),
                       style=None, figsize=None):
    """Rows = event kinds, columns = quantities; mean ± SEM over events (all worms) and the null band — the grid
    layout of fig_group_eta without the single-worm traces."""
    st = _st(style)
    set_style(st['font'] - 1)
    kinds = [k for k in kinds if k in G['pooled']]
    labels = {'speed_q50': 'flow speed (µm/s)', 'out_ap': 'outward A-P (µm/s)', 'out_dv': 'outward D-V (µm/s)', 'net_ux': 'net A-P (µm/s)', 'net_uy': 'net D-V (µm/s)'}
    figsize = figsize or (3.3 * len(keys), 2.1 * len(kinds) + 0.8)
    fig, ax = plt.subplots(len(kinds), len(keys), figsize=figsize, squeeze=False, sharex=True)
    for r, kd in enumerate(kinds):
        col = st['event_colors'].get(kd, '0.3')
        for c, key in enumerate(keys):
            a = ax[r, c]
            Pk = G['pooled'][kd].get(key)
            if Pk is None:
                a.axis('off'); continue
            tau = np.asarray(Pk['tau']); m = np.asarray(Pk.get('ev_mean', Pk['mean']))
            a.fill_between(tau, np.asarray(Pk['null_lo']), np.asarray(Pk['null_hi']), color=st['null_color'], alpha=st['null_alpha'], lw=0)
            if 'ev_sem' in Pk:
                a.fill_between(tau, m - np.asarray(Pk['ev_sem']), m + np.asarray(Pk['ev_sem']), color=col, alpha=st['sem_alpha'], lw=0)
            a.plot(tau, m, c=col, lw=st['lw'])
            a.axvline(0, c='k', lw=0.8, ls='--')
            if key != 'speed_q50':
                a.axhline(0, c='k', lw=0.6)
            if r == 0:
                a.set_title(labels.get(key, key), loc='left', fontsize=st['font'])
            if c == 0:
                a.set_ylabel(f"{st['event_names'].get(kd, kd)}\n(n = {Pk.get('ev_n', G['pooled'][kd]['n_events'])})", color=col, fontsize=st['font'] - 1)
            if r == len(kinds) - 1:
                a.set_xlabel('time from onset (s)')
    fig.suptitle('Flow around events — mean ± SEM over events (all worms), grey = 95 % shift null', x=0.01, ha='left', fontsize=st['font'] + 1)
    fig.subplots_adjust(top=0.92, bottom=0.07, left=0.08, right=0.98, hspace=0.25, wspace=0.3)
    return fig


def _vel_kymo_on_signal(ax, K, U, t, ys, st, ul, vertical=False):
    """A signed-velocity kymograph drawn over the faded signal (so undefined samples show the signal, not white)."""
    ext = [t[0], t[-1], ys[-1], ys[0]]
    Kp = K.T if vertical else K.T
    ax.imshow(Kp, aspect='auto', cmap=st['bg_cmap'], vmin=np.nanpercentile(K, 1), vmax=np.nanpercentile(K, 99.5), origin='upper', extent=ext,
              interpolation='nearest', alpha=st['bg_alpha'])
    Um = np.ma.masked_invalid(U.T)
    return ax.imshow(Um, aspect='auto', cmap=st['vel_cmap'], vmin=-ul, vmax=ul, origin='upper', extent=ext, interpolation='nearest')


def fig_projections_clean(w: dict, E: dict | None = None, strips: bool = False, style=None, figsize=None):
    """The 1-D projections for a presentation: the signal kymographs and, over a faded copy of the signal, the A-P
    velocity u_x(t, x) and the D-V velocity u_y(t, y) of the whole support (``strips=True``: per dorsal / middle /
    ventral strip and anterior / middle / posterior third instead). No white gaps: where no vector is reported the
    faded signal shows through."""
    st = _st(style)
    set_style(st['font'])
    pr, t = w['proj'], np.asarray(w['t'])
    K = np.asarray(pr['K'], np.float32).mean(0)
    KD = np.asarray(pr['K_dv'], np.float32).mean(0)
    UX = np.asarray(pr['ux_ap'], np.float32) if strips else np.asarray(pr['ux_all'], np.float32)[None]
    UY = np.asarray(pr['uy_dv'], np.float32) if strips else np.asarray(pr['uy_all'], np.float32)[None]
    n = UX.shape[0]
    xs, ys = x_um(K.shape[1]), (np.arange(KD.shape[1]) + 0.5) * fl.PX_UM
    ul = float(np.nanpercentile(np.abs(np.concatenate([UX[np.isfinite(UX)], UY[np.isfinite(UY)]])), 98)) if np.isfinite(UX).any() else 1.0
    figsize = figsize or (16, 2.3 * (n + 1) + 1)
    fig, ax = plt.subplots(n + 1, 2, figsize=figsize, sharex=True, squeeze=False, gridspec_kw=dict(width_ratios=[1.1, 1.0], hspace=0.3, wspace=0.15))
    lo, hi = _lims(K[np.isfinite(K)], 99)
    im = _kymo(ax[0, 0], K, t, xs, st['signal_cmap'], lo, hi)
    ax[0, 0].set_title('signal along the body  K(t, x)', loc='left'); ax[0, 0].set_ylabel('A-P (µm)')
    if E is not None:
        _events(ax[0, 0], E, t=t)
    fig.colorbar(im, ax=ax[0, 0], fraction=0.03, pad=0.01, label='ΔR/R₀')
    im = ax[0, 1].imshow(KD.T, aspect='auto', cmap=st['signal_cmap'], vmin=lo, vmax=hi, origin='upper', extent=[t[0], t[-1], ys[-1], ys[0]], interpolation='nearest')
    ax[0, 1].set_title('signal across the body  K(t, y)', loc='left'); ax[0, 1].set_ylabel('D-V (µm, dorsal at top)')
    fig.colorbar(im, ax=ax[0, 1], fraction=0.03, pad=0.01, label='ΔR/R₀')
    names_dv = ['dorsal third', 'middle third', 'ventral third'] if n == 3 else ['whole body']
    names_ap = ['anterior third', 'middle third', 'posterior third'] if n == 3 else ['whole body']
    Kd_bg = KD
    for i in range(n):
        im1 = _vel_kymo_on_signal(ax[i + 1, 0], K, UX[i], t, xs, st, ul)
        ax[i + 1, 0].set_title(f'A-P velocity u_x(t, x), {names_dv[i]}   red = posterior-ward', loc='left'); ax[i + 1, 0].set_ylabel('A-P (µm)')
        fig.colorbar(im1, ax=ax[i + 1, 0], fraction=0.03, pad=0.01, label='u_x (µm/s)')
        im2 = _vel_kymo_on_signal(ax[i + 1, 1], Kd_bg, UY[i], t, ys, st, ul)
        ax[i + 1, 1].set_title(f'D-V velocity u_y(t, y), {names_ap[i]}   red = ventral-ward', loc='left'); ax[i + 1, 1].set_ylabel('D-V (µm)')
        fig.colorbar(im2, ax=ax[i + 1, 1], fraction=0.03, pad=0.01, label='u_y (µm/s)')
    for a in ax[-1]:
        a.set_xlabel('t (s from encounter)')
    fig.suptitle(f"{w['name']}: where the signal moves along and across the body ({w['method']}, past-only field)", x=0.01, ha='left', fontsize=st['font'] + 2)
    fig.subplots_adjust(top=0.9, bottom=0.08, left=0.06, right=0.97)
    return fig


def fig_group_kymos_clean(G: dict, style=None, figsize=None):
    """All worms: signal K(t, x), A-P velocity and D-V velocity over the faded signal (no white gaps)."""
    st = _st(style)
    set_style(st['font'])
    names = list(G['names'])
    figsize = figsize or (17, 2.6 * len(names) + 1)
    fig, ax = plt.subplots(len(names), 3, figsize=figsize, squeeze=False, gridspec_kw=dict(width_ratios=[1, 1, 0.9], hspace=0.45, wspace=0.18))
    ul = float(np.nanpercentile(np.abs(np.concatenate([np.asarray(G['worms'][n]['proj']['ux_all'], np.float32).ravel() for n in names])), 98))
    for r, n in enumerate(names):
        w = G['worms'][n]
        pr, t = w['proj'], np.asarray(w['t'])
        K = np.asarray(pr['K'], np.float32).mean(0); KD = np.asarray(pr['K_dv'], np.float32).mean(0)
        xs = x_um(K.shape[1]); ys = (np.arange(KD.shape[1]) + 0.5) * fl.PX_UM
        lo, hi = _lims(K[np.isfinite(K)], 99)
        im0 = _kymo(ax[r, 0], K, t, xs, st['signal_cmap'], lo, hi)
        ax[r, 0].set_ylabel(f'{n}\nA-P (µm)')
        im1 = _vel_kymo_on_signal(ax[r, 1], K, np.asarray(pr['ux_all'], np.float32), t, xs, st, ul)
        im2 = _vel_kymo_on_signal(ax[r, 2], KD, np.asarray(pr['uy_all'], np.float32), t, ys, st, ul)
        ax[r, 2].set_ylabel('D-V (µm)')
        if r == 0:
            ax[r, 0].set_title('signal K(t, x)', loc='left'); ax[r, 1].set_title('A-P velocity u_x(t, x)   red = posterior-ward', loc='left')
            ax[r, 2].set_title('D-V velocity u_y(t, y)   red = ventral-ward', loc='left')
        if 'events' in w:
            _events(ax[r, 0], {'events': w['events']}, t=t)
        fig.colorbar(im0, ax=ax[r, 0], fraction=0.03, pad=0.01, label='ΔR/R₀')
        fig.colorbar(im1, ax=ax[r, 1], fraction=0.03, pad=0.01, label='µm/s')
        fig.colorbar(im2, ax=ax[r, 2], fraction=0.03, pad=0.01, label='µm/s')
    for a in ax[-1]:
        a.set_xlabel('t (s from encounter)')
    fig.suptitle(f"All worms: where the signal moves ({G['method']}, past-only field)", x=0.01, ha='left', fontsize=st['font'] + 2)
    fig.subplots_adjust(top=0.92, bottom=0.08, left=0.06, right=0.97)
    return fig


# ----------------------------------------------------------------------------- synthetic validation (was notebook 09, cell 8)
def fig_synthetic_validation(v_px: float = 0.5, T: int = 36, noise: float = 0.12, seed: int = 1, t: int = 10, figsize=(15, 3.2)):
    """Live TV-L1 validation on a translating synthetic blob: the recovered field at k = 1 and k = 2 over the smoothed
    frame, and the direction / speed image (hue = direction, brightness = speed). Prints true vs recovered speed and
    direction (expect direction within 15°, speed within ~25 %, with a systematic ~15 % under-estimate for smooth blobs).
    Returns (fig, table of true / recovered speed and direction per lag)."""
    from ..testing.synthetic_flow import DT, PX_UM, build
    S_syn, truth = build('translate', T=T, v_px=v_px, noise=noise, seed=seed, bad_frac=0)
    sup = fl.support_mask(S_syn)
    prep = fl.prep_frames(S_syn, sup, DT, truth['frame_ok'])
    fig, axs = plt.subplots(1, 3, figsize=figsize)
    rows = []
    yy, xx = np.mgrid[0:S_syn.shape[1], 0:S_syn.shape[2]]
    ux = uy = None
    for ax, k in zip(axs[:2], (1, 2)):
        f = fl.flow_stack(prep['Sp'], prep['ok_frame'], k, backward=False)
        ux, uy = fl.to_um_s(f['d'], k, DT)
        _im(ax, prep['Ss'][t], CM['signal'], 0, np.nanmax(prep['Ss'][t]), f'synthetic blob, k = {k}', cbar=False)
        quiver_sub(ax, ux[t], uy[t], fl.erode(sup), step=5, scale=6, color='w', width=0.006)
        vt = np.hypot(truth['vx'][t:t + k].mean(), truth['vy'][t:t + k].mean()) * PX_UM / DT
        core = ((yy - truth['y'][t]) / 7) ** 2 + ((xx - truth['x'][t]) / 14) ** 2 <= 1
        rec = float(np.nanmedian(np.hypot(ux[t], uy[t])[core]))
        d_true = float(np.degrees(np.arctan2(truth['vy'][t], truth['vx'][t])))
        d_rec = float(np.degrees(np.arctan2(np.nanmedian(uy[t][core]), np.nanmedian(ux[t][core]))))
        rows.append(dict(k=k, true_speed=vt, recovered_speed=rec, true_dir_deg=d_true, recovered_dir_deg=d_rec))
        print(f'k={k}: true speed {vt:.2f} µm/s, recovered (blob median) {rec:.2f} µm/s; true direction {d_true:.0f}°, recovered {d_rec:.0f}°')
    axs[2].imshow(flow_rgb(ux[t], uy[t], 1.5), extent=extent_um(*S_syn.shape[1:]))
    axs[2].set_title('direction / speed image', loc='left')
    axs[2].axis('off')
    return fig, pd.DataFrame(rows)
