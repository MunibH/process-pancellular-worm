"""Figures of the signal-vs-behaviour sections of notebook 26 (``behavior``). Each takes the bundle ``Bh`` of
``behavior.load`` and returns the figure.

    fig_beh_windows(Bh)                 who is in, how long each analysed window is
    fig_beh_example(Bh, worm)           one worm: kymograph, whole-head trace and its slow cycle, phase, behaviour
    fig_phase_curves(Bh)                behaviour over the whole-head cycle, every worm and the mean
    fig_stages(Bh, worm)                one worm: the three stages as kymographs, and the fit numbers
    fig_common(Bh)                      across worms: how much of each position is common, and the delays
    fig_phase_maps(Bh, col)             behaviour by each position's own phase: stage x group, with the tests
    fig_phase_worms(Bh, col, stage)     the same map, one panel per worm
    fig_phase_kymo(Bh)                  the signal of each position on the whole-head clock: stage x group
    fig_xcorr(Bh, col)                  correlation of behaviour with the signal at every delay: stage x group
    fig_encode(Bh)                      what behaviour predicts beyond the delayed common component
    fig_rev_triggered(Bh)               the signal around reversal starts: stage x group

Colours: sensor worms green, controls purple. Behaviour and signed maps use a two-sided map (red above, blue
below the middle value named on the colour bar).
"""
from __future__ import annotations

import warnings

import numpy as np

from ..common.style import GROUP_COLORS, savefig, set_style
from . import behavior as BH
from . import data as XD

C_GROUP = {'main': GROUP_COLORS['g5ht'], 'ctrl': GROUP_COLORS['gfp']}
G_LABEL = {'main': 'sensor worms', 'ctrl': 'controls'}
AP_LABEL = 'A-P position on worm001 (µm)'
C_STAGE = {'raw': '0.2', 'zero': '#e08214', 'lag': '#2166ac'}


def _q(fn, a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, **kw)


def _plt(cfg):
    import matplotlib.pyplot as plt
    set_style(cfg.style.preset, cfg.style.font)
    return plt


def _save(fig, name, cfg):
    if cfg.style.save:
        savefig(fig, name, XD.STUDY, formats=tuple(cfg.style.formats))
    return fig


def _empty(plt, text):
    fig, ax = plt.subplots(figsize=(8, 1.4))
    ax.text(0.5, 0.5, text, ha='center', va='center')
    ax.set_axis_off()
    return fig


def _groups(Bh) -> list:
    return [g for g in ('main', 'ctrl') if BH.group(Bh, g)]


def _glabel(Bh, g) -> str:
    return f'{G_LABEL[g]} (n = {len(BH.group(Bh, g))})'


def _ext(xv, y):
    dx = xv[1] - xv[0] if len(xv) > 1 else 1.0
    dy = y[1] - y[0] if len(y) > 1 else 1.0
    return (xv[0] - dx / 2, xv[-1] + dx / 2, y[-1] + dy / 2, y[0] - dy / 2)


def _map(ax, M, xv, y, cmap, vmin, vmax):
    """``M`` (len(y), len(xv)) with the A-P positions ``y`` down the panel (anterior at top)."""
    return ax.imshow(np.asarray(M, float), aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, extent=_ext(xv, y),
                     interpolation='nearest')


def _lim(M, pct=98.0):
    a = np.abs(np.asarray(M, float))
    a = a[np.isfinite(a)]
    return float(np.percentile(a, pct)) if a.size and np.percentile(a, pct) > 0 else 1.0


def _phase_axis(ax, label=True):
    ax.set_xticks(BH.PHASE_TICKS[0])
    ax.set_xticklabels(BH.PHASE_TICKS[1] if label else [], fontsize=7)
    ax.set_xlim(-np.pi, np.pi)


def _contour(ax, sig, xv, y):
    sig = np.asarray(sig, bool)
    if sig.any() and not sig.all():
        ax.contour(xv, y, sig.astype(float), levels=[0.5], colors='k', linewidths=0.8)


def _lines(ax, x, W, color, label=None, stat=np.nanmedian):
    """Thin line per worm, thick line = the median across worms."""
    for w in W:
        ax.plot(x, w, color=color, lw=0.5, alpha=0.35)
    if len(W):
        ax.plot(x, _q(stat, np.asarray(W, float), axis=0), color=color, lw=2.2, label=label)


def _stages(stages):
    stages = (stages,) if isinstance(stages, str) else tuple(stages)
    bad = [s for s in stages if s not in BH.STAGES]
    if bad:
        raise ValueError(f'stages must be among {BH.STAGES}, not {bad}')
    return stages


# ----------------------------------------------------------------------------- who is in / one worm
def fig_beh_windows(Bh: dict):
    cfg = Bh['cfg']
    plt = _plt(cfg)
    st = Bh['status']
    if not len(st):
        return _empty(plt, 'no worm')
    fig, ax = plt.subplots(figsize=(cfg.style.width * 0.7, 0.24 * len(st) + 1.2), constrained_layout=True)
    for i, (w, r) in enumerate(st.iterrows()):
        c = C_GROUP['ctrl' if r['role'] == 'control' else 'main']
        v = r['window_s'] if np.isfinite(r['window_s']) else 0.0
        ax.barh(i, v, color=c if r['used'] else 'none', edgecolor=c, hatch=None if r['used'] else '///', height=0.7)
        note = (f"{r['cycles']:.1f} cycles" if np.isfinite(r['cycles']) else '') if r['used'] else f"left out: {r['why']}"
        ax.text(v + 5, i, note, va='center', fontsize=7, color='0.2' if r['used'] else '0.45')
    ax.axvline(cfg.beh.min_window_s, color='0.5', ls=':', lw=0.8)
    ax.set_yticks(range(len(st)))
    ax.set_yticklabels(st.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('analysed window (s)')
    ax.set_title(f'Analysed windows: sensor worms (green) from {cfg.beh.t_from_s:g} s after the encounter; controls '
                 f'(purple) the whole recording.\nFilled = analysed, hatched = left out; the number = whole-head slow '
                 f'cycles in the window', fontsize=9, loc='left')
    return _save(fig, 'beh_windows', cfg)


def fig_beh_example(Bh: dict, worm: str):
    """One worm: the kymograph, the whole-head trace with its slow cycle, the phase, velocity and motion energy."""
    cfg = Bh['cfg']
    plt = _plt(cfg)
    r = BH.rec_of(Bh, worm)
    t, x = r['t'], r['x']
    fig, axs = plt.subplots(5, 1, figsize=(cfg.style.width, 9.0), sharex=True, constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[2.2, 1.2, 0.9, 1, 1]))
    K = r['X']['raw']
    v = _lim(K)
    im = _map(axs[0], K.T, t, x, cfg.style.cmap_div, -v, v)
    fig.colorbar(im, ax=axs[0], pad=0.01, label='signal − its mean')
    axs[0].set_ylabel(AP_LABEL.replace(' (', '\n('))
    axs[1].plot(t, r['g'], color='0.5', lw=0.8, label='whole head (mean over positions)')
    axs[1].plot(t, r['g_bp'], color=C_GROUP['main'], lw=1.6, label=f"slow band ({cfg.beh.band_s[0]:g}–{cfg.beh.band_s[1]:g} s)")
    axs[1].axhline(0, color='0.7', lw=0.5)
    axs[1].legend(fontsize=7, ncol=2, loc='upper right')
    axs[1].set_ylabel('signal − mean')
    axs[2].plot(t, r['g_ph'], color=C_GROUP['main'], lw=0.9)
    axs[2].set_yticks(BH.PHASE_TICKS[0])
    axs[2].set_yticklabels(BH.PHASE_TICKS[1], fontsize=7)
    axs[2].set_ylabel('phase of\nthe slow band')
    axs[3].plot(t, r['beh']['velocity'], color='0.2', lw=0.8)
    axs[3].axhline(0, color='0.7', lw=0.5)
    rev = np.nan_to_num(r['beh']['reversal']) > 0.5
    axs[3].fill_between(t, 0, 1, where=rev, transform=axs[3].get_xaxis_transform(), color='#d7191c', alpha=0.15, lw=0)
    axs[3].set_ylabel('velocity (µm/s)\nred = reversing')
    axs[4].plot(t, r['beh']['motion'], color='0.2', lw=0.8)
    axs[4].set_ylabel('motion energy')
    axs[4].set_xlabel(f"time from the {r['clock']} (s)")
    fig.suptitle(f"{worm}: one whole-head cycle lasts about {r['period_s']:.0f} s; {r['cycles']:.1f} cycles analysed",
                 fontsize=10)
    return _save(fig, f'beh_example_{worm}', cfg)


def fig_phase_curves(Bh: dict, cols=None):
    """Behaviour over the whole-head cycle (one clock): thin = one worm, thick = mean, band = s.e.m."""
    cfg = Bh['cfg']
    plt = _plt(cfg)
    cols = tuple(cols or cfg.beh.cols)
    gs = _groups(Bh)
    if not gs:
        return _empty(plt, 'no worm')
    fig, axs = plt.subplots(len(gs), len(cols), figsize=(4.6 * len(cols), 2.9 * len(gs)), squeeze=False,
                            constrained_layout=True, sharex=True)
    for i, g in enumerate(gs):
        for j, c in enumerate(cols):
            ax = axs[i, j]
            p = BH.pool_tuning(Bh, g, 'raw', c, 'one')
            M = p['mean'][:, 0, :]
            ph = p['phase']
            # for w, m in zip(p['names'], M):
            #     ax.plot(ph, m, color=C_GROUP[g], lw=0.6, alpha=0.4)
            mu = _q(np.nanmean, M, axis=0)
            se = _q(np.nanstd, M, axis=0, ddof=1) / np.sqrt(max(len(M), 1)) if len(M) > 1 else np.zeros_like(mu)
            ax.fill_between(ph, mu - se, mu + se, color=C_GROUP[g], alpha=0.25, lw=0)
            ax.plot(ph, mu, color=C_GROUP[g], lw=2.4)
            if c == 'velocity':
                ax.axhline(0, color='0.6', lw=0.5)
            nsig = int(np.nansum(p['sig'][:, 0]))
            verdict = 'worms agree on the phase' if p['agree'][0] else 'no agreement on the phase beyond chance'
            ax.set_title(f"{_glabel(Bh, g)}: {nsig} worm(s) beyond own chance\n{verdict} "
                         f"({p['stat'][0]:.2f} vs {p['thr']:.2f})", fontsize=8)
            ax.set_ylabel(BH.BEH_LABEL.get(c, c))
            _phase_axis(ax, i == len(gs) - 1)
    axs[-1, 0].set_xlabel('phase of the whole-head slow cycle')
    return _save(fig, 'beh_phase_curves', cfg)


# ----------------------------------------------------------------------------- the three stages
def fig_stages(Bh: dict, worm: str, vmax=None):
    """One worm: the three stages as kymographs (one colour scale), and per position the share of the variance
    that the common component explains, the delay, and the size of what is left."""
    cfg = Bh['cfg']
    plt = _plt(cfg)
    r = BH.rec_of(Bh, worm)
    t, x, st = r['t'], r['x'], r['st']
    fig = plt.figure(figsize=(cfg.style.width, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(4, 4, height_ratios=[0.6, 1, 1, 1])
    a0 = fig.add_subplot(gs[0, :3])
    a0.plot(t, r['g'], color='0.5', lw=0.8, label='whole-head mean')
    a0.plot(t, _q(np.nanmedian, st['M'], axis=1), color='k', lw=1.2, label='common component (median over positions)')
    a0.legend(fontsize=7, ncol=2, loc='upper right')
    a0.set_ylabel('signal − mean')
    a0.set_xlim(t[0], t[-1])
    v = _lim(st['X']['raw']) if vmax is None else float(vmax)
    for i, s in enumerate(BH.STAGES):
        ax = fig.add_subplot(gs[i + 1, :3], sharex=a0)
        im = _map(ax, st['X'][s].T, t, x, cfg.style.cmap_div, -v, v)
        ax.set_ylabel(AP_LABEL.replace(' on worm001', '').replace(' (', '\n('))
        ax.set_title(BH.STAGE_LABEL[s].replace('\n', ' '), fontsize=9, loc='left', color=C_STAGE[s])
        fig.colorbar(im, ax=ax, pad=0.01)
    ax.set_xlabel(f"time from the {r['clock']} (s)")
    panels = [('share of the variance that is common', [('share0', 'same moment', C_STAGE['zero']),
                                                         ('share1', 'delays allowed', C_STAGE['lag'])], (0, 1.02)),
              ('delay against the common component (s)\n+ = this position is later', [('delay_s', None, 'k')], None),
              ('s.d. of the signal (thin: as recorded)', None, None)]
    for i, (lab, items, lim) in enumerate(panels):
        ax = fig.add_subplot(gs[i + 1, 3])
        if items is None:
            for s in BH.STAGES:
                ax.plot(_q(np.nanstd, st['X'][s], axis=0), x, color=C_STAGE[s], lw=0.9 if s == 'raw' else 1.8,
                        label=BH.STAGE_LABEL[s].replace('\n', ' '))
            ax.legend(fontsize=6)
        else:
            for k, name, c in items:
                ax.plot(st[k], x, color=c, lw=1.8, marker='o', ms=2.5, label=name)
            if items[0][1]:
                ax.legend(fontsize=6)
            if k == 'delay_s':
                ax.axvline(0, color='0.6', lw=0.5)
        if lim:
            ax.set_xlim(*lim)
        ax.set_ylim(x[-1], x[0])
        ax.set_xlabel(lab, fontsize=8)
    fig.suptitle(f'{worm}: removing the component common to all A-P positions', fontsize=10)
    return _save(fig, f'beh_stages_{worm}', cfg)


def fig_common(Bh: dict):
    """Across worms, per A-P position: the common share (same moment / delays allowed), the held-out fit, the delay
    against the common component and the phase lead on the whole-head clock."""
    cfg = Bh['cfg']
    plt = _plt(cfg)
    x = Bh['x']
    panels = [('share0', 'share of the variance that is common\n(same moment)', (-0.05, 1.02), 'st'),
              ('share1', 'share that is common\n(delays allowed)', (-0.05, 1.02), 'st'),
              ('r2_lag', 'the same, on held-out time (R²)', (-0.2, 1.02), 'st'),
              ('delay_s', 'delay against the common\ncomponent (s; + = later)', None, 'st'),
              ('lock', 'locking of the position\'s slow cycle\nto the whole-head cycle (0–1)', (0, 1.02), 'lock')]
    fig, axs = plt.subplots(1, len(panels), figsize=(cfg.style.width, 3.4), constrained_layout=True)
    for ax, (k, lab, lim, src) in zip(axs, panels):
        for g in _groups(Bh):
            rs = BH.group(Bh, g)
            W = [r['st'][k] if src == 'st' else r['lock']['raw'] for r in rs]
            _lines(ax, x, W, C_GROUP[g], _glabel(Bh, g))
        if lim:
            ax.set_ylim(*lim)
        if k == 'delay_s':
            ax.axhline(0, color='0.6', lw=0.5)
        ax.set_title(lab, fontsize=8)
        ax.set_xlabel(AP_LABEL, fontsize=8)
    axs[0].legend(fontsize=7)
    fig.suptitle('How much of each A-P position is shared with the others (thin = one worm, thick = median)',
                 fontsize=10)
    return _save(fig, 'beh_common', cfg)


# ----------------------------------------------------------------------------- behaviour by phase
def _beh_map(p, col):
    """Across-worm mean map of the behaviour relative to each worm's own mean over the cycle (per position), so
    that a worm that is simply faster overall does not set the colours."""
    if not len(p['mean']):
        return p['map'], ''
    M = p['mean'] - _q(np.nanmean, p['mean'], axis=2)[..., None]
    n = np.isfinite(M).sum(0)
    return np.where(n >= 3, _q(np.nanmean, M, axis=0), np.nan), 'minus the mean over the cycle'


def fig_phase_maps(Bh: dict, col: str = 'velocity', stages=BH.STAGES, vmax=None):
    """Mean behaviour by the phase of each A-P position's own slow cycle, pooled across worms.

    Top rows (one per group): the across-worm mean map for each stage; colour = behaviour minus that worm's mean
    over the cycle. Black dots: positions where the worms agree
    on the phase beyond chance, at the pooled preferred phase. Row "tuning": each worm's tuning strength divided by
    its own chance level (thin; thick = median; dashed line 1 = chance). Bottom row: fraction of worms whose tuning
    at that position beats their own map-wide chance level."""
    cfg = Bh['cfg']
    plt = _plt(cfg)
    stages = _stages(stages)
    gs = _groups(Bh)
    if not gs:
        return _empty(plt, 'no worm')
    x = Bh['x']
    P = {(g, s): BH.pool_tuning(Bh, g, s, col) for g in gs for s in stages}
    maps = {k: _beh_map(p, col) for k, p in P.items()}
    v = float(vmax) if vmax is not None else max(_lim(m[0]) for m in maps.values())
    nr = len(gs) + 2
    fig, axs = plt.subplots(nr, len(stages), figsize=(4.4 * len(stages) + 0.8, 3.0 * len(gs) + 4.2), squeeze=False,
                            constrained_layout=True, gridspec_kw=dict(height_ratios=[1.5] * len(gs) + [1, 0.8]))
    for j, s in enumerate(stages):
        for i, g in enumerate(gs):
            ax, p = axs[i, j], P[(g, s)]
            im = _map(ax, maps[(g, s)][0], p['phase'], x, cfg.style.cmap_div, -v, v)
            ok = p['agree'] & np.isfinite(p['pref'])
            ax.plot(p['pref'][ok], x[ok], 'o', color='k', ms=3.5, mec='w', mew=0.4)
            _phase_axis(ax)
            ax.set_title(f"{BH.STAGE_LABEL[s]}\n{_glabel(Bh, g)}" if i == 0 else _glabel(Bh, g), fontsize=8,
                         color=C_STAGE[s] if i == 0 else 'k')
            if j == 0:
                ax.set_ylabel(AP_LABEL.replace(' (', '\n('), fontsize=8)
        ax_e, ax_f = axs[len(gs), j], axs[len(gs) + 1, j]
        for k, g in enumerate(gs):
            p = P[(g, s)]
            _lines(ax_e, x, p['eff'], C_GROUP[g], G_LABEL[g])
            ax_f.bar(x + (k - 0.5 * (len(gs) - 1)) * 2.4, np.nan_to_num(p['frac_sig']), width=2.4, color=C_GROUP[g])
        ax_e.axhline(1, color='k', ls='--', lw=0.7)
        ax_e.set_ylim(0, max(2.5, ax_e.get_ylim()[1]))
        ax_f.set_ylim(0, 1)
        ax_f.set_xlabel(AP_LABEL, fontsize=8)
        if j == 0:
            ax_e.set_ylabel('tuning /\nown chance level', fontsize=8)
            ax_f.set_ylabel('fraction of worms\nbeyond chance', fontsize=8)
            ax_e.legend(fontsize=6)
    fig.colorbar(im, ax=axs[:len(gs), :], pad=0.01, shrink=0.7, label=f'{BH.BEH_LABEL.get(col, col)}\n{maps[(gs[0], stages[0])][1]}')
    fig.suptitle(f'{BH.BEH_LABEL.get(col, col)} by the phase of each A-P position (x = phase of that position\'s slow cycle)',
                 fontsize=10)
    return _save(fig, f'beh_phase_maps_{col}', cfg)


def fig_phase_worms(Bh: dict, col: str = 'velocity', stage: str = 'raw', which: str = 'main', ncol: int = 6):
    """The map of ``fig_phase_maps``, one panel per worm (own colour scale). A black bar on the right edge marks the
    positions beyond that worm's map-wide chance level; '*' in the title = at least one such position."""
    cfg = Bh['cfg']
    plt = _plt(cfg)
    rs = BH.group(Bh, which)
    if not rs:
        return _empty(plt, f'no {G_LABEL[which]}')
    x = Bh['x']
    ncol = max(1, min(ncol, len(rs)))
    nr = int(np.ceil(len(rs) / ncol))
    fig, axs = plt.subplots(nr, ncol, figsize=(cfg.style.width, 2.5 * nr + 0.6), squeeze=False, sharex=True, sharey=True,
                            constrained_layout=True)
    for ax in axs.ravel()[len(rs):]:
        ax.set_axis_off()
    for ax, r in zip(axs.ravel(), rs):
        tu = BH.tuning(r, stage, col)
        M = tu['mean'] - _q(np.nanmean, tu['mean'], axis=1)[:, None]
        v = _lim(M)
        _map(ax, M, tu['phase'], x, cfg.style.cmap_div, -v, v)
        sig = np.nan_to_num(tu['sig']).astype(bool)
        for xi in x[sig]:
            ax.plot([0.96, 1.0], [xi, xi], transform=ax.get_yaxis_transform(), color='k', lw=2.5, clip_on=False)
        ax.set_title(f"{r['worm']}{' *' if sig.any() else ''}  ±{v:.2g}", fontsize=8)
        _phase_axis(ax)
        ax.tick_params(axis='x', labelrotation=60)
    fig.supylabel(AP_LABEL, fontsize=9)
    fig.suptitle(f"{BH.BEH_LABEL.get(col, col)} by each position's own phase, {G_LABEL[which]}, stage: "
                 f"{BH.STAGE_LABEL[stage].replace(chr(10), ' ')}", fontsize=10)
    return _save(fig, f'beh_phase_worms_{col}_{stage}_{which}', cfg)


def fig_phase_kymo(Bh: dict, stages=BH.STAGES):
    """The signal of each A-P position in bins of the WHOLE-HEAD phase (one clock), pooled. Dots: the phase at which
    each position is highest (median across worms; only positions with a clear swing in half of the worms)."""
    cfg = Bh['cfg']
    plt = _plt(cfg)
    stages = _stages(stages)
    gs = _groups(Bh)
    if not gs:
        return _empty(plt, 'no worm')
    x = Bh['x']
    fig, axs = plt.subplots(len(gs), len(stages), figsize=(4.4 * len(stages) + 0.6, 3.3 * len(gs) + 0.8), squeeze=False,
                            constrained_layout=True)
    for i, g in enumerate(gs):
        for j, s in enumerate(stages):
            ax = axs[i, j]
            p = BH.pool_phase_kymo(Bh, g, s)
            v = _lim(p['map'])
            im = _map(ax, p['map'], p['phase'], x, cfg.style.cmap_div, -v, v)
            fig.colorbar(im, ax=ax, pad=0.01)
            z = np.exp(-1j * 2 * np.pi * p['ahead_s'] / np.array([r['period_s'] for r in BH.group(Bh, g)])[:, None])
            zb = _q(np.nanmean, z, axis=0)
            ok = (np.abs(zb) > 0.5) & (np.isfinite(z).sum(0) >= cfg.beh.min_worms)
            ax.plot(np.angle(zb)[ok], x[ok], 'o', color='k', ms=3, mec='w', mew=0.4)
            _phase_axis(ax)
            ax.set_title(f"{BH.STAGE_LABEL[s]}\n{_glabel(Bh, g)}" if i == 0 else _glabel(Bh, g), fontsize=8,
                         color=C_STAGE[s] if i == 0 else 'k')
            if j == 0:
                ax.set_ylabel(AP_LABEL.replace(' (', '\n('), fontsize=8)
    fig.suptitle('Signal of each A-P position on ONE clock (x = phase of the whole-head slow cycle); colour = signal '
                 '− its mean, own scale per panel', fontsize=10)
    return _save(fig, 'beh_phase_kymo', cfg)


# ----------------------------------------------------------------------------- delays / encoding / events
def _stage_group_maps(Bh, pool, stages, title, xlabel, name, zero_line=True, same_scale=True):
    cfg = Bh['cfg']
    plt = _plt(cfg)
    stages = _stages(stages)
    gs = _groups(Bh)
    if not gs:
        return _empty(plt, 'no worm')
    x = Bh['x']
    P = {(g, s): pool(g, s) for g in gs for s in stages}
    v_all = max(_lim(p['map'], 99.5) for p in P.values())
    fig, axs = plt.subplots(len(gs), len(stages), figsize=(4.4 * len(stages) + 0.8, 3.3 * len(gs) + 0.8), squeeze=False,
                            constrained_layout=True)
    for i, g in enumerate(gs):
        for j, s in enumerate(stages):
            ax, p = axs[i, j], P[(g, s)]
            v = v_all if same_scale else _lim(p['map'], 99.5)
            M = p['map'] if p['map'].shape[0] == len(x) else p['map'].T
            sig = p['sig'] if p['sig'].shape[0] == len(x) else p['sig'].T
            im = _map(ax, M, p['lags'], x, cfg.style.cmap_div, -v, v)
            _contour(ax, sig, p['lags'], x)
            if zero_line:
                ax.axvline(0, color='k', lw=0.6, ls='--')
            if not same_scale:
                fig.colorbar(im, ax=ax, pad=0.01)
            n_sig = int(np.nansum(sig))
            ax.set_title((f"{BH.STAGE_LABEL[s]}\n" if i == 0 else '') + f"{_glabel(Bh, g)}; "
                         f"{'outlined: differs from 0 across worms' if n_sig else 'nothing differs from 0 across worms'}",
                         fontsize=8, color=C_STAGE[s] if i == 0 else 'k')
            if j == 0:
                ax.set_ylabel(AP_LABEL.replace(' (', '\n('), fontsize=8)
            if i == len(gs) - 1:
                ax.set_xlabel(xlabel, fontsize=8)
    if same_scale:
        fig.colorbar(im, ax=axs, pad=0.01, shrink=0.7)
    fig.suptitle(title, fontsize=10)
    return _save(fig, name, cfg)


def fig_xcorr(Bh: dict, col: str = 'velocity', stages=BH.STAGES):
    """Correlation of the behaviour with the signal of each position at every delay, pooled (mean across worms).
    Right of the dashed line the signal comes AFTER the behaviour. Outlined = differs from 0 across worms
    (sign-flip test, corrected over the whole map)."""
    return _stage_group_maps(Bh, lambda g, s: BH.pool_xcorr(Bh, g, s, col), stages,
                             f'Correlation of {BH.BEH_LABEL.get(col, col)} with the signal, by delay (colour = r)',
                             'delay (s): signal after behaviour →', f'beh_xcorr_{col}')


def fig_rev_triggered(Bh: dict, stages=('raw', 'lag')):
    """The signal around reversal starts (each event minus its mean before the start), pooled across worms."""
    cfg = Bh['cfg']
    return _stage_group_maps(Bh, lambda g, s: BH.pool_triggered(Bh, g, s), stages,
                             f'Signal around reversal starts (minus its mean {cfg.beh.trig_base_s[0]:g} to '
                             f'{cfg.beh.trig_base_s[1]:g} s before); own colour scale per panel',
                             'time from the reversal start (s)', 'beh_rev_triggered', same_scale=False)


def fig_encode(Bh: dict, cols=None):
    """Held-out R2 of each position from behaviour alone, from the delayed common component alone, and what
    behaviour adds beyond it (``unique``). Thin = one worm, thick = median. Last panel: number of worms in which
    ``unique`` beats that worm's map-wide chance level (behaviour shifted in time)."""
    cfg = Bh['cfg']
    plt = _plt(cfg)
    gs = _groups(Bh)
    if not gs:
        return _empty(plt, 'no worm')
    x = Bh['x']
    E = {g: BH.pool_encode(Bh, g, cols) for g in gs}
    cols = tuple(cols or cfg.beh.cols)
    panels = [('r2_beh', f"from behaviour alone\n({', '.join(cols)})"), ('r2_m', 'from the common component\n(delays allowed)'),
              ('unique', 'what behaviour adds beyond\nthe common component')]
    fig, axs = plt.subplots(1, 4, figsize=(cfg.style.width, 3.6), constrained_layout=True)
    for ax, (k, lab) in zip(axs, panels):
        for g in gs:
            _lines(ax, x, E[g][k], C_GROUP[g], _glabel(Bh, g))
            if k == 'unique':
                ax.plot(x, _q(np.nanmedian, E[g]['null95'], axis=0), color=C_GROUP[g], ls='--', lw=1,
                        label='chance level (median of the worms\' 95 % levels)' if g == gs[0] else None)
                sig = np.nan_to_num(E[g]['test']['sig']).astype(bool)
                ax.plot(x[sig], np.full(sig.sum(), ax.get_ylim()[1]), 'v', color=C_GROUP[g], ms=5)
        ax.axhline(0, color='0.6', lw=0.5)
        ax.set_title(lab, fontsize=8)
        ax.set_xlabel(AP_LABEL, fontsize=8)
        ax.set_ylabel('held-out R²', fontsize=8)
    axs[0].set_ylim(-0.2, 1.0)
    axs[1].set_ylim(-0.2, 1.0)
    lo, hi = axs[2].get_ylim()
    axs[2].set_ylim(max(lo, -0.3), min(max(hi, 0.3), 1.0))
    axs[2].legend(fontsize=6)
    for k, g in enumerate(gs):
        axs[3].bar(x + (k - 0.5 * (len(gs) - 1)) * 2.4, E[g]['sig'].sum(0), width=2.4, color=C_GROUP[g],
                   label=_glabel(Bh, g))
    axs[3].set_ylim(0, max(len(BH.group(Bh, g)) for g in gs))
    axs[3].set_title('worms in which behaviour adds\nsomething beyond chance', fontsize=8)
    axs[3].set_xlabel(AP_LABEL, fontsize=8)
    axs[3].set_ylabel('number of worms', fontsize=8)
    axs[3].legend(fontsize=6)
    fig.suptitle('Predicting each A-P position on held-out time', fontsize=10)
    return _save(fig, 'beh_encode', cfg)
