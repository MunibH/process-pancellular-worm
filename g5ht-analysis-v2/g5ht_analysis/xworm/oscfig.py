"""Figures of the slow-cycle section of notebook 26 (``osc``). Each takes the bundle ``U`` of ``osc.units`` (A-P
positions or landmark regions) and returns the figure.

    fig_osc_example(U, worm)      one worm: signal, slow band, phase and envelope of every place over time
    fig_osc_traces(U, worm)       one worm: the slow band of every place as a line, peaks marked
    fig_osc_spectra(U)            where the variance sits (periods), per place and per worm
    fig_osc_profiles(U)           per place: size, cycle length, regularity, share in the slow band, locking to the head
    fig_osc_matrices(U)           place x place: locking, delay, correlation, cross-correlation delay, envelope
    fig_osc_delays(U)             every place against the whole head: correlation at every delay, and who is first
    fig_osc_distance(U)           locking / correlation / delay against the distance between two places
    fig_osc_worms(U, key)         one place x place matrix per worm

Colours: sensor worms green, controls purple. Delay maps: red = the row place is earlier, blue = later.
"""
from __future__ import annotations

import numpy as np

from . import behavior as BH
from . import osc as OS
from .behfig import C_GROUP, G_LABEL, _empty, _lim, _plt, _q, _save

PAIR_LABEL = {'plv': 'phase locking (0–1)', 'lag_s': 'delay from the phase (s)\nred = row place earlier',
              'r_raw': 'correlation, signal as recorded', 'r_band': 'correlation, slow band',
              'r_env': 'correlation of the envelopes\n(do the cycles grow and shrink together)',
              'xc_peak': 'largest cross-correlation', 'xc_lag': 'delay of the largest cross-correlation (s)\n'
              'red = row place earlier'}
SIGNED = ('lag_s', 'xc_lag')


def _groups(U) -> list:
    return [g for g in ('main', 'ctrl') if OS.group(U, g)]


def _glabel(U, g) -> str:
    return f'{G_LABEL[g]} (n = {len(OS.group(U, g))})'


def _coords(U) -> tuple:
    """(positions along the axis, axis label): um for A-P positions, 0..n-1 for regions (labelled by their points)."""
    if U['kind'] == 'pos':
        return np.asarray(U['x'], float), OS.KIND_LABEL['pos']
    return np.arange(len(U['labels']), dtype=float), 'region (between reference points; anterior first)'


def _ticks(ax, U, axis='x', every=None):
    if U['kind'] == 'pos':
        return
    n = len(U['labels'])
    idx = np.arange(0, n, every or 1)
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(idx)
    (ax.set_xticklabels if axis == 'x' else ax.set_yticklabels)([U['labels'][i] for i in idx], fontsize=7,
                                                                 rotation=45 if axis == 'x' else 0)


def _extent(tv, c):
    dx = np.median(np.diff(tv)) if len(tv) > 1 else 1.0
    dc = np.median(np.diff(c)) if len(c) > 1 else 1.0
    return (tv[0] - dx / 2, tv[-1] + dx / 2, c[-1] + dc / 2, c[0] - dc / 2)


def _name(U) -> str:
    return 'A-P positions' if U['kind'] == 'pos' else 'landmark regions'


def _lines(ax, x, W, color, label=None):
    for w in W:
        ax.plot(x, w, color=color, lw=0.5, alpha=0.35)
    if len(W):
        ax.plot(x, _q(np.nanmedian, np.asarray(W, float), axis=0), color=color, lw=2.2, label=label,
                marker='o' if len(x) <= 12 else None, ms=3)


# ----------------------------------------------------------------------------- one worm
def fig_osc_example(U: dict, worm: str):
    """One worm, every place over time. Top to bottom: the signal minus its mean; its slow band; the phase of the
    slow band (a peak that slants across places = the places peak one after the other); the envelope (how large the
    cycle is at that moment); the whole-head slow band with its peaks."""
    cfg = U['cfg']
    plt = _plt(cfg)
    u = OS.rec_of(U, worm)
    c, lab = _coords(U)
    t = u['t']
    fig, axs = plt.subplots(5, 1, figsize=(cfg.style.width, 11.0), sharex=True, constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[1.5, 1.5, 1.5, 1.5, 0.9]))
    ext = _extent(t, c)
    v = _lim(u['X'])
    vb = _lim(u['bp'])
    rows = [(u['X'], cfg.style.cmap_div, -v, v, 'signal − its mean'),
            (u['bp'], cfg.style.cmap_div, -vb, vb, f'slow band\n({cfg.beh.band_s[0]:g}–{cfg.beh.band_s[1]:g} s)'),
            (u['ph'], 'twilight_shifted', -np.pi, np.pi, 'phase of the slow band'),
            (u['amp'], 'magma', 0, _lim(u['amp']), 'envelope (half of\npeak-to-trough)')]
    for ax, (M, cm, lo, hi, cl) in zip(axs, rows):
        im = ax.imshow(M.T, aspect='auto', cmap=cm, vmin=lo, vmax=hi, extent=ext, interpolation='nearest')
        cb = fig.colorbar(im, ax=ax, pad=0.01, label=cl)
        if cm == 'twilight_shifted':
            cb.set_ticks(BH.PHASE_TICKS[0])
            cb.set_ticklabels(BH.PHASE_TICKS[1])
        ax.set_ylabel(lab.replace(' (', '\n('), fontsize=8)
        _ticks(ax, U, 'y')
    axs[4].plot(t, u['g_bp'], color=C_GROUP['ctrl' if u['ctrl'] else 'main'], lw=1.5)
    for pk in OS.peak_times(u['g_ph'], t):
        for p in pk:
            axs[4].axvline(p, color='0.4', lw=0.6, ls=':')
    axs[4].axhline(0, color='0.7', lw=0.5)
    axs[4].set_ylabel('whole head,\nslow band')
    axs[4].set_xlabel(f"time from the {u['clock']} (s); dotted = peaks of the whole-head cycle")
    fig.suptitle(f'{worm}: the slow cycles of every place ({_name(U)})', fontsize=10)
    return _save(fig, f'osc_example_{U["kind"]}_{worm}', cfg)


def fig_osc_traces(U: dict, worm: str, every: int | None = None):
    """One worm: the slow band of every place as a line (anterior at the top, each shifted down), the detrended
    signal behind it in grey, and a dot on every peak. Dots that line up vertically = the places peak together;
    a slanted row of dots = one after the other."""
    cfg = U['cfg']
    plt = _plt(cfg)
    u = OS.rec_of(U, worm)
    n = len(U['labels'])
    every = every or (1 if n <= 12 else 2)
    idx = [j for j in range(0, n, every) if np.isfinite(u['bp'][:, j]).any()]
    if not idx:
        return _empty(plt, f'{worm}: no place with data')
    Y = OS.detrend(u['X'])
    step = 2.5 * float(_q(np.nanmedian, _q(np.nanstd, u['bp'][:, idx], axis=0)))
    fig, ax = plt.subplots(figsize=(cfg.style.width, 0.42 * len(idx) + 2.2), constrained_layout=True)
    cmap = plt.get_cmap('viridis')
    for k, j in enumerate(idx):
        col = cmap(0.05 + 0.85 * k / max(1, len(idx) - 1))
        off = -k * step
        ax.plot(u['t'], Y[:, j] + off, color='0.75', lw=0.6)
        ax.plot(u['t'], u['bp'][:, j] + off, color=col, lw=1.4)
        for pk in OS.peak_times(u['ph'][:, j], u['t']):
            ii = np.searchsorted(u['t'], pk)
            ii = ii[ii < len(u['t'])]
            ax.plot(u['t'][ii], u['bp'][ii, j] + off, 'o', color='k', ms=3)
    ax.set_yticks([-k * step for k in range(len(idx))])
    ax.set_yticklabels([U['labels'][j] + (' µm' if U['kind'] == 'pos' else '') for j in idx], fontsize=7)
    ax.set_ylabel('place (anterior at the top)')
    ax.set_xlabel(f"time from the {u['clock']} (s)")
    ax.set_title(f'{worm}: slow band of every place (colour), detrended signal (grey), peaks (dots); '
                 f'lines are {step:.2g} signal units apart', fontsize=9, loc='left')
    return _save(fig, f'osc_traces_{U["kind"]}_{worm}', cfg)


# ----------------------------------------------------------------------------- across worms
def fig_osc_spectra(U: dict):
    """Where the variance of the detrended signal sits. Left panels: mean across worms, place x period (each
    place's spectrum sums to 1). Right: the spectrum averaged over places, one thin line per worm, thick = mean.
    Shaded / dashed = the slow band used for the phase. A rhythm would be a narrow peak at the same period in
    every worm; a drift is a slope that keeps rising to the right."""
    cfg = U['cfg']
    plt = _plt(cfg)
    gs = _groups(U)
    if not gs:
        return _empty(plt, 'no worm')
    c, lab = _coords(U)
    band = sorted(cfg.beh.band_s)
    fig, axs = plt.subplots(1, len(gs) + 1, figsize=(cfg.style.width, 4.0), constrained_layout=True)
    P = {g: OS.pool_measures(U, g) for g in gs}
    per = P[gs[0]]['periods']
    vmax = max(float(_q(np.nanpercentile, _q(np.nanmean, P[g]['spec'], axis=0), q=99)) for g in gs)
    for ax, g in zip(axs, gs):
        M = _q(np.nanmean, P[g]['spec'], axis=0)
        im = ax.imshow(M, aspect='auto', cmap='magma', vmin=0, vmax=vmax, interpolation='nearest',
                       extent=(0, len(per), c[-1] + (c[-1] - c[-2]) / 2 if len(c) > 1 else 1,
                               c[0] - (c[1] - c[0]) / 2 if len(c) > 1 else 0))
        tk = [20, 40, 80, 150, 250, 400]
        tk = [p for p in tk if per[0] <= p <= per[-1]]
        ax.set_xticks([np.interp(np.log(p), np.log(per), np.arange(len(per)) + 0.5) for p in tk])
        ax.set_xticklabels([f'{p:g}' for p in tk])
        for b in band:
            ax.axvline(np.interp(np.log(b), np.log(per), np.arange(len(per)) + 0.5), color='w', lw=0.8, ls='--')
        ax.set_xlabel('period (s)')
        ax.set_ylabel(lab, fontsize=8)
        _ticks(ax, U, 'y')
        ax.set_title(_glabel(U, g), fontsize=9)
        fig.colorbar(im, ax=ax, pad=0.01, label='share of the variance')
    ax = axs[-1]
    for g in gs:
        W = _q(np.nanmean, P[g]['spec'], axis=1)
        for w in W:
            ax.plot(per, w, color=C_GROUP[g], lw=0.5, alpha=0.4)
        ax.plot(per, _q(np.nanmean, W, axis=0), color=C_GROUP[g], lw=2.2, label=_glabel(U, g))
    ax.axvspan(*band, color='0.9', zorder=0)
    ax.set_xscale('log')
    ax.set_xticks([20, 40, 80, 150, 250, 400])
    ax.set_xticklabels(['20', '40', '80', '150', '250', '400'])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(per[0], per[-1])
    ax.set_xlabel('period (s)')
    ax.set_ylabel('share of the variance (mean over places)')
    ax.legend(fontsize=7)
    ax.set_title('one line per worm', fontsize=9)
    fig.suptitle(f'Spectrum of the detrended signal, {_name(U)}', fontsize=10)
    return _save(fig, f'osc_spectra_{U["kind"]}', cfg)


def fig_osc_profiles(U: dict):
    """Per place (thin = one worm, thick = median across worms; green = sensor, purple = controls).

    Top: size of the slow cycle (median envelope; peak-to-trough = 2 x this), the same divided by the whole-head
    value, the cycle length three ways, the spread of the peak-to-peak times. Bottom: share of the variance in the
    slow band and rhythmicity, each with the median of the worm's own random-drift signals (dashed) and the
    fraction of worms beyond their chance level (bars, right axis); locking to the whole-head cycle."""
    cfg = U['cfg']
    plt = _plt(cfg)
    gs = _groups(U)
    if not gs:
        return _empty(plt, 'no worm')
    c, lab = _coords(U)
    P = {g: OS.pool_measures(U, g) for g in gs}
    fig, axs = plt.subplots(2, 4, figsize=(cfg.style.width, 7.0), constrained_layout=True)
    simple = [(axs[0, 0], 'amp', 'size of the slow cycle\n(median envelope, signal units)', None),
              (axs[0, 1], 'rel_amp', 'size relative to the whole-head cycle', None),
              (axs[0, 3], 'cyc_cv', 'spread of the peak-to-peak times\n(s.d. / mean; 0 = a perfect clock)', (0, 1)),
              (axs[1, 2], 'lock', 'locking to the whole-head cycle (0–1)', (0, 1.02))]
    for ax, k, title, lim in simple:
        for g in gs:
            _lines(ax, c, P[g][k], C_GROUP[g], _glabel(U, g))
        if k == 'rel_amp':
            ax.axhline(1, color='0.6', lw=0.5)
            ax.set_ylim(0, min(ax.get_ylim()[1], 5))
        if lim:
            ax.set_ylim(*lim)
        ax.set_title(title, fontsize=8)
    axs[0, 0].legend(fontsize=7)
    ax = axs[0, 2]
    for k, ls, nm in (('period_s', '-', 'from the phase'), ('acf_period_s', '--', 'from the autocorrelation'),
                      ('peak_period_s', ':', 'largest in the spectrum')):
        for g in gs:
            ax.plot(c, _q(np.nanmedian, P[g][k], axis=0), color=C_GROUP[g], ls=ls, lw=1.8,
                    label=nm if g == gs[0] else None)
    ax.set_title('cycle length (s), median across worms,\nthree ways of measuring it', fontsize=8)
    ax.legend(fontsize=6)
    ax.set_ylim(0, None)
    for ax, k, title in ((axs[1, 0], 'band', 'share of the variance in the slow band'),
                         (axs[1, 1], 'rhythm', 'rhythmicity: how well one cycle predicts\nthe next (0–1)')):
        key = 'band_share' if k == 'band' else 'rhythm'
        for g in gs:
            _lines(ax, c, np.clip(P[g][key], None, 1.5), C_GROUP[g])
            ax.plot(c, _q(np.nanmedian, P[g][f'null_{k}'], axis=0), color=C_GROUP[g], ls='--', lw=1.2)
        ax.set_ylim(0, 1.1)
        ax.set_title(title + '\nsolid = data, dashed = random drift', fontsize=8)
    ax = axs[1, 3]
    wd = (np.median(np.diff(c)) if len(c) > 1 else 1.0) * 0.4
    for i, g in enumerate(gs):
        for j, (k, a) in enumerate((('band', 0.9), ('rhythm', 0.4))):
            ax.bar(c + (i - 0.5) * wd, P[g][f'frac_{k}'], width=wd, color=C_GROUP[g], alpha=a,
                   label=f"{G_LABEL[g]}: {'slow-band share' if k == 'band' else 'rhythmicity'}")
    ax.axhline(0.05, color='0.4', lw=0.6, ls=':')
    ax.set_ylim(0, 1)
    ax.set_title('fraction of worms beyond their own\nrandom-drift level (dotted = expected by chance)', fontsize=8)
    ax.legend(fontsize=6)
    for ax in axs.ravel():
        ax.set_xlabel(lab, fontsize=8)
        _ticks(ax, U, 'x')
    fig.suptitle(f'The slow cycle of every place, {_name(U)} (thin = one worm, thick = median)', fontsize=10)
    return _save(fig, f'osc_profiles_{U["kind"]}', cfg)


def _matrix(ax, M, U, key, vmax=None):
    n = len(U['labels'])
    if key in SIGNED:
        v = vmax or _lim(M)
        im = ax.imshow(M, cmap=U['cfg'].style.cmap_div, vmin=-v, vmax=v, interpolation='nearest')
    else:
        im = ax.imshow(M, cmap='viridis', vmin=min(0.0, float(_q(np.nanmin, M)) if np.isfinite(M).any() else 0.0),
                       vmax=1, interpolation='nearest')
    if U['kind'] == 'pos':
        idx = np.arange(0, n, 4)
        ax.set_xticks(idx)
        ax.set_yticks(idx)
        ax.set_xticklabels([U['labels'][i] for i in idx], fontsize=6)
        ax.set_yticklabels([U['labels'][i] for i in idx], fontsize=6)
    else:
        _ticks(ax, U, 'x')
        _ticks(ax, U, 'y')
    return im


def fig_osc_matrices(U: dict, keys=('plv', 'lag_s', 'r_band', 'xc_lag', 'r_env')):
    """Place x place, mean across worms (one row of panels per group). Both axes run anterior (top / left) to
    posterior. Delay panels: red = the ROW place is earlier than the column place; black dots = the delay differs
    from 0 across worms (sign-flip test, corrected over the whole matrix)."""
    cfg = U['cfg']
    plt = _plt(cfg)
    gs = _groups(U)
    if not gs:
        return _empty(plt, 'no worm')
    P = {g: OS.pool_pairs(U, g) for g in gs}
    vl = {k: max(_lim(P[g]['mean'][k]) for g in gs[:1]) for k in keys if k in SIGNED}
    fig, axs = plt.subplots(len(gs), len(keys), figsize=(3.1 * len(keys) + 0.6, 3.2 * len(gs) + 0.5), squeeze=False,
                            constrained_layout=True)
    for i, g in enumerate(gs):
        for j, k in enumerate(keys):
            ax = axs[i, j]
            im = _matrix(ax, P[g]['mean'][k], U, k, vl.get(k))
            fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
            if k in SIGNED:
                sig = P[g]['lag_test' if k == 'lag_s' else 'xc_test']['sig']
                yy, xx = np.nonzero(np.asarray(sig, bool))
                ax.plot(xx, yy, '.', color='k', ms=2.5 if U['kind'] == 'pos' else 5)
            if i == 0:
                ax.set_title(PAIR_LABEL[k], fontsize=8)
            if j == 0:
                ax.set_ylabel(_glabel(U, g) + '\n' + ('µm' if U['kind'] == 'pos' else 'region'), fontsize=8)
    fig.suptitle(f'How the slow cycles of two places relate, {_name(U)} (mean across worms)', fontsize=10)
    return _save(fig, f'osc_matrices_{U["kind"]}', cfg)


def fig_osc_worms(U: dict, key: str = 'plv', which: str = 'main'):
    """One place x place matrix per worm (``key`` among ``osc.PAIRS``)."""
    cfg = U['cfg']
    plt = _plt(cfg)
    rs = OS.group(U, which)
    if not rs:
        return _empty(plt, 'no worm')
    P = OS.pool_pairs(U, which)
    nc = min(6, len(rs))
    nr = int(np.ceil(len(rs) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.5 * nc + 0.6, 2.6 * nr + 0.5), squeeze=False, constrained_layout=True)
    v = _lim(P[key]) if key in SIGNED else None
    im = None
    for ax in axs.ravel()[len(rs):]:
        ax.set_axis_off()
    for ax, r, M in zip(axs.ravel(), rs, P[key]):
        im = _matrix(ax, M, U, key, v)
        ax.set_title(r['worm'] + (' *' if r.get('flag') else ''), fontsize=8)
    fig.colorbar(im, ax=axs, pad=0.01, shrink=0.7, label=PAIR_LABEL[key].replace('\n', ', '))
    fig.suptitle(f'{PAIR_LABEL[key].splitlines()[0]}, one worm per panel ({G_LABEL[which]}, {_name(U)})', fontsize=10)
    return _save(fig, f'osc_worms_{U["kind"]}_{key}_{which}', cfg)


def fig_osc_delays(U: dict):
    """Every place against the whole head. Left panels: correlation of the place's slow band with the whole-head
    slow band at every delay (mean across worms); the black line joins the largest value of each place. A bright
    ridge that bends = the places follow the same time course at different delays. Right: when each place is in
    its cycle relative to the whole head (+ = earlier), from the phase (solid) and from the largest cross-
    correlation (dashed); thin = one worm (phase)."""
    cfg = U['cfg']
    plt = _plt(cfg)
    gs = _groups(U)
    if not gs:
        return _empty(plt, 'no worm')
    c, lab = _coords(U)
    fig, axs = plt.subplots(1, len(gs) + 1, figsize=(cfg.style.width, 4.2), constrained_layout=True)
    for ax, g in zip(axs, gs):
        P = OS.pool_pairs(U, g)
        lags = P['xc_lags_s']
        H = P['xc_head']
        dc = (c[1] - c[0]) if len(c) > 1 else 1.0
        im = ax.imshow(H.T, aspect='auto', cmap=cfg.style.cmap_div, vmin=-1, vmax=1, interpolation='nearest',
                       extent=(lags[0], lags[-1], c[-1] + dc / 2, c[0] - dc / 2))
        ok = np.isfinite(H).all(0)
        pk = np.where(ok, lags[np.argmax(np.where(np.isfinite(H), H, -np.inf), axis=0)], np.nan)
        ax.plot(pk, c, color='k', lw=1.2)
        ax.axvline(0, color='0.3', lw=0.5, ls=':')
        ax.set_xlabel('delay of the place against the whole head (s)\n(right = the place is later)', fontsize=8)
        ax.set_ylabel(lab, fontsize=8)
        _ticks(ax, U, 'y')
        ax.set_title(_glabel(U, g), fontsize=9)
        fig.colorbar(im, ax=ax, pad=0.01, label='correlation')
    ax = axs[-1]
    for g in gs:
        M = OS.pool_measures(U, g)
        _lines(ax, c, M['lead_s'], C_GROUP[g], _glabel(U, g) + ', phase')
        ax.plot(c, -_q(np.nanmedian, OS.head_delay(U, g), axis=0), color=C_GROUP[g], ls='--', lw=1.5,
                label='cross-correlation')
    ax.axhline(0, color='0.6', lw=0.5)
    ax.set_ylim(-30, 30)
    ax.set_xlabel(lab, fontsize=8)
    _ticks(ax, U, 'x')
    ax.set_ylabel('lead against the whole head (s; + = earlier)')
    ax.legend(fontsize=6)
    fig.suptitle(f'Which place is first, {_name(U)}', fontsize=10)
    return _save(fig, f'osc_delays_{U["kind"]}', cfg)


def fig_osc_distance(U: dict, keys=('plv', 'r_band', 'r_env', 'lag_s')):
    """Each pair measure against the distance between the two places (centre to centre, um on worm001): thin = one
    worm, thick = median. For the delay the size is shown (how many seconds apart, whichever is first)."""
    cfg = U['cfg']
    plt = _plt(cfg)
    gs = _groups(U)
    if not gs:
        return _empty(plt, 'no worm')
    fig, axs = plt.subplots(1, len(keys), figsize=(cfg.style.width, 3.4), constrained_layout=True)
    for ax, k in zip(np.atleast_1d(axs), keys):
        for g in gs:
            d = OS.distance(U, g, k)
            _lines(ax, d['d_um'], d['per_worm'], C_GROUP[g], _glabel(U, g))
        if k not in SIGNED:
            ax.axhline(0, color='0.6', lw=0.5)
            ax.set_ylim(-0.5, 1.02)
        ax.set_title(PAIR_LABEL[k].splitlines()[0] + (' (size)' if k in SIGNED else ''), fontsize=8)
        ax.set_xlabel('distance between the two places (µm)', fontsize=8)
    np.atleast_1d(axs)[0].legend(fontsize=7)
    fig.suptitle(f'Do places that are further apart agree less? ({_name(U)})', fontsize=10)
    return _save(fig, f'osc_distance_{U["kind"]}', cfg)


# ----------------------------------------------------------------------------- single cycles (section 15)
C_FIRST, C_LATER = '#d95f02', '0.45'
CYC_LABEL = {'amp': 'size of the rise (trough to peak, signal units)', 'duration_s': 'duration (trough to trough, s)',
             'freq_mhz': 'frequency (1000 / duration, mHz)', 'rise_s': 'time from trough to peak (s)',
             'fall_s': 'time from peak to next trough (s)', 'fall': 'size of the fall (peak to next trough)'}


def fig_cycle_traces(C: dict):
    """One panel per worm: the trace (grey), the smoothed trace used to find the cycles (black), peaks (dots) and
    troughs (triangles). Orange = the first cycle after the encounter (dashed line = encounter). Check here that
    the cycles were found where you would mark them by eye."""
    cfg = C['cfg']
    plt = _plt(cfg)
    tb, names = C['table'], list(C['traces'])
    if not names:
        return _empty(plt, 'no worm')
    nc = min(4, len(names))
    nr = int(np.ceil(len(names) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, 2.1 * nr + 0.6), squeeze=False, constrained_layout=True)
    for ax in axs.ravel()[len(names):]:
        ax.set_axis_off()
    for ax, w in zip(axs.ravel(), names):
        t, y, ys = C['traces'][w]
        ax.plot(t, y, color='0.75', lw=0.6)
        ax.plot(t, ys, color='k', lw=1.0)
        g = tb[tb['worm'] == w]
        for _, c in g.iterrows():
            col = C_FIRST if c['first'] else C_LATER
            if c['first'] and np.isfinite(c['t_end']):
                ax.axvspan(c['t_start'], c['t_end'], color=C_FIRST, alpha=0.15, lw=0)
            ax.plot(c['t_peak'], c['y_peak'], 'o', color=col, ms=4)
            ax.plot(c['t_start'], c['y_start'], 'v', color=col, ms=3.5)
        ax.axvline(0, color='0.3', lw=0.6, ls='--')
        ax.set_title(f'{w}: {len(g)} cycles', fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axs[-1]:
        ax.set_xlabel('time from the encounter (s)', fontsize=8)
    fig.suptitle(f"Cycles found in each worm ({'whole head' if C['place'] == 'head' else 'region ' + C['place']}); "
                 'orange = first cycle after the encounter', fontsize=10)
    return _save(fig, f'cycles_traces_{C["place"]}', cfg)


def _paired(ax, C, col):
    fl = OS.first_vs_later(C, col)
    rng = np.random.default_rng(0)
    for i, (k, c) in enumerate((('first', C_FIRST), ('later', C_LATER))):
        v = fl[k].to_numpy()
        ax.bar(i, np.nanmean(v) if len(v) else np.nan, color=c, alpha=0.45, width=0.6)
    for _, r in fl.iterrows():
        j = rng.uniform(-0.06, 0.06)
        ax.plot([0 + j, 1 + j], [r['first'], r['later']], '-o', color='0.2', lw=0.6, ms=3.5)
    n_up = int((fl['first'] > fl['later']).sum())
    p = OS.paired_p(fl['first'] - fl['later'])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['first cycle', 'later cycles\n(median per worm)'], fontsize=8)
    ax.set_ylabel(CYC_LABEL[col], fontsize=8)
    ax.set_title(f'first larger in {n_up} of {len(fl)} worms' + (f', p = {p:.3g}' if np.isfinite(p) else ''), fontsize=8)


def fig_cycles(C: dict, max_k: int = 8):
    """One point per cycle. Orange = the first cycle after the encounter, grey = later cycles.

    Top row: size, duration and frequency of every cycle against its number (thin lines join one worm's cycles;
    black line = median across worms). Bottom row: first cycle against the median of the worm's later cycles, one
    line per worm, bars = mean across worms (title: in how many worms the first is larger, and the Wilcoxon
    signed-rank p); right: size against duration of every cycle."""
    cfg = C['cfg']
    plt = _plt(cfg)
    tb = C['table']
    if not len(tb):
        return _empty(plt, 'no cycle found')
    fig, axs = plt.subplots(2, 3, figsize=(cfg.style.width, 7.4), constrained_layout=True)
    rng = np.random.default_rng(1)
    for ax, col in zip(axs[0], ('amp', 'duration_s', 'freq_mhz')):
        for w, g in tb.groupby('worm', sort=False):
            g = g[g['k'] <= max_k]
            ax.plot(g['k'], g[col], color='0.8', lw=0.6, zorder=1)
            ax.scatter(g['k'] + rng.uniform(-0.12, 0.12, len(g)), g[col], s=18, zorder=2,
                       c=[C_FIRST if f else C_LATER for f in g['first']], edgecolors='none')
        med = tb[tb['k'] <= max_k].groupby('k')[col].agg(['median', 'count'])
        med = med[med['count'] >= 3]
        ax.plot(med.index, med['median'], color='k', lw=1.8, zorder=3)
        ax.set_xlabel('cycle number after the encounter (1 = first)', fontsize=8)
        ax.set_ylabel(CYC_LABEL[col], fontsize=8)
        ax.set_xticks(range(1, max_k + 1))
        ax.set_ylim(0, None)
    _paired(axs[1, 0], C, 'amp')
    _paired(axs[1, 1], C, 'duration_s')
    ax = axs[1, 2]
    for f, c, lab in ((False, C_LATER, 'later cycles'), (True, C_FIRST, 'first cycle')):
        g = tb[tb['first'] == f]
        ax.scatter(g['duration_s'], g['amp'], s=22, color=c, label=lab, edgecolors='none', alpha=0.9)
    ax.set_xlabel(CYC_LABEL['duration_s'], fontsize=8)
    ax.set_ylabel(CYC_LABEL['amp'], fontsize=8)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.legend(fontsize=7)
    n_w = tb['worm'].nunique()
    fig.suptitle(f"Every cycle of every worm ({'whole head' if C['place'] == 'head' else 'region ' + C['place']}): "
                 f'{len(tb)} cycles in {n_w} worms', fontsize=10)
    return _save(fig, f'cycles_{C["place"]}', cfg)
