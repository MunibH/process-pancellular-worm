"""Figures of the decay section of notebook 20 (§13). ``D`` is the dict of ``decay.analyze``; axes, colours and
conventions are those of ``figures`` (A-P in µm from the nose; u_x > 0 = towards the tail, red; falls purple; sink ▼).

    fig_kymos        the whole recording, nothing hidden: S trace, signal, dS/dt, fractional rate, u_x, divergence
    fig_events       every decay aligned to its peak: signal, dS/dt, fractional rate, u_x, divergence
    fig_average      the decays averaged, how well they agree, and each decay against the average of the others
    fig_frames       mean frames over the decays (all, early … late): signal, dS/dt, decay rate, flow, divergence
    fig_where_when   timeline, and per decay × A-P: signal lost, decay rate, when each position peaks
    fig_rates        decay rate along A-P: fits, half-times, the instantaneous estimate, the 2-D map, checks
    fig_rate_flow    decay rate against flow speed and convergence (along A-P, per bin, per frame, per decay)
    fig_rate_sink    decay rate and signal relative to the sink; the sink of the no-transport models
    fig_readings     flow during decays against what decay in place predicts; where each reading puts the uptake
    fig_truth        the two readings on simulations with a known loss rate and velocity
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..common.style import STATE_COLORS
from . import decay as DK
from . import release as RL
from .config import Config
from .figures import CM, MODEL_COLORS, _ap, _image, _quiver, _save, _space, _ulim, apply_style

READ_COLORS = {'inplace': '#5e3c99', 'transport': '#1b9e77'}
RATE_CMAP = 'viridis'


def _empty(msg='no decays in this recording'):
    fig, ax = plt.subplots(figsize=(6, 1.6))
    ax.text(0.5, 0.5, msg, ha='center', va='center')
    ax.axis('off')
    return fig


def _plim(v, q=98, default=1.0):
    v = np.abs(np.asarray(v, float))
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if v.size and np.percentile(v, q) > 0 else default


def _band(ax, x, prof, color, label=None, lw=2.0, ls='-', alpha=0.22):
    """A profile (value, lo, hi) as a line with its bootstrap band."""
    v = prof[0]
    ax.plot(x, v, color=color, lw=lw, ls=ls, label=label)
    if len(prof) == 3 and np.isfinite(prof[1]).any():
        ax.fill_between(x, prof[1], prof[2], color=color, alpha=alpha, lw=0)


def _crop(axes, B, M=None, pad_um: float = 8.0):
    """Zoom image axes to the bounding box of the finite pixels of M (default: the head mask) plus a margin."""
    m = B['mask'] if M is None else np.isfinite(M)
    if not m.any():
        return
    cols, rows = np.flatnonzero(m.any(0)), np.flatnonzero(m.any(1))
    x, y = B['x_um'], B['y_um']
    for a in np.atleast_1d(axes):
        a.set_xlim(x[cols[0]] - pad_um, x[cols[-1]] + pad_um)
        a.set_ylim(y[rows[-1]] + pad_um, y[rows[0]] - pad_um)


def _zoom_x(ax, x, v, pad_um: float = 20.0):
    ok = np.isfinite(v)
    if ok.any():
        ax.set_xlim(x[ok][0] - pad_um, x[ok][-1] + pad_um)


def _spans(mask):
    """(start, stop) index pairs of the runs of True in a boolean vector (stop inclusive)."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _cmap(name, bad='0.82'):
    """A colour map in which missing values (no flow estimate, signal too dim) are light grey, not white."""
    cm = (plt.get_cmap(name) if isinstance(name, str) else name).copy()
    cm.set_bad(bad)
    return cm


def _landmarks(ax, cfg, axis='x', labels=True):
    """Anatomical reference lines from ``cfg.decay.landmarks_um`` ({name: µm from the nose}) on an A-P axis."""
    for name, v in (cfg.decay.landmarks_um or {}).items():
        (ax.axvline if axis == 'x' else ax.axhline)(v, color='0.25', lw=0.7, ls=(0, (4, 3)), zorder=5)
        if labels and axis == 'x':
            ax.text(v, 1.0, name, transform=ax.get_xaxis_transform(), rotation=90, ha='right', va='top', fontsize=plt.rcParams['font.size'] - 3.5, color='0.25')
        elif labels:
            ax.text(1.0, v, name, transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=plt.rcParams['font.size'] - 3.5, color='0.25')


def _fall_lines(ax, D, cfg, lw=0.7):
    t = D['t']
    for e in D['falls'].itertuples():
        ax.axvline(t[int(e.f0)], color=cfg.style.fall_color, lw=lw, zorder=3)
        ax.axvline(t[int(e.fe)], color=cfg.style.fall_color, lw=lw, ls=':', zorder=3)


def _sinks(ax, D, B, cfg, ms=6):
    Fa, t = D['falls'], D['t']
    if len(Fa):
        ax.plot(0.5 * (t[Fa['f0'].to_numpy(int)] + t[Fa['fw'].to_numpy(int)]), Fa['x_flow'], 'v', color=cfg.style.sink_color, mec='k', mew=0.5,
                ms=ms, zorder=4)


def _default_tlim(B, A, pad=20.0):
    ev = A['EV']['used']
    t = np.asarray(B['t'], float)
    if not len(ev):
        return float(t[0]), float(t[-1])
    return max(float(t[0]), float(ev['t0'].min()) - pad), min(float(t[-1]), float(ev['t1'].max()) + pad)


# ============================================================================= 1. the whole recording
def fig_kymos(B: dict, A: dict, D: dict, cfg: Config, t_lim=None, d_lim: float | None = None, r_lim: float | None = None):
    """All the data on one time axis, nothing hidden. (1) the global signal S; decays shaded purple and named, rises
    faint orange. (2) the signal along A-P. (3) dS/dt (blue = falling). (4) the fractional rate (dS/dt)/(S − b) in
    1/s (blue = decaying; grey where the signal is too dim to divide by). (5) the apparent flow u_x with the sink ▼
    of each decay. (6) the divergence of the flow (blue = converging). Grey in (5, 6) = no flow estimate (the signal
    is below the estimator's gate). Thin purple lines: start (solid) and end (dotted) of each decay.
    ``t_lim`` = (t0, t1) in s zooms; the default is the whole recording."""
    apply_style(cfg)
    K, RK, t, x = A['K'], D['RK'], D['t'], D['x']
    fig = plt.figure(figsize=(cfg.style.width, 1.5 + 5 * cfg.style.row_h))
    gs = fig.add_gridspec(6, 2, width_ratios=[1, 0.012], height_ratios=[0.6, 1, 1, 1, 1, 1], wspace=0.02, hspace=0.3)
    ax = [fig.add_subplot(gs[0, 0])]
    ax += [fig.add_subplot(gs[i, 0], sharex=ax[0]) for i in range(1, 6)]
    cax = [fig.add_subplot(gs[i, 1]) for i in range(1, 6)]
    fig.add_subplot(gs[0, 1]).axis('off')
    S = A['EV']['S']
    ax[0].plot(t, S, color='k', lw=1.1)
    lo, hi = np.nanmin(S), np.nanmax(S)
    for e in A['EV']['used'].itertuples():
        ax[0].axvspan(e.t0, e.t1, color=cfg.style.rise_color if e.kind == 'rise' else cfg.style.fall_color, alpha=0.10 if e.kind == 'rise' else 0.30, lw=0)
    for e in D['falls'].itertuples():
        ax[0].text(0.5 * (t[int(e.f0)] + t[int(e.fe)]), hi + 0.04 * (hi - lo), e.id, ha='center', va='bottom', fontsize=cfg.style.font - 3,
                   color=cfg.style.fall_color, clip_on=True)
    if B.get('enc') is not None:
        ax[0].axvline(0, color='0.4', lw=0.8, ls='--')
    ax[0].set_ylim(lo - 0.05 * (hi - lo), hi + 0.3 * (hi - lo))
    ax[0].set_ylabel('S (SD)')
    ax[0].set_title(f"{B['name']}: global signal; decays shaded purple (rises faint orange)", loc='left', fontsize=cfg.style.font)
    sel = np.asarray(B['ok'], bool) if t_lim is None else (np.asarray(B['ok'], bool) & (t >= t_lim[0]) & (t <= t_lim[1]))
    dl = d_lim or _plim(RK['dSdt'][sel], 99.5)
    rl = r_lim or _plim(RK['rate'][sel], 98, 0.1)
    ul = float(cfg.style.u_lim) if cfg.style.u_lim else _ulim(K['ux'][sel], cfg)
    vl = _plim(K['div'][sel], 98, 0.05)
    rows = ((K['S'], CM['signal'], B['s_lo'], B['s_hi'], 'ΔR/R₀', 'signal along A-P'),
            (RK['dSdt'], CM['div'], -dl, dl, 'dS/dt (ΔR/R₀ per s)\nblue = falling', 'rate of change dS/dt'),
            (RK['rate'], CM['div'], -rl, rl, '(dS/dt)/(S − b) (1/s)\nblue = decaying', 'fractional rate of change (dS/dt) / (S − b)'),
            (K['ux'], CM['fluc'], -ul, ul, 'u_x (µm/s)\n+ = to the tail', 'apparent flow u_x  (▼ sink of each decay; grey = no estimate)'),
            (K['div'], CM['div'], -vl, vl, 'divergence (1/s)\nblue = converging', 'divergence of the apparent flow ∇·u  (grey = no estimate)'))
    for a, c, (M, cmap, v0, v1, lab, title) in zip(ax[1:], cax, rows):
        im = a.imshow(np.ma.masked_invalid(np.asarray(M, float).T), aspect='auto', cmap=_cmap(cmap), vmin=v0, vmax=v1, interpolation='nearest',
                      extent=[t[0], t[-1], x[-1], x[0]])
        _ap(a, x, 'y')
        plt.colorbar(im, cax=c).set_label(lab)
        _fall_lines(a, D, cfg, lw=0.5)
        _landmarks(a, cfg, 'y')
        a.set_title(title, loc='left', fontsize=cfg.style.font)
    _sinks(ax[4], D, B, cfg)
    for a in ax[:-1]:
        plt.setp(a.get_xticklabels(), visible=False)
    ax[-1].set_xlabel('time from the food encounter (s)' if B.get('enc') is not None else 'time (s)')
    ax[0].set_xlim(*(t_lim or (float(t[0]), float(t[-1]))))
    return _save(fig, 'decay_kymos' if t_lim is None else 'decay_kymos_zoom', cfg, B)


# ============================================================================= 2. every decay, aligned
EVENT_ROWS = (('S', 'signal', 'ΔR/R₀'), ('dSdt', 'dS/dt', 'dS/dt\n(ΔR/R₀ per s)'), ('rate', 'fractional rate', '(dS/dt)/(S − b)\n(1/s)'),
              ('ux', 'u_x', 'u_x (µm/s)\n+ = to the tail'), ('div', 'divergence', '∇·u (1/s)\nblue = converging'))


def _event_scales(B, A, D, cfg):
    K, RK, fr = A['K'], D['RK'], D['frames']
    dl, rl, ul, vl = _plim(RK['dSdt'][fr], 99.5), _plim(RK['rate'][fr], 98, 0.1), _ulim(K['ux'][fr], cfg), _plim(K['div'][fr], 98, 0.05)
    return dict(S=(CM['signal'], B['s_lo'], B['s_hi']), dSdt=(CM['div'], -dl, dl), rate=(CM['div'], -rl, rl), ux=(CM['fluc'], -ul, ul),
                div=(CM['div'], -vl, vl), frac=('viridis', 0, 1.1))


def fig_events(B: dict, A: dict, D: dict, cfg: Config, max_n: int = 8, ids=None):
    """Every decay on its own, nothing averaged. One column per decay, time measured from its start (the peak of S;
    solid line) to past its end (dotted line). Rows: the signal; dS/dt; the fractional rate (dS/dt)/(S − b); the
    apparent flow u_x with its sink ▼; the divergence of the flow. White dots on the signal row: the time at which
    each A-P position reaches its own maximum. Grey = no value (no flow estimate / signal too dim)."""
    apply_style(cfg)
    falls = D['falls'] if ids is None else D['falls'][D['falls']['id'].isin(ids)]
    falls = falls.head(max_n)
    n = len(falls)
    if not n:
        return _empty()
    K, RK, x, dt = A['K'], D['RK'], D['x'], B['dt']
    pre, post = int(round(cfg.decay.pre_s / dt)), int(round(cfg.decay.post_s / dt))
    src = dict(S=K['S'], dSdt=RK['dSdt'], rate=RK['rate'], ux=K['ux'], div=K['div'])
    sc = _event_scales(B, A, D, cfg)
    nr = len(EVENT_ROWS)
    fig = plt.figure(figsize=(cfg.style.width, 1.0 + nr * 1.8))
    gs = fig.add_gridspec(nr, n + 1, width_ratios=[1] * n + [0.06], wspace=0.08, hspace=0.12)
    for r, (q, name, lab) in enumerate(EVENT_ROWS):
        M, (cmap, v0, v1) = src[q], sc[q]
        im = None
        for c, e in enumerate(falls.itertuples()):
            a = fig.add_subplot(gs[r, c])
            f0 = int(e.f0)
            a0, a1 = max(0, f0 - pre), min(B['T'] - 1, f0 + post)
            tt = (np.arange(a0, a1 + 1) - f0) * dt
            im = a.imshow(np.ma.masked_invalid(np.asarray(M[a0:a1 + 1], float).T), aspect='auto', cmap=_cmap(cmap), vmin=v0, vmax=v1, interpolation='nearest',
                          extent=[tt[0], tt[-1], x[-1], x[0]])
            a.axvline(0, color='k' if r else 'w', lw=0.8)
            a.axvline((int(e.fe) - f0) * dt, color='k' if r else 'w', lw=0.8, ls=':')
            a.set_xlim(-cfg.decay.pre_s, cfg.decay.post_s)
            _ap(a, x, 'y', label=(c == 0))
            _landmarks(a, cfg, 'y', labels=(c == 0))
            if c == 0:
                a.set_ylabel(f'{name}\nA-P (µm)')
            else:
                a.set_yticklabels([])
            if r == 0:
                k = int(np.flatnonzero(D['falls']['id'].to_numpy() == e.id)[0])
                a.plot(D['lag'][k], x, '.', color='w', ms=1.6)
                a.set_title(f'{e.id}  ({e.t0:.0f} s)', fontsize=cfg.style.font)
            if q in ('ux', 'div') and np.isfinite(e.x_flow):
                a.plot(0.5 * (int(e.fw) - f0) * dt, e.x_flow, 'v', color=cfg.style.sink_color, mec='k', mew=0.5, ms=7)
            if r < nr - 1:
                a.set_xticklabels([])
            else:
                a.set_xlabel('s from the peak')
        plt.colorbar(im, cax=fig.add_subplot(gs[r, n])).set_label(lab)
    return _save(fig, 'decay_events', cfg, B)


# ============================================================================= 2b. the average decay
AVG_COLS = (('frac', 'signal left\n(fraction of the peak)'), ('dSdt', 'dS/dt\n(ΔR/R₀ per s)'), ('rate', 'fractional rate\n(1/s)'),
            ('ux', 'u_x (µm/s)'), ('div', 'divergence (1/s)'))


def fig_average(B: dict, A: dict, D: dict, cfg: Config):
    """Can the decays be averaged? All decays aligned to their peak (time 0), each cut at its own end.

    Top row: the mean across decays of the signal left (signal above the floor ÷ its value at the peak, per
    position), dS/dt, the fractional rate, u_x and the divergence. Second row: how well the decays agree at each
    (time, position): for the signal, the SD across decays; for the others, the fraction of decays whose value has
    the same sign as the mean (0.5 = no better than a coin, 1 = all agree). Third row: number of decays contributing
    at each time (decays have different lengths). Bottom: (left) signal left at the A-P positions with enough
    amplitude, one line per decay and the mean; (right) each decay correlated with the average of the *other* decays
    (one dot per decay; bar = median). Red line = the median sink."""
    apply_style(cfg)
    AL = D['aligned']
    E_ = len(D['falls'])
    if E_ < 2:
        return _empty('averaging needs at least two decays')
    x, tau = D['x'], AL['tau']
    sc = _event_scales(B, A, D, cfg)
    nc = len(AVG_COLS)
    fig = plt.figure(figsize=(cfg.style.width, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(4, nc, height_ratios=[1, 1, 0.3, 1.1])
    xs = float(np.nanmedian(D['falls']['x_flow'])) if D['falls']['x_flow'].notna().any() else np.nan
    ext = [tau[0], tau[-1], x[-1], x[0]]
    for c, (q, lab) in enumerate(AVG_COLS):
        cmap, v0, v1 = sc[q]
        a = fig.add_subplot(gs[0, c])
        im = a.imshow(np.ma.masked_invalid(AL['mean'][q].T), aspect='auto', cmap=_cmap(cmap), vmin=v0, vmax=v1, interpolation='nearest', extent=ext)
        plt.colorbar(im, ax=a, orientation='horizontal', fraction=0.07, pad=0.03, aspect=25).set_label(lab)
        a.set_title(f'mean of {E_} decays' if c == 0 else '', loc='left', fontsize=cfg.style.font)
        b = fig.add_subplot(gs[1, c], sharex=a)
        if q == 'frac':
            im = b.imshow(np.ma.masked_invalid(AL['agree'][q].T), aspect='auto', cmap=_cmap('magma'), vmin=0, vmax=_plim(AL['agree'][q], 98, 0.3), interpolation='nearest', extent=ext)
            lab2 = 'SD across decays'
        else:
            im = b.imshow(np.ma.masked_invalid(AL['agree'][q].T), aspect='auto', cmap=_cmap('cividis'), vmin=0.5, vmax=1, interpolation='nearest', extent=ext)
            lab2 = 'fraction with the sign of the mean'
        plt.colorbar(im, ax=b, orientation='horizontal', fraction=0.07, pad=0.03, aspect=25).set_label(lab2)
        b.set_title('agreement across decays' if c == 0 else '', loc='left', fontsize=cfg.style.font)
        for ax_ in (a, b):
            _ap(ax_, x, 'y', label=(c == 0))
            ax_.axvline(0, color='k', lw=0.7)
            if np.isfinite(xs):
                ax_.axhline(xs, color=cfg.style.sink_color, lw=0.8, alpha=0.8)
            _landmarks(ax_, cfg, 'y', labels=(c == 0))
            plt.setp(ax_.get_xticklabels(), visible=False)
            if c:
                ax_.set_yticklabels([])
        n_ = fig.add_subplot(gs[2, c], sharex=a)
        n_.step(tau, AL['n_ev'], where='mid', color='k', lw=1.0)
        n_.set_ylim(0, E_ + 0.5)
        n_.set_xlabel('s from the peak')
        if c == 0:
            n_.set_ylabel('decays')
        else:
            n_.set_yticklabels([])
    gb = gs[3, :].subgridspec(1, 2, width_ratios=[1.5, 1])
    a = fig.add_subplot(gb[0])
    col = plt.get_cmap('viridis')(np.linspace(0.05, 0.9, E_))
    with np.errstate(invalid='ignore'):
        for k in range(E_):
            a.plot(tau, DK._nanmean(AL['stack']['frac'][k], 1), color=col[k], lw=1.0, label=D['falls']['id'].iloc[k])
        a.plot(tau, DK._nanmean(AL['mean']['frac'], 1), color='k', lw=2.2, label='mean')
    a.axvline(0, color='0.5', lw=0.6)
    a.axhline(0.5, color='0.6', lw=0.6, ls=':')
    a.set_xlabel('s from the peak')
    a.set_ylabel('signal left, mean over A-P\n(fraction of the peak)')
    a.legend(fontsize=cfg.style.font - 3.5, ncol=2, loc='upper right')
    a.set_title('each decay (colour = order in time) and the mean', loc='left', fontsize=cfg.style.font)
    b = fig.add_subplot(gb[1])
    for j, (q, lab) in enumerate(AVG_COLS):
        r = AL['loo'][q]
        b.scatter(np.full(r.size, j) + np.linspace(-0.18, 0.18, r.size), r, c=col, s=22, lw=0.3, edgecolors='k', zorder=3)
        if np.isfinite(r).any():
            b.plot([j - 0.3, j + 0.3], [np.nanmedian(r)] * 2, color='k', lw=2)
    b.axhline(0, color='0.5', lw=0.6)
    b.set_xticks(range(nc))
    b.set_xticklabels([lab.split('\n')[0] for _, lab in AVG_COLS], fontsize=cfg.style.font - 2.5, rotation=15)
    b.set_ylim(-0.5, 1.05)
    b.set_ylabel('r, one decay against\nthe mean of the others')
    b.set_title('does the average represent single decays?', loc='left', fontsize=cfg.style.font)
    return _save(fig, 'decay_average', cfg, B)


# ============================================================================= 3. mean frames
def fig_frames(B: dict, A: dict, D: dict, cfg: Config, step: int = 4):
    """Mean frames over the decays. Rows: all decay frames, then each part of the decays (early … late). Columns:
    the mean signal; the mean dS/dt; the decay rate −⟨dS/dt⟩/⟨S − b⟩ (1/s; grey where the signal is too dim);
    the mean apparent flow (arrows) on the mean u_x (colour); the mean divergence of the flow (blue = converging).
    Flow panels are drawn where the flow is estimated in at least ``decay.min_est_frac`` of the frames (grey
    elsewhere). Red lines: the sink of each decay along A-P."""
    apply_style(cfg)
    if not D['frames'].size:
        return _empty()
    M = D['maps']
    rows = [dict(M, label='all decay frames', n=int(D['frames'].size))] + list(D['phases'])
    nr, nc = len(rows), 5
    h = cfg.style.width / nc / 2.8 * 1.15
    fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, nr * h + 1.3), squeeze=False, constrained_layout=True)
    dl = _plim(np.stack([r['dS'] for r in rows]), 99.5)
    kl = _plim(np.stack([r['k_inplace_all'] for r in rows]), 98, 0.1)
    ul = _plim(np.stack([r['ux'] for r in rows]), 98, 0.1)
    vl = _plim(np.stack([r['div'] for r in rows]), 98, 0.05)
    sp = np.hypot(M['ux'], M['uy'])
    scale = max(np.nanpercentile(sp, 95), 1e-6) / (1.6 * step) if np.isfinite(sp).any() else None
    xs = D['falls']['x_flow'].dropna().to_numpy(float)
    head = np.where(B['mask'], 1.0, np.nan)
    ims = [None] * nc

    def img(a, v, **kw):
        a.imshow(head, cmap='Greys', vmin=0, vmax=5.5, interpolation='nearest', extent=[B['x_um'][0], B['x_um'][-1], B['y_um'][-1], B['y_um'][0]])
        return _image(a, v, B, **kw)
    for i, r in enumerate(rows):
        last = i == nr - 1
        ims[0] = _image(axs[i, 0], r['S'], B, xlabel=last)
        ims[1] = img(axs[i, 1], r['dS'], cmap=CM['div'], vmin=-dl, vmax=dl, xlabel=last, ylabel=False)
        ims[2] = img(axs[i, 2], r['k_inplace_all'], cmap=RATE_CMAP, vmin=0, vmax=kl, xlabel=last, ylabel=False)
        ims[3] = img(axs[i, 3], r['ux'], cmap=CM['fluc'], vmin=-ul, vmax=ul, xlabel=last, ylabel=False)
        _quiver(axs[i, 3], B, r['ux'], r['uy'], step=step, color='k', scale=scale, width=0.004)
        _space(axs[i, 3], B, xlabel=last, ylabel=False)
        ims[4] = img(axs[i, 4], r['div'], cmap=CM['div'], vmin=-vl, vmax=vl, xlabel=last, ylabel=False)
        for j in (3, 4):
            if not np.isfinite(r['ux']).any():
                axs[i, j].text(0.5, 0.5, 'no flow estimate\n(signal below the gate)', transform=axs[i, j].transAxes, ha='center', va='center',
                               fontsize=cfg.style.font - 3, color='0.3')
        _crop(axs[i], B)
        for a in axs[i, 1:]:
            for xv in xs:
                a.axvline(xv, color=cfg.style.sink_color, lw=0.4, alpha=0.35)
        for a in axs[i]:
            _landmarks(a, cfg, 'x', labels=(i == 0))
        axs[i, 0].set_ylabel(f"{r['label']}\nD-V (µm)", fontsize=cfg.style.font - 1)
    for j, (title, lab) in enumerate((('mean signal', 'ΔR/R₀'), ('mean dS/dt  (blue = falling)', 'ΔR/R₀ per s'),
                                      ('decay rate  −⟨dS/dt⟩ / ⟨S − b⟩', '1/s'), ('mean flow (arrows) on mean u_x', 'u_x (µm/s), + = to the tail'),
                                      ('mean divergence ∇·u', '1/s, blue = converging'))):
        axs[0, j].set_title(title, fontsize=cfg.style.font - 1)
        fig.colorbar(ims[j], ax=axs[:, j], orientation='horizontal', fraction=0.04, pad=0.02, aspect=30).set_label(lab)
    return _save(fig, 'decay_frames', cfg, B)


# ============================================================================= 4. where and when
def _fall_heat(ax, M, D, cfg, cmap, vmin, vmax, label, marks=True):
    x, Fa = D['x'], D['falls']
    n = len(Fa)
    hx = 0.5 * (x[1] - x[0])
    im = ax.imshow(M, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest', extent=[x[0] - hx, x[-1] + hx, n - 0.5, -0.5])
    _ap(ax, x, 'x')
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(Fa['id']), fontsize=cfg.style.font - 2)
    if marks:
        ax.plot(Fa['x_peak0'], np.arange(n), 'o', mfc='w', mec='k', mew=0.6, ms=4.5)
        ax.plot(Fa['x_flow'], np.arange(n), 'v', color=cfg.style.sink_color, mec='k', mew=0.5, ms=5.5)
    plt.colorbar(im, ax=ax, orientation='horizontal', fraction=0.06, pad=0.2, aspect=30).set_label(label)
    return im


def fig_where_when(B: dict, A: dict, D: dict, cfg: Config):
    """(A) When: the global signal with every decay shaded and labelled with its half-time; the strip underneath is
    the locomotion state (blue forward, red reverse). (B–D) Where, one row per decay against A-P position:
    (B) signal lost over the decay (signal units); (C) fitted decay rate λ (1/s); (D) when each position reaches its
    own maximum relative to the peak of S (s; positive = that position starts to decay later).
    ○ = maximum of the signal profile at the peak, ▼ = sink of the apparent flow."""
    apply_style(cfg)
    Fa = D['falls']
    if not len(Fa):
        return _empty()
    t, T = D['t'], D['table']
    n = len(Fa)
    fig = plt.figure(figsize=(cfg.style.width, 3.0 + 1.4 + 0.3 * n), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1.4 + 0.3 * n])
    a = fig.add_subplot(gs[0, :])
    S = A['EV']['S']
    a.plot(t, S, color='k', lw=1.1)
    lo, hi = np.nanmin(S), np.nanmax(S)
    for e, r in zip(Fa.itertuples(), T.itertuples()):
        a.axvspan(t[int(e.f0)], t[int(e.fe)], color=cfg.style.fall_color, alpha=0.28, lw=0)
        lab = e.id + (f'\n{r.half_time_s:.0f} s' if np.isfinite(r.half_time_s) else '')
        a.text(0.5 * (t[int(e.f0)] + t[int(e.fe)]), hi + 0.05 * (hi - lo), lab, ha='center', va='bottom', fontsize=cfg.style.font - 3, color=cfg.style.fall_color)
    st = B['D']['state'].to_numpy(float) if 'state' in B['D'] else None
    y0, y1 = lo - 0.16 * (hi - lo), lo - 0.07 * (hi - lo)
    if st is not None and np.isfinite(st).any():
        for sv in (1, -1):
            for i0, i1 in _spans(st == sv):
                a.fill_between([t[i0], t[i1]], y0, y1, color=STATE_COLORS[sv], lw=0)
    a.set_ylim(y0, hi + 0.42 * (hi - lo))
    a.set_xlim(*_default_tlim(B, A))
    a.set_xlabel('time from the food encounter (s)')
    a.set_ylabel('S (SD)')
    a.set_title(f"A  when: {n} decays, {D['numbers']['decay_s']:.0f} s in total ({D['numbers']['frac_time']:.0%} of the post-encounter time); "
                'label = half-time of the A-P mean', loc='left', fontsize=cfg.style.font)
    b = fig.add_subplot(gs[1, 0])
    _fall_heat(b, D['lost'], D, cfg, CM['signal'], 0, _plim(D['lost'], 99.5), 'signal lost over the decay (ΔR/R₀)')
    b.set_title('B  where the signal is lost', loc='left', fontsize=cfg.style.font)
    c = fig.add_subplot(gs[1, 1])
    _fall_heat(c, D['lam'], D, cfg, RATE_CMAP, 0, _plim(D['lam'], 98, 0.1), 'decay rate λ (1/s)')
    c.set_title('C  how fast, at each position', loc='left', fontsize=cfg.style.font)
    d = fig.add_subplot(gs[1, 2])
    ll = _plim(D['lag'], 98, 5.0)
    _fall_heat(d, D['lag'], D, cfg, CM['curl'], -ll, ll, 'local peak − peak of S (s); + = later')
    d.set_title('D  when each position starts to decay', loc='left', fontsize=cfg.style.font)
    return _save(fig, 'decay_where_when', cfg, B)


# ============================================================================= 5. decay rate along A-P
def fig_rates(B: dict, A: dict, D: dict, cfg: Config):
    """How fast the signal decays at each A-P position, estimated in independent ways.

    (A) fitted rate λ(x) of each decay (thin), the median with its 95 % bootstrap interval over decays (black), and
    the median when the floor is each decay's own trough instead of the percentile floor (dashed).
    (B) model-free time to half amplitude. (C) the instantaneous estimate −Σ dS/dt / Σ (S − b) over all decay frames
    (purple) against the fitted median (black); grey = mean signal above the floor (right axis).
    (D) the instantaneous decay rate per pixel, with contours of the mean signal. (E) rate against amplitude, one
    point per decay and 6.5 µm bin, coloured by A-P position. (F) median λ(x) of the first and the second half of the
    decays (chronological)."""
    apply_style(cfg)
    if not len(D['falls']):
        return _empty()
    x, P_, col = D['x'], D['prof'], cfg.style.fall_color
    fig = plt.figure(figsize=(cfg.style.width, 7.6))
    gs = fig.add_gridspec(2, 6)
    a = fig.add_subplot(gs[0, :2])
    for row in D['lam']:
        a.plot(x, row, color=col, lw=0.6, alpha=0.45)
    _band(a, x, P_['lam'], 'k', 'median, percentile floor')
    a.plot(x, P_['lam_trough'][0], color='0.35', lw=1.4, ls='--', label="median, floor = each decay's trough")
    a.axhline(0, color='0.5', lw=0.6)
    _ap(a, x, 'x')
    _landmarks(a, cfg, 'x')
    a.set_ylabel('decay rate λ (1/s)')
    a.legend(fontsize=cfg.style.font - 3, loc='upper right')
    het = A.get('het') or {}
    a.set_title(f"A  fitted rate per decay (split-half r = {het.get('split_r', np.nan):.2f}, p = {het.get('p', np.nan):.3g})", loc='left', fontsize=cfg.style.font)
    b = fig.add_subplot(gs[0, 2:4])
    for row in D['t_half']:
        b.plot(x, row, color=col, lw=0.6, alpha=0.45)
    _band(b, x, P_['t_half'], 'k')
    _ap(b, x, 'x')
    _landmarks(b, cfg, 'x')
    b.set_ylabel('time to half amplitude (s)')
    b.set_title('B  half-time, no model', loc='left', fontsize=cfg.style.font)
    c = fig.add_subplot(gs[0, 4:])
    c2 = c.twinx()
    c2.fill_between(x, 0, np.nan_to_num(P_['amp'][0]), color='0.85', lw=0)
    c2.set_ylabel('mean S − b during decays (ΔR/R₀)', color='0.5')
    c2.set_ylim(0, None)
    c.set_zorder(c2.get_zorder() + 1)
    c.patch.set_visible(False)
    _band(c, x, P_['k_inplace_all'], col, 'all decay frames: −Σ dS/dt / Σ (S − b)')
    c.plot(x, P_['lam'][0], color='k', lw=1.4, label='fitted λ (panel A)')
    c.axhline(0, color='0.5', lw=0.6)
    _ap(c, x, 'x')
    _landmarks(c, cfg, 'x')
    c.set_ylabel('decay rate (1/s)')
    c.legend(fontsize=cfg.style.font - 3, loc='best')
    c.set_title('C  two estimates of the same rate', loc='left', fontsize=cfg.style.font)
    d = fig.add_subplot(gs[1, :2])
    km = D['maps']['k_inplace_all']
    im = _image(d, km, B, cmap=RATE_CMAP, vmin=0, vmax=_plim(km, 98, 0.1))
    Sm = D['maps']['S']
    if np.isfinite(Sm).any():
        d.contour(B['x_um'], B['y_um'], Sm, levels=np.linspace(np.nanpercentile(Sm, 60), np.nanpercentile(Sm, 99), 4), colors='w', linewidths=0.5, alpha=0.8)
    _crop(d, B)
    plt.colorbar(im, ax=d, fraction=0.03).set_label('decay rate (1/s)')
    d.set_title('D  decay rate per pixel (contours: mean signal)', loc='left', fontsize=cfg.style.font)
    e = fig.add_subplot(gs[1, 2:4])
    ar = D['amp_rate']
    if ar['lam'].size:
        sc = e.scatter(ar['amp'], ar['lam'], c=ar['x'], cmap=CM['time'], s=12, alpha=0.8, lw=0)
        plt.colorbar(sc, ax=e, fraction=0.04).set_label('A-P (µm)')
    e.axhline(0, color='0.5', lw=0.6)
    e.set_xlabel('signal above the floor at the peak (ΔR/R₀)')
    e.set_ylabel('decay rate λ (1/s)')
    e.set_title(f"E  rate against amplitude (rank r = {ar['r']:.2f})", loc='left', fontsize=cfg.style.font)
    f = fig.add_subplot(gs[1, 4:])
    if D['halves'] is not None:
        h0, h1 = D['halves']
        n = len(D['falls'])
        f.plot(x, h0, color='#2c7bb6', lw=1.8, label=f'first {n // 2} decays')
        f.plot(x, h1, color='#d7191c', lw=1.8, label=f'last {n - n // 2} decays')
        ok = np.isfinite(h0) & np.isfinite(h1)
        r = np.corrcoef(h0[ok], h1[ok])[0, 1] if ok.sum() > 5 else np.nan
        f.legend(fontsize=cfg.style.font - 3)
        f.set_title(f'F  early against late decays (r = {r:.2f})', loc='left', fontsize=cfg.style.font)
    else:
        f.set_title('F  (needs ≥ 4 decays)', loc='left', fontsize=cfg.style.font)
    f.axhline(0, color='0.5', lw=0.6)
    _ap(f, x, 'x')
    _landmarks(f, cfg, 'x')
    f.set_ylabel('median decay rate λ (1/s)')
    fig.tight_layout()
    return _save(fig, 'decay_rates', cfg, B)


# ============================================================================= 5b. decay rate against the flow
def _scatter_r(ax, xv, yv, c, cfg, r, cmap, clabel, s=14):
    ok = np.isfinite(xv) & np.isfinite(yv)
    sc = ax.scatter(xv[ok], yv[ok], c=np.asarray(c)[ok], cmap=cmap, s=s, alpha=0.85, lw=0)
    if ok.any():
        plt.colorbar(sc, ax=ax, fraction=0.045, pad=0.02).set_label(clabel)
    ax.axhline(0, color='0.6', lw=0.5)
    return f'rank r = {r[0]:.2f}, p = {r[1]:.2g}, n = {r[2]}'


def _identity(ax, label='rate = convergence'):
    lo, hi = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.plot([lo, hi], [lo, hi], color='k', lw=0.9, ls='--', label=label, zorder=4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(y0, y1)


def fig_rate_flow(B: dict, A: dict, D: dict, cfg: Config):
    """How the decay rate relates to the apparent flow.

    (A) along A-P, three panels on one x axis: the fitted decay rate λ(x), the mean flow speed |u_x| and the mean
    convergence −∇·u during decays (median over decays with bootstrap bands); red lines = the sink of each decay.
    (B) decay rate against flow speed and (C) against convergence, one point per decay × 6.5 µm A-P bin, coloured by
    A-P position. Dashed line in C: rate = convergence, where the points would lie if all of the loss were signal
    carried into a point by a real flow; above it, signal is lost that the flow does not account for.
    (D) the same comparison frame by frame: the instantaneous rate −(dS/dt)/(S − b) against the convergence, for
    every decay frame × A-P bin with a flow estimate (density). The title also gives the same correlation when the
    convergence is that of the no-transport models' apparent flow (movies in which nothing moves).
    (E, F) one point per decay: decay rate of the A-P mean against the median flow speed over the head and against
    the velocity step across the sink."""
    apply_style(cfg)
    if not len(D['falls']):
        return _empty()
    x, P_, RF = D['x'], D['prof'], D['rate_flow']
    fig = plt.figure(figsize=(cfg.style.width, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 12)
    ga = gs[0, :6].subgridspec(3, 1, hspace=0.08)
    a = fig.add_subplot(ga[0])
    a2, a3 = fig.add_subplot(ga[1], sharex=a), fig.add_subplot(ga[2], sharex=a)
    sp = tuple(RL.smooth_profile(v, cfg.release.smooth_um) * np.where(np.isfinite(v), 1, np.nan) for v in RF['prof']['speed'])
    cv = tuple(-RL.smooth_profile(v, cfg.release.smooth_um) * np.where(np.isfinite(v), 1, np.nan) for v in RF['prof']['div'])
    _band(a, x, P_['lam'], 'k')
    _band(a2, x, sp, '#2c7bb6', lw=1.6)
    _band(a3, x, (cv[0], cv[2], cv[1]), '#1b9e77', lw=1.6)
    a.set_ylabel('decay rate λ\n(1/s)')
    a2.set_ylabel('flow speed |u_x|\n(µm/s)')
    a3.set_ylabel('convergence −∇·u\n(1/s)')
    a.set_ylim(0, None)
    a2.set_ylim(0, None)
    a3.axhline(0, color='0.5', lw=0.6)
    for ax_ in (a, a2, a3):
        for xv in D['falls']['x_flow'].dropna():
            ax_.axvline(xv, color=cfg.style.sink_color, lw=0.6, alpha=0.6)
        _ap(ax_, x, 'x', label=ax_ is a3)
        _landmarks(ax_, cfg, 'x', labels=ax_ is a)
    plt.setp(a.get_xticklabels(), visible=False)
    plt.setp(a2.get_xticklabels(), visible=False)
    a.set_title('A  along A-P during decays (median of decays, 95 % band; red = sinks)', loc='left', fontsize=cfg.style.font)
    bn = RF['bins']
    b = fig.add_subplot(gs[0, 6:])
    tt = _scatter_r(b, bn['speed'], bn['lam'], bn['x'], cfg, bn['r_speed'], CM['time'], 'A-P (µm)')
    b.set_xlabel('mean flow speed |u_x| during the decay (µm/s)')
    b.set_ylabel('decay rate λ (1/s)')
    b.set_title(f'B  rate against flow speed: {tt}', loc='left', fontsize=cfg.style.font)
    c = fig.add_subplot(gs[1, :3])
    tt = _scatter_r(c, bn['conv'], bn['lam'], bn['x'], cfg, bn['r_conv'], CM['time'], 'A-P (µm)')
    _identity(c)
    c.legend(fontsize=cfg.style.font - 3.5, loc='best')
    c.set_xlabel('mean convergence −∇·u during the decay (1/s)')
    c.set_ylabel('decay rate λ (1/s)')
    c.set_title(f'C  rate against convergence\n{tt}', loc='left', fontsize=cfg.style.font)
    d = fig.add_subplot(gs[1, 3:6])
    fr = RF['frames']
    if fr['rate'].size >= 30:
        lx, ly = _plim(fr['conv'], 99, 0.1), _plim(fr['rate'], 99, 0.1)
        hb = d.hexbin(fr['conv'], fr['rate'], gridsize=40, extent=(-lx, lx, -ly, ly), cmap='Greys', bins='log', mincnt=1, lw=0)
        plt.colorbar(hb, ax=d, fraction=0.045, pad=0.02).set_label('points (log)')
        d.set_xlim(-lx, lx)
        d.set_ylim(-ly, ly)
        _identity(d)
        d.axhline(0, color='0.6', lw=0.5)
        d.axvline(0, color='0.6', lw=0.5)
        mm = '; '.join(f"{k_}: {v_['r'][0]:.2f}" for k_, v_ in fr['models'].items() if k_ in ('separable', 'local'))
        d.set_title(f"D  frame by frame: rank r = {fr['r_conv'][0]:.2f}, n = {fr['r_conv'][2]}" + (f'\nnothing-moves models: {mm}' if mm else ''), loc='left', fontsize=cfg.style.font)
    else:
        d.set_title('D  (too few frames with a flow estimate)', loc='left', fontsize=cfg.style.font)
    d.set_xlabel('convergence −∇·u (1/s)')
    d.set_ylabel('instantaneous rate −(dS/dt)/(S − b) (1/s)')
    dec, rd = RF['decays'], RF['r_dec']
    n = len(dec)
    for j, (col_, xl, key) in enumerate((('speed', 'median flow speed over the head (µm/s)', 'E'), ('jump', 'velocity step across the sink (µm/s)', 'F'))):
        e = fig.add_subplot(gs[1, 6 + 3 * j:9 + 3 * j])
        e.scatter(dec[col_], dec['lam'], c=np.arange(n), cmap='viridis', s=42, edgecolors='k', lw=0.4)
        for r_ in dec.itertuples():
            if np.isfinite(getattr(r_, col_)) and np.isfinite(r_.lam):
                e.annotate(r_.id, (getattr(r_, col_), r_.lam), fontsize=cfg.style.font - 4, xytext=(3, 3), textcoords='offset points')
        e.set_xlabel(xl, fontsize=cfg.style.font - 1.5)
        if j == 0:
            e.set_ylabel('decay rate of the A-P mean (1/s)')
        e.set_title(f'{key}  per decay\nrank r = {rd[col_][0]:.2f} (n = {rd[col_][2]})', loc='left', fontsize=cfg.style.font)
    return _save(fig, 'decay_rate_flow', cfg, B)


# ============================================================================= 5c. decay rate against the sink
POS_ROWS = (('x_sink', 'sink of the flow', 'v'), ('x_conv', 'most convergent ∇·u', 'D'), ('x_signal_max', 'signal maximum at the peak', 'o'),
            ('x_loss_max', 'largest loss of signal', 's'), ('x_rate_max', 'fastest decay rate', '*'))


def fig_rate_sink(B: dict, A: dict, D: dict, cfg: Config):
    """Is the sink a place where the signal decays faster, or only where the estimator's arrows meet?

    (A) per decay (rows, in time order), the A-P position of: the sink ▼, the most convergent divergence ◆, the
    signal maximum at the peak ○, the largest loss of signal ■, the fastest fitted decay rate ★, and the sink that
    the same locator finds in the apparent flow of the no-transport models (× ; movies in which every pixel only
    dims in place). Grey band: range of the fitted positions.
    (B) decay rate against distance from each decay's sink (thin: single decays; black: median with a bootstrap
    band), as a multiple of that decay's own median rate. Flat = the sink is not special; a peak at 0 = faster decay
    at the sink. (C) the same alignment for the signal at the peak and the signal lost (each ÷ its maximum).
    (D) the sink position of each no-transport model against the measured sink, one point per decay; on the dashed
    line the model reproduces the sink without any transport. (E) measured sink against the signal maximum, the
    largest loss and the fastest decay. (F) the decay rate at the sink against away from it, one point per decay."""
    apply_style(cfg)
    if not len(D['falls']):
        return _empty()
    SK, x = D['sink'], D['x']
    T, d = SK['table'], SK['d']
    n = len(T)
    sc_ = cfg.style.sink_color
    fig = plt.figure(figsize=(cfg.style.width, 9.6), constrained_layout=True)
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 0.16, 1])
    a = fig.add_subplot(gs[0, :2])
    y = np.arange(n)
    cols = {'x_sink': sc_, 'x_conv': '#1b9e77', 'x_signal_max': 'w', 'x_loss_max': '#e08214', 'x_rate_max': '#5e3c99'}
    for key, lab, mk in POS_ROWS:
        a.plot(T[key], y, mk, color=cols[key], mec='k', mew=0.6, ms=9 if mk == '*' else 6.5, label=lab, ls='none', zorder=3 if key != 'x_sink' else 4)
    for m_ in SK['models']:
        a.plot(T[f'x_sink_{m_}'], y, 'x', color=MODEL_COLORS.get(m_, '0.3'), ms=7, mew=1.6, ls='none', label=f'sink of the "{m_}" model (nothing moves)')
    fin = np.isfinite(D['prof']['lam'][0])
    if fin.any():
        a.axvspan(x[fin][0], x[fin][-1], color='0.93', lw=0, zorder=0)
    a.set_yticks(y)
    a.set_yticklabels(list(T['id']), fontsize=cfg.style.font - 2)
    a.set_ylim(n - 0.5, -0.5)
    _ap(a, x, 'x')
    _landmarks(a, cfg, 'x')
    lg = fig.add_subplot(gs[1, :])
    lg.axis('off')
    lg.legend(*a.get_legend_handles_labels(), fontsize=cfg.style.font - 3, loc='center', ncol=5, frameon=False, title='panel A')
    a.set_title('A  positions, per decay', loc='left', fontsize=cfg.style.font)
    b = fig.add_subplot(gs[0, 2:4])
    for row in SK['per']['lam_rel']:
        b.plot(d, row, color=cfg.style.fall_color, lw=0.6, alpha=0.45)
    _band(b, d, SK['prof']['lam_rel'], 'k', 'median of decays')
    b.axvline(0, color=sc_, lw=1.2)
    b.axhline(1, color='0.5', lw=0.6, ls=':')
    b.set_xlabel('distance from the sink (µm); + = posterior')
    b.set_ylabel("decay rate ÷ the decay's median rate")
    b.set_ylim(0, None)
    b.set_title(f"B  decay rate around the sink\nat the sink ÷ away = {SK['numbers']['lam_ratio']:.2f}", loc='left', fontsize=cfg.style.font)
    c = fig.add_subplot(gs[0, 4:])
    _band(c, d, SK['prof']['amp_rel'], '0.35', 'signal above the floor at the peak')
    _band(c, d, SK['prof']['lost_rel'], '#e08214', 'signal lost over the decay')
    c.axvline(0, color=sc_, lw=1.2)
    c.set_xlabel('distance from the sink (µm); + = posterior')
    c.set_ylabel('÷ its maximum along A-P')
    c.set_ylim(0, 1.05)
    c.legend(fontsize=cfg.style.font - 3.5, loc='lower center')
    c.set_title('C  signal around the sink', loc='left', fontsize=cfg.style.font)

    def ident(ax_, vals):
        v = np.concatenate([np.asarray(v_, float) for v_ in vals])
        v = v[np.isfinite(v)]
        if v.size:
            lo, hi = v.min() - 8, v.max() + 8
            ax_.plot([lo, hi], [lo, hi], color='k', lw=0.8, ls='--')
            ax_.set_xlim(lo, hi)
            ax_.set_ylim(lo, hi)
        ax_.set_aspect('equal')
    e = fig.add_subplot(gs[2, :2])
    for m_ in SK['models']:
        e.scatter(T['x_sink'], T[f'x_sink_{m_}'], color=MODEL_COLORS.get(m_, '0.3'), s=36, marker='x', lw=1.8,
                  label=f"{m_}: median |Δ| = {SK['numbers'].get(f'd_sink_{m_}', np.nan):.0f} µm")
    ident(e, [T['x_sink']] + [T[f'x_sink_{m_}'] for m_ in SK['models']])
    e.set_xlabel('measured sink (µm from the nose)')
    e.set_ylabel('sink when nothing moves (µm)')
    if SK['models']:
        e.legend(fontsize=cfg.style.font - 3.5, loc='best')
        e.set_title('D  does dimming in place make the same sink?', loc='left', fontsize=cfg.style.font)
    else:
        e.set_title('D  (no-transport models not computed)', loc='left', fontsize=cfg.style.font)
    f = fig.add_subplot(gs[2, 2:4])
    for key, lab, mk in POS_ROWS[2:]:
        f.plot(T['x_sink'], T[key], mk, color=cols[key], mec='k', mew=0.6, ms=9 if mk == '*' else 6.5, ls='none',
               label=f"{lab}: |Δ| = {SK['numbers'].get('d_' + key[2:], np.nan):.0f} µm")
    ident(f, [T['x_sink']] + [T[k_] for k_, _, _ in POS_ROWS[2:]])
    f.set_xlabel('measured sink (µm from the nose)')
    f.set_ylabel('position of … (µm)')
    f.legend(fontsize=cfg.style.font - 3.5, loc='best')
    f.set_title('E  sink against signal and decay positions', loc='left', fontsize=cfg.style.font)
    g = fig.add_subplot(gs[2, 4:])
    g.scatter(T['lam_far'], T['lam_sink'], c=np.arange(n), cmap='viridis', s=44, edgecolors='k', lw=0.4)
    for r_ in T.itertuples():
        if np.isfinite(r_.lam_far) and np.isfinite(r_.lam_sink):
            g.annotate(r_.id, (r_.lam_far, r_.lam_sink), fontsize=cfg.style.font - 4, xytext=(3, 3), textcoords='offset points')
    v = np.r_[T['lam_far'].to_numpy(float), T['lam_sink'].to_numpy(float)]
    v = v[np.isfinite(v)]
    if v.size:
        g.plot([0, v.max() * 1.1], [0, v.max() * 1.1], color='k', lw=0.8, ls='--')
    g.set_xlabel('decay rate away from the sink (1/s)')
    g.set_ylabel('decay rate at the sink (1/s)')
    g.set_title('F  rate at the sink against elsewhere', loc='left', fontsize=cfg.style.font)
    return _save(fig, 'decay_rate_sink', cfg, B)


# ============================================================================= 6. the flow during decays, and the two readings
def fig_readings(B: dict, A: dict, D: dict, cfg: Config, step: int = 3):
    """The apparent flow during decays, and where each reading of it puts the loss of signal.

    (A) mean u_x along A-P during each decay (thin), the median with its bootstrap interval (black), and the apparent
    flow of the no-transport models, in which every pixel only dims (colours). + in front and − behind a position =
    flow into it; ticks = the sinks.
    (B) where the signal is removed, per µm, as a share of everything the head loses: if nothing moves, over the
    whole head (purple, dotted) and over the pixels and frames with a flow estimate (purple, solid); and if the flow
    is real (green; exists only where there is an estimate). Grey: mean signal above the floor (scaled).
    (C) the loss rate (1/s) each reading requires at each position; negative = signal would have to be *added*.
    (D, E) the same two rates per pixel, one colour scale. (F) the mean flow of all decay frames on the mean signal."""
    apply_style(cfg)
    if not len(D['falls']):
        return _empty()
    x, P_ = D['x'], D['prof']
    cI, cT = READ_COLORS['inplace'], READ_COLORS['transport']
    fig = plt.figure(figsize=(cfg.style.width, 7.8))
    gs = fig.add_gridspec(2, 6)
    a = fig.add_subplot(gs[0, :2])
    for row in D['ux_fall']:
        a.plot(x, RL.smooth_profile(row, cfg.release.smooth_um), color=cfg.style.fall_color, lw=0.6, alpha=0.4)
    _band(a, x, P_['ux'], 'k', 'measured (median of decays)')
    for name in ('separable', 'local'):
        if name in D['ux_models']:
            a.plot(x, RL.smooth_profile(D['ux_models'][name], cfg.release.smooth_um), color=MODEL_COLORS[name], lw=1.5, label=f'nothing moves ({name} model)')
    for xv in D['falls']['x_flow'].dropna():
        a.plot(xv, 0, '|', color=cfg.style.sink_color, ms=10, mew=1.3)
    a.axhline(0, color='0.5', lw=0.6)
    _ap(a, x, 'x')
    _landmarks(a, cfg, 'x')
    _zoom_x(a, x, P_['ux'][0])
    a.set_ylabel('mean u_x during decays (µm/s)\n+ = to the tail')
    a.legend(fontsize=cfg.style.font - 3.5, loc='best')
    a.set_title('A  the flow during decays', loc='left', fontsize=cfg.style.font)
    b = fig.add_subplot(gs[0, 2:4])
    amp = P_['amp'][0]
    top = np.nanmax(np.r_[P_['share_inplace_all'][0], P_['share_transport'][0]]) if np.isfinite(P_['share_inplace_all'][0]).any() else 1.0
    if np.isfinite(amp).any():
        b.fill_between(x, 0, np.nan_to_num(amp) / np.nanmax(amp) * top, color='0.88', lw=0, label='mean signal above the floor (scaled)')
    _band(b, x, P_['share_inplace_all'], cI, 'nothing moves: whole head', lw=1.3, ls=':', alpha=0.12)
    _band(b, x, P_['share_inplace'], cI, 'nothing moves: where the flow is estimated')
    _band(b, x, P_['share_transport'], cT, 'the flow is real (only where estimated)')
    b.axhline(0, color='0.5', lw=0.6)
    _ap(b, x, 'x')
    _landmarks(b, cfg, 'x')
    b.set_ylabel("share of the head's loss of signal (per µm)")
    b.legend(fontsize=cfg.style.font - 3.5, loc='best')
    b.set_title('B  where the signal is removed', loc='left', fontsize=cfg.style.font)
    c = fig.add_subplot(gs[0, 4:])
    _band(c, x, P_['k_inplace'], cI, 'k if nothing moves')
    _band(c, x, P_['k_transport'], cT, 'k if the flow is real')
    c.axhline(0, color='0.5', lw=0.6)
    _ap(c, x, 'x')
    _landmarks(c, cfg, 'x')
    _zoom_x(c, x, P_['k_transport'][0])
    c.set_ylabel('loss rate k required (1/s)')
    c.legend(fontsize=cfg.style.font - 3.5, loc='best')
    c.set_title('C  uptake rate each reading needs', loc='left', fontsize=cfg.style.font)
    M = D['maps']
    kl = _plim(np.stack([M['k_inplace'], M['k_transport']]), 98, 0.1)
    d = fig.add_subplot(gs[1, :2])
    _image(d, M['k_inplace'], B, cmap=CM['div'], vmin=-kl, vmax=kl)
    d.set_title('D  loss rate if nothing moves', loc='left', fontsize=cfg.style.font, color=cI)
    e = fig.add_subplot(gs[1, 2:4])
    im = _image(e, M['k_transport'], B, cmap=CM['div'], vmin=-kl, vmax=kl, ylabel=False)
    e.set_title('E  loss rate if the flow is real', loc='left', fontsize=cfg.style.font, color=cT)
    f = fig.add_subplot(gs[1, 4:])
    _image(f, M['S'], B, ylabel=False)
    _quiver(f, B, M['ux'], M['uy'], step=step, color='w', width=0.004)
    _space(f, B, ylabel=False)
    f.set_title('F  mean flow during decays, on the mean signal', loc='left', fontsize=cfg.style.font)
    _crop([d, e], B, M['k_transport'], pad_um=15.0)
    _crop(f, B)
    for ax_ in (d, e, f):
        for xv in D['falls']['x_flow'].dropna():
            ax_.axvline(xv, color=cfg.style.sink_color, lw=0.4, alpha=0.4)
    fig.tight_layout()
    cb = fig.colorbar(im, ax=[d, e], orientation='horizontal', fraction=0.05, pad=0.16, aspect=40)
    cb.set_label('loss rate k (1/s): red = signal removed there, blue = signal would have to be added there')
    return _save(fig, 'decay_readings', cfg, B)


# ============================================================================= 7. known truth
def fig_truth(cfg: Config, TS: list | None = None):
    """The two readings on 1-D simulations in which the loss rate λ(x) and the velocity u(x) are known.

    Row 1: what was put in (purple: loss rate, left axis; orange: velocity, right axis). Row 2: the signal profile at
    0, 10 and 20 s. Row 3: the flow the estimator reports (black) against the true velocity (orange). Row 4: the
    loss rate recovered by each reading (purple: nothing moves; green: the flow is real) against the true one (black)."""
    apply_style(cfg)
    TS = DK.truth_scenarios(cfg) if TS is None else TS
    n = len(TS)
    cI, cT = READ_COLORS['inplace'], READ_COLORS['transport']
    fig, ax = plt.subplots(4, n, figsize=(cfg.style.width, 8.2), sharex=True, squeeze=False)
    lmax = max(float(np.nanmax(s['lam'])) for s in TS)
    kmax = max(float(np.nanmax(np.r_[s['lam'], np.nan_to_num(s['k_inplace']), np.nan_to_num(s['k_transport'])])) for s in TS)
    kmin = min(float(np.nanmin(np.r_[0.0, np.nan_to_num(s['k_inplace']), np.nan_to_num(s['k_transport'])])) for s in TS)
    umax = max(max(float(np.nanmax(np.abs(s['u']))), float(np.nanmax(np.abs(np.nan_to_num(s['u_est']))))) for s in TS) * 1.15 + 1e-6
    for j, s in enumerate(TS):
        x = s['x']
        a = ax[0, j]
        a.plot(x, s['lam'], color=cI, lw=2)
        a.set_ylim(0, lmax * 1.3)
        a2 = a.twinx()
        a2.plot(x, s['u'], color='#e08214', lw=2)
        a2.set_ylim(-umax, umax)
        a2.axhline(0, color='#e08214', lw=0.4, alpha=0.5)
        if j == n - 1:
            a2.set_ylabel('true velocity (µm/s)', color='#e08214')
        else:
            a2.set_yticklabels([])
        a.set_title(s['label'], fontsize=cfg.style.font - 1)
        for i, col in zip((0, s['S'].shape[0] // 2, s['S'].shape[0] - 1), ('k', '0.45', '0.7')):
            ax[1, j].plot(x, s['S'][i], color=col, lw=1.5, label=f"{s['t'][i]:.0f} s")
        ax[2, j].plot(x, s['u'], color='#e08214', lw=2, label='true velocity')
        ax[2, j].plot(x, s['u_est'], color='k', lw=1.6, label='estimated flow')
        ax[2, j].axhline(0, color='0.5', lw=0.6)
        ax[2, j].set_ylim(-umax, umax)
        ax[3, j].plot(x, np.where(np.isfinite(s['k_inplace']), s['lam'], np.nan), color='k', lw=3, alpha=0.35, label='true loss rate')
        ax[3, j].plot(x, s['k_inplace'], color=cI, lw=1.8, label='reading: nothing moves')
        ax[3, j].plot(x, s['k_transport'], color=cT, lw=1.8, label='reading: the flow is real')
        ax[3, j].axhline(0, color='0.5', lw=0.6)
        ax[3, j].set_ylim(kmin * 1.1 - 0.005, kmax * 1.25)
        ax[3, j].set_xlabel('A-P (µm)')
        ok = np.isfinite(s['k_inplace'])
        if ok.any():
            ax[3, j].set_xlim(x[ok][0] - 10, x[ok][-1] + 10)
        if j:
            for r in range(4):
                ax[r, j].set_yticklabels([])
    ax[0, 0].set_ylabel('put in:\nloss rate (1/s)', color=cI)
    ax[1, 0].set_ylabel('signal')
    ax[2, 0].set_ylabel('u_x (µm/s)')
    ax[3, 0].set_ylabel('loss rate recovered (1/s)')
    ax[1, -1].legend(fontsize=cfg.style.font - 3, title='time')
    ax[2, -1].legend(fontsize=cfg.style.font - 3)
    ax[3, 0].legend(fontsize=cfg.style.font - 3, loc='upper left')
    fig.tight_layout()
    return _save(fig, 'decay_truth', cfg)
