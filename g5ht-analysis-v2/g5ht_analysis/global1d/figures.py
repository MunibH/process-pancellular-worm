"""Figures of the 1-D global-signal notebook (15). Every function takes ``cfg`` (``config.Config``) for colours and
sizes (``cfg.style``) and returns the figure; with ``cfg.style.save`` it is also written to
``figures/global1d/<worm>_<name>.<fmt>``.

Rise / fall figures: trace, methods, gallery, aligned, metrics, metric_pairs, noise, sweep, robustness, legacy.
Behaviour figures:   reversal_triggered, hazard, phase, behaviour_by_excursion, tau_sweep, integration, eta, gain.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.style import STATE_COLORS_BY_NAME, savefig, set_style
from . import excursions as X
from .config import Config

UM = 1000.0          # mm/s -> µm/s on velocity axes


def apply_style(cfg: Config):
    set_style(cfg.style.preset, cfg.style.font)


def _save(fig, name: str, cfg: Config, data=None):
    if cfg.style.save:
        savefig(fig, f'{data.name}_{name}' if data is not None else name, 'global1d', formats=tuple(cfg.style.formats))
    return fig


def _kc(cfg, kind):
    return cfg.style.rise_color if kind == 'rise' else cfg.style.fall_color


def ylab(data, short: bool = False) -> str:
    return (f'S [{data.units_label}]' if short else f'{data.signal_label}\n[{data.units_label}]')


def _states(ax, D):
    t = D['t'].to_numpy(float)
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        ax.fill_between(t, 0, 1, where=(D['state'] == k).to_numpy(), color=STATE_COLORS_BY_NAME[name], lw=0,
                        step='mid', label=name)
    ax.set_yticks([])
    ax.set_ylim(0, 1)


class _quiet(warnings.catch_warnings):
    """Silence the empty-slice warnings of nan-means over short windows."""
    def __enter__(self):
        out = super().__enter__()
        warnings.simplefilter('ignore', RuntimeWarning)
        return out


def _shade(ax, ev, cfg, mc=None, alpha=0.18, label=True):
    k = set(X.kept(ev, cfg.metrics if mc is None else mc).id)
    done = set()
    for r in ev.itertuples():
        used = r.id in k
        lab = None
        if label and used and r.kind not in done:
            lab = f'{r.kind}s'
            done.add(r.kind)
        ax.axvspan(r.t0, r.t1, color=_kc(cfg, r.kind), alpha=alpha if used else alpha * 0.4, lw=0,
                   hatch=None if used else '///', label=lab)


# ============================================================================= rise / fall
def trace(data, det, ev, cfg: Config, t_range=None, show_ids: bool = True, title: str = None):
    """The detection on the whole recording (or ``t_range`` s): raw and smoothed signal with each rise / fall
    shaded (faint + hatched = excluded from summaries: short or cut by an edge / gap), peaks ▼ and troughs ▲
    (hollow = unconfirmed / at an edge; ✕ = found by find_peaks but dropped by the legacy pairing), the threshold
    δ as a scale bar; dS/dt; low-passed velocity with reversal onsets; locomotion states."""
    import matplotlib.pyplot as plt
    st = cfg.style
    D, t = data.D, data.t
    fig, ax = plt.subplots(4, 1, figsize=(st.width, st.row_h * 3.6), sharex=True,
                           gridspec_kw={'height_ratios': [3, 1.2, 1.2, 0.35]})
    a = ax[0]
    _shade(a, ev, cfg)
    a.plot(t, det['y'], c=st.raw_color, lw=0.6, label='raw')
    a.plot(t, det['s'], c=st.smooth_color, lw=1.6, label=f"smoothed ({det['cfg'].smoother} {det['cfg'].smooth_s:g} s)")
    E = det['extrema']
    used = set(ev.i0) | set(ev.i1)
    for typ, mk in (('peak', 'v'), ('trough', '^')):
        e = E[E.type == typ]
        good = e.confirmed & ~e.edge
        a.scatter(e.t[good], e.y[good], marker=mk, c='k', s=28, zorder=5, label=f'{typ}s')
        a.scatter(e.t[~good], e.y[~good], marker=mk, facecolors='none', edgecolors='k', s=28, zorder=5)
        drop = e[~e.i.isin(used)]
        if len(drop) and det['cfg'].method == 'find_peaks':
            a.scatter(drop.t, drop.y, marker='x', c='r', s=40, zorder=6,
                      label='dropped by pairing' if typ == 'peak' else None)
    if show_ids:
        for r in ev.itertuples():
            a.text(0.5 * (r.t0 + r.t1), max(r.y0, r.y1), r.id, ha='center', va='bottom', fontsize=7,
                   color=_kc(cfg, r.kind))
    x0 = t_range[1] if t_range else np.nanmax(t)
    ylo = np.nanpercentile(det['s'], 5)
    a.plot([x0, x0], [ylo, ylo + det['delta']], c='k', lw=3, solid_capstyle='butt', clip_on=False)
    a.text(x0, ylo + det['delta'] / 2, f"  δ = {det['delta']:.3g}", va='center', fontsize=8)
    a.set_ylabel(ylab(data))
    a.legend(fontsize=7, ncol=6, loc='upper left')
    a = ax[1]
    a.plot(t, det['ds'], c='purple', lw=1)
    a.axhline(0, c='0.5', lw=0.5)
    if det['cfg'].method == 'derivative':
        for s_ in (-1, 1):
            a.axhline(s_ * det['slope_thr'], c='purple', ls=':', lw=0.8)
    a.set_ylabel(f"dS/dt\n[units/s; {det['cfg'].deriv_s:g} s SG]")
    a = ax[2]
    a.plot(t, D['velocity'] * UM, c='0.75', lw=0.5)
    a.plot(t, D['vel_lp'] * UM, c='k', lw=1)
    a.axhline(0, c='0.5', lw=0.5)
    for o in data.rev_onsets:
        a.axvline(t[o], c=STATE_COLORS_BY_NAME['reverse'], lw=0.8, alpha=0.7)
    a.set_ylabel('velocity\n[µm/s]')
    _states(ax[3], D)
    h, l = ax[3].get_legend_handles_labels()
    ax[2].legend(h, l, fontsize=7, ncol=3, loc='upper right', title='states (bottom row)', title_fontsize=7)
    ax[3].set_xlabel('time from encounter (s)' if np.isfinite(data.t_enc) else 'time (s)')
    if t_range:
        ax[0].set_xlim(*t_range)
        m = (t >= t_range[0]) & (t <= t_range[1])
        lo, hi = np.nanmin(det['y'][m]), np.nanmax(det['y'][m])
        ax[0].set_ylim(lo - 0.05 * (hi - lo), hi + 0.12 * (hi - lo))
    n = ev.kind.value_counts()
    fig.suptitle(title or (f"{data.name} ({data.group}): {det['cfg'].method}, δ = {det['cfg'].prominence:g} × "
                           f"{det['cfg'].prom_mode} = {det['delta']:.3g} — {n.get('rise', 0)} rises, "
                           f"{n.get('fall', 0)} falls ({len(X.kept(ev, cfg.metrics))} kept); red lines = reversal onsets"),
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, f"trace_{det['cfg'].method}", cfg, data)


def methods(data, evs: dict, cfg: Config, t_range=None):
    """Every detector's rises (up, orange) and falls (down, purple) on one time axis under the smoothed signal.
    Faint = excluded from summaries. Same event in two rows = the detectors agree."""
    import matplotlib.pyplot as plt
    st = cfg.style
    t = data.t
    n = len(evs)
    fig, ax = plt.subplots(n + 1, 1, figsize=(st.width, st.row_h * (1.4 + 0.45 * n)), sharex=True,
                           gridspec_kw={'height_ratios': [3] + [1] * n})
    s = X.smooth(data.y, data.dt, cfg.detect)
    ax[0].plot(t, data.y, c=st.raw_color, lw=0.6)
    ax[0].plot(t, s, c=st.smooth_color, lw=1.5)
    for o in data.rev_onsets:
        ax[0].axvline(t[o], c=STATE_COLORS_BY_NAME['reverse'], lw=0.6, alpha=0.5)
    ax[0].set_ylabel(ylab(data, True))
    ax[0].set_title(f'{data.name}: detectors compared (smoothed with the current cfg.detect; red = reversal onsets)',
                    fontsize=9, loc='left')
    for a, (name, ev) in zip(ax[1:], evs.items()):
        k = set(X.kept(ev, cfg.metrics).id)
        for r in ev.itertuples():
            y0 = 0.5 if r.kind == 'rise' else 0.0
            a.add_patch(plt.Rectangle((r.t0, y0 + 0.05), r.t1 - r.t0, 0.4, color=_kc(cfg, r.kind),
                                      alpha=0.85 if r.id in k else 0.25, lw=0))
        a.set_ylim(0, 1)
        a.set_yticks([0.25, 0.75])
        a.set_yticklabels(['fall', 'rise'], fontsize=7)
        nr, nf = (X.kept(ev, cfg.metrics).kind.value_counts().get(q, 0) for q in ('rise', 'fall'))
        a.set_ylabel(f'{name}\n{nr}↑ {nf}↓', rotation=0, ha='right', va='center', fontsize=8)
    ax[-1].set_xlabel('time from encounter (s)')
    if t_range:
        ax[0].set_xlim(*t_range)
    fig.tight_layout()
    return _save(fig, 'methods', cfg, data)


def agreement(M: pd.DataFrame, cfg: Config, data=None):
    """Fraction of row-detector events (kept) that the column detector also finds (same kind, IoU ≥ 0.5)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.2 * len(M) + 2.5, 0.9 * len(M) + 1.5))
    im = ax.imshow(M.to_numpy(float), vmin=0, vmax=1, cmap='viridis')
    for i in range(len(M)):
        for j in range(len(M)):
            v = M.iloc[i, j]
            ax.text(j, i, f'{v:.2f}' if np.isfinite(v) else '—', ha='center', va='center',
                    color='w' if (np.isfinite(v) and v < 0.6) else 'k', fontsize=8)
    ax.set_xticks(range(len(M)), M.columns, rotation=30, ha='right')
    ax.set_yticks(range(len(M)), M.index)
    ax.set_xlabel('also found by …')
    ax.set_ylabel('events of …')
    fig.colorbar(im, ax=ax, label='fraction matched')
    fig.tight_layout()
    return _save(fig, 'agreement', cfg, data)


def gallery(data, det, ev, cfg: Config, kind: str = 'fall', page: int = 0, sort: str = 't0', ids=None):
    """One panel per event (``cfg.style.gallery_rows × gallery_cols`` per page, ``page`` 0-based, sorted by
    ``sort``): raw (dots), smoothed (line), the event span, start / end levels (dotted), 10 / 50 / 90 % completion
    (ticks), the exponential fit (dashed) and reversal onsets (red ticks at the bottom). Title: id, amplitude,
    duration, 10–90 % duration, τ and its R² vs a line's R²; [short] / [edge] = excluded from summaries."""
    import matplotlib.pyplot as plt
    st, mc = cfg.style, cfg.metrics
    e = ev[ev.kind == kind] if ids is None else ev[ev.id.isin(ids)]
    e = e.sort_values(sort).reset_index(drop=True)
    per = st.gallery_rows * st.gallery_cols
    n_pages = max(1, int(np.ceil(len(e) / per)))
    e = e.iloc[page * per:(page + 1) * per]
    if not len(e):
        print(f'no {kind} events on page {page}')
        return None
    rows = int(np.ceil(len(e) / st.gallery_cols))
    fig, axes = plt.subplots(rows, st.gallery_cols, figsize=(st.width, 2.4 * rows), squeeze=False)
    t, y, s, dt = data.t, det['y'], det['s'], data.dt
    ons = data.rev_onsets
    for a, r in zip(axes.ravel(), e.itertuples()):
        sg = X.SIGN[r.kind]
        lo, hi = r.t0 - mc.pad_s, r.t1 + mc.pad_s
        m = (t >= lo) & (t <= hi)
        a.axvspan(r.t0, r.t1, color=_kc(cfg, r.kind), alpha=0.15, lw=0)
        a.plot(t[m], y[m], '.', c=st.raw_color, ms=2)
        a.plot(t[m], s[m], c=st.smooth_color, lw=1.4)
        a.axhline(r.y0, c='0.4', ls=':', lw=0.7)
        a.axhline(r.y1, c='0.4', ls=':', lw=0.7)
        a.plot([r.t0, r.t1], [r.y0, r.y1], 'o', c='k', ms=3.5)
        for lev, tl in zip(mc.levels, (r.t10, r.t50, r.t90)):
            if np.isfinite(tl):
                a.plot(r.t0 + tl, r.y0 + sg * lev * r.amp, '|', c='k', ms=9, mew=1.2)
        if mc.fit_exp and np.isfinite(getattr(r, 'tau', np.nan)):
            tt = np.linspace(0, r.t1 - r.t0 - r.fit_x0, 100)
            a.plot(r.t0 + r.fit_x0 + tt, r.y0 + sg * (r.fit_b + r.fit_A * (1 - np.exp(-tt / r.tau))), '--',
                   c=st.fit_color, lw=1.2)
        yl = a.get_ylim()
        for o in ons[(t[ons] >= lo) & (t[ons] <= hi)]:
            a.plot([t[o], t[o]], [yl[0], yl[0] + 0.08 * (yl[1] - yl[0])], c=STATE_COLORS_BY_NAME['reverse'], lw=1.5)
        a.set_ylim(yl)
        a.set_xlim(lo, hi)
        flags = ('' if r.complete else ' [edge]') + (' [short]' if r.short else '')
        tau = (f"τ {r.tau:.1f}s R² {r.tau_r2:.2f}/{r.lin_r2:.2f}" + ('' if r.tau_ok else ' (~linear: τ n/a)')
               if mc.fit_exp and np.isfinite(getattr(r, 'tau', np.nan)) else 'no fit')
        a.set_title(f'{r.id}{flags}: amp {r.amp:.2f}, {r.duration_s:.0f} s (10–90 {r.dur_10_90:.0f} s)\n{tau}',
                    fontsize=7.5, color='k' if flags == '' else '0.5')
        a.tick_params(labelsize=7)
    for a in axes.ravel()[len(e):]:
        a.axis('off')
    fig.supxlabel('time from encounter (s)', fontsize=9)
    fig.supylabel(ylab(data, True), fontsize=9)
    fig.suptitle(f"{data.name}: {kind}s, page {page + 1}/{n_pages} (sorted by {sort}); dashed = exp. fit, "
                 f"ticks = 10/50/90 % completed, red = reversal onsets", fontsize=10)
    fig.tight_layout()
    return _save(fig, f'gallery_{kind}_p{page}', cfg, data)


def aligned(data, det, ev, cfg: Config, kind: str = 'fall', window=(-20.0, 60.0)):
    """Every kept ``kind`` event aligned at its start extremum, rows sorted by duration (white dot = its end):
    (A) the signal minus its start level; (B) velocity; (C) mean ± SEM of A, thin = single events;
    (D) time-normalised shape: progress 0 → 1 against time 0 → 1 (start → end), with a straight line and the
    exponential of the median τ/duration for reference."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from ..common.events import event_triggered
    st = cfg.style
    e = X.kept(ev, cfg.metrics)
    e = e[e.kind == kind].sort_values('duration_s').reset_index(drop=True)
    if not len(e):
        print(f'no kept {kind} events')
        return None
    dt = data.dt
    lo, hi = int(round(window[0] / dt)), int(round(window[1] / dt))
    rel = np.arange(lo, hi + 1) * dt
    h = max(-lo, hi)
    full = np.arange(-h, h + 1) * dt
    sel = (full >= rel[0] - 1e-9) & (full <= rel[-1] + 1e-9)
    Y = event_triggered(det['s'], e.i0.to_numpy(int), h)[:, sel] - e.y0.to_numpy()[:, None]
    V = event_triggered(data.D['vel_lp'].to_numpy(float) * UM, e.i0.to_numpy(int), h)[:, sel]
    fig, ax = plt.subplots(1, 4, figsize=(st.width, 4.2), gridspec_kw={'width_ratios': [1.2, 1.2, 1, 1]})
    lim = np.nanpercentile(np.abs(Y), 98)
    im = ax[0].imshow(Y, aspect='auto', cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim), interpolation='nearest',
                      extent=(rel[0], rel[-1], len(e) - 0.5, -0.5))
    ax[0].scatter(e.duration_s, np.arange(len(e)), c='w', s=10, edgecolors='k', lw=0.5)
    fig.colorbar(im, ax=ax[0], label=f'S − start level [{data.units}]')
    ax[0].set_ylabel(f'{kind} # (sorted by duration)')
    vl = np.nanpercentile(np.abs(V), 98)
    im = ax[1].imshow(V, aspect='auto', cmap='coolwarm', norm=TwoSlopeNorm(0, -vl, vl), interpolation='nearest',
                      extent=(rel[0], rel[-1], len(e) - 0.5, -0.5))
    ax[1].scatter(e.duration_s, np.arange(len(e)), c='w', s=10, edgecolors='k', lw=0.5)
    fig.colorbar(im, ax=ax[1], label='velocity [µm/s]')
    with _quiet():
        mu = np.nanmean(Y, 0)
        se = np.nanstd(Y, 0) / np.sqrt(np.maximum(np.isfinite(Y).sum(0), 1))
    ax[2].plot(rel, Y.T, c=_kc(cfg, kind), lw=0.5, alpha=0.3)
    ax[2].fill_between(rel, mu - se, mu + se, color=_kc(cfg, kind), alpha=0.3, lw=0)
    ax[2].plot(rel, mu, c=_kc(cfg, kind), lw=2.2)
    ax[2].axhline(0, c='0.5', lw=0.5)
    ax[2].set_ylabel(f'S − start level [{data.units}]')
    ax[2].set_title(f'mean ± SEM (n = {len(e)})', fontsize=9)
    sg = X.SIGN[kind]
    for r in e.itertuples():
        i0, i1 = int(r.i0), int(r.i1)
        x = (data.t[i0:i1 + 1] - r.t0) / r.duration_s
        ax[3].plot(x, sg * (det['s'][i0:i1 + 1] - r.y0) / r.amp, c=_kc(cfg, kind), lw=0.6, alpha=0.5)
    xx = np.linspace(0, 1, 101)
    ax[3].plot(xx, xx, c='k', ls=':', lw=1.2, label='linear')
    q = float(np.nanmedian(e.loc[e.tau_ok.astype(bool), 'tau_over_dur'])) if 'tau_ok' in e and e.tau_ok.any() else np.nan
    if np.isfinite(q) and q > 0:
        ax[3].plot(xx, (1 - np.exp(-xx / q)) / (1 - np.exp(-1 / q)), c=st.fit_color, ls='--', lw=1.5,
                   label=f'exponential, median τ/dur = {q:.2f}')
    ax[3].set_xlabel('time from start / duration')
    ax[3].set_ylabel('fraction of amplitude completed')
    ax[3].legend(fontsize=7)
    ax[3].set_title('shape (time-normalised)', fontsize=9)
    for a in ax[:3]:
        a.axvline(0, c='k', lw=0.6, ls='--')
        a.set_xlabel(f'time from {kind} start (s)')
    fig.suptitle(f'{data.name}: {kind}s aligned at their start extremum', fontsize=10)
    fig.tight_layout()
    return _save(fig, f'aligned_{kind}', cfg, data)


def metrics(ev, cfg: Config, data=None, cols=('amp', 'duration_s', 'dur_10_90', 't50', 'shape', 'slope_max', 'tau',
                                               'tau_r2', 'snr')):
    """Rises vs falls, one dot per kept event (box = median and IQR) for each metric in ``cols``."""
    import matplotlib.pyplot as plt
    e = X.kept(ev, cfg.metrics)
    cols = [c for c in cols if c in e]
    nc = min(5, len(cols))
    nr = int(np.ceil(len(cols) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(cfg.style.width, 3.0 * nr), squeeze=False)
    rng = np.random.default_rng(0)
    for a, c in zip(axes.ravel(), cols):
        for i, kind in enumerate(X.KINDS):
            q = e[(e.kind == kind) & (e['tau_ok'].astype(bool) if c in ('tau', 'tau_r2') and 'tau_ok' in e else True)]
            v = q[c].astype(float).dropna().to_numpy()
            if not v.size:
                continue
            a.boxplot([v], positions=[i], widths=0.5, showfliers=False, medianprops=dict(color='k'))
            a.scatter(i + rng.uniform(-0.15, 0.15, v.size), v, s=14, c=_kc(cfg, kind), alpha=0.8, zorder=3)
        a.set_xticks([0, 1], [f'rise\n(n={int((e.kind == "rise").sum())})', f'fall\n(n={int((e.kind == "fall").sum())})'])
        a.set_title(X.SUMMARY_METRICS.get(c, c), fontsize=9)
        if c == 'shape':
            a.axhline(0.5, c='0.5', ls=':', lw=0.8)
        if c == 'snr':
            a.set_yscale('log')
    for a in axes.ravel()[len(cols):]:
        a.axis('off')
    fig.suptitle(f'{data.name + ": " if data is not None else ""}per-event metrics (kept events: complete, ≥ '
                 f'{cfg.detect.min_dur_s:g} s)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'metrics', cfg, data)


def metric_pairs(ev, cfg: Config, data=None, pairs=(('duration_s', 'amp'), ('amp', 'slope_max'),
                                                    ('duration_s', 'tau'), ('duration_s', 'dur_10_90'))):
    """Scatter of metric pairs (colour = kind) and the rise → fall coupling: the amplitude of each fall against
    the rise just before it, and of each rise against the fall just before it."""
    import matplotlib.pyplot as plt
    e = X.kept(ev, cfg.metrics)
    if 'tau_ok' in e:
        e = e.assign(tau=e.tau.where(e.tau_ok.astype(bool)))          # τ only where it is a measurement
    fig, axes = plt.subplots(1, len(pairs) + 1, figsize=(cfg.style.width, 3.4))
    for a, (x, y) in zip(axes, pairs):
        for kind in X.KINDS:
            q = e[e.kind == kind]
            a.scatter(q[x], q[y], s=16, c=_kc(cfg, kind), label=kind, alpha=0.85)
        a.set_xlabel(X.SUMMARY_METRICS.get(x, x))
        a.set_ylabel(X.SUMMARY_METRICS.get(y, y))
        if (x, y) == ('duration_s', 'dur_10_90'):
            m = np.nanmax(e[[x, y]].to_numpy(float)) if len(e) else 1
            a.plot([0, m], [0, m], c='0.5', ls=':', lw=0.8)
            a.plot([0, m], [0, 0.8 * m], c='0.7', ls=':', lw=0.8)
    axes[0].legend(fontsize=7)
    a = axes[-1]
    for kind in X.KINDS:
        q = e[e.kind == kind]
        a.scatter(q.prev_amp, q.amp, s=16, c=_kc(cfg, kind), label=f'{kind} vs the {"fall" if kind == "rise" else "rise"} before')
    m = np.nanmax(e[['amp', 'prev_amp']].to_numpy(float)) if len(e) else 1
    a.plot([0, m], [0, m], c='0.5', ls=':', lw=0.8)
    a.set_xlabel('amplitude of the preceding opposite excursion')
    a.set_ylabel('amplitude')
    a.legend(fontsize=6)
    fig.tight_layout()
    return _save(fig, 'metric_pairs', cfg, data)


def noise(nf: dict, ev, cfg: Config, data=None):
    """Left: amplitudes of every turning-point pair (no threshold) in the data vs in noise-only surrogates after
    the same smoothing (density, log scale); the detection threshold δ and the noise 95th percentile. Right: the
    detected events' amplitudes in units of the smoothed-noise SD."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width * 0.75, 3.6), gridspec_kw={'width_ratios': [2, 1]})
    a = ax[0]
    hi = max(np.nanmax(nf['real_amps']) if nf['real_amps'].size else 1, nf['delta'] * 1.5)
    bins = np.linspace(0, hi, 50)
    a.hist(nf['noise_amps'], bins, density=True, color='0.6', alpha=0.7, label=f"noise ({nf['model']}, {nf['n_sur']} surrogates)")
    a.hist(nf['real_amps'], bins, density=True, histtype='step', color=cfg.style.smooth_color, lw=2, label='data')
    a.axvline(nf['delta'], c='k', lw=1.5, label=f"threshold δ = {nf['delta']:.3g}")
    a.axvline(nf['amp95'], c='0.4', ls='--', lw=1, label=f"noise 95th pct = {nf['amp95']:.3g}")
    a.set_yscale('log')
    a.set_xlabel(f'amplitude of a turning-point pair [{data.units if data is not None else "units"}]')
    a.set_ylabel('density')
    a.legend(fontsize=7)
    a.set_title(f"false events / min from noise alone: {nf['fp_per_min']:.2f}  (data: {nf['real_per_min']:.2f})",
                fontsize=9)
    a = ax[1]
    e = X.kept(ev, cfg.metrics)
    rng = np.random.default_rng(0)
    for i, kind in enumerate(X.KINDS):
        v = (e.loc[e.kind == kind, 'amp'] / nf['sd_smooth']).to_numpy(float)
        a.scatter(i + rng.uniform(-0.15, 0.15, v.size), v, c=_kc(cfg, kind), s=14)
    a.axhline(nf['delta'] / nf['sd_smooth'], c='k', lw=1.2)
    a.axhline(nf['amp95'] / nf['sd_smooth'], c='0.4', ls='--', lw=1)
    a.set_xticks([0, 1], X.KINDS)
    a.set_yscale('log')
    a.set_ylabel('amplitude / smoothed-noise SD')
    fig.tight_layout()
    return _save(fig, 'noise_floor', cfg, data)


def sweep(sw: pd.DataFrame, cfg: Config, data=None, method: str = None,
          cols=('n', 'med_duration_s', 'med_amp', 'med_tau')):
    """Heatmaps over smoothing window × prominence for rises (top) and falls (bottom): number of kept events and
    median metrics. Box = the current cfg.detect setting. Look for plateaus."""
    import matplotlib.pyplot as plt
    method = method or cfg.detect.method
    s = sw[sw.method == method]
    labels = {'n': 'kept events', 'med_duration_s': 'median duration (s)', 'med_amp': 'median amplitude',
              'med_tau': 'median τ (s)', 'med_dur_10_90': 'median 10–90 % (s)', 'med_slope_max': 'median max slope',
              'med_t50': 'median t50 (s)'}
    fig, axes = plt.subplots(2, len(cols), figsize=(cfg.style.width, 6.4), squeeze=False)
    for i, kind in enumerate(X.KINDS):
        for j, c in enumerate(cols):
            P = s[s.kind == kind].pivot(index='smooth_s', columns='prominence', values=c)
            a = axes[i, j]
            im = a.imshow(P.to_numpy(float), aspect='auto', origin='lower', cmap='viridis')
            for (yy, xx), v in np.ndenumerate(P.to_numpy(float)):
                if np.isfinite(v):
                    a.text(xx, yy, f'{v:.0f}' if c == 'n' or v >= 10 else f'{v:.2g}', ha='center', va='center',
                           fontsize=6.5, color='w')
            a.set_xticks(range(P.shape[1]), [f'{v:g}' for v in P.columns], fontsize=7)
            a.set_yticks(range(P.shape[0]), [f'{v:g}' for v in P.index], fontsize=7)
            if cfg.detect.smooth_s in P.index and cfg.detect.prominence in P.columns:
                yy, xx = list(P.index).index(cfg.detect.smooth_s), list(P.columns).index(cfg.detect.prominence)
                a.add_patch(plt.Rectangle((xx - 0.5, yy - 0.5), 1, 1, fill=False, ec='r', lw=2))
            a.set_title(f'{kind}s: {labels.get(c, c)}', fontsize=9)
            a.set_xlabel(f'prominence (× {cfg.detect.prom_mode})')
            a.set_ylabel('smoothing window (s)')
            fig.colorbar(im, ax=a)
    fig.suptitle(f'{data.name + ": " if data is not None else ""}parameter sweep, method = {method}', fontsize=10)
    fig.tight_layout()
    return _save(fig, f'sweep_{method}', cfg, data)


def robustness(data, det, rob: pd.DataFrame, cfg: Config):
    """Top: the signal with each event shaded by its robustness (fraction of smoothing × prominence × method
    settings that also find it). Bottom: robustness per event, overall (bar) and per method (markers)."""
    import matplotlib.pyplot as plt
    st = cfg.style
    fig, ax = plt.subplots(2, 1, figsize=(st.width, 6.2), gridspec_kw={'height_ratios': [1.6, 1]})
    cmap = plt.get_cmap('viridis')
    t = data.t
    for r in rob.itertuples():
        ax[0].axvspan(r.t0, r.t1, color=cmap(r.robust), alpha=0.55, lw=0)
        ax[0].text(0.5 * (r.t0 + r.t1), max(r.y0, r.y1), r.id, ha='center', va='bottom', fontsize=7)
    ax[0].plot(t, det['y'], c=st.raw_color, lw=0.6)
    ax[0].plot(t, det['s'], c='k', lw=1.4)
    ax[0].set_ylabel(ylab(data, True))
    ax[0].set_xlabel('time from encounter (s)')
    sm_ = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    fig.colorbar(sm_, ax=ax[0], label='robustness')
    x = np.arange(len(rob))
    ax[1].bar(x, rob.robust, color=[_kc(cfg, k) for k in rob.kind], alpha=0.6)
    mk = {'zigzag': 'o', 'find_peaks': 's', 'derivative': '^'}
    for c in [c for c in rob if c.startswith('robust_')]:
        m = c.replace('robust_', '')
        ax[1].plot(x, rob[c], mk.get(m, 'd'), c='k', ms=4, mfc='none', label=m)
    ax[1].set_xticks(x, rob.id, rotation=90, fontsize=7)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel('fraction of settings')
    ax[1].legend(fontsize=7, ncol=3)
    fig.suptitle(f'{data.name}: robustness of each event ({int(rob.n_settings.iloc[0]) if len(rob) else 0} settings)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'robustness', cfg, data)


def legacy(data, det, ev, leg: dict, cfg: Config):
    """The legacy code on the same trace: decay_compare.falls_of falls (bars), decay_compare.decays_of decay
    onsets (purple ticks; filled = a reversal followed within 10 s), signal_behavior.find_events peaks / troughs,
    against the current detection (shaded)."""
    import matplotlib.pyplot as plt
    st = cfg.style
    t = data.t
    fig, ax = plt.subplots(2, 1, figsize=(st.width, 5.5), sharex=True, gridspec_kw={'height_ratios': [2.2, 1]})
    a = ax[0]
    _shade(a, ev, cfg, label=True)
    a.plot(t, det['y'], c=st.raw_color, lw=0.6)
    a.plot(t, leg['s'], c='0.2', lw=1.0, label='decay_compare smoothing (5 s)')
    a.plot(t, data.D['S_s'], c=st.smooth_color, lw=1.0, ls='--', label=f'S_s (prep {cfg.prep.smooth_s:g} s)')
    a.plot(t[leg['peaks']], data.D['S_s'].to_numpy()[leg['peaks']], 'v', c='k', label='find_events peaks')
    a.plot(t[leg['troughs']], data.D['S_s'].to_numpy()[leg['troughs']], '^', c='0.5', label='find_events troughs')
    a.set_ylabel(ylab(data, True))
    a.legend(fontsize=7, ncol=3)
    a = ax[1]
    for r in leg['falls'].itertuples():
        a.add_patch(plt.Rectangle((r.t0, 0.55), r.t1 - r.t0, 0.35, color=cfg.style.fall_color, alpha=0.7, lw=0))
    if len(leg['decays']):
        for r in leg['decays'].itertuples():
            a.plot([r.t, r.t], [0.1, 0.45], c=cfg.style.fall_color, lw=2 if r.label else 0.8,
                   alpha=1 if r.label else 0.6)
    a.set_yticks([0.27, 0.72], ['decays_of\n(onsets)', 'falls_of'])
    a.set_ylim(0, 1)
    a.set_xlabel('time from encounter (s)')
    fig.suptitle(f"{data.name}: legacy code on this trace — {len(leg['falls'])} falls_of falls, "
                 f"{len(leg['decays'])} decays_of decays, {len(leg['peaks'])} / {len(leg['troughs'])} find_events "
                 f"peaks / troughs", fontsize=10)
    fig.tight_layout()
    return _save(fig, 'legacy', cfg, data)


# ============================================================================= behaviour
def _mean_band(a, rel, W, c, label=None, alpha_single=0.25):
    with _quiet():
        mu = np.nanmean(W, 0)
        se = np.nanstd(W, 0) / np.sqrt(np.maximum(np.isfinite(W).sum(0), 1))
    if len(W):
        a.plot(rel, W.T, c=c, lw=0.4, alpha=alpha_single)
    a.fill_between(rel, mu - se, mu + se, color=c, alpha=0.3, lw=0)
    a.plot(rel, mu, c=c, lw=2, label=label)


def reversal_triggered(rt: dict, data, cfg: Config):
    """S (baseline-subtracted), dS/dt and velocity around every reversal onset: thin = single onsets, thick =
    mean ± SEM."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(cfg.style.width, 3.6))
    rel = rt['rel']
    _mean_band(ax[0], rel, rt['S'], cfg.style.smooth_color)
    ax[0].axvspan(*rt['base'], color='0.9', lw=0)
    ax[0].set_ylabel(f'S − baseline [{data.units}]')
    _mean_band(ax[1], rel, rt['dS'], 'purple')
    ax[1].set_ylabel('dS/dt [units/s]')
    _mean_band(ax[2], rel, rt['vel'] * UM, 'k')
    ax[2].set_ylabel('velocity [µm/s]')
    for a in ax:
        a.axvline(0, c='r', lw=0.8)
        a.axhline(0, c='0.5', lw=0.5)
        a.set_xlabel('time from reversal onset (s)')
    fig.suptitle(f"{data.name}: around {len(rt['onsets'])} reversal onsets ({cfg.prep.reversal_rule} rule; "
                 f"grey = baseline window)", fontsize=10)
    fig.tight_layout()
    return _save(fig, 'reversal_triggered', cfg, data)


def hazard(hz: pd.DataFrame, data, cfg: Config, horizon_s: float = 10.0):
    """P(a reversal begins within the horizon) by dS/dt bin (not reversing), against the shifted-onset null."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.fill_between(hz.dS_mid, hz.null_lo, hz.null_hi, color='0.85', lw=0, label='shift null 95 %')
    ax.plot(hz.dS_mid, hz.null_mean, c='0.5', lw=1)
    ax.plot(hz.dS_mid, hz.p_onset, 'o-', c=STATE_COLORS_BY_NAME['reverse'], lw=2, label='data')
    ax.axvline(0, c='0.5', lw=0.5)
    ax.set_xlabel('dS/dt [units/s] (equal-count bins)')
    ax.set_ylabel(f'P(reversal onset within {horizon_s:g} s)')
    ax.legend(fontsize=8)
    ax.set_title(f'{data.name}: reversal hazard by the slope of S', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'hazard', cfg, data)


def phase(ph: dict, data, cfg: Config, ax=None):
    """Reversal-onset rate per minute in each phase bin of the rises / falls (0 = start extremum, 1 = end), with
    the shifted-onset null; bars = time spent in each bin."""
    import matplotlib.pyplot as plt
    phs = ph if isinstance(ph, (list, tuple)) else [ph]
    fig, axes = plt.subplots(1, len(phs), figsize=(5.2 * len(phs), 3.8), squeeze=False)
    for a, p in zip(axes[0], phs):
        b = p['bins']
        cen = 0.5 * (b[1:] + b[:-1])
        w = np.diff(b)
        a2 = a.twinx()
        a2.bar(cen, p['occupancy_s'], width=w * 0.9, color='0.92', zorder=0)
        a2.set_ylabel('time in bin (s)', color='0.5')
        a.set_zorder(a2.get_zorder() + 1)
        a.patch.set_visible(False)
        a.fill_between(cen, p['null_lo'], p['null_hi'], color='0.75', alpha=0.6, lw=0, label='shift null 95 %')
        a.plot(cen, p['rate_per_min'], 'o-', c=_kc(cfg, p['kind']), lw=2, label='data')
        a.set_xlabel(f"fraction of the {p['kind']} completed")
        a.set_ylabel('reversal onsets / min')
        a.set_title(f"{p['kind']}s: {p['n_inside']} of {p['n_onsets']} onsets inside, {p['frac_time']:.0%} of the time",
                    fontsize=9)
        a.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, 'phase', cfg, data)


def tau_sweep(ts: pd.DataFrame, data, cfg: Config):
    """corr(S, LI_τ(velocity)) against the integration time τ (τ = 0: velocity itself), with the shift null."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.8))
    if 'null_lo' in ts:
        ax.fill_between(ts.tau, ts.null_lo, ts.null_hi, color='0.85', lw=0, label='shift null 95 %')
    ax.plot(ts.tau, ts.r, 'o-', c=cfg.style.smooth_color, lw=2, label='data')
    ax.axhline(0, c='0.5', lw=0.5)
    ax.set_xlabel('integration time τ (s)')
    ax.set_ylabel('r = corr(S, LI_τ(velocity))')
    ax.legend(fontsize=8)
    ax.set_title(f'{data.name}: does S follow integrated velocity?', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'tau_sweep', cfg, data)


def integration(intg: pd.DataFrame, data, cfg: Config):
    import matplotlib.pyplot as plt
    a_ = intg.attrs
    fig, ax = plt.subplots(figsize=(cfg.style.width, 3.2))
    ax.plot(intg.t, intg.S, c=cfg.style.smooth_color, lw=1, label='S')
    ax.plot(intg.t, intg.fit, c='k', lw=1.3, label=f"g · LI_{a_['tau']:g}s(v) + c  (r = {a_['r']:.2f})")
    ax.set_xlabel('time from encounter (s)')
    ax.set_ylabel(ylab(data, True))
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, 'integration', cfg, data)


def eta(tab: pd.DataFrame, traces: dict, data, cfg: Config):
    """S around reverse and forward onsets (baseline −20…−5 s removed); amplitude = mean 0…20 s, with its
    shifted-onset null 95 % range in the legend."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(traces), figsize=(5.2 * len(traces), 3.6), sharey=True)
    for a, (ev, (rel, tr)) in zip(np.atleast_1d(ax), traces.items()):
        r = tab.loc[ev]
        a.plot(rel, tr, c=STATE_COLORS_BY_NAME[ev], lw=2,
               label=f"amp {r.amp:.3g} (null {r.null_lo:.2g}…{r.null_hi:.2g}, p = {r.p:.3f}, n = {r.n_events})")
        a.axvspan(-20, -5, color='0.92', lw=0)
        a.axvspan(0, 20, color='0.97', lw=0)
        a.axvline(0, c='k', lw=0.6)
        a.axhline(0, c='0.5', lw=0.5)
        a.set_xlabel(f'time from {ev} onset (s)')
        a.legend(fontsize=7)
    np.atleast_1d(ax)[0].set_ylabel(f'S − baseline [{data.units}]')
    fig.tight_layout()
    return _save(fig, 'eta', cfg, data)


def gain(lags, slopes, gtab: pd.DataFrame, data, cfg: Config):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(lags, slopes, 'o-', c='k', lw=1.5)
    if len(gtab) and 'null95' in gtab:
        ax.axhspan(-gtab.null95.iloc[0], gtab.null95.iloc[0], color='0.88', lw=0, label='shift null 95 % (max over lags)')
    ax.axhline(0, c='0.5', lw=0.5)
    ax.axvline(0, c='0.5', lw=0.5)
    ax.set_xlabel('lag L (s): velocity at t − L predicts S at t')
    ax.set_ylabel(f'ΔS per SD of velocity [{data.units}]')
    ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, 'gain', cfg, data)


# ============================================================================= didactic
TOY_REGIONS = ((25, 100, '(1) two swings 25 s apart'), (125, 265, '(2) a slow swing'),
               (265, 420, '(3) a fast transient on a flat baseline'))


def toy_trace(dt: float = 0.525, seed: int = 0, noise: float = 0.03):
    """A synthetic signal with the situations that separate the detectors, plus small white noise:
    (1) two peaks 25 s apart with a full-depth trough between them (a 40 s minimum distance or 20 s smoothing merges
    them); (2) a slow swing (max slope ≈ 0.03 / s: below a 0.05 / s derivative threshold); (3) a fast transient
    after a long flat stretch (extremum-to-extremum durations absorb the flat part; t10–t90 does not)."""
    t = np.arange(0, 420, dt)
    g = lambda c, w, a: a * np.exp(-0.5 * ((t - c) / w) ** 2)          # noqa: E731
    y = g(50, 6, 1.0) + g(75, 6, 1.0) + g(190, 22, 1.0) + g(320, 7, 1.0)
    return t, y + np.random.default_rng(seed).normal(0, noise, t.size)


def didactic_detectors(cfg: Config, variants: dict | None = None, prominence: float = 0.3):
    """The toy trace through each detector (rows), every detector at the same absolute threshold: ▼ / ▲ = extrema
    found (✕ = found but not used by any reported pair), bars = the rises (orange, upper) and falls (purple, lower)
    it reports (faint = cut by the trace edge). Returns (fig, table of every reported event with its duration and
    10–90 % duration)."""
    import matplotlib.pyplot as plt
    from .config import MetricsCfg, PRESETS
    variants = variants or {k: PRESETS[k] for k in ('signal_behavior', 'decay_compare', 'zigzag', 'derivative')}
    t, y = toy_trace()
    dt = t[1] - t[0]
    D0 = pd.DataFrame({'t': t, 'state': 0.0, 'vel_lp': 0.0, 'velocity': 0.0, 'rev': 0.0})
    fig, axes = plt.subplots(len(variants), 1, figsize=(cfg.style.width, 1.9 * len(variants)), sharex=True)
    rows = []
    for a, (name, ov) in zip(axes, variants.items()):
        c = cfg.with_(detect={**ov, 'prom_mode': 'abs', 'prominence': prominence})
        det = X.detect(y, dt, c.detect, t=t)
        ev = X.measure(det, D0, MetricsCfg(fit_exp=False))
        rows.append(ev.assign(detector=name)[['detector', 'id', 'kind', 't0', 't1', 'duration_s', 'dur_10_90', 'amp',
                                              'complete']])
        a.plot(t, y, c=cfg.style.raw_color, lw=0.6)
        a.plot(t, det['s'], c='k', lw=1.3)
        used = set(ev.i0) | set(ev.i1)
        E = det['extrema']
        for typ, mk in (('peak', 'v'), ('trough', '^')):
            e = E[E.type == typ]
            a.scatter(e.t, e.y, marker=mk, c='k', s=26, zorder=5)
            dr = e[~e.i.isin(used)]
            a.scatter(dr.t, dr.y, marker='x', c='r', s=60, zorder=6)
        lo, hi = np.nanmin(y), np.nanmax(y)
        for r in ev.itertuples():
            yb = lo - (0.10 if r.kind == 'rise' else 0.22) * (hi - lo)
            a.plot([r.t0, r.t1], [yb, yb], c=_kc(cfg, r.kind), lw=5, solid_capstyle='butt',
                   alpha=1 if r.complete else 0.35)
        n = ev.kind.value_counts()
        a.set_title(f"{name}: {c.detect.method}, smoothing {c.detect.smooth_s:g} s"
                    + (f", min distance {c.detect.min_sep_s:g} s" if c.detect.method == 'find_peaks' else '')
                    + (f", |dS/dt| > {c.detect.slope_thr:g}/s" if c.detect.method == 'derivative' else '')
                    + f" — {n.get('rise', 0)} rises, {n.get('fall', 0)} falls", fontsize=9, loc='left')
        for x0, x1, lab in TOY_REGIONS:
            a.axvspan(x0, x1, color='0.96', lw=0, zorder=0)
            a.text(x0 + 2, hi, lab, fontsize=7, va='top', color='0.4')
        a.set_ylim(lo - 0.3 * (hi - lo), hi + 0.05 * (hi - lo))
    axes[-1].set_xlabel('time (s)')
    fig.suptitle(f'synthetic trace, threshold δ = {prominence:g} for every detector', fontsize=10)
    fig.tight_layout()
    return fig, pd.concat(rows, ignore_index=True)
