"""Figures of notebook 17, part 1: bending, features, the models and what their states look like (video, movies).

Signal figures (states / bending against S and the kymograph) are in ``figures_signal``.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ..common.style import STATE_COLORS_BY_NAME, savefig
from ..kinematics import catalog as CT
from ..kinematics.figures import C_PHEAD, C_S, C_SPEED, UM, _crop, _plt
from ..kinematics.figures_catalog import _draw_worm, _ffmpeg, _frames, _head_mask, _scalebar
from . import bends as BD, data as SD, features as FT, model as MD

C_NOSE = '#e6550d'       # orange
C_HEAD = C_PHEAD         # magenta
C_BODY = '#2166ac'       # blue
ANGLE_COLORS = {'nose': C_NOSE, 'head': C_HEAD, 'body': C_BODY}
MODEL_TITLES = {'loco': 'locomotion states', 'head': 'head states', 'nose': 'nose states', 'joint': 'joint states'}


def _save(fig, name, cfg, d=None):
    if cfg.style.save:
        savefig(fig, f'{d.name}_{name}' if d is not None else name, 'states', formats=tuple(cfg.style.formats))
    return fig


def _vel_states(ax, D):
    t = D['t'].to_numpy(float)
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        ax.fill_between(t, 0, 1, where=(D['state'] == k).to_numpy(), color=STATE_COLORS_BY_NAME[name], lw=0,
                        step='mid', alpha=0.25, transform=ax.get_xaxis_transform(), label=name)


def strip(ax, t, state, colors, y0=0.0, y1=1.0):
    """Coloured state strip (runs of one state as rectangles) between y0 and y1 (axes fraction)."""
    s = np.asarray(state, int)
    cuts = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        if s[a] >= 0:
            ax.axvspan(t[a], t[min(b, len(t) - 1)], ymin=y0, ymax=y1, color=colors[s[a]], lw=0)


def _legend(ax, M, **kw):
    from matplotlib.patches import Patch
    kw.setdefault('fontsize', 7)
    ax.legend(handles=[Patch(color=c, label=f'{k}: {n}') for k, (c, n) in enumerate(zip(M.colors, M.names))], **kw)


def busiest(d, t_len: float = 60.0, col: str = 'p_all') -> tuple:
    """(t0, t1) of the t_len window with the most movement (default example window)."""
    t, y = d.t, np.nan_to_num(d.D[col].to_numpy(float))
    n = max(1, int(round(t_len / d.dt)))
    if len(y) <= n:
        return float(t[0]), float(t[-1])
    c = np.convolve(y, np.ones(n), 'valid')
    i = int(np.argmax(c))
    return float(t[i]), float(t[i + n - 1])


# ============================================================================= bending
def bend_diagram(d, cfg, k: int | None = None):
    """One video frame, three times: the points and the two vectors of the nose, head and body angle."""
    plt = _plt()
    kin, B = d.extra['kin'], d.extra['bends']
    raw = B['raw']
    if k is None:
        w = np.flatnonzero(SD.window20(d) & np.isfinite(B['b_nose']) & np.isfinite(B['b_body']))
        score = np.abs(B['b_nose'][w]) / 20 + np.abs(B['b_head'][w]) / 20 + np.abs(B['b_body'][w]) / 40
        k = int(w[np.argsort(score)[int(0.9 * len(w))]])               # a clearly bent, but ordinary, frame
    img = kin.images([k])[0]
    pts = raw['points'][k]                                             # nose, n1, n2, h1, h2, b1, b2
    spl = kin.splines[k]
    fig, ax = plt.subplots(1, 3, figsize=(cfg.style.width, cfg.style.width / 3 + 0.4))
    sets = (('nose', 1, 2, f'vertex {cfg.bend.nose_um[0]:g} µm, back point {cfg.bend.nose_um[1]:g} µm'),
            ('head', 3, 4, f'vertex {cfg.bend.head_um[0]:g} µm (~grinder), back point {cfg.bend.head_um[1]:g} µm'),
            ('body', 5, 6, f'vertex {raw["s_um"][5]:g} µm, back point {raw["s_um"][6]:g} µm'))
    for a, (name, iv, ib, txt) in zip(ax, sets):
        v, b_, nose = pts[iv], pts[ib], pts[0]
        sel = np.array([nose, v, b_])
        margin = {'nose': 45, 'head': 60, 'body': 40}[name]
        crop, (r0, c0) = _crop(img, sel if name != 'body' else spl, margin=margin)
        a.imshow(crop, cmap='gray')
        a.plot(spl[:, 1] - c0, spl[:, 0] - r0, color='#ffd92f', lw=0.8, alpha=0.7)
        c = ANGLE_COLORS[name]
        a.annotate('', xy=(nose[1] - c0, nose[0] - r0), xytext=(v[1] - c0, v[0] - r0),
                   arrowprops=dict(arrowstyle='-|>', color=c, lw=2))
        a.annotate('', xy=(v[1] - c0, v[0] - r0), xytext=(b_[1] - c0, b_[0] - r0),
                   arrowprops=dict(arrowstyle='-|>', color='w', lw=2))
        ref = v + (v - b_) / np.linalg.norm(v - b_) * np.linalg.norm(nose - v)       # straight-ahead reference
        a.plot([v[1] - c0, ref[1] - c0], [v[0] - r0, ref[0] - r0], '--', color='w', lw=1)
        a.plot([p[1] - c0 for p in sel], [p[0] - r0 for p in sel], 'o', color='w', mec='k', ms=5)
        a.set_title(f'{name} angle = {B["raw"][f"b_{name}"][k]:+.0f}°\n{txt}', fontsize=9, color='k')
        a.set_xlim(0, crop.shape[1]); a.set_ylim(crop.shape[0], 0)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f'{d.name}, t = {kin.t[k]:.1f} s: bending angle = the turn from the white arrow (back point → '
                 'vertex) to the coloured arrow (vertex → nose tip); dashed = straight ahead (0°)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'bend_diagram', cfg, d)


def bend_events(d, cfg, which: str = 'nose', t_range: tuple | None = None):
    """b(t) at 20 Hz with its extrema and the bending events (the paper's Fig. 5), then frequency and amplitude."""
    plt = _plt()
    B, kin = d.extra['bends'], d.extra['kin']
    t0, t1 = t_range or busiest(d, 40.0)
    w = (kin.t >= t0) & (kin.t <= t1)
    b, t = B[f'b_{which}'], kin.t
    ev = B['events'][which]
    ev = ev[(ev.t_ep >= t0) & (ev.t_sp <= t1)]
    c = ANGLE_COLORS[which]
    fig, ax = plt.subplots(3, 1, figsize=(cfg.style.width, 7.2), sharex=True, height_ratios=[2.2, 1, 1])
    a = ax[0]
    a.plot(t[w], B['raw'][f'b_{which}'][w], color='0.8', lw=0.6, label='raw (every frame)')
    a.plot(t[w], b[w], color=c, lw=1.2, label='despiked + smoothed')
    a.axhline(0, color='k', lw=0.5)
    ix, kind = BD.extrema(np.where(w, b, np.nan), B['prom'][which])
    a.plot(t[ix], b[ix], 'o', color='k', ms=3, label='extrema')
    for e in ev.itertuples():
        col = '#1b7837' if e.crit == 1 else '#762a83'
        a.plot([e.t_sp, e.t_mp, e.t_ep], [e.sp, e.mp, e.ep], '-', color=col, lw=2, alpha=0.5)
    a.plot([], [], '-', color='#1b7837', lw=2, alpha=0.5, label='event, criterion 1 (crosses the midline)')
    a.plot([], [], '-', color='#762a83', lw=2, alpha=0.5, label=f'event, criterion 2 (same side, swing > '
                                                                f'{cfg.bend.alpha:g} × start)')
    a.set_ylabel(f'{which} angle (deg)\n+ / − = the two sides')
    a.legend(fontsize=7, ncol=3, loc='upper left')
    a.set_title(f'{d.name}: {which} bending events = three consecutive extrema (start, middle, end). An extremum '
                f'counts when it stands out by ≥ {B["prom"][which]:.1f}° (jitter SD {B["jitter"][f"b_{which}"]:.1f}°)',
                fontsize=10)
    ax[1].plot(t[w], B[f'{which}_freq'][w], color=c)
    ax[1].set_ylabel(f'frequency (Hz)\n{cfg.bend.win_s:g} s window')
    ax[2].plot(t[w], B[f'{which}_amp'][w], color=c)
    ax[2].set_ylabel('amplitude (deg)\n|start − middle|')
    ax[2].set_xlabel('time from encounter (s)')
    ax[2].set_xlim(t0, t1)
    fig.tight_layout()
    return _save(fig, f'bend_events_{which}', cfg, d)


def bend_overview(d, cfg):
    """Whole recording on the volume clock: velocity, bending frequency and amplitude, the 0-1 amounts, S."""
    plt = _plt()
    D, t = d.D, d.t
    fig, ax = plt.subplots(5, 1, figsize=(cfg.style.width, 10), sharex=True)
    ax[0].plot(t, D['vel_lp'] * UM, 'k', lw=0.8)
    ax[0].axhline(0, color='0.5', lw=0.5)
    _vel_states(ax[0], D)
    ax[0].set_ylabel('velocity (µm/s)')
    ax[0].legend(fontsize=7, ncol=3, loc='upper right')
    for a, (cols, yl) in zip(ax[1:4], ((('nose_freq', 'head_freq'), 'bending frequency (Hz)'),
                                        (('nose_amp', 'head_amp'), 'bending amplitude (deg)'),
                                        (('p_nose', 'p_headbend', 'p_head', 'p_all'), 'amount (0–1)'))):
        for c in cols:
            col = C_NOSE if 'nose' in c else C_HEAD if c in ('head_freq', 'head_amp', 'p_headbend') else \
                '#7a0177' if c == 'p_head' else 'k'
            a.plot(t, D[c], color=col, lw=0.9, alpha=0.9, label=BD.LABELS.get(c, {'p_head': 'P(move_head)',
                                                                                   'p_all': 'P(move_all)'}.get(c, c)))
        a.set_ylabel(yl)
        a.legend(fontsize=7, ncol=4, loc='upper right')
    ax[4].plot(t, d.y, color=C_S, lw=0.9)
    ax[4].set_ylabel(f'S ({d.units})')
    ax[4].set_xlabel('time from encounter (s)')
    ax[0].set_title(f'{d.name}: nose and head bending over the recording (orange = nose, magenta = head)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'bend_overview', cfg, d)


def bend_checks(d, cfg):
    """Is the measurement sound? (a) spline head angle vs the independent DLC keypoint angle; (b) nose vs head angle;
    (c) event cycle durations; (d) bending frequency by direction of travel."""
    plt = _plt()
    B, kin, w = d.extra['bends'], d.extra['kin'], SD.window20(d)
    fig, ax = plt.subplots(1, 4, figsize=(cfg.style.width, 3.7))
    a = ax[0]
    x, y = B['b_head'][w], B['b_kp'][w]
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() > 50:
        a.hexbin(x[ok], y[ok], gridsize=45, cmap='Greys', mincnt=1, bins='log')
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        a.set_title(f'(a) head angle: spline vs DLC keypoints\nr = {r:.2f} ({ok.mean():.0%} of frames)', fontsize=9)
    else:
        a.set_title('(a) no confident DLC keypoints', fontsize=9)
    a.set_xlabel('spline head angle (deg)'); a.set_ylabel('DLC angle: grinder → metacorpus → nose (deg)')
    a = ax[1]
    x, y = B['b_head'][w], B['b_nose'][w]
    ok = np.isfinite(x) & np.isfinite(y)
    a.hexbin(x[ok], y[ok], gridsize=45, cmap='Greys', mincnt=1, bins='log')
    r = np.corrcoef(x[ok], y[ok])[0, 1]
    a.set_title(f'(b) nose vs head angle: r = {r:.2f}\n(slope {B["nose_head_slope"]:.2f}: removed in "nose, head removed")',
                fontsize=9)
    a.set_xlabel('head angle (deg)'); a.set_ylabel('nose angle (deg)')
    a = ax[2]
    bins = np.linspace(0, cfg.bend.max_cycle_s, 31)
    for name in ('nose', 'head'):
        ev = B['events'][name]
        ev = ev[(ev.t_sp >= d.t[0]) & (ev.t_ep <= d.t[-1])]
        a.hist(ev.dur_s, bins=bins, histtype='step', color=ANGLE_COLORS[name], lw=1.5,
               label=f'{name}: {len(ev)} events, median {ev.dur_s.median():.1f} s')
    a.set_xlabel('duration of one event, start → end (s)'); a.set_ylabel('events')
    a.set_title('(c) how long one bending cycle takes', fontsize=9)
    a.legend(fontsize=7)
    a = ax[3]
    st = d.D['state'].to_numpy()
    for i, (k, nm) in enumerate(((1, 'forward'), (0, 'pause'), (-1, 'reverse'))):
        for j, (c, colr) in enumerate((('nose_freq', C_NOSE), ('head_freq', C_HEAD))):
            v = d.D[c].to_numpy(float)[st == k]
            v = v[np.isfinite(v)]
            if v.size:
                a.bar(i + (j - 0.5) * 0.36, v.mean(), 0.34, color=colr, yerr=v.std() / np.sqrt(max(1, v.size * d.dt / 5)),
                      label=('nose', 'head')[j] if i == 0 else None)
    a.set_xticks(range(3), ['forward', 'pause', 'reverse'])
    a.set_ylabel('bending frequency (Hz)')
    a.set_title('(d) frequency by direction of travel\n(mean; bars = SEM over ~5 s blocks)', fontsize=9)
    a.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, 'bend_checks', cfg, d)


# ============================================================================= features
def arc_valid(d, cfg, arcs=(500.0, 600.0, 650.0, 700.0)):
    """Fraction of NIR frames whose first ``arc`` µm are inside the image (usable for posture / curvature)."""
    import dataclasses
    plt = _plt()
    kin = d.extra['kin']
    fr = [float(kin.body(dataclasses.replace(cfg.kin, arc_um=a))[1][SD.window20(d)].mean()) for a in arcs]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    bars = ax.bar([f'{a:g}' for a in arcs], fr, color=['0.6' if not np.isclose(a, cfg.feat.arc_um) else C_BODY for a in arcs])
    ax.bar_label(bars, [f'{f:.0%}' for f in fr], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel('µm from the nose analysed'); ax.set_ylabel('fraction of frames usable')
    ax.set_title(f'{d.name}: longer stretch = more of the body, fewer usable frames\n(blue = feat.arc_um)', fontsize=9)
    fig.tight_layout()
    return _save(fig, 'arc_valid', cfg, d), pd.Series(fr, index=arcs, name='usable fraction')


def feature_traces(d, cfg, t_range: tuple | None = None):
    """The standardised features over an example window (rows = features, grouped by block; colour = robust SDs
    from this worm's median) with the velocity on top."""
    plt = _plt()
    kin = d.extra['kin']
    X = d.extra['feat_raw']
    F = FT.Features()
    Z, _ = FT.standardise(X, cfg.feat.clip, F.pooled)
    t0, t1 = t_range or busiest(d, 90.0)
    w = (kin.t >= t0) & (kin.t <= t1)
    order = [(b, c) for b in ('travel', 'posture', 'curv', 'head', 'nose') for c in F.blocks[b]]
    M = Z.loc[w, [c for _, c in order]].to_numpy(float).T
    fig, ax = plt.subplots(2, 1, figsize=(cfg.style.width, 0.21 * len(order) + 2.6), sharex=True,
                           height_ratios=[1, 0.21 * len(order) / 1.3], layout='constrained')
    ax[0].plot(kin.t[w], X['vel'][w], 'k', lw=0.8)
    ax[0].axhline(0, color='0.5', lw=0.5)
    ax[0].set_ylabel('velocity (µm/s)')
    im = ax[1].imshow(M, aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3, interpolation='nearest',
                      extent=[t0, t1, len(order) - 0.5, -0.5])
    ax[1].set_yticks(range(len(order)), [c for _, c in order], fontsize=7)
    edge = 0
    for b in ('travel', 'posture', 'curv', 'head', 'nose'):
        n = len(F.blocks[b])
        ax[1].axhline(edge - 0.5, color='k', lw=0.8)
        ax[1].text(t1, edge + n / 2 - 0.5, f' {b}', va='center', fontsize=8, fontweight='bold')
        edge += n
    ax[1].set_xlabel('time from encounter (s)')
    fig.colorbar(im, ax=ax[1], label='robust SDs from the median (velocity, wave_rot: from 0)', shrink=0.6, pad=0.06)
    ax[0].set_title(f'{d.name}: the features the classifiers see (20 Hz)', fontsize=10)
    return _save(fig, 'feature_traces', cfg, d)


# ============================================================================= choosing the model
def k_selection(cfg, models=MD.MODELS):
    """Held-out log-likelihood per frame against the number of states (worms left out in folds), with the chosen K;
    below, how reproducible the states are (two random starts) and how close the time-free GMM labels are."""
    plt = _plt()
    models = [m for m in models if os.path.exists(MD.model_path(m))]
    fig, ax = plt.subplots(2, len(models), figsize=(cfg.style.width, 6), squeeze=False, sharex='col')
    for j, m in enumerate(models):
        M = MD.Model(m)
        c = MD.k_curve(m)
        a = ax[0, j]
        a.errorbar(c.k, c.heldout, c.heldout_sem, color='k', marker='o', capsize=2, label='held-out worms')
        a.plot(c.k, c.train, color='0.6', marker='.', ls='--', label='all worms (training)')
        a.axvline(M.k, color='r', lw=1.5, label=f'K = {M.k} ({"automatic" if M.auto else "fixed"})')
        a.set_title(f'{MODEL_TITLES[m]} ({len(M.cols)} features)', fontsize=10)
        a.set_ylabel('log-likelihood per frame' if j == 0 else '')
        a.legend(fontsize=7)
        b = ax[1, j]
        b.plot(c.k, c.seed_ari, 'o-', color='#1b7837', label='two random starts agree (ARI)')
        b.plot(c.k, c.gmm_ari, 's-', color='#762a83', label='HMM vs GMM labels (ARI)')
        b.axvline(M.k, color='r', lw=1.5)
        b.set_ylim(0, 1.05)
        b.set_xlabel('number of states K'); b.set_ylabel('agreement (1 = identical)' if j == 0 else '')
        b.legend(fontsize=7)
    fig.suptitle('How many states? Higher held-out likelihood = the states describe unseen worms better', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'k_selection', cfg)


def hmm_vs_gmm(d, cfg, m: str = 'loco', t_range: tuple | None = None):
    """Same features, same K: HMM (uses time) against GMM (each frame alone). Top: both label strips over an example
    window; bottom: how long runs of one label last."""
    plt = _plt()
    st, M = d.extra['st'], d.extra['models'][m]
    t = st['t']
    t0, t1 = t_range or busiest(d, 60.0)
    w = (t >= t0) & (t <= t1)
    fig = plt.figure(figsize=(cfg.style.width, 5.2), layout='constrained')
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.6])
    a = fig.add_subplot(gs[0, :])
    strip(a, t[w], st[f'{m}_state'][w], M.colors, 0.52, 1.0)
    strip(a, t[w], st[f'{m}_gmm'][w], M.colors, 0.0, 0.48)
    a.set_yticks([0.24, 0.76], ['GMM', 'HMM'])
    a.set_xlim(t0, t1)
    a.set_xlabel('time from encounter (s)')
    _legend(a, M, ncol=min(M.k, 5), loc='lower center', bbox_to_anchor=(0.5, 1.02))
    w20 = SD.window20(d)
    bins = np.logspace(np.log10(0.05), np.log10(60), 40)
    rows = []
    for j, (key, nm) in enumerate(((f'{m}_state', 'HMM'), (f'{m}_gmm', 'GMM'))):
        b = MD.bouts(np.where(w20, st[key], -1), t)
        ax = fig.add_subplot(gs[1, j])
        ax.hist(b.dur_s, bins=bins, color='0.4')
        ax.set_xscale('log')
        ax.set_xlabel('duration of one run of a label (s)'); ax.set_ylabel('runs')
        ax.set_title(f'{nm}: {len(b)} runs, median {b.dur_s.median():.2f} s, {np.mean(b.dur_s < 0.25):.0%} shorter '
                     'than 0.25 s', fontsize=9)
        rows.append(dict(model=nm, runs=len(b), median_s=b.dur_s.median(), frac_under_0p25s=np.mean(b.dur_s < 0.25),
                         switches_per_min=len(b) / (w20.sum() / 20 / 60)))
    return _save(fig, f'hmm_vs_gmm_{m}', cfg, d), pd.DataFrame(rows).set_index('model')


# ============================================================================= what the states are
def ethogram(d, cfg, t_range: tuple | None = None, models=None):
    """State strips of every model (20 Hz) above the velocity, the bending frequencies and S."""
    plt = _plt()
    st, Ms = d.extra['st'], d.extra['models']
    models = [m for m in (models or MD.MODELS) if m in Ms]
    t = st['t']
    t0, t1 = t_range or (float(d.t[0]), float(d.t[-1]))
    w = (t >= t0) & (t <= t1)
    wd = (d.t >= t0) & (d.t <= t1)
    n = len(models)
    fig, ax = plt.subplots(n + 3, 1, figsize=(cfg.style.width, 1.0 * n + 6.3), sharex=True,
                           height_ratios=[0.55] * n + [1.2, 1.2, 1.2], layout='constrained')
    for a, m in zip(ax, models):
        strip(a, t[w], st[f'{m}_state'][w], Ms[m].colors)
        a.set_yticks([])
        a.set_ylabel(m, rotation=0, ha='right', va='center')
        _legend(a, Ms[m], ncol=min(Ms[m].k, 6), loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False)
    kin = d.extra['kin']
    wk = (kin.t >= t0) & (kin.t <= t1)
    a = ax[n]
    a.plot(kin.t[wk], kin.velocity[wk] * UM, 'k', lw=0.6)
    a.axhline(0, color='0.5', lw=0.5)
    a.set_ylabel('velocity (µm/s)')
    a = ax[n + 1]
    B = d.extra['bends']
    a.plot(kin.t[wk], B['nose_freq'][wk], color=C_NOSE, lw=0.9, label='nose')
    a.plot(kin.t[wk], B['head_freq'][wk], color=C_HEAD, lw=0.9, label='head')
    a.set_ylabel('bending freq. (Hz)')
    a.legend(fontsize=7, ncol=2, loc='upper right')
    a = ax[n + 2]
    a.plot(d.t[wd], d.y[wd], color=C_S, lw=1)
    a.set_ylabel(f'S ({d.units})')
    a.set_xlabel('time from encounter (s)')
    a.set_xlim(t0, t1)
    fig.suptitle(f'{d.name}: behaviour states over time (white = not classified)', fontsize=10)
    return _save(fig, 'ethogram', cfg, d)


def state_table(d, m: str, pooled: bool = False) -> pd.DataFrame:
    """Median of each raw measure (``features.PROFILE``) in each state, plus the fraction of time and bout length.
    ``pooled`` = every worm's frames instead of this worm's."""
    M = d.extra['models'][m]
    if pooled:
        F = FT.Features()
        Xs, ss = [], []
        for w in F.worms:
            if os.path.exists(MD.worm_path(w)):
                Xs.append(F.raw(w))
                ss.append(MD.load_states(w)[f'{m}_state'])
        X, s = pd.concat(Xs, ignore_index=True), np.concatenate(ss)
    else:
        w = SD.window20(d)
        X, s = d.extra['feat_raw'][w].reset_index(drop=True), d.extra['st'][f'{m}_state'][w]
    cols = [c for c in FT.PROFILE if c in X]
    rows = []
    for k in range(M.k):
        sel = s == k
        r = dict(state=k, name=M.names[k], frac_time=sel.sum() / max(1, (s >= 0).sum()))
        r.update({c: float(np.nanmedian(X.loc[sel, c])) if sel.any() else np.nan for c in cols})
        rows.append(r)
    T = pd.DataFrame(rows).set_index('state')
    ref = X.loc[s >= 0, cols]
    T.attrs['centre'] = ref.median()
    T.attrs['scale'] = (ref.quantile(0.75) - ref.quantile(0.25)).replace(0, np.nan) / 1.349
    return T


def state_profiles(d, cfg, m: str = 'loco', pooled: bool = False):
    """Heat map of ``state_table``: one row per state, one column per raw measure. Colour = how far the state's
    median is from the all-frames median (in robust SDs); the numbers are the medians in real units."""
    plt = _plt()
    M = d.extra['models'][m]
    T = state_table(d, m, pooled)
    cols = [c for c in FT.PROFILE if c in T]
    Zs = ((T[cols] - T.attrs['centre']) / T.attrs['scale']).to_numpy(float)
    fig, ax = plt.subplots(figsize=(cfg.style.width, 0.55 * M.k + 2.2), layout='constrained')
    im = ax.imshow(Zs, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
    for i in range(M.k):
        for j, c in enumerate(cols):
            v = T[c].iloc[i]
            ax.text(j, i, f'{v:.2g}' if abs(v) < 100 else f'{v:.0f}', ha='center', va='center', fontsize=7,
                    color='w' if abs(Zs[i, j]) > 1.3 else 'k')
    ax.set_xticks(range(len(cols)), [f'{c}\n({FT.UNITS.get(c, "")})' for c in cols], fontsize=7)
    ax.set_yticks(range(M.k), [f'{k}: {n}  ({T.frac_time.iloc[k]:.0%})' for k, n in enumerate(M.names)], fontsize=8)
    for k, tl in enumerate(ax.get_yticklabels()):
        tl.set_color(M.colors[k]); tl.set_fontweight('bold')
    fig.colorbar(im, ax=ax, label='robust SDs from the all-frames median', shrink=0.8)
    ax.set_title(f'{"all worms" if pooled else d.name}: {MODEL_TITLES[m]}: median of each measure in each state '
                 '(% = share of classified time)', fontsize=10)
    return _save(fig, f'state_profiles_{m}{"_pooled" if pooled else ""}', cfg, d)


def _aligned(spl, length_um, arc_um):
    """Centreline in µm with the nose at the origin and the first 110 µm pointing up."""
    p = (spl - spl[0]) * (1000.0 / 791)
    n = len(p)
    keep = np.arange(n) * length_um / (n - 1) <= arc_um
    j = int(np.clip(round(110.0 / length_um * (n - 1)), 1, n - 1))
    h = p[0] - p[j]
    ang = np.arctan2(h[1], -h[0])                                   # rotate so the head direction is -row (up)
    c, s = np.cos(ang), np.sin(ang)
    x = p[:, 1] * c + p[:, 0] * s
    y = -(-p[:, 1] * s + p[:, 0] * c)
    return x[keep], y[keep]


def state_shapes(d, cfg, m: str = 'loco', n: int = 40, seed: int = 0):
    """Body shapes in each state: n random frames of the state, nose at the top pointing up (µm), and the mean
    |curvature| along the body in each state."""
    plt = _plt()
    M, st = d.extra['models'][m], d.extra['st'][f'{m}_state']
    kin, kf = d.extra['kin'], SD.feat_kin(d)
    rng = np.random.default_rng(seed)
    w = SD.window20(d) & np.isfinite(kin.splines).all((1, 2))
    fig, ax = plt.subplots(1, M.k + 1, figsize=(cfg.style.width, 3.6), width_ratios=[1] * M.k + [1.6],
                           layout='constrained')
    s_mid = (kf.s_um[:-1] + kf.s_um[1:]) / 2
    for k in range(M.k):
        a = ax[k]
        ix = np.flatnonzero(w & (st == k))
        for i in rng.choice(ix, min(n, len(ix)), replace=False) if len(ix) else []:
            x, y = _aligned(kin.splines[i].astype(float), kin.length_um[i], cfg.feat.arc_um)
            a.plot(x, y, color=M.colors[k], lw=0.5, alpha=0.5)
        a.plot(0, 0, 'o', color='w', mec='k', ms=4)
        a.set_aspect('equal')
        a.set_xlim(-400, 400); a.set_ylim(-cfg.feat.arc_um - 20, 60)
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f'{k}: {M.names[k]}', fontsize=8, color=M.colors[k], fontweight='bold')
        sel = (st == k) & SD.window20(d)
        if sel.any():
            ax[-1].plot(s_mid, np.nanmean(np.abs(kf.kappa[sel]), 0), color=M.colors[k], lw=1.5)
    ax[-1].set_xlabel('µm from the nose'); ax[-1].set_ylabel('mean |curvature| (rad/mm)')
    ax[-1].set_title('how bent, where', fontsize=9)
    fig.suptitle(f'{d.name}: {MODEL_TITLES[m]}: {n} random body shapes per state (nose at the dot, head pointing up, '
                 f'first {cfg.feat.arc_um:g} µm)', fontsize=10)
    return _save(fig, f'state_shapes_{m}', cfg, d)


def dwell_transitions(d, cfg, m: str = 'loco'):
    """How long each state lasts (bout durations) and where the worm goes next (of the switches out of a state, the
    fraction into each other state)."""
    plt = _plt()
    M, st = d.extra['models'][m], d.extra['st']
    s = np.where(SD.window20(d), st[f'{m}_state'], -1)
    b = MD.bouts(s, st['t'])
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width, 4), width_ratios=[1.5, 1], layout='constrained')
    data = [b.dur_s[b.state == k].to_numpy() for k in range(M.k)]
    a = ax[0]
    for k, v in enumerate(data):
        if len(v):
            a.scatter(np.random.default_rng(k).normal(k, 0.08, len(v)), v, s=6, color=M.colors[k], alpha=0.5)
            a.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, 'k', lw=2)
    a.set_yscale('log')
    a.set_xticks(range(M.k), [f'{k}: {n}\n(n = {len(v)})' for k, (n, v) in enumerate(zip(M.names, data))], fontsize=7,
                 rotation=20)
    a.set_ylabel('bout duration (s)')
    a.set_title('how long each state lasts (dot = one bout, bar = median)', fontsize=9)
    C = MD.transitions(s, M.k)
    with np.errstate(all='ignore'):
        Pm = C / C.sum(1, keepdims=True)
    a = ax[1]
    im = a.imshow(Pm, cmap='viridis', vmin=0, vmax=1)
    for i in range(M.k):
        for j in range(M.k):
            if i != j and np.isfinite(Pm[i, j]):
                a.text(j, i, f'{Pm[i, j]:.2f}', ha='center', va='center', fontsize=7,
                       color='w' if Pm[i, j] < 0.6 else 'k')
    a.set_xticks(range(M.k)); a.set_yticks(range(M.k))
    a.set_xlabel('to state'); a.set_ylabel('from state')
    a.set_title('where it goes next\n(fraction of the switches out of the row state)', fontsize=9)
    fig.colorbar(im, ax=a, shrink=0.8)
    fig.suptitle(f'{d.name}: {MODEL_TITLES[m]}', fontsize=10)
    return _save(fig, f'dwell_transitions_{m}', cfg, d)


def occupancy_worms(cfg, m: str = 'loco'):
    """Fraction of classified time in each state, one bar per worm (sensor worms, then GFP controls)."""
    from ..common.registry import ALL
    plt = _plt()
    M = MD.Model(m)
    rows = {}
    for w in ALL:
        if os.path.exists(MD.worm_path(w)):
            s = MD.load_states(w)[f'{m}_state']
            rows[w] = np.bincount(s[s >= 0], minlength=M.k) / max(1, (s >= 0).sum())
    T = pd.DataFrame(rows, index=[f'{k}: {n}' for k, n in enumerate(M.names)]).T
    fig, ax = plt.subplots(figsize=(cfg.style.width, 3.6), layout='constrained')
    bottom = np.zeros(len(T))
    for k, c in enumerate(T.columns):
        ax.bar(range(len(T)), T[c], bottom=bottom, color=M.colors[k], label=c)
        bottom += T[c].to_numpy()
    ax.set_xticks(range(len(T)), [f'{w}\n({ALL[w].group})' for w in T.index], fontsize=7)
    ax.set_ylabel('fraction of classified time')
    ax.legend(fontsize=7, ncol=min(M.k, 5), loc='lower center', bbox_to_anchor=(0.5, 1.0))
    return _save(fig, f'occupancy_worms_{m}', cfg), T


def category_agreement(d, cfg, m: str = 'loco'):
    """The unsupervised states against notebook 16's hand-defined categories (volume clock): of the volumes in each
    category (row), the fraction whose majority state is each state (column)."""
    plt = _plt()
    M = d.extra['models'][m]
    K = CT.masks(d)
    s = d.D[f'{m}_state'].to_numpy(int)
    cats = [c for c in CT.CATS if K[c].sum() > 0]
    A = np.array([[np.mean(s[K[c].to_numpy() & (s >= 0)] == k) if (K[c].to_numpy() & (s >= 0)).any() else np.nan
                   for k in range(M.k)] for c in cats])
    fig, ax = plt.subplots(figsize=(1.2 * M.k + 4, 0.42 * len(cats) + 1.8), layout='constrained')
    im = ax.imshow(A, cmap='viridis', vmin=0, vmax=1, aspect='auto')
    for i in range(len(cats)):
        for j in range(M.k):
            if np.isfinite(A[i, j]):
                ax.text(j, i, f'{A[i, j]:.2f}', ha='center', va='center', fontsize=7, color='w' if A[i, j] < 0.6 else 'k')
    ax.set_xticks(range(M.k), [f'{k}: {n}' for k, n in enumerate(M.names)], rotation=25, ha='right', fontsize=8)
    ax.set_yticks(range(len(cats)), [f'{CT.LABELS[c]} (n = {int(K[c].sum())})' for c in cats], fontsize=8)
    ax.set_title(f'{d.name}: hand-defined category (row) → {MODEL_TITLES[m]} (column)', fontsize=10)
    fig.colorbar(im, ax=ax, label='fraction of the row')
    return _save(fig, f'category_agreement_{m}', cfg, d), pd.DataFrame(A, index=cats, columns=M.names)


def state_cross(d, cfg, a: str = 'loco', b: str = 'head'):
    """Do head / nose states depend on the locomotion state? Of the frames in each ``a`` state (row), the fraction in
    each ``b`` state (column); bottom row = all frames."""
    plt = _plt()
    Ma, Mb, st = d.extra['models'][a], d.extra['models'][b], d.extra['st']
    w = SD.window20(d) & (st[f'{a}_state'] >= 0) & (st[f'{b}_state'] >= 0)
    sa, sb = st[f'{a}_state'][w], st[f'{b}_state'][w]
    A = np.array([[np.mean(sb[sa == i] == j) if (sa == i).any() else np.nan for j in range(Mb.k)]
                  for i in range(Ma.k)] + [[np.mean(sb == j) for j in range(Mb.k)]])
    fig, ax = plt.subplots(figsize=(1.3 * Mb.k + 4, 0.45 * (Ma.k + 1) + 1.8), layout='constrained')
    im = ax.imshow(A, cmap='viridis', vmin=0, vmax=max(0.5, np.nanmax(A)), aspect='auto')
    for i in range(A.shape[0]):
        for j in range(Mb.k):
            if np.isfinite(A[i, j]):
                ax.text(j, i, f'{A[i, j]:.2f}', ha='center', va='center', fontsize=7, color='w')
    ax.axhline(Ma.k - 0.5, color='w', lw=2)
    ax.set_xticks(range(Mb.k), [f'{k}: {n}' for k, n in enumerate(Mb.names)], rotation=25, ha='right', fontsize=8)
    ax.set_yticks(range(Ma.k + 1), [f'{k}: {n}' for k, n in enumerate(Ma.names)] + ['all frames'], fontsize=8)
    ax.set_title(f'{d.name}: {MODEL_TITLES[b]} (columns) within each of the {MODEL_TITLES[a]} (rows)', fontsize=10)
    fig.colorbar(im, ax=ax, label='fraction of the row')
    return _save(fig, f'state_cross_{a}_{b}', cfg, d)


# ----------------------------------------------------------------------------- video
def state_bouts(d, m: str, k: int, min_s: float = 1.0) -> pd.DataFrame:
    """Bouts of state k inside the loaded window with a centreline throughout, longest first."""
    st, kin = d.extra['st'], d.extra['kin']
    b = MD.bouts(np.where(SD.window20(d), st[f'{m}_state'], -1), st['t'], min_s=min_s).query('state == @k')
    ok = [np.isfinite(kin.splines[r.i0:r.i1]).all() for r in b.itertuples()]
    return b[ok].sort_values('dur_s', ascending=False).reset_index(drop=True)


def state_frames(d, cfg, m: str = 'loco', k: int = 0, n: int = 6, trail_s: float = 1.5, seed: int = 0):
    """n bouts of state k (spread over the recording): the video frame in the middle of the bout with the
    centrelines of the surrounding trail_s (purple → yellow = time; white dot = nose at the end)."""
    plt = _plt()
    from matplotlib import cm
    M, kin = d.extra['models'][m], d.extra['kin']
    b = state_bouts(d, m, k, min_s=min(trail_s, 1.0))
    if b.empty:
        raise ValueError(f'{m} state {k} has no bout >= 1 s with a centreline in this window')
    pick = b.iloc[:max(n * 3, n)].sample(min(n, len(b)), random_state=seed).sort_values('t0')
    fig, ax = plt.subplots(1, n, figsize=(cfg.style.width, cfg.style.width / n + 0.7), squeeze=False)
    for a in ax[0]:
        a.axis('off')
    for a, r in zip(ax[0], pick.itertuples()):
        mid = (r.i0 + r.i1) // 2
        h = int(round(trail_s * kin.fs / 2))
        ks = np.arange(max(r.i0, mid - h), min(r.i1, mid + h + 1), 2)
        img = kin.images([mid])[0]
        pts = kin.splines[ks]
        crop, (r0, c0) = _crop(img, pts, margin=30)
        a.imshow(crop, cmap='gray')
        for c, s_ in zip(cm.viridis(np.linspace(0, 1, len(ks))), pts):
            a.plot(s_[:, 1] - c0, s_[:, 0] - r0, color=c, lw=0.8)
        a.plot(pts[-1, 0, 1] - c0, pts[-1, 0, 0] - r0, 'o', color='w', mec='k', ms=4)
        v = np.nanmean(kin.velocity[r.i0:r.i1]) * UM
        a.set_title(f't = {r.t0:.0f} s, {r.dur_s:.1f} s bout\nvel {v:+.0f} µm/s', fontsize=7)
    fig.suptitle(f'{d.name}: {m} state {k}: {M.names[k]}', fontsize=10, color=M.colors[k], fontweight='bold')
    fig.tight_layout()
    return _save(fig, f'state_frames_{m}_{k}', cfg, d)


def movie_window(d, m: str, k: int, rank: int = 0, pad_s: float = 2.0, max_s: float = 15.0) -> tuple:
    """(t0, t1) around the rank-th longest bout of state k (padded, at most max_s long)."""
    b = state_bouts(d, m, k)
    if len(b) <= rank:
        raise ValueError(f'{m} state {k}: only {len(b)} bouts >= 1 s')
    r = b.iloc[rank]
    t0 = max(float(d.t[0]), r.t0 - pad_s)
    return t0, min(float(d.t[-1]), min(r.t1 + pad_s, t0 + max_s))


def state_movie(d, cfg, t0: float, t1: float, name: str = 'states', out: str | None = None, step: int = 2,
                speedup: float = 1.0, dpi: int = 90, trail_s: float = 1.0, models=None) -> str:
    """An .mp4 of t0..t1: left the NIR video (head magenta, nose white) titled with the current states; middle the
    track on the plate (lab frame); right, with a moving cursor: the state strips, the nose / head angles and the
    velocity. Every ``step``-th frame, real time when speedup = 1. Returns the path."""
    plt = _plt()
    from matplotlib import animation
    from ..common.paths import movie_dir
    kin, st, Ms, B = d.extra['kin'], d.extra['st'], d.extra['models'], d.extra['bends']
    models = [m for m in (models or MD.MODELS) if m in Ms]
    kc = cfg.kin
    ks = np.flatnonzero(kin.window(t0, t1))[::step]
    if ks.size < 2:
        raise ValueError(f'no frames in {t0:.1f}-{t1:.1f} s')
    imgs = kin.images(ks)
    fin = np.isfinite(kin.splines[ks]).all((1, 2))
    crop0, (r0, c0) = _crop(imgs[0], kin.splines[ks][fin] if fin.any() else np.array([[[366, 484]]]), margin=50)
    hh, ww = crop0.shape
    has_lab = kin.stage is not None
    L = kin.lab_xy(ks) if has_lab else None
    n = len(models)
    fig = plt.figure(figsize=(11.6, 4.6))                      # x dpi 90 = 1044 x 414 px (libx264 needs even sizes)
    gs = fig.add_gridspec(n + 2, 3, width_ratios=[1.15, 1, 1.3], height_ratios=[0.35] * n + [1, 1], wspace=0.3,
                          hspace=0.45)
    av = fig.add_subplot(gs[:, 0])
    im = av.imshow(imgs[0][r0:r0 + hh, c0:c0 + ww], cmap='gray', vmin=np.percentile(imgs, 0.5),
                   vmax=np.percentile(imgs, 99.5))
    body_ln, = av.plot([], [], color='#ffd92f', lw=1.5)
    head_ln, = av.plot([], [], color=C_PHEAD, lw=2)
    nose_pt, = av.plot([], [], 'o', color='w', mec='k', ms=5)
    av.set_xticks([]); av.set_yticks([])
    ttl = av.set_title('', fontsize=8)
    al = fig.add_subplot(gs[:, 1])
    if has_lab and np.isfinite(L).any():
        lo, hi = np.nanmin(L.reshape(-1, 2), 0), np.nanmax(L.reshape(-1, 2), 0)
        c, s = (lo + hi) / 2, max(np.max(hi - lo) * 1.1, 0.3)
        al.set_xlim(c[0] - s / 2, c[0] + s / 2); al.set_ylim(c[1] - s / 2, c[1] + s / 2)
        al.set_aspect('equal'); al.invert_xaxis()
        _scalebar(al)
    al.set_xticks([]); al.set_yticks([])
    al.set_title('on the plate (lab frame)', fontsize=9)
    ntr = max(1, int(round(trail_s * kin.fs / step)))
    trail = [al.plot([], [], color='0.75', lw=0.7)[0] for _ in range(ntr)]
    lab_body, = al.plot([], [], color='#e6ab02', lw=1.8)
    lab_head, = al.plot([], [], color=C_PHEAD, lw=2.2)
    lab_nose, = al.plot([], [], 'k-', lw=0.7)
    w = kin.window(t0, t1)
    curs = []
    for i, m in enumerate(models):
        a = fig.add_subplot(gs[i, 2])
        strip(a, kin.t[w], st[f'{m}_state'][w], Ms[m].colors)
        a.set_xlim(t0, t1); a.set_yticks([]); a.set_xticks([])
        a.set_ylabel(m, rotation=0, ha='right', va='center', fontsize=8)
        curs.append(a.axvline(t0, color='k', lw=1.5))
    ab = fig.add_subplot(gs[n, 2])
    ab.plot(kin.t[w], B['b_nose'][w], color=C_NOSE, lw=0.9, label='nose')
    ab.plot(kin.t[w], B['b_head'][w], color=C_HEAD, lw=0.9, label='head')
    ab.axhline(0, color='0.5', lw=0.5)
    ab.set_xlim(t0, t1); ab.set_ylabel('angle (deg)', fontsize=8); ab.set_xticks([])
    ab.legend(fontsize=6, ncol=2, loc='upper left')
    curs.append(ab.axvline(t0, color='r', lw=1))
    avel = fig.add_subplot(gs[n + 1, 2])
    avel.plot(kin.t[w], kin.velocity[w] * UM, color='k', lw=0.8, label='velocity')
    avel.plot(kin.t[w], kin.speed[w] * UM, color=C_SPEED, lw=0.8, label='speed')
    avel.axhline(0, color='0.5', lw=0.5)
    avel.set_xlim(t0, t1); avel.set_ylabel('µm/s', fontsize=8); avel.set_xlabel('time from encounter (s)')
    avel.legend(fontsize=6, ncol=2, loc='upper left')
    curs.append(avel.axvline(t0, color='r', lw=1))
    fig.suptitle(f'{kin.name}: {name}', fontsize=10)

    def draw(i):
        k = ks[i]
        im.set_data(imgs[i][r0:r0 + hh, c0:c0 + ww])
        if fin[i]:
            pts, hm = kin.splines[k], _head_mask(kin, k, kc)
            body_ln.set_data(pts[~hm, 1] - c0, pts[~hm, 0] - r0)
            head_ln.set_data(pts[hm, 1] - c0, pts[hm, 0] - r0)
            nose_pt.set_data([pts[0, 1] - c0], [pts[0, 0] - r0])
        else:
            for ln in (body_ln, head_ln, nose_pt):
                ln.set_data([], [])
        lab = [f'{m}: {Ms[m].names[st[f"{m}_state"][k]]}' if st[f'{m}_state'][k] >= 0 else f'{m}: –'
               for m in models if m != 'joint']
        ttl.set_text(f't = {kin.t[k]:.1f} s\n' + '\n'.join(lab))
        if has_lab:
            for j, ln in enumerate(trail):
                ii = i - 1 - j
                ln.set_data(L[ii, :, 0], L[ii, :, 1]) if ii >= 0 else ln.set_data([], [])
            hm = _head_mask(kin, k, kc) if fin[i] else np.zeros(L.shape[1], bool)
            lab_body.set_data(L[i, ~hm, 0], L[i, ~hm, 1])
            lab_head.set_data(L[i, hm, 0], L[i, hm, 1])
            lab_nose.set_data(L[:i + 1, 0, 0], L[:i + 1, 0, 1])
        for c_ in curs:
            c_.set_xdata([kin.t[k]] * 2)
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(ks), blit=False)
    ext = '.mp4' if _ffmpeg() else '.gif'
    out = out or os.path.join(movie_dir('states'), f'{kin.name}_{name.replace(" ", "_").replace(",", "").replace(":", "")}'
                                                   f'_{t0:.0f}s{ext}')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fps = kin.fs / step * speedup
    writer = (animation.FFMpegWriter(fps=fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p']) if ext == '.mp4'
              else animation.PillowWriter(fps=fps))
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    return out
