"""Figures and movies that check the movement amounts against the video (notebook 16 §3d-§3i).

    move_all_trace     P(move), P(speed), P(move_all) (which one wins), P(move_head), velocity, episode ethogram
    move_all_scatter   P(move) vs P(speed): where speed adds movement the eigenworms miss
    metric_ladder      what P = 0.05 ... 0.95 looks like: centrelines over 2 s in the lab frame and on the video
    category_profile   the four P's in each behaviour category (still, head only, slow reverse, ...)
    coverage_heatmap   of the moments each independent measure calls "moving", how many each P catches
    episode            one episode: video frames, lab-frame track, the P's, shape velocities, velocity / speed
    episode_movie      the same as an .mp4: video + lab track + traces with a moving cursor

Lab frame: centreline (px) -> stage position - (px - image centre) * mm/px (``Kin.lab_xy``, the same transform as
the NIR locomotion), x axis drawn inverted so the lab panels have the same orientation as the video. The camera
follows the worm, so travel is invisible in the video alone; the lab-frame panels show it.
"""
from __future__ import annotations

import os

import numpy as np

from ..common.style import STATE_COLORS_BY_NAME
from . import catalog as CT
from .figures import C_PHEAD, C_PMOVE, C_SPEED, UM, _crop, _plt, _save, _states
from .movement import LABELS as P_LABELS, P_COLS

C_PALL = '#000000'
P_COLORS = {'p_move': C_PMOVE, 'p_head': C_PHEAD, 'p_speed': C_SPEED, 'p_all': C_PALL}
CAT_COLORS = dict(zip(CT.CATS, ['#bdbdbd', '#878787', C_PHEAD, '#8c510a', '#4393c3', '#a6dba0', '#1b7837',
                                '#f4a582', '#b2182b', '#000000']))


# ----------------------------------------------------------------------------- helpers
def _frames(kin, t0, t1, need_stage=False):
    """20 Hz frames in [t0, t1] with a finite centreline (and stage position)."""
    w = np.flatnonzero(kin.window(t0, t1))
    if kin.splines is None:
        return w[:0]
    ok = np.isfinite(kin.splines[w]).all((1, 2))
    if need_stage:
        ok = ok & np.isfinite(kin.stage[w]).all(1) if kin.stage is not None else ok & False
    return w[ok]


def _head_mask(kin, k, kc):
    n = kin.splines.shape[1]
    pos = np.arange(n) * kin.length_um[k] / (n - 1)
    return pos <= kc.head_um[1]


def _draw_worm(ax, pts, head, c0=0.0, r0=0.0, lw=1.5, body_color='#ffd92f', alpha=1.0):
    """Centreline in image coordinates (row, col): head magenta, rest yellow, nose white dot."""
    ax.plot(pts[~head, 1] - c0, pts[~head, 0] - r0, color=body_color, lw=lw, alpha=alpha)
    ax.plot(pts[head, 1] - c0, pts[head, 0] - r0, color=C_PHEAD, lw=lw + 0.5, alpha=alpha)
    ax.plot(pts[0, 1] - c0, pts[0, 0] - r0, 'o', color='w', mec='k', mew=0.5, ms=4, alpha=alpha)


def _scalebar(ax, um=100.0):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    L = um / UM * np.sign(x1 - x0)
    xs = x0 + 0.06 * (x1 - x0)
    ys = y0 + 0.06 * (y1 - y0)
    ax.plot([xs, xs + L], [ys, ys], color='k', lw=2)
    ax.text(xs + L / 2, ys + 0.03 * (y1 - y0), f'{um:g} µm', ha='center', va='bottom', fontsize=7)


def _p_lines(ax, d, t0, t1, cols=P_COLS, lw=1.2):
    D = d.D
    w = (D.t >= t0) & (D.t <= t1)
    for c in sorted(cols, key=lambda c: c != 'p_all'):        # P(move_all) first, as a wide band behind the others
        if c in D:
            ax.step(D.t[w], D[c][w], where='mid', color=P_COLORS[c], lw=lw + 3 if c == 'p_all' else lw,
                    alpha=0.3 if c == 'p_all' else 1.0, label=P_LABELS[c], ls='--' if c == 'p_head' else '-')
    ax.set_ylim(-0.04, 1.04)
    ax.set_ylabel('amount (0-1)')


# ----------------------------------------------------------------------------- whole-recording views
def move_all_trace(d, cfg, M=None, cats=('still', 'head_only', 'travel_little_shape', 'slow_forward',
                                         'fast_forward', 'slow_reverse', 'fast_reverse')):
    """Velocity; P(move) and P(speed); P(move_all) with the area coloured by which one sets it; P(move_head);
    the behaviour-episode ethogram (definitions from the raw measures); the velocity states."""
    plt = _plt()
    D = d.D
    M = CT.masks(d) if M is None else M
    t = D.t.to_numpy(float)
    fig, ax = plt.subplots(6, 1, figsize=(cfg.style.width, cfg.style.row_h * 5.2), sharex=True,
                           gridspec_kw={'height_ratios': [1.1, 1.2, 1.3, 1.0, 0.25 * len(cats), 0.3]})
    ax[0].plot(t, D.k_vel * UM, color='k', lw=0.8)
    ax[0].axhline(0, color='0.5', lw=0.5)
    ax[0].set_ylabel('velocity\n(µm/s)')
    ax[1].plot(t, D.p_move, color=C_PMOVE, lw=1.1, label='P(move): shape (eigenworms)')
    ax[1].plot(t, D.p_speed, color=C_SPEED, lw=1.1, label='P(speed): travel')
    ax[1].set_ylim(-0.03, 1.03)
    ax[1].legend(fontsize=7, ncol=2, loc='upper right')
    ax[1].set_ylabel('0-1')
    pa = D.p_all.to_numpy(float)
    sp = D.p_all_speed.to_numpy(float) == 1
    ax[2].fill_between(t, 0, pa, where=~sp, color=C_PMOVE, alpha=0.45, lw=0, step='mid', label='set by P(move)')
    ax[2].fill_between(t, 0, pa, where=sp, color=C_SPEED, alpha=0.45, lw=0, step='mid', label='set by P(speed)')
    ax[2].plot(t, pa, color=C_PALL, lw=1.0)
    ax[2].set_ylim(-0.03, 1.03)
    ax[2].set_ylabel('P(move_all)')
    ax[2].legend(fontsize=7, ncol=2, loc='upper right')
    ax[3].plot(t, D.p_head, color=C_PHEAD, lw=1.1)
    ax[3].set_ylim(-0.03, 1.03)
    ax[3].set_ylabel('P(move_head)')
    for i, k in enumerate(cats):
        ax[4].fill_between(t, i, i + 0.85, where=M[k].to_numpy(), color=CAT_COLORS[k], lw=0, step='mid')
    ax[4].set_yticks(np.arange(len(cats)) + 0.42, [CT.LABELS[k] for k in cats], fontsize=7)
    ax[4].set_ylim(0, len(cats))
    ax[4].invert_yaxis()
    _states(ax[5], D)
    ax[5].set_ylabel('velocity\nstate', rotation=0, ha='right', va='center', fontsize=8)
    ax[5].legend(fontsize=7, ncol=3, loc='upper left', bbox_to_anchor=(0, -0.6))
    ax[5].set_xlabel('time from encounter (s)')
    ax[0].set_title(f'{d.name}: P(move_all) = {cfg.move.combine}(P(move), P(speed)); ethogram rows are defined from '
                    'the raw measures, not from the P\'s', fontsize=9)
    fig.tight_layout()
    return _save(fig, 'move_all_trace', cfg, d)


def move_all_scatter(d, cfg):
    """P(move) vs P(speed) per volume (colour = velocity state): above the diagonal P(speed) sets P(move_all).
    Middle: how much P(move_all) adds over P(move). Right: P(move_all) per velocity state."""
    plt = _plt()
    D = d.D
    fig, ax = plt.subplots(1, 3, figsize=(cfg.style.width, 3.8), gridspec_kw={'width_ratios': [1.1, 1, 1]})
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        m = D.state == k
        ax[0].scatter(D.p_move[m], D.p_speed[m], s=4, alpha=0.6, color=STATE_COLORS_BY_NAME[name], label=name)
    ax[0].plot([0, 1], [0, 1], color='0.4', ls=':', lw=1)
    f = np.nanmean(D.p_all_speed)
    ax[0].text(0.03, 0.97, f'P(speed) larger in {f:.0%}\nof volumes', transform=ax[0].transAxes, va='top', fontsize=8)
    ax[0].set_xlabel('P(move) (shape)')
    ax[0].set_ylabel('P(speed) (travel)')
    ax[0].legend(fontsize=7, markerscale=3, loc='lower right')
    gain = (D.p_all - D.p_move).to_numpy(float)
    gain = gain[np.isfinite(gain)]
    ax[1].hist(gain, bins=np.linspace(0, 1, 26), color=C_SPEED, alpha=0.8)
    ax[1].set_yscale('log')
    ax[1].set_xlabel('P(move_all) − P(move)')
    ax[1].set_ylabel('volumes')
    ax[1].set_title(f'added by speed: median {np.median(gain):.2f}, >0.2 in {np.mean(gain > 0.2):.0%}', fontsize=9)
    bins = np.linspace(0, 1, 21)
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        x = D.loc[D.state == k, 'p_all'].dropna()
        if len(x) > 5:
            ax[2].hist(x, bins=bins, density=True, histtype='step', lw=1.6, color=STATE_COLORS_BY_NAME[name],
                       label=name)
    ax[2].set_xlabel('P(move_all)')
    ax[2].set_ylabel('density')
    ax[2].legend(fontsize=7)
    fig.suptitle(f'{d.name}: what speed adds to the eigenworm P(move)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'move_all_scatter', cfg, d)


def category_profile(d, cfg, M=None):
    """Box plots (median, IQR, 5-95 %) of each P in each behaviour category; letters under a box = what it should
    do (L low, M above still, H high); n = volumes; % = share of the recording."""
    plt = _plt()
    M = CT.masks(d) if M is None else M
    cats = list(CT.CATS)
    fig, ax = plt.subplots(figsize=(cfg.style.width, 4.2))
    w = 0.19
    for j, p in enumerate(P_COLS):
        data, pos = [], []
        for i, k in enumerate(cats):
            x = d.D[p].to_numpy(float)[M[k].to_numpy()]
            data.append(x[np.isfinite(x)] if np.isfinite(x).any() else np.array([np.nan]))
            pos.append(i + (j - 1.5) * w)
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, whis=(5, 95), showfliers=False, patch_artist=True,
                        medianprops=dict(color='w' if p == 'p_all' else 'k', lw=1.4))
        for b in bp['boxes']:
            b.set_facecolor(P_COLORS[p])
            b.set_alpha(0.85)
        ax.plot([], [], 's', color=P_COLORS[p], label=P_LABELS[p])
        for i, k in enumerate(cats):
            e = CT.EXPECT.loc[k, p]
            if e:
                ax.text(pos[i], -0.09, e[0].upper(), ha='center', va='top', fontsize=6, color=P_COLORS[p])
    for i, k in enumerate(cats):
        n = int(M[k].sum())
        ax.text(i, 1.06, f'n={n}\n{n / len(M):.0%}', ha='center', va='bottom', fontsize=6)
    ax.set_xticks(range(len(cats)), [CT.LABELS[k] for k in cats], rotation=25, ha='right', fontsize=8)
    ax.set_ylim(-0.16, 1.18)
    ax.axhline(0, color='0.8', lw=0.5)
    ax.set_ylabel('amount (0-1)')
    ax.legend(fontsize=7, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.32))
    ax.set_title(f'{d.name}: the movement amounts in behaviour categories defined from the raw measures', fontsize=9)
    fig.tight_layout()
    return _save(fig, 'category_profile', cfg, d)


def coverage_heatmap(cov, cfg, d=None):
    """Rows: independent measures; cell = share of that measure's clearly-moving volumes (top 10 %) where the P is
    >= cat.cov_thr. Last row: share of 'still' volumes where the P is below it. 1 = perfect."""
    plt = _plt()
    A = cov[list(P_COLS)].to_numpy(float)
    fig, ax = plt.subplots(figsize=(min(cfg.style.width, 7.5), 0.38 * len(cov) + 1.4))
    im = ax.imshow(A, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    for (i, j), v in np.ndenumerate(A):
        ax.text(j, i, f'{v:.2f}' if np.isfinite(v) else '–', ha='center', va='center', fontsize=8)
    ax.set_xticks(range(len(P_COLS)), [P_LABELS[p] for p in P_COLS], fontsize=8)
    ax.set_yticks(range(len(cov)), [f'{m}  (n={n})' for m, n in zip(cov.index, cov.n)], fontsize=8)
    ax.axhline(len(cov) - 1.5, color='k', lw=1)
    fig.colorbar(im, ax=ax, fraction=0.04, label='share caught')
    c = cfg.cat
    ax.set_title(f'{d.name if d is not None else ""}: top {100 - c.top_pct:g} % of each measure → P ≥ {c.cov_thr:g}?',
                 fontsize=9)
    fig.tight_layout()
    return _save(fig, 'coverage', cfg, d)


# ----------------------------------------------------------------------------- what a P value looks like
def _pick_window(kin, d, col, target, half_s, need_stage=True, n_try=80):
    """Volume row closest to P = target whose +-half_s of 20 Hz frames all have a centreline (and stage)."""
    p = d.D[col].to_numpy(float)
    order = np.argsort(np.abs(np.nan_to_num(p, nan=9.0) - target))
    for j in order[:n_try]:
        tc = float(d.D.t.iloc[j])
        w = np.flatnonzero(kin.window(tc - half_s, tc + half_s))
        if w.size < 2 * half_s * kin.fs * 0.95:
            continue
        ok = np.isfinite(kin.splines[w]).all() and kin.valid[w].mean() > 0.9
        if need_stage and kin.stage is not None:
            ok &= np.isfinite(kin.stage[w]).all()
        if ok:
            return j, w
    return None, None


def metric_ladder(kin, d, cfg, col='p_all', pcts=(5, 25, 50, 75, 95), trail_s=2.0, step=2):
    """What a value of ``col`` looks like. One column per percentile of ``col``: top, the centrelines over trail_s
    in the LAB frame (all panels the same scale: shape change = lines fan out, travel = lines slide along); bottom,
    the video frame with the same centrelines in camera coordinates (travel cancels there)."""
    plt = _plt()
    from matplotlib import cm
    half = trail_s / 2
    picks = []
    for q in pcts:
        target = float(np.nanpercentile(d.D[col], q))
        j, w = _pick_window(kin, d, col, target, half, need_stage=kin.stage is not None)
        picks.append((q, j, w))
    lab = [kin.lab_xy(w[::step]) if w is not None else None for _, _, w in picks]
    span = max([np.nanmax(np.ptp(L.reshape(-1, 2), axis=0)) for L in lab if L is not None] + [0.3]) * 1.08
    fig, ax = plt.subplots(2, len(pcts), figsize=(cfg.style.width, cfg.style.width / len(pcts) * 2 + 0.9),
                           squeeze=False)
    for i, ((q, j, w), L) in enumerate(zip(picks, lab)):
        a, b = ax[0, i], ax[1, i]
        if w is None:
            a.set_title(f'{q}th pct: no clean window', fontsize=8)
            a.axis('off'); b.axis('off')
            continue
        ks = w[::step]
        cols = cm.viridis(np.linspace(0, 1, len(ks)))
        if np.isfinite(L).any():
            for c, xy in zip(cols, L):
                a.plot(xy[:, 0], xy[:, 1], color=c, lw=0.9)
            a.plot(L[:, 0, 0], L[:, 0, 1], 'k-', lw=0.6)
            a.plot(L[-1, 0, 0], L[-1, 0, 1], 'o', color=cols[-1], mec='k', ms=4)
            cx, cy = np.nanmean(L[..., 0]), np.nanmean(L[..., 1])
            a.set_xlim(cx - span / 2, cx + span / 2)
            a.set_ylim(cy - span / 2, cy + span / 2)
            a.set_aspect('equal')
            a.invert_xaxis()
            _scalebar(a)
        a.set_xticks([]); a.set_yticks([])
        r = d.D.iloc[j]
        a.set_title(f'{q}th pct: {P_LABELS.get(col, col)} {r[col]:.2f}\nP(move) {r.p_move:.2f} · P(speed) '
                    f'{r.p_speed:.2f} · head {r.p_head:.2f}', fontsize=7)
        k = ks[len(ks) // 2]
        img = kin.images([k])[0]
        pts = kin.splines[ks]
        crop, (r0, c0) = _crop(img, pts, margin=30)
        b.imshow(crop, cmap='gray')
        for c, s_ in zip(cols, pts):
            b.plot(s_[:, 1] - c0, s_[:, 0] - r0, color=c, lw=0.8)
        b.plot(pts[-1, 0, 1] - c0, pts[-1, 0, 0] - r0, 'o', color=cols[-1], mec='k', ms=4)
        b.set_xticks([]); b.set_yticks([])
        b.set_title(f't = {kin.t[k]:.0f} s (camera frame)', fontsize=7)
    ax[0, 0].set_ylabel('lab frame', fontsize=9)
    ax[1, 0].set_ylabel('video', fontsize=9)
    fig.suptitle(f'{kin.name}: what {P_LABELS.get(col, col)} looks like: centrelines over {trail_s:g} s, purple → '
                 'yellow = time, dot = nose at the end', fontsize=10)
    fig.tight_layout()
    return _save(fig, f'ladder_{col}', cfg, d)


# ----------------------------------------------------------------------------- one episode
def travel(kin, t0, t1) -> tuple:
    """(net, path) in µm over t0..t1 from the 20 Hz NIR velocity / speed: net = integral of the signed velocity
    (> 0 forward), path = integral of the speed."""
    w = kin.window(t0, t1)
    dt = 1.0 / kin.fs
    return float(np.nansum(kin.velocity[w]) * dt * UM), float(np.nansum(kin.speed[w]) * dt * UM)


def episode(kin, d, cfg, ep, n_frames: int = 6, title: str | None = None):
    """One episode (a row of ``catalog.episodes`` / ``catalog.missed``, or anything with t0, t1):
    top, n_frames video frames spanning it (head magenta, nose white, dashed = first frame);
    left, its lab-frame track (centrelines at 4 Hz coloured by time, black = nose path);
    right, the P's (volume clock, episode shaded, frame times as ticks), the 20 Hz shape velocities, and the 20 Hz
    velocity / speed."""
    plt = _plt()
    from matplotlib import cm
    from matplotlib.gridspec import GridSpec
    kc, pad = cfg.kin, cfg.cat.pad_s
    t0, t1 = float(ep['t0']), float(ep['t1'])
    good = _frames(kin, t0, t1)
    if good.size == 0:
        raise ValueError(f'no centreline in {t0:.1f}-{t1:.1f} s')
    ks = good[np.linspace(0, good.size - 1, n_frames).round().astype(int)]
    imgs = kin.images(ks)
    nt = max(2, n_frames // 3)
    allpts = kin.splines[ks]
    c_, _ = _crop(imgs[0], allpts, margin=30)
    h0 = min(cfg.style.width / n_frames * c_.shape[0] / c_.shape[1], 3.2) + 0.45
    fig = plt.figure(figsize=(cfg.style.width, h0 + 2 * 2.3 + 0.6), layout='constrained')
    gs = GridSpec(3, n_frames, figure=fig, height_ratios=[h0, 2.3, 2.3])
    for i, (k, img) in enumerate(zip(ks, imgs)):
        a = fig.add_subplot(gs[0, i])
        crop, (r0, c0) = _crop(img, allpts, margin=30)
        a.imshow(crop, cmap='gray')
        s0 = kin.splines[ks[0]]
        a.plot(s0[:, 1] - c0, s0[:, 0] - r0, '--', color='w', lw=0.7, alpha=0.7)
        _draw_worm(a, kin.splines[k], _head_mask(kin, k, kc), c0, r0, lw=1.2)
        v = kin.velocity[k] * UM
        a.set_title(f'+{kin.t[k] - t0:.1f} s\nvel {v:+.0f} µm/s' if np.isfinite(v) else f'+{kin.t[k] - t0:.1f} s',
                    fontsize=7)
        a.set_xticks([]); a.set_yticks([])
    # lab track
    a = fig.add_subplot(gs[1:, :nt])
    lk = _frames(kin, t0, t1, need_stage=True)
    if lk.size and kin.stage is not None:
        lk = lk[::max(1, int(round(kin.fs / 4)))]
        L = kin.lab_xy(lk)
        cols = cm.viridis(np.linspace(0, 1, len(lk)))
        for c, xy in zip(cols, L):
            a.plot(xy[:, 0], xy[:, 1], color=c, lw=0.8)
        a.plot(L[:, 0, 0], L[:, 0, 1], 'k-', lw=0.8)
        a.plot(L[0, 0, 0], L[0, 0, 1], 'ko', mfc='w', ms=5, label='nose, start')
        a.plot(L[-1, 0, 0], L[-1, 0, 1], 'ko', ms=5, label='nose, end')
        a.set_aspect('equal', adjustable='datalim')
        a.legend(fontsize=6, loc='best')
        a.set_xticks([]); a.set_yticks([])
        a.margins(0.08)
        a.invert_xaxis()
        _scalebar(a)
        net, path = travel(kin, t0, t1)
        a.set_title(f'lab frame (purple → yellow)\nnet travel {net:+.0f} µm ({"forward" if net > 0 else "backward"}),'
                    f' path {path:.0f} µm', fontsize=8)
    else:
        a.text(0.5, 0.5, 'no stage position\n(re-run the extract stage)', ha='center', va='center',
               transform=a.transAxes, fontsize=8)
        a.axis('off')
    # traces
    a1 = fig.add_subplot(gs[1, nt:])
    _p_lines(a1, d, t0 - pad, t1 + pad)
    a1.axvspan(t0, t1, color='0.9', zorder=0)
    for k in ks:
        a1.axvline(kin.t[k], color='0.5', lw=0.5, ls=':')
    a1.legend(fontsize=6, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.28))
    h = (n_frames - nt) // 2
    w = kin.window(t0 - pad, t1 + pad)
    a2 = fig.add_subplot(gs[2, nt:nt + h], sharex=a1)
    a2.plot(kin.t[w], kin.v_post[w], color=C_PMOVE, lw=0.8, label='v_posture')
    for f_, c_, lab in (('head_vpost', C_PHEAD, 'head'), ('body_vpost', '#4d9221', 'body (no head)')):
        if f_ in kin.feats:
            a2.plot(kin.t[w], kin.feats[f_][w], color=c_, lw=0.7, label=lab)
    a2.axvspan(t0, t1, color='0.9', zorder=0)
    a2.set_ylabel('shape vel.\n(rad/s)', fontsize=8)
    a2.set_xlabel('time (s)')
    a2.legend(fontsize=6)
    a3 = fig.add_subplot(gs[2, nt + h:], sharex=a1)
    a3.plot(kin.t[w], kin.velocity[w] * UM, color='k', lw=0.8, label='velocity')
    a3.plot(kin.t[w], kin.speed[w] * UM, color=C_SPEED, lw=0.8, label='speed')
    a3.axhline(0, color='0.5', lw=0.5)
    vt = CT.vel_threshold(d)
    for s_ in (-1, 1):
        a3.axhline(s_ * vt * UM, color='0.6', ls=':', lw=0.7)
    a3.axvspan(t0, t1, color='0.9', zorder=0)
    a3.set_ylabel('µm/s', fontsize=8)
    a3.set_xlabel('time (s)')
    a3.legend(fontsize=6)
    lab = ep.get('label', '') if hasattr(ep, 'get') else ''
    if title is None:
        title = f'{kin.name} · {lab} {t0:.0f}–{t1:.0f} s ({t1 - t0:.1f} s)'
        if 'cat' in ep:
            title += f' — {CT.DEFINITIONS[ep["cat"]]}'
        elif 'measure' in ep:
            title += f' — flagged by {ep["measure"]} ({ep["pct"]:.0f}th pct)'
    fig.suptitle(title, fontsize=9)
    tag = ep.get('cat', 'episode') if hasattr(ep, 'get') else 'episode'
    return _save(fig, f'episode_{tag}_{t0:.0f}', cfg, d)


# ----------------------------------------------------------------------------- movies
def _ffmpeg():
    import matplotlib as mpl
    try:
        import imageio_ffmpeg
        mpl.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
        return True
    except Exception:                                                   # noqa: BLE001
        from matplotlib.animation import FFMpegWriter
        return FFMpegWriter.isAvailable()


def episode_movie(kin, d, cfg, t0: float, t1: float, name: str = 'episode', out: str | None = None,
                  step: int = 2, speedup: float = 1.0, dpi: int = 90, trail_s: float = 1.0) -> str:
    """An .mp4 (or .gif without ffmpeg) of t0..t1: left the NIR video (head magenta, nose white), middle the lab-frame
    track (grey = the last trail_s, black line = nose path), right the P's and velocity with a moving cursor.
    Every ``step``-th 20 Hz frame, played at 20 / step * speedup fps (speedup 1 = real time). Returns the path;
    show it in the notebook with IPython.display.Video(path, embed=True)."""
    plt = _plt()
    from matplotlib import animation
    from matplotlib.gridspec import GridSpec
    from ..common.paths import movie_dir
    kc = cfg.kin
    ks = np.flatnonzero(kin.window(t0, t1))[::step]
    if ks.size < 2:
        raise ValueError(f'no frames in {t0:.1f}-{t1:.1f} s')
    imgs = kin.images(ks)
    fin = np.isfinite(kin.splines[ks]).all((1, 2)) if kin.splines is not None else np.zeros(len(ks), bool)
    crop0, (r0, c0) = _crop(imgs[0], kin.splines[ks][fin] if fin.any() else np.array([[[366, 484]]]), margin=50)
    hh, ww = crop0.shape
    has_lab = kin.stage is not None
    L = kin.lab_xy(ks) if has_lab else None
    fig = plt.figure(figsize=(11, 4.2))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.15, 1, 1.25], height_ratios=[1.3, 1], wspace=0.3, hspace=0.35)
    av = fig.add_subplot(gs[:, 0])
    im = av.imshow(imgs[0][r0:r0 + hh, c0:c0 + ww], cmap='gray', vmin=np.percentile(imgs, 0.5),
                   vmax=np.percentile(imgs, 99.5))
    body_ln, = av.plot([], [], color='#ffd92f', lw=1.5)
    head_ln, = av.plot([], [], color=C_PHEAD, lw=2)
    nose_pt, = av.plot([], [], 'o', color='w', mec='k', ms=5)
    av.set_xticks([]); av.set_yticks([])
    ttl = av.set_title('', fontsize=9)
    al = fig.add_subplot(gs[:, 1])
    if has_lab and np.isfinite(L).any():
        lo, hi = np.nanmin(L.reshape(-1, 2), 0), np.nanmax(L.reshape(-1, 2), 0)
        c, s = (lo + hi) / 2, max(np.max(hi - lo) * 1.1, 0.3)
        al.set_xlim(c[0] - s / 2, c[0] + s / 2)
        al.set_ylim(c[1] - s / 2, c[1] + s / 2)
        al.set_aspect('equal')
        al.invert_xaxis()
        _scalebar(al)
    al.set_xticks([]); al.set_yticks([])
    al.set_title('lab frame', fontsize=9)
    ntr = max(1, int(round(trail_s * kin.fs / step)))
    trail = [al.plot([], [], color='0.75', lw=0.7)[0] for _ in range(ntr)]
    lab_body, = al.plot([], [], color='#e6ab02', lw=1.8)
    lab_head, = al.plot([], [], color=C_PHEAD, lw=2.2)
    lab_nose, = al.plot([], [], 'k-', lw=0.7)
    ap = fig.add_subplot(gs[0, 2])
    _p_lines(ap, d, t0, t1, lw=1.0)
    ap.legend(fontsize=6, ncol=2, loc='upper left')
    ap.set_xlim(t0, t1)
    cur1 = ap.axvline(t0, color='r', lw=1)
    avel = fig.add_subplot(gs[1, 2], sharex=ap)
    w = kin.window(t0, t1)
    avel.plot(kin.t[w], kin.velocity[w] * UM, color='k', lw=0.8, label='velocity')
    avel.plot(kin.t[w], kin.speed[w] * UM, color=C_SPEED, lw=0.8, label='speed')
    avel.axhline(0, color='0.5', lw=0.5)
    avel.set_ylabel('µm/s', fontsize=8)
    avel.set_xlabel('time from encounter (s)')
    avel.legend(fontsize=6, loc='upper left')
    cur2 = avel.axvline(t0, color='r', lw=1)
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
        v = kin.velocity[k] * UM
        ttl.set_text(f't = {kin.t[k]:.1f} s   vel {v:+.0f} µm/s' if np.isfinite(v) else f't = {kin.t[k]:.1f} s')
        if has_lab:
            for j, ln in enumerate(trail):
                ii = i - 1 - j
                ln.set_data(L[ii, :, 0], L[ii, :, 1]) if ii >= 0 else ln.set_data([], [])
            hm = _head_mask(kin, k, kc) if fin[i] else np.zeros(L.shape[1], bool)
            lab_body.set_data(L[i, ~hm, 0], L[i, ~hm, 1])
            lab_head.set_data(L[i, hm, 0], L[i, hm, 1])
            lab_nose.set_data(L[:i + 1, 0, 0], L[:i + 1, 0, 1])
        cur1.set_xdata([kin.t[k]] * 2)
        cur2.set_xdata([kin.t[k]] * 2)
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(ks), blit=False)
    fps = kin.fs / step * speedup
    ext = '.mp4' if _ffmpeg() else '.gif'
    out = out or os.path.join(movie_dir('kinematics'), f'{kin.name}_{name.replace(" ", "_").replace(",", "")}'
                                                       f'_{t0:.0f}s{ext}')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if ext == '.mp4':
        writer = animation.FFMpegWriter(fps=fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p'])
    else:
        writer = animation.PillowWriter(fps=fps)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    return out
