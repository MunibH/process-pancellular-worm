"""Movies of nose bending: the NIR head close-up with the centreline and the nose angle drawn on, next to scrolling
traces (S, velocity, the nose angle, its frequency) with a cursor at the current frame.

    from g5ht_analysis.nose import movies as MV
    path = MV.nose_movie(d, cfg, t0=100, t1=130)            # movies/nose/<worm>_nose_100-130s.mp4
    from IPython.display import Video; Video(path, embed=True, width=900)

Frames are read from <dataset>.h5 in chunks while the movie is written (a 60 s movie at step 1 = 1200 frames ~
1 GB raw, so it is never held at once). Rendering runs at ~6 movie frames/s on the login node (10 s at step 1 =
200 frames ~ 35 s); use movie.step = 2 for long windows.
"""
from __future__ import annotations

import os

import numpy as np

from ..common.style import STATE_COLORS_BY_NAME
from . import figures as F
from .data import at_frames

STATE_NAMES = {1: 'forward', 0: 'pause', -1: 'reverse'}


class _Chunks:
    """kin.images(ks[i]) with chunked reads (one h5 read per ``size`` consecutive movie frames)."""

    def __init__(self, kin, ks, size=200):
        self.kin, self.ks, self.size = kin, np.asarray(ks, int), size
        self.lo, self.buf = -1, None

    def __getitem__(self, i):
        if self.buf is None or not (self.lo <= i < self.lo + len(self.buf)):
            self.lo = (i // self.size) * self.size
            self.buf = self.kin.images(self.ks[self.lo:self.lo + self.size])
        return self.buf[i - self.lo]


def _centres(nm, ks, fs, follow_s):
    """(k, 2) close-up centres: the bend vertex, gaps filled forward, running median over follow_s."""
    import pandas as pd
    from scipy.ndimage import median_filter
    v = pd.DataFrame(nm.pts[ks, 1]).ffill().bfill().to_numpy(float)
    if not np.isfinite(v).all():
        v = np.where(np.isfinite(v), v, [[F.NM.IMG_H / 2, F.NM.IMG_W / 2]])
    m = max(1, int(round(follow_s * fs)))
    return median_filter(v, size=(m, 1), mode='nearest') if m > 1 else v


def nose_movie(d, cfg, t0: float, t1: float, out: str | None = None, name: str = 'nose',
               vcols=('S', 'velocity'), freq_col: str = 'f_spec') -> str:
    """mp4 (gif without ffmpeg) of t0..t1 (s from the encounter). Left: the head close-up following the bend
    vertex (+ the whole frame, small). Right: scrolling ``vcols`` of d.D, the signed nose angle with its envelope,
    and the nose frequency; the red line is now. Uses cfg.movie (step, speedup, crop_um, trace_s, dpi). Returns
    the path."""
    from matplotlib import animation
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle
    from ..common.paths import movie_dir
    from ..kinematics.figures_catalog import _ffmpeg
    plt = F._plt()
    kin, nm = d.extra['kin'], d.extra['nose']
    mc = cfg.movie
    ks = np.flatnonzero(nm.window(t0, t1))[::max(int(mc.step), 1)]
    if ks.size < 2:
        raise ValueError(f'no frames in {t0:.1f}-{t1:.1f} s')
    if ks.size > mc.max_frames:
        raise ValueError(f'{ks.size} frames > movie.max_frames={mc.max_frames}: shorten t0..t1, raise movie.step, '
                         'or raise max_frames on purpose')
    frames = _Chunks(kin, ks)
    cen = _centres(nm, ks, nm.fs / mc.step, mc.follow_s)
    side = mc.crop_um / F.UM
    first = frames[0]
    lo, hi = F._clim(first)
    st = at_frames(d, kin, 'state') if 'state' in d.D else np.full(len(nm.t), np.nan)

    fig = plt.figure(figsize=(12.5, 5.6))
    nr = len(vcols) + 1
    gs = GridSpec(nr, 2, figure=fig, width_ratios=[1.0, 1.45], wspace=0.18, hspace=0.12, left=0.02, right=0.98,
                  top=0.92, bottom=0.09)
    av = fig.add_subplot(gs[:, 0])
    r0, c0, s = F.crop_box(cen[0], side)
    im = av.imshow(F.crop(first, r0, c0, s), cmap='gray', vmin=lo, vmax=hi)
    av.set_xticks([]); av.set_yticks([])
    F._scalebar(av)
    if mc.show_full:
        ai = av.inset_axes([0.62, 0.0, 0.38, 0.38 * 732 / 968])
        im_full = ai.imshow(first[::4, ::4], cmap='gray', vmin=lo, vmax=hi)
        ai.set_xticks([]); ai.set_yticks([])
        box = ai.add_patch(Rectangle((c0 / 4, r0 / 4), s / 4, s / 4, fill=False, ec='y', lw=0.8))
        spl_full, = ai.plot([], [], color=F.C_BODY, lw=0.6)
    ttl = av.set_title('', fontsize=10, loc='left')

    D = d.D
    tv = D.t.to_numpy(float)
    half = mc.trace_s / 2
    wv = (tv >= t0 - half) & (tv <= t1 + half)
    w20 = nm.window(t0 - half, t1 + half)
    axs, curs = [], []
    for i, c in enumerate(vcols):
        a = fig.add_subplot(gs[i, 1], sharex=axs[0] if axs else None)
        col = F.C_S if c == 'S' else F.C_VEL if c == 'velocity' else 'k'
        a.plot(tv[wv], D[c].to_numpy(float)[wv], color=col, lw=1.3)
        if c == 'velocity':
            a.axhline(0, color='0.6', lw=0.5)
            if 'state' in D:
                F._states(a, D, t0 - half, t1 + half)
        a.set_ylabel({'S': 'S', 'velocity': 'velocity\n(mm/s)'}.get(c, c), fontsize=8)
        axs.append(a)
    a = fig.add_subplot(gs[len(vcols), 1], sharex=axs[0] if axs else None)
    base = nm.deg - nm.bp
    a.fill_between(nm.t[w20], (base - nm.env)[w20], (base + nm.env)[w20], color=F.C_ENV, alpha=0.45, lw=0)
    a.plot(nm.t[w20], nm.raw[w20], color='0.75', lw=0.5)
    a.plot(nm.t[w20], nm.deg[w20], color=F.C_ANGLE, lw=1.0)
    a.axhline(0, color='0.5', lw=0.5)
    a.set_ylabel('nose angle\n(deg)', fontsize=8)
    axs.append(a)
    # a = fig.add_subplot(gs[len(vcols) + 1, 1], sharex=axs[0])
    # a.plot(nm.t[w20], getattr(nm, freq_col)[w20], '.', ms=2, color=F.C_FREQ.get(freq_col, 'k'))
    # a.set_ylim(0, cfg.nose.band_hz[1])
    # a.set_ylabel(f'{freq_col}\n(Hz)', fontsize=8)
    # a.set_xlabel('s from encounter')
    # axs.append(a)
    for a in axs:
        curs.append(a.axvline(t0, color='r', lw=1))
        a.tick_params(labelsize=7)
        if a is not axs[-1]:
            a.tick_params(labelbottom=False)
    fig.suptitle(f'{nm.name}: nose bending, {t0:.1f}-{t1:.1f} s from encounter '
                 f'(x{mc.speedup:g} speed; magenta = nose segment, cyan = neck)', fontsize=10)
    drawn = []

    def draw(i):
        nonlocal drawn
        k = ks[i]
        img = frames[i]
        r0, c0, s = F.crop_box(cen[i], side)
        im.set_data(F.crop(img, r0, c0, s))
        for art in drawn:
            art.remove()
        drawn = F.draw_nose(av, kin, nm, k, r0, c0, fontsize=10)
        if mc.show_full:
            im_full.set_data(img[::4, ::4])
            box.set_xy((c0 / 4, r0 / 4))
            S = kin.splines[k]
            spl_full.set_data(S[:, 1] / 4, S[:, 0] / 4) if np.isfinite(S).all() else spl_full.set_data([], [])
        sname = STATE_NAMES.get(st[k]) if np.isfinite(st[k]) else None
        f = getattr(nm, freq_col)[k]
        ttl.set_text(f't = {nm.t[k]:6.2f} s' + (f'   {sname}' if sname else '') +
                     (f'   {f:.2f} Hz' if np.isfinite(f) else ''))
        ttl.set_color(STATE_COLORS_BY_NAME.get(sname, 'k') if sname else 'k')
        tk = nm.t[k]
        axs[0].set_xlim(tk - half, tk + half)
        for c in curs:
            c.set_xdata([tk, tk])
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(ks), blit=False)
    fps = nm.fs / mc.step * mc.speedup
    ext = '.mp4' if _ffmpeg() else '.gif'
    out = out or os.path.join(movie_dir('nose'), f'{nm.name}_{name}_{t0:.0f}-{t1:.0f}s{ext}')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    writer = (animation.FFMpegWriter(fps=fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p'])
              if ext == '.mp4' else animation.PillowWriter(fps=fps))
    anim.save(out, writer=writer, dpi=mc.dpi)
    plt.close(fig)
    return out
