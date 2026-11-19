"""Figures of notebook 18: NIR frames with the centreline and the nose angle drawn on, frame strips, nose-aligned
posture stacks, time series with the 5-HT signal and behaviour, spectrograms, distributions, triggered averages.

Drawing convention (every overlay): centreline yellow, back ("neck") segment cyan, front (nose) segment magenta,
the straight continuation of the back segment dashed white, the angle as an arc between that and the nose segment,
DLC keypoints as small crosses (nose red, metacorpus orange, grinder blue). Images are shown as imshow does
(row 0 at the top), so a + angle is a counter-clockwise turn of the nose on screen.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..common.style import STATE_COLORS_BY_NAME, savefig
from . import metrics as NM

C_BODY, C_BACK, C_FRONT, C_EXT = '#ffd92f', '#00bfc4', '#e7298a', 'w'
C_ANGLE = '#5e3c99'        # the nose angle trace
C_ENV = '#b2abd2'          # its envelope
C_S = '#1b7837'            # 5-HT signal (sensor green, as everywhere)
C_VEL = '#2166ac'
C_PUMP = '#8c510a'
C_FREQ = {'f_hilb': '#e66101', 'f_spec': '#5e3c99', 'f_zc': '#1b9e77'}
DLC_COLORS = ('#d7191c', '#fdae61', '#2c7bb6')
UM = NM.UM_PER_PX


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _save(fig, name, cfg, nm=None):
    if cfg is not None and cfg.style.save:
        savefig(fig, f'{nm.name}_{name}' if nm is not None else name, 'nose', formats=tuple(cfg.style.formats))
    return fig


# ----------------------------------------------------------------------------- picking frames
def pick_frames(nm, t0: float, t1: float, n: int = 6) -> np.ndarray:
    """n evenly spaced frames (indices) passing QC between t0 and t1 (s from the encounter)."""
    cand = np.flatnonzero(nm.ok & nm.window(t0, t1) & np.isfinite(nm.deg))
    if not cand.size:
        raise ValueError(f'no valid frames in {t0:.1f}-{t1:.1f} s')
    return cand[np.linspace(0, cand.size - 1, min(n, cand.size)).round().astype(int)]


def pick_extremes(nm, t0: float | None = None, t1: float | None = None) -> np.ndarray:
    """[most negative, straightest, most positive] frame of the smoothed angle (inside t0..t1 if given)."""
    w = nm.ok & np.isfinite(nm.deg)
    if t0 is not None:
        w &= nm.window(t0, t1)
    c = np.flatnonzero(w)
    x = nm.deg[c]
    return c[[int(np.argmin(x)), int(np.argmin(np.abs(x))), int(np.argmax(x))]]


def crop_box(center_rc, side_px: float, shape=(NM.IMG_H, NM.IMG_W)) -> tuple:
    """(r0, c0, side) of a square crop centred on (row, col); it may extend past the image (padded with black)."""
    s = int(round(side_px))
    return int(round(center_rc[0] - s / 2)), int(round(center_rc[1] - s / 2)), s


def crop(img: np.ndarray, r0: int, c0: int, s: int) -> np.ndarray:
    out = np.zeros((s, s), img.dtype)
    R0, C0 = max(r0, 0), max(c0, 0)
    R1, C1 = min(r0 + s, img.shape[0]), min(c0 + s, img.shape[1])
    if R1 > R0 and C1 > C0:
        out[R0 - r0:R1 - r0, C0 - c0:C1 - c0] = img[R0:R1, C0:C1]
    return out


def _clim(imgs):
    return float(np.percentile(imgs, 0.5)), float(np.percentile(imgs, 99.5))


# ----------------------------------------------------------------------------- the overlay
def _arc_patch(vertex, ext_dir, front_dir, radius, color='w'):
    """Arc (data coords: x = col, y = row) from the straight continuation to the nose segment, the short way."""
    from matplotlib.patches import Arc
    a1 = np.degrees(np.arctan2(ext_dir[0], ext_dir[1]))
    a2 = np.degrees(np.arctan2(front_dir[0], front_dir[1]))
    dlt = (a2 - a1 + 180) % 360 - 180
    th1, th2 = (a1, a1 + dlt) if dlt >= 0 else (a2, a2 - dlt)
    return Arc((vertex[1], vertex[0]), 2 * radius, 2 * radius, theta1=th1, theta2=th2, color=color, lw=1.2)


def draw_nose(ax, kin, nm, k: int, r0: float = 0.0, c0: float = 0.0, body: bool = True, dlc: bool = True,
              label: bool = True, lw: float = 1.6, fontsize: int = 9) -> list:
    """Draw frame k's centreline, nose segments, angle arc and DLC points on ``ax`` (image already shown, offset
    by (r0, c0) = top-left corner of the crop). Returns the artists (for animations)."""
    art = []
    lims = ax.get_xlim(), ax.get_ylim()                 # keep the image's limits (the body runs past a crop)
    ax.set_autoscale_on(False)
    S = kin.splines[k].astype(float) - [r0, c0]
    if body and np.isfinite(S).all():
        art += ax.plot(S[:, 1], S[:, 0], color=C_BODY, lw=lw * 0.8, alpha=0.9)
    tip, vtx, back = nm.pts[k] - [r0, c0]
    if np.isfinite(nm.pts[k]).all():
        art += ax.plot([back[1], vtx[1]], [back[0], vtx[0]], color=C_BACK, lw=lw + 1.2, solid_capstyle='round')
        art += ax.plot([vtx[1], tip[1]], [vtx[0], tip[0]], color=C_FRONT, lw=lw + 1.2, solid_capstyle='round')
        u = vtx - back
        L = np.linalg.norm(tip - vtx)
        ext = vtx + u / np.linalg.norm(u) * L
        art += ax.plot([vtx[1], ext[1]], [vtx[0], ext[0]], '--', color=C_EXT, lw=1.0, alpha=0.9)
        art.append(ax.add_patch(_arc_patch(vtx, u, tip - vtx, 0.55 * L)))
        art += ax.plot(tip[1], tip[0], 'o', color='w', mec='k', mew=0.5, ms=4)
        if label:
            a = nm.deg[k] if np.isfinite(nm.deg[k]) else nm.raw[k]
            art.append(ax.text(0.03, 0.97, f'{a:+.0f}°', transform=ax.transAxes, ha='left', va='top', color='w',
                               fontsize=fontsize + 2, fontweight='bold',
                               bbox=dict(boxstyle='round,pad=0.2', fc='k', ec='none', alpha=0.5)))
    if dlc and getattr(kin, 'kp', None) is not None:
        for j, col in enumerate(DLC_COLORS):
            x, y, cf = kin.kp[k, :, j]
            if cf >= nm.cfg.nose.dlc_min_conf:
                art += ax.plot(x - c0, y - r0, 'x', color=col, ms=5, mew=1.2)
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
    return art


def _scalebar(ax, um=50.0, color='w'):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    L = um / UM
    xs, ys = x0 + 0.06 * (x1 - x0), y0 + 0.07 * (y1 - y0)
    ax.plot([xs, xs + L], [ys, ys], color=color, lw=2.5)
    ax.text(xs + L / 2, ys + 0.04 * (y1 - y0), f'{um:g} µm', ha='center', va='bottom', color=color, fontsize=7)


def _crop_for(nm, k, cfg):
    side = cfg.movie.crop_um / UM
    v = nm.pts[k, 1]
    if not np.isfinite(v).all():
        v = np.array([NM.IMG_H / 2, NM.IMG_W / 2])
    return crop_box(v, side)


def frame(kin, nm, k: int, cfg, img: np.ndarray | None = None):
    """One frame: the whole NIR image with the centreline (box = close-up) | the head close-up with the angle."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    img = kin.images([k])[0] if img is None else img
    lo, hi = _clim(img)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(width_ratios=[1.32, 1]))
    ax[0].imshow(img, cmap='gray', vmin=lo, vmax=hi)
    draw_nose(ax[0], kin, nm, k, label=False, lw=1.0)
    r0, c0, s = _crop_for(nm, k, cfg)
    ax[0].add_patch(Rectangle((c0, r0), s, s, fill=False, ec='w', lw=1, ls=':'))
    ax[0].set_title(f'{nm.name}  frame {k}  t = {nm.t[k]:.2f} s from encounter', fontsize=9)
    ax[1].imshow(crop(img, r0, c0, s), cmap='gray', vmin=lo, vmax=hi)
    draw_nose(ax[1], kin, nm, k, r0, c0)
    _scalebar(ax[1])
    nc = nm.cfg.nose
    ax[1].set_title(f'nose angle {nm.raw[k]:+.1f}° raw, {nm.deg[k]:+.1f}° smoothed '
                    f'(vertex {nc.vertex_um:g} µm, back {nc.back_um:g} µm)', fontsize=9)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    return _save(fig, f'frame_{k}', cfg, nm)


def frame_strip(kin, nm, ks, cfg, ncol: int = 6, title: str | None = None, panel_in: float = 2.0):
    """Head close-ups of frames ``ks`` (one panel each) with the nose angle drawn on."""
    plt = _plt()
    ks = np.asarray(ks, int)
    imgs = kin.images(ks)
    lo, hi = _clim(imgs)
    nrow = int(np.ceil(len(ks) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(panel_in * ncol, panel_in * nrow + 0.4), squeeze=False)
    for a in axs.ravel():
        a.axis('off')
    for i, k in enumerate(ks):
        a = axs.ravel()[i]
        r0, c0, s = _crop_for(nm, k, cfg)
        a.imshow(crop(imgs[i], r0, c0, s), cmap='gray', vmin=lo, vmax=hi)
        draw_nose(a, kin, nm, k, r0, c0, fontsize=7, lw=1.2)
        a.set_title(f't = {nm.t[k]:.2f} s', fontsize=8)
    _scalebar(axs.ravel()[0])
    fig.suptitle(title or f'{nm.name}: nose close-ups (magenta = nose segment, cyan = neck, dashed = straight)',
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, f'strip_{int(ks[0])}_{int(ks[-1])}', cfg, nm)


# ----------------------------------------------------------------------------- posture in nose coordinates
def aligned(kin, nm, ks, s_max_um: float = 150.0, n: int = 61) -> np.ndarray:
    """(k, n, 2) the first s_max_um of each frame's centreline in µm, as (x, y) with y up: the bend vertex at the
    origin and the back segment along +x (the nose points right). A + angle bends the nose up (+y)."""
    ks = np.asarray(ks, int)
    s = np.linspace(0, s_max_um, n)
    p = NM.points_at(kin.splines[ks], kin.length_um[ks], s) * UM                 # (k, n, 2) µm (row, col)
    xy = np.stack([p[..., 1], -p[..., 0]], -1)                                   # y up: screen CCW = math CCW
    v = nm.pts[ks, 1] * UM
    b = nm.pts[ks, 2] * UM
    v_xy = np.stack([v[:, 1], -v[:, 0]], -1)
    u = v_xy - np.stack([b[:, 1], -b[:, 0]], -1)
    th = np.arctan2(u[:, 1], u[:, 0])
    c, sn = np.cos(-th), np.sin(-th)
    q = xy - v_xy[:, None]
    return np.stack([c[:, None] * q[..., 0] - sn[:, None] * q[..., 1],
                     sn[:, None] * q[..., 0] + c[:, None] * q[..., 1]], -1)


def overlay_stack(kin, nm, t0: float, t1: float, cfg, step: int = 2, color_by: str = 'time', ax=None,
                  s_max_um: float = 150.0):
    """Every step-th frame's anterior centreline between t0 and t1, in nose coordinates (``aligned``), coloured by
    time or by the nose angle. Shows the fan of nose positions the worm swept through."""
    plt = _plt()
    ks = np.flatnonzero(nm.ok & nm.window(t0, t1))[::step]
    A = aligned(kin, nm, ks, s_max_um)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
    else:
        fig = ax.figure
    if color_by == 'time':
        val, cmap, lab, norm = nm.t[ks], 'viridis', 's from encounter', None
    else:
        from matplotlib.colors import TwoSlopeNorm
        val, cmap, lab = nm.deg[ks], 'PuOr', 'nose angle (deg)'
        m = np.nanmax(np.abs(val)) if np.isfinite(val).any() else 1
        norm = TwoSlopeNorm(0, -m, m)
    from matplotlib.collections import LineCollection
    lc = LineCollection(list(A), array=val, cmap=cmap, norm=norm, lw=0.8, alpha=0.6)
    ax.add_collection(lc)
    ax.plot(0, 0, 'ko', ms=3)
    ax.axvline(0, color='0.7', lw=0.5)
    ax.axhline(0, color='0.7', lw=0.5)
    ax.set_xlim(np.nanmin(A[..., 0]) - 5, np.nanmax(A[..., 0]) + 5)
    ax.set_ylim(np.nanmin(A[..., 1]) - 5, np.nanmax(A[..., 1]) + 5)
    ax.set_aspect('equal')
    ax.set_xlabel('µm (back segment along +x, nose to the right)')
    ax.set_ylabel('µm (+ = + angle side)')
    plt.colorbar(lc, ax=ax, label=lab, shrink=0.8)
    ax.set_title(f'{nm.name}: {len(ks)} frames, {t0:.0f}-{t1:.0f} s', fontsize=9)
    if own:
        fig.tight_layout()
        return _save(fig, f'stack_{t0:.0f}_{t1:.0f}', cfg, nm)
    return fig


# ----------------------------------------------------------------------------- time series
def _states(ax, D, t0, t1):
    t = D['t'].to_numpy(float)
    w = (t >= t0) & (t <= t1)
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        ax.fill_between(t[w], 0, 1, where=(D['state'] == k).to_numpy()[w], color=STATE_COLORS_BY_NAME[name], lw=0,
                        step='mid', label=name, transform=ax.get_xaxis_transform(), alpha=0.18)


def timeseries(d, nm, cfg, t0: float | None = None, t1: float | None = None, spectro: bool = True,
               freq: tuple = ('f_hilb', 'f_spec', 'f_zc'), states: bool = True):
    """Stacked panels on one time axis: S, velocity (+ states), pumping, the signed nose angle (raw grey, smoothed,
    ± envelope), |angle|, frequency, and (spectro) the spectrogram. 20 Hz panels show every frame."""
    plt = _plt()
    D = d.D
    t0 = float(D.t.iloc[0]) if t0 is None else t0
    t1 = float(D.t.iloc[-1]) if t1 is None else t1
    w = nm.window(t0, t1)
    wv = ((D.t >= t0) & (D.t <= t1)).to_numpy()
    has_pump = 'pump_lp' in D and np.isfinite(D.pump_lp[wv]).any()
    rows = ['S', 'vel'] + (['pump'] if has_pump else []) + ['deg', 'abs', 'freq'] + (['spec'] if spectro else [])
    hr = {'S': 1, 'vel': 1, 'pump': 0.7, 'deg': 1.5, 'abs': 1, 'freq': 1, 'spec': 1.2}
    fig, axs = plt.subplots(len(rows), 1, figsize=(12, 1.35 * sum(hr[r] for r in rows) + 0.6), sharex=True,
                            gridspec_kw=dict(height_ratios=[hr[r] for r in rows], hspace=0.12))
    ax = dict(zip(rows, axs))
    tv, t20 = D.t.to_numpy(float), nm.t
    ax['S'].plot(tv[wv], D.S[wv], color=C_S, lw=1.2)
    ax['S'].set_ylabel(f'S\n({getattr(d, "units", "")})', fontsize=8)
    ax['vel'].plot(tv[wv], D.velocity[wv], color=C_VEL, lw=1)
    ax['vel'].axhline(0, color='0.6', lw=0.5)
    ax['vel'].set_ylabel('velocity\n(mm/s)', fontsize=8)
    if has_pump:
        ax['pump'].plot(tv[wv], D.pump_lp[wv], color=C_PUMP, lw=1)
        ax['pump'].set_ylabel('pumping\n(Hz)', fontsize=8)
    a = ax['deg']
    a.plot(t20[w], nm.raw[w], color='0.75', lw=0.5, label='raw')
    base = nm.deg - nm.bp                                       # the slow posture the oscillation rides on
    a.fill_between(t20[w], (base - nm.env)[w], (base + nm.env)[w], color=C_ENV, alpha=0.45, lw=0,
                   label='slow posture ± envelope')
    a.plot(t20[w], nm.deg[w], color=C_ANGLE, lw=0.9, label='smoothed')
    a.axhline(0, color='0.5', lw=0.5)
    a.set_ylabel('nose angle\n(deg, signed)', fontsize=8)
    a.legend(fontsize=7, loc='upper right', ncol=3, frameon=False)
    a = ax['abs']
    a.plot(t20[w], nm.abs[w], color=C_ANGLE, lw=0.7, label='|angle|')
    a.plot(t20[w], nm.env[w], color='k', lw=0.9, label='envelope')
    a.axhline(nm.cfg.nose.env_min_deg, color='r', lw=0.6, ls=':', label='bending threshold')
    a.set_ylabel('amplitude\n(deg)', fontsize=8)
    a.legend(fontsize=7, loc='upper right', ncol=3, frameon=False)
    a = ax['freq']
    for c in freq:
        a.plot(t20[w], getattr(nm, c)[w], '.', ms=1.2, color=C_FREQ[c], label=c)
    a.set_ylim(0, nm.cfg.nose.band_hz[1])
    a.set_ylabel('frequency\n(Hz)', fontsize=8)
    a.legend(fontsize=7, loc='upper right', ncol=3, frameon=False, markerscale=6)
    if spectro:
        spectrogram(nm, cfg, t0, t1, ax=ax['spec'], colorbar=False)
    if states and 'state' in D:
        for r in ('vel', 'deg', 'abs'):
            _states(ax[r], D, t0, t1)
        ax['vel'].legend(fontsize=7, loc='upper right', ncol=3, frameon=False)
    axs[-1].set_xlabel('s from encounter')
    axs[-1].set_xlim(t0, t1)
    fig.suptitle(f'{nm.name}: nose bending with the 5-HT signal and behaviour', fontsize=10)
    fig.subplots_adjust(top=0.95, bottom=0.06, left=0.08, right=0.98)
    fig.align_ylabels(axs)
    return _save(fig, f'timeseries_{t0:.0f}_{t1:.0f}', cfg, nm)


def spectrogram(nm, cfg, t0: float | None = None, t1: float | None = None, ax=None, colorbar: bool = True):
    """log10 power of the nose angle in sliding windows (nose.spec_win_s); dots = f_spec peaks."""
    plt = _plt()
    sp = nm.spec
    tw = np.interp(sp['t_idx'], np.arange(len(nm.t)), nm.t)
    t0 = tw[0] if t0 is None else t0
    t1 = tw[-1] if t1 is None else t1
    w = (tw >= t0) & (tw <= t1)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(12, 2.6))
    with np.errstate(divide='ignore', invalid='ignore'):
        L = np.log10(sp['power'][w]).T
    fin = L[np.isfinite(L)]
    vmin, vmax = (np.percentile(fin, [5, 99.5]) if fin.size else (None, None))
    m = ax.pcolormesh(tw[w], sp['f'], L, shading='nearest', cmap='magma', vmin=vmin, vmax=vmax, rasterized=True)
    pk = sp['peak'][w]
    ax.plot(tw[w], pk, '.', color='c', ms=1.5)
    ax.set_ylim(0, nm.cfg.nose.fmax_hz)
    ax.set_ylabel('Hz', fontsize=8)
    if colorbar:
        plt.colorbar(m, ax=ax, label='log10 power (deg²/Hz)')
    if own:
        ax.set_xlabel('s from encounter')
        ax.set_title(f'{nm.name}: spectrogram of the nose angle ({sp.get("win_s", np.nan):.1f} s windows); '
                     'cyan = peak in band', fontsize=9)
        fig.tight_layout()
        return _save(fig, 'spectrogram', cfg, nm)
    return ax.figure


def distributions(nm, d, cfg, by_state: bool = True):
    """Histograms of the signed angle, |angle|, and half-cycle frequency, split by locomotion state."""
    plt = _plt()
    from .data import at_frames
    kin = d.extra['kin']
    st = at_frames(d, kin, 'state') if by_state and 'state' in d.D else np.full(len(nm.t), np.nan)
    groups = [('all (post-encounter)' if by_state else 'all', np.isfinite(st) if by_state
               else np.ones(len(nm.t), bool), 'k')]
    if by_state:
        groups += [(name, st == k, STATE_COLORS_BY_NAME[name]) for k, name in ((1, 'forward'), (0, 'pause'),
                                                                               (-1, 'reverse'))]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for lab, m, col in groups:
        ax[0].hist(nm.deg[m & nm.ok], bins=np.arange(-90, 91, 3), histtype='step', density=True, color=col,
                   label=f'{lab} (n={int((m & nm.ok).sum())})')
        ax[1].hist(nm.abs[m & nm.ok], bins=np.arange(0, 91, 2), histtype='step', density=True, color=col)
    H = nm.halves
    if len(H):
        big = H[H.peak_deg.abs() >= nm.cfg.nose.env_min_deg]
        ks = big.k_peak.to_numpy(int)
        for lab, m, col in groups:
            sel = m[ks]
            ax[2].hist(big.freq_hz.to_numpy()[sel], bins=np.linspace(0, nm.cfg.nose.band_hz[1], 31), histtype='step',
                       density=True, color=col)
    ax[0].set_xlabel('nose angle (deg, signed)')
    ax[1].set_xlabel('|nose angle| (deg)')
    ax[2].set_xlabel('half-cycle frequency 1 / (2 duration) (Hz)')
    for a in ax:
        a.set_ylabel('density')
    ax[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f'{nm.name}: nose bending distributions', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'distributions', cfg, nm)


def method_check(nm, cfg):
    """Does the definition hold up? spline angle vs DLC keypoint angle | f_hilb vs f_spec | half-cycle peak vs
    duration."""
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    m = np.isfinite(nm.deg) & np.isfinite(nm.kp_deg)
    if m.sum() > 10:
        ax[0].hexbin(nm.kp_deg[m], nm.deg[m], gridsize=60, bins='log', cmap='Greys', extent=(-90, 90, -90, 90))
        ax[0].plot([-90, 90], [-90, 90], 'r-', lw=0.6)
        ax[0].set_title(f'r = {np.corrcoef(nm.kp_deg[m], nm.deg[m])[0, 1]:.2f} (n = {m.sum()})', fontsize=9)
    ax[0].set_xlabel('DLC head angle (deg)\n(grinder→metacorpus vs metacorpus→nose)')
    ax[0].set_ylabel('spline nose angle (deg)')
    m = np.isfinite(nm.f_hilb) & np.isfinite(nm.f_spec)
    hi = nm.cfg.nose.band_hz[1]
    if m.sum() > 10:
        ax[1].hexbin(nm.f_spec[m], nm.f_hilb[m], gridsize=50, bins='log', cmap='Greys', extent=(0, hi, 0, hi))
        ax[1].plot([0, hi], [0, hi], 'r-', lw=0.6)
        ax[1].set_title(f'r = {np.corrcoef(nm.f_spec[m], nm.f_hilb[m])[0, 1]:.2f}', fontsize=9)
    ax[1].set_xlabel('f_spec (Hz)')
    ax[1].set_ylabel('f_hilb (Hz)')
    H = nm.halves
    if len(H):
        ax[2].scatter(H.dur_s, H.peak_deg.abs(), s=4, c=np.where(H.side > 0, '#e66101', '#5e3c99'), alpha=0.6)
        ax[2].axhline(nm.cfg.nose.env_min_deg, color='r', lw=0.6, ls=':')
    ax[2].set_xlabel('half-cycle duration (s)')
    ax[2].set_ylabel('|peak| (deg)')
    ax[2].set_title('half-cycles (orange = + side, purple = − side)', fontsize=9)
    fig.tight_layout()
    return _save(fig, 'method_check', cfg, nm)


def qc_table(nm):
    """Fraction of frames passing each QC check."""
    import pandas as pd
    return pd.DataFrame({'fraction passing': nm.qc.mean(), 'frames failing': (~nm.qc).sum()})


# ----------------------------------------------------------------------------- triggered averages
def triggered(nm, d, cfg, times, cols=('env', 'abs', 'f_spec'), vcols=('S', 'velocity'), pre: float = 15.0,
              post: float = 30.0, title: str = 'reversal onsets', smooth_s: float = 1.0):
    """Mean ± SEM of 20 Hz nose columns (moving average over smooth_s first) and per-volume columns of d.D around
    event times (s from encounter)."""
    plt = _plt()
    times = np.asarray(times, float)
    fs = nm.fs
    lag20 = np.arange(-int(pre * fs), int(post * fs) + 1) / fs
    lagv = np.arange(-int(pre / d.dt), int(post / d.dt) + 1) * d.dt
    tv = d.D.t.to_numpy(float)
    fig, axs = plt.subplots(1, len(cols) + len(vcols), figsize=(3.1 * (len(cols) + len(vcols)), 2.9))
    for a, c in zip(axs, list(vcols) + list(cols)):
        is20 = c in cols
        lag = lag20 if is20 else lagv
        x = NM._ma(getattr(nm, c), int(round(smooth_s * fs))) if is20 else d.D[c].to_numpy(float)
        tt = nm.t if is20 else tv
        M = np.vstack([np.interp(t + lag, tt, x, left=np.nan, right=np.nan) for t in times]) if len(times) else \
            np.full((1, len(lag)), np.nan)
        if is20:   # np.interp ignores NaN gaps: mask samples whose nearest frame is NaN
            j = np.clip(np.searchsorted(tt, times[:, None] + lag[None]), 0, len(tt) - 1)
            M[~np.isfinite(x[j])] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mu = np.nanmean(M, 0)
            se = np.nanstd(M, 0) / np.sqrt(np.maximum(np.isfinite(M).sum(0), 1))
        col = C_S if c == 'S' else C_VEL if c == 'velocity' else C_FREQ.get(c, C_ANGLE)
        a.fill_between(lag, mu - se, mu + se, color=col, alpha=0.25, lw=0)
        a.plot(lag, mu, color=col, lw=1.2)
        a.axvline(0, color='k', lw=0.6, ls=':')
        a.set_title(NM.LABELS.get(c, c), fontsize=8)
        a.set_xlabel('s from event')
    fig.suptitle(f'{nm.name}: triggered on {len(times)} {title} (mean ± SEM)', fontsize=10)
    fig.tight_layout()
    return _save(fig, f'triggered_{title.replace(" ", "_")}', cfg, nm)
