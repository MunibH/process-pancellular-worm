"""Every figure of notebook 19 (signal <-> behaviour). Functions return the matplotlib figure; with
``cfg.style.save`` they are also written to figures/sigbeh/<worm>_<name>."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.style import GROUP_COLORS, STATE_COLORS_BY_NAME, savefig, set_style
from . import analyses as AN, ap as AP, data as SD, events as EV
from .data import C_S

MODE_COLORS = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d', '#666666']
PHASE_TICKS = ([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ['trough', 'rising', 'peak', 'falling', 'trough'])


def _plt():
    import matplotlib.pyplot as plt
    return plt


def apply_style(cfg):
    set_style(cfg.style.preset, cfg.style.font)


def _save(fig, name, cfg, d=None):
    if cfg.style.save:
        savefig(fig, f'{d.name}_{name}' if d is not None else name, 'sigbeh', formats=tuple(cfg.style.formats))
    return fig


def _grid(n, ncols, cfg, h=2.6, sharex=True, sharey=False, **kw):
    plt = _plt()
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, ax = plt.subplots(nrows, ncols, figsize=(cfg.style.width, h * nrows + 0.7), squeeze=False, sharex=sharex,
                           sharey=sharey, **kw)
    for a in ax.ravel()[n:]:
        a.axis('off')
    return fig, ax


def _shade(ax, ev, cfg, alpha=0.15):
    for e in ev.itertuples():
        ax.axvspan(e.t0, e.t1, color=cfg.style.rise_color if e.kind == 'rise' else cfg.style.fall_color, alpha=alpha, lw=0)


def _states(ax, D):
    t = D['t'].to_numpy(float)
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        ax.fill_between(t, 0, 1, where=(D['state'] == k).to_numpy(), color=STATE_COLORS_BY_NAME[name], lw=0,
                        step='mid', label=name)


def busiest(d, t_len: float = 120.0, col: str = 'speed_um') -> tuple:
    """(t0, t1) of the t_len window where ``col`` varies most (default close-up window)."""
    t, y = d.t, d.D[col].to_numpy(float)
    n = max(2, int(round(t_len / d.dt)))
    if len(y) <= n:
        return float(t[0]), float(t[-1])
    s = pd.Series(y).rolling(n, min_periods=n // 2).std().to_numpy(float)
    i = int(np.nanargmax(s)) if np.isfinite(s).any() else n
    return float(t[max(0, i - n + 1)]), float(t[i])


# ============================================================================= 1. overview
def overview(d, det, ev, cfg, t_range: tuple | None = None, title: str | None = None):
    """Everything on one time axis: S with its zigzag peaks / troughs and rises / falls; velocity; speed; velocity
    state and reversals; nose bending (amplitude and frequency); pumping; v_posture with its envelopes."""
    plt = _plt()
    D, t = d.D, d.t
    kin, env, nm = d.extra['kin'], d.extra['env'], d.extra['nose']
    t0, t1 = t_range or (float(t[0]), float(t[-1]))
    has_pump = np.isfinite(D['pump_lp']).sum() > 50
    rows = ['S', 'vel', 'speed', 'state', 'nose', 'nosef'] + (['pump'] if has_pump else []) + ['vpost']
    hr = {'S': 1.5, 'state': 0.45}
    fig, ax = plt.subplots(len(rows), 1, figsize=(cfg.style.width, 1.45 * len(rows) + 1.2), sharex=True,
                           height_ratios=[hr.get(r, 1.0) for r in rows], layout='constrained')
    A = dict(zip(rows, ax))
    a = A['S']
    a.plot(t, D['S'], color=cfg.style.raw_color, lw=0.8, label='S')
    a.plot(det['t'], det['s'], color=C_S, lw=1.4, label='S smoothed')
    _shade(a, ev, cfg)
    ex = det['extrema']
    for typ, mk, c in (('peak', 'v', cfg.style.fall_color), ('trough', '^', cfg.style.rise_color)):
        e = ex[(ex['type'] == typ) & ex['confirmed']]
        a.plot(e['t'], e['y'], mk, color=c, ms=6, mec='k', mew=0.4, label=f'{typ}s ({len(e)})')
    a.set_ylabel(f'S ({d.units})')
    a.legend(fontsize=7, ncol=4, loc='upper right')
    a = A['vel']
    a.plot(t, D['vel_um'], color=SD.BEH['vel_um']['color'], lw=0.9)
    a.axhline(0, color='0.5', lw=0.5)
    a.set_ylabel('velocity\n(µm/s)')
    A['speed'].plot(t, D['speed_um'], color=SD.BEH['speed_um']['color'], lw=0.9)
    A['speed'].set_ylabel('speed\n(µm/s)')
    a = A['state']
    _states(a, D)
    rev = D['rev'].to_numpy(float) == 1
    a.fill_between(t, 1.05, 1.35, where=rev, color=EV.COLORS['reversal'], lw=0, step='mid', label='reversal (merged rule)')
    a.set_ylim(0, 1.4); a.set_yticks([])
    a.set_ylabel('state\n(colours: right)', rotation=0, ha='right', va='center', fontsize=7)
    a.legend(fontsize=6, ncol=4, loc='upper right', framealpha=0.9)
    a = A['nose']
    w = (nm.t >= t0) & (nm.t <= t1)
    if (t1 - t0) <= 200:
        a.plot(nm.t[w], np.abs(nm.deg[w]), color='0.75', lw=0.5, label='|nose angle|, 20 Hz')
    a.plot(t, D['nose_env'], color=SD.BEH['nose_env']['color'], lw=1.1, label='bending amplitude (envelope)')
    a.axhline(cfg.nose.env_min_deg, color='k', ls=':', lw=0.7)
    a.set_ylabel('nose bending\n(deg)')
    a.legend(fontsize=6, ncol=2, loc='upper right')
    A['nosef'].plot(t, D['nose_f_spec'], color=SD.BEH['nose_f_spec']['color'], lw=1.0)
    A['nosef'].set_ylabel('nose freq.\n(Hz)')
    if has_pump:
        A['pump'].plot(t, D['pumping'], color='0.75', lw=0.5, label='per volume')
        A['pump'].plot(t, D['pump_lp'], color=SD.BEH['pump_lp']['color'], lw=1.1, label='low-passed')
        A['pump'].set_ylabel('pumping\n(Hz)')
        A['pump'].legend(fontsize=6, ncol=2, loc='upper right')
    a = A['vpost']
    wk = (kin.t >= t0) & (kin.t <= t1)
    if (t1 - t0) <= 200:
        a.plot(kin.t[wk], env['v'][wk], color='0.75', lw=0.4, label='v_posture, 20 Hz')
    else:
        a.plot(t, D['v_post'], color='0.7', lw=0.6, label='v_posture, volume mean')
    a.plot(t, D['vpost_up'], color=SD.BEH['vpost_up']['color'], lw=1.2, label='upper envelope')
    a.plot(t, D['vpost_lo'], color=SD.BEH['vpost_lo']['color'], lw=1.0, label='lower envelope')
    a.set_ylabel('v_posture\n(rad/s)')
    a.legend(fontsize=6, ncol=3, loc='upper right')
    a.set_xlabel('time from encounter (s)')
    a.set_xlim(t0, t1)
    for r in rows[1:]:
        if r != 'state':
            _shade(A[r], ev, cfg, alpha=0.07)
    fig.suptitle(title or f'{d.name}: signal and behaviours (orange / purple shading = rises / falls of S, zigzag)',
                 fontsize=10)
    return _save(fig, 'overview' + ('_zoom' if t_range else ''), cfg, d)


# ============================================================================= 2a. eigenworms
def _shape(theta, ds=1.0):
    """Centreline (x, y) from tangent angles, nose at the origin, first 10 % pointing up."""
    th = theta - np.mean(theta[:max(2, len(theta) // 10)]) + np.pi / 2
    x, y = np.r_[0, np.cumsum(np.cos(th))] * ds, np.r_[0, np.cumsum(np.sin(th))] * ds
    return x, -y


def eigen_modes(d, cfg, n_show: int | None = None):
    """The eigenworm modes e_i(s) (how each mode bends the body along its length) and the fraction of posture
    variance each explains: pooled basis (used) against this recording's own PCA."""
    plt = _plt()
    kin = d.extra['kin']
    b = kin.basis
    C, evr = np.asarray(b['components']), np.asarray(b['evr'])
    n = n_show or cfg.kin.n_modes
    s = kin.s_um
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width, 3.6), width_ratios=[2.2, 1])
    for i in range(min(n, len(C))):
        ax[0].plot(s, C[i], color=MODE_COLORS[i], lw=1.8, label=f'mode {i + 1} ({evr[i]:.0%})')
    ax[0].axhline(0, color='k', lw=0.5)
    ax[0].axvspan(*cfg.kin.head_um, color='0.92', lw=0, label='head')
    ax[0].set_xlabel('µm from the nose'); ax[0].set_ylabel('mode weight e_i(s)')
    ax[0].legend(fontsize=7, ncol=3)
    ax[0].set_title(f'the {b.get("kind", "")} eigenworm modes used in v_posture', fontsize=9)
    k = np.arange(1, len(evr) + 1)
    ax[1].plot(k, np.cumsum(evr), 'o-', color='k', label='pooled basis (all worms)')
    if kin.own_body is not None:
        eo = np.asarray(kin.own_body['evr'])
        ax[1].plot(np.arange(1, len(eo) + 1), np.cumsum(eo), 's--', color='0.5', label="this recording's own PCA")
    ax[1].axvline(cfg.kin.n_modes, color='r', lw=1, label=f'n_modes = {cfg.kin.n_modes}')
    ax[1].set_ylim(0, 1.02)
    ax[1].set_xlabel('number of modes'); ax[1].set_ylabel('cumulative variance explained')
    ax[1].legend(fontsize=7)
    fig.suptitle(f'{d.name}: eigenworms of the first {cfg.kin.arc_um:g} µm', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'eigen_modes', cfg, d)


def eigen_postures(d, cfg, n_sd=(-2, -1, 0, 1, 2)):
    """What each mode looks like as a body shape: the mean posture with the mode's amplitude set to -2 ... +2 SD
    of this recording (nose at the top, head pointing up)."""
    plt = _plt()
    from matplotlib import cm
    kin = d.extra['kin']
    C, mu = np.asarray(kin.basis['components']), np.asarray(kin.basis['mean'])
    n = cfg.kin.n_modes
    sd = np.nanstd(kin.alpha[:, :n], 0)
    ds = float(np.median(np.diff(kin.s_um)))
    fig, ax = plt.subplots(1, n, figsize=(cfg.style.width, 3.8), squeeze=False)
    cols = cm.coolwarm(np.linspace(0, 1, len(n_sd)))
    for i, a in enumerate(ax[0]):
        for c, k in zip(cols, n_sd):
            x, y = _shape(mu + k * sd[i] * C[i], ds)
            a.plot(x, y, color=c, lw=2 if k == 0 else 1.2, label=f'{k:+d} SD' if i == 0 else None)
        a.plot(0, 0, 'o', color='w', mec='k', ms=5)
        a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
        a.set_title(f'mode {i + 1}: SD {sd[i]:.2f} rad', fontsize=9, color=MODE_COLORS[i])
    ax[0, 0].legend(fontsize=7, loc='lower left')
    fig.suptitle(f'{d.name}: body shape as each mode goes from −2 to +2 SD (dot = nose)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'eigen_postures', cfg, d)


def pick_frame(d, t: float | None = None) -> int:
    kin = d.extra['kin']
    ok = kin.valid & (kin.t >= d.t[0]) & (kin.t <= d.t[-1]) & np.isfinite(kin.splines).all((1, 2))
    cand = np.flatnonzero(ok)
    return int(cand[np.argmin(np.abs(kin.t[cand] - (float(np.median(d.t)) if t is None else t)))])


def _crop(img, pts, margin=40):
    r0 = int(max(0, np.nanmin(pts[..., 0]) - margin)); r1 = int(min(img.shape[0], np.nanmax(pts[..., 0]) + margin))
    c0 = int(max(0, np.nanmin(pts[..., 1]) - margin)); c1 = int(min(img.shape[1], np.nanmax(pts[..., 1]) + margin))
    return img[r0:r1, c0:c1], (r0, c0)


def eigen_frame(d, cfg, k: int | None = None):
    """One video frame with its centreline, and that frame's tangent-angle profile against its reconstruction from
    1 ... n_modes eigenworms: how well a few numbers describe the posture."""
    plt = _plt()
    kin = d.extra['kin']
    k = pick_frame(d) if k is None else k
    C, mu = np.asarray(kin.basis['components']), np.asarray(kin.basis['mean'])
    img = kin.images([k])[0]
    spl = kin.splines[k]
    n_pts = len(spl)
    pos = np.arange(n_pts) * kin.length_um[k] / (n_pts - 1)
    inside = pos <= cfg.kin.arc_um
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width, 4), width_ratios=[1, 1.4])
    crop, (r0, c0) = _crop(img, spl)
    ax[0].imshow(crop, cmap='gray')
    ax[0].plot(spl[:, 1] - c0, spl[:, 0] - r0, color='0.8', lw=1, ls='--')
    ax[0].plot(spl[inside, 1] - c0, spl[inside, 0] - r0, color='#ffd92f', lw=2, label=f'analysed: first {cfg.kin.arc_um:g} µm')
    ax[0].plot(spl[0, 1] - c0, spl[0, 0] - r0, 'o', color='w', mec='k', ms=5, label='nose')
    ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].legend(fontsize=7, loc='lower right')
    ax[0].set_title(f't = {kin.t[k]:.1f} s', fontsize=9)
    th = kin.angles[k]
    ax[1].plot(kin.s_um, th, 'k', lw=2.2, label='this frame')
    a = kin.alpha_raw[k]
    for m in range(1, cfg.kin.n_modes + 1):
        rec = mu + a[:m] @ C[:m]
        r2 = 1 - np.sum((th - rec) ** 2) / np.sum((th - mu) ** 2)
        ax[1].plot(kin.s_um, rec, color=MODE_COLORS[m - 1], lw=1.2, label=f'{m} mode{"s" if m > 1 else ""} (R² {r2:.2f})')
    ax[1].set_xlabel('µm from the nose'); ax[1].set_ylabel('tangent angle θ(s) (rad)')
    ax[1].legend(fontsize=7)
    ax[1].set_title('α_i = how much of mode i this posture contains: ' +
                    ', '.join(f'α{i + 1} = {v:+.1f}' for i, v in enumerate(a[:cfg.kin.n_modes])), fontsize=9)
    fig.suptitle(f'{d.name}: a posture and its eigenworm reconstruction', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'eigen_frame', cfg, d)


def alpha_zoom(d, cfg, t0: float | None = None, dur: float = 30.0):
    """20 Hz close-up of the chain: eigenworm amplitudes alpha_i -> their derivatives -> v_posture =
    sqrt(sum (d alpha_i / dt)^2) -> its upper and lower envelope -> the per-volume values used against the signal."""
    plt = _plt()
    kin, env, n = d.extra['kin'], d.extra['env'], cfg.kin.n_modes
    t0 = busiest(d, dur)[0] if t0 is None else t0
    w = (kin.t >= t0) & (kin.t <= t0 + dur)
    wd = (d.t >= t0) & (d.t <= t0 + dur)
    fig, ax = plt.subplots(3, 1, figsize=(cfg.style.width, 7.5), sharex=True)
    for i in range(n):
        ax[0].plot(kin.t[w], kin.alpha[w, i], color=MODE_COLORS[i], lw=1, label=f'α{i + 1}')
        ax[1].plot(kin.t[w], kin.dalpha[w, i], color=MODE_COLORS[i], lw=0.9, label=f'dα{i + 1}/dt')
    ax[0].set_ylabel('amplitude α (rad)'); ax[0].legend(fontsize=7, ncol=n, loc='upper right')
    ax[1].axhline(0, color='k', lw=0.4)
    ax[1].set_ylabel('dα/dt (rad/s)'); ax[1].legend(fontsize=7, ncol=n, loc='upper right')
    a = ax[2]
    a.plot(kin.t[w], env['v'][w], color='0.55', lw=0.8, label='v_posture (20 Hz)')
    a.plot(kin.t[w], env['up'][w], color=SD.BEH['vpost_up']['color'], lw=1.6, label='upper envelope')
    a.plot(kin.t[w], env['lo'][w], color=SD.BEH['vpost_lo']['color'], lw=1.4, label='lower envelope')
    a.step(d.t[wd], d.D['v_post'][wd], where='mid', color='#8c510a', lw=1, label='volume mean')
    a.plot(d.t[wd], d.D['vpost_up'][wd], 'o', color=SD.BEH['vpost_up']['color'], ms=3, label='upper envelope per volume')
    a.set_ylabel('v_posture (rad/s)'); a.set_xlabel('time from encounter (s)')
    a.legend(fontsize=7, ncol=3, loc='upper right')
    a.set_xlim(t0, t0 + dur)
    fig.suptitle(f'{d.name}: from eigenworm amplitudes to v_posture and its envelope ({env["win_s"]:g} s window)',
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, 'alpha_zoom', cfg, d)


# ============================================================================= 2b. envelope
def envelope_windows(d, cfg, wins=(1.0, 2.0, 4.0), t0: float | None = None, dur: float = 40.0):
    """The upper / lower envelope for several window lengths, on the same 20 Hz stretch: too short follows every
    swing, too long lags behind changes in vigour."""
    from . import envelope as EN
    plt = _plt()
    kin = d.extra['kin']
    t0 = busiest(d, dur)[0] if t0 is None else t0
    w = (kin.t >= t0) & (kin.t <= t0 + dur)
    fig, ax = plt.subplots(len(wins), 1, figsize=(cfg.style.width, 2.2 * len(wins) + 0.8), sharex=True, sharey=True)
    for a, ws in zip(np.atleast_1d(ax), wins):
        up, lo = EN.envelope(kin.v_post, kin.fs, ws, cfg.env.method, cfg.kin.max_gap_s)
        a.plot(kin.t[w], kin.v_post[w], color='0.6', lw=0.7, label='v_posture (20 Hz)')
        a.plot(kin.t[w], up[w], color=SD.BEH['vpost_up']['color'], lw=1.6, label='upper')
        a.plot(kin.t[w], lo[w], color=SD.BEH['vpost_lo']['color'], lw=1.4, label='lower')
        a.set_ylabel('rad/s')
        a.set_title(f'window {ws:g} s' + ('  ← env.win_s' if np.isclose(ws, cfg.env.win_s) else ''), fontsize=9, loc='left')
    np.atleast_1d(ax)[0].legend(fontsize=7, ncol=3, loc='upper right')
    np.atleast_1d(ax)[-1].set_xlabel('time from encounter (s)')
    fig.suptitle(f"{d.name}: envelope of v_posture, method '{cfg.env.method}'", fontsize=10)
    fig.tight_layout()
    return _save(fig, 'envelope_windows', cfg, d)


def behaviour_matrix(d, cfg, cols=None, method: str = 'spearman'):
    """Correlations between the behaviour columns (volume clock): which of them say the same thing."""
    plt = _plt()
    cols = [c for c in (cols or (*cfg.beh.cols, *cfg.beh.extra, 'v_post', 'vpost_range')) if c in d.D
            and np.isfinite(d.D[c]).sum() > 50]
    cols = list(dict.fromkeys(cols))
    R = d.D[cols].corr(method=method)
    fig, ax = plt.subplots(figsize=(0.75 * len(cols) + 3.5, 0.6 * len(cols) + 2))
    im = ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f'{R.iloc[i, j]:.2f}', ha='center', va='center', fontsize=7,
                    color='w' if abs(R.iloc[i, j]) > 0.6 else 'k')
    lab = [SD.info(c)['short'] for c in cols]
    ax.set_xticks(range(len(cols)), lab, rotation=35, ha='right', fontsize=8)
    ax.set_yticks(range(len(cols)), lab, fontsize=8)
    fig.colorbar(im, ax=ax, label=f'{method} r')
    ax.set_title(f'{d.name}: how the behaviours relate to each other', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'behaviour_matrix', cfg, d), R


# ============================================================================= 2c. nose
def nose_frame(d, cfg, k: int | None = None):
    """The nose bending angle on a video frame (notebook 18's geometry): the turn from the back segment
    (back point -> vertex) to the front segment (vertex -> tip)."""
    plt = _plt()
    kin, nm = d.extra['kin'], d.extra['nose']
    if k is None:
        w = np.flatnonzero(nm.ok & (nm.t >= d.t[0]) & (nm.t <= d.t[-1]) & np.isfinite(nm.deg))
        k = int(w[np.argsort(np.abs(nm.deg[w]))[int(0.9 * len(w))]])
    img = kin.images([k])[0]
    tip, vert, back = nm.pts[k]
    um_px = 791 / 1000.0
    half = cfg.nose.back_um * um_px * 1.6
    r0, c0 = int(max(0, vert[0] - half)), int(max(0, vert[1] - half))
    crop = img[r0:int(vert[0] + half), c0:int(vert[1] + half)]
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width * 0.75, 4.2), width_ratios=[1, 1])
    full, (R0, C0) = _crop(img, kin.splines[k])
    ax[0].imshow(full, cmap='gray')
    ax[0].plot(kin.splines[k][:, 1] - C0, kin.splines[k][:, 0] - R0, color='#ffd92f', lw=1)
    ax[0].add_patch(plt.Rectangle((c0 - C0, r0 - R0), crop.shape[1], crop.shape[0], fill=False, ec='w', lw=1))
    ax[0].set_title(f't = {nm.t[k]:.1f} s', fontsize=9)
    a = ax[1]
    a.imshow(crop, cmap='gray')
    a.plot(kin.splines[k][:, 1] - c0, kin.splines[k][:, 0] - r0, color='#ffd92f', lw=0.8, alpha=0.7)
    a.annotate('', xy=(vert[1] - c0, vert[0] - r0), xytext=(back[1] - c0, back[0] - r0),
               arrowprops=dict(arrowstyle='-|>', color='w', lw=2))
    a.annotate('', xy=(tip[1] - c0, tip[0] - r0), xytext=(vert[1] - c0, vert[0] - r0),
               arrowprops=dict(arrowstyle='-|>', color=SD.BEH['nose_env']['color'], lw=2))
    ref = vert + (vert - back) / np.linalg.norm(vert - back) * np.linalg.norm(tip - vert)
    a.plot([vert[1] - c0, ref[1] - c0], [vert[0] - r0, ref[0] - r0], '--', color='w', lw=1)
    a.set_xlim(0, crop.shape[1]); a.set_ylim(crop.shape[0], 0)
    a.set_title(f'nose angle = {nm.deg[k]:+.0f}°  (vertex {cfg.nose.vertex_um:g} µm, back point {cfg.nose.back_um:g} µm)',
                fontsize=9)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f'{d.name}: nose bending angle = turn from the white arrow to the orange arrow; dashed = straight (0°)',
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, 'nose_frame', cfg, d)


def nose_trace(d, cfg, t0: float | None = None, dur: float = 40.0):
    """20 Hz nose angle, its slow posture and bending amplitude (Hilbert envelope of the 0.15-3 Hz band), and the
    bending frequency, with the per-volume values used against the signal."""
    plt = _plt()
    nm = d.extra['nose']
    t0 = busiest(d, dur)[0] if t0 is None else t0
    w = (nm.t >= t0) & (nm.t <= t0 + dur)
    wd = (d.t >= t0) & (d.t <= t0 + dur)
    c = SD.BEH['nose_env']['color']
    fig, ax = plt.subplots(3, 1, figsize=(cfg.style.width, 6.6), sharex=True)
    base = nm.deg - nm.bp
    ax[0].plot(nm.t[w], nm.raw[w], color='0.8', lw=0.5, label='raw')
    ax[0].plot(nm.t[w], nm.deg[w], color='k', lw=1, label='cleaned angle')
    ax[0].plot(nm.t[w], base[w], color='#3182bd', lw=1.2, label='slow posture')
    ax[0].fill_between(nm.t[w], (base - nm.env)[w], (base + nm.env)[w], color=c, alpha=0.2, lw=0, label='± bending amplitude')
    ax[0].axhline(0, color='0.5', lw=0.5)
    ax[0].set_ylabel('nose angle (deg)'); ax[0].legend(fontsize=7, ncol=4, loc='upper right')
    ax[1].plot(nm.t[w], nm.env[w], color=c, lw=1.2, label='20 Hz')
    ax[1].step(d.t[wd], d.D['nose_env'][wd], where='mid', color='k', lw=1, label='per volume (nose_env)')
    ax[1].axhline(cfg.nose.env_min_deg, color='k', ls=':', lw=0.8, label=f'"bending" ≥ {cfg.nose.env_min_deg:g}°')
    ax[1].set_ylabel('bending amplitude (deg)'); ax[1].legend(fontsize=7, ncol=3, loc='upper right')
    for f, col, lab in (('f_hilb', '0.6', 'Hilbert'), ('f_zc', '#9ecae1', 'zero crossings'), ('f_spec', SD.BEH['nose_f_spec']['color'], 'spectral (used)')):
        ax[2].plot(nm.t[w], getattr(nm, f)[w], color=col, lw=1.2 if f == 'f_spec' else 0.8, label=lab)
    ax[2].set_ylabel('bending frequency (Hz)'); ax[2].set_xlabel('time from encounter (s)')
    ax[2].legend(fontsize=7, ncol=3, loc='upper right')
    ax[2].set_xlim(t0, t0 + dur)
    fig.suptitle(f'{d.name}: nose bending as in notebook 18', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'nose_trace', cfg, d)


# ============================================================================= 3. rises / falls
def excursion_gallery(d, det, ev, cfg, kind: str = 'fall', n: int = 10, sort: str = 'amp'):
    """The n largest (or first, sort='t0') rises / falls, each in its own panel: raw S, smoothed S, the event
    in colour, with its amplitude and duration."""
    plt = _plt()
    E = ev[ev.kind == kind].copy()
    E = E.reindex(E[sort].abs().sort_values(ascending=sort == 't0').index).head(n)
    c = cfg.style.rise_color if kind == 'rise' else cfg.style.fall_color
    fig, ax = _grid(max(1, len(E)), 5, cfg, h=2.3, sharex=False)
    pad = cfg.metrics.pad_s
    for a, e in zip(ax.ravel(), E.itertuples()):
        w = (d.t >= e.t0 - pad) & (d.t <= e.t1 + pad)
        a.plot(d.t[w], d.y[w], color=cfg.style.raw_color, lw=0.8)
        a.plot(det['t'][w], det['s'][w], color=C_S, lw=1.2)
        m = (det['t'] >= e.t0) & (det['t'] <= e.t1)
        a.plot(det['t'][m], det['s'][m], color=c, lw=2.5)
        a.set_title(f'{e.id}: {abs(e.amp):.2f} in {e.duration_s:.0f} s', fontsize=8)
        a.tick_params(labelsize=7)
    fig.suptitle(f'{d.name}: the {len(E)} largest {kind}s of S (zigzag)', fontsize=10)
    fig.tight_layout()
    return _save(fig, f'excursion_gallery_{kind}', cfg, d)


def excursion_metrics(ev, cfg, d=None, cols=('amp', 'duration_s', 'slope_max', 'dur_10_90', 't50', 'tau')):
    """Distributions of the rise / fall metrics (rises orange, falls purple; line = median)."""
    plt = _plt()
    cols = [c for c in cols if c in ev]
    lab = {'amp': 'amplitude (signal units)', 'duration_s': 'duration (s)', 'slope_max': 'steepest slope (units/s)',
           'dur_10_90': '10–90 % duration (s)', 't50': 'time to half (s)', 'tau': 'exponential time constant (s)'}
    fig, ax = _grid(len(cols), 3, cfg, h=2.6, sharex=False)
    for a, c in zip(ax.ravel(), cols):
        vals = [ev.loc[ev.kind == k, c].abs().dropna().to_numpy(float) for k in ('rise', 'fall')]
        allv = np.concatenate(vals) if sum(len(v) for v in vals) else np.array([0.0, 1.0])
        bins = np.linspace(np.nanmin(allv), np.nanpercentile(allv, 98) if len(allv) > 3 else np.nanmax(allv) + 1e-9, 16)
        for v, k in zip(vals, ('rise', 'fall')):
            col = cfg.style.rise_color if k == 'rise' else cfg.style.fall_color
            a.hist(v, bins=bins, histtype='stepfilled', alpha=0.4, color=col,
                   label=f'{k}s (n = {len(v)}, median {np.median(v):.2g})' if len(v) else f'{k}s (none)')
            if len(v):
                a.axvline(np.median(v), color=col, lw=1.5)
        a.set_xlabel(lab.get(c, c)); a.legend(fontsize=7)
    for a in ax[:, 0]:
        a.set_ylabel('events')
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'metrics of the rises and falls of S', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'excursion_metrics', cfg, d)


def excursion_aligned(d, det, ev, cfg, window=(-20.0, 60.0)):
    """All rises (left) and all falls (right) aligned on their start: thin = each event (start value subtracted),
    thick = the mean."""
    plt = _plt()
    s, t = det['s'], det['t']
    h0, h1 = int(round(window[0] / d.dt)), int(round(window[1] / d.dt))
    rel = np.arange(h0, h1 + 1) * d.dt
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width, 3.6), sharey=True)
    for a, kind in zip(ax, ('rise', 'fall')):
        c = cfg.style.rise_color if kind == 'rise' else cfg.style.fall_color
        W = []
        for e in ev[ev.kind == kind].itertuples():
            j = e.i0 + np.arange(h0, h1 + 1)
            ok = (j >= 0) & (j < len(s))
            row = np.where(ok, s[np.clip(j, 0, len(s) - 1)], np.nan) - s[e.i0]
            W.append(row)
            a.plot(rel, row, color=c, lw=0.5, alpha=0.4)
        if W:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                a.plot(rel, np.nanmean(W, 0), color='k', lw=2, label=f'mean of {len(W)}')
        a.axvline(0, color='k', lw=0.6, ls='--'); a.axhline(0, color='k', lw=0.4)
        a.set_xlabel(f'time from the start of the {kind} (s)'); a.legend(fontsize=7)
    ax[0].set_ylabel(f'S − S at start ({d.units})')
    fig.suptitle(f'{d.name}: average time course of rises and falls', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'excursion_aligned', cfg, d)


# ============================================================================= 4. behaviour events
def bout_raster(d, M: dict, cfg, t_range: tuple | None = None, ev=None):
    """One row per bout kind (coloured = in a bout) above S, so the timing of every behaviour is visible at once."""
    plt = _plt()
    t = d.t
    kinds = [k for k in EV.KINDS if k in M]
    fig, ax = plt.subplots(2, 1, figsize=(cfg.style.width, 0.42 * len(kinds) + 3.4), sharex=True,
                           height_ratios=[0.42 * len(kinds), 1.6], layout='constrained')
    a = ax[0]
    for i, k in enumerate(kinds):
        a.fill_between(t, i + 0.1, i + 0.9, where=M[k], color=EV.COLORS[k], lw=0, step='mid')
    a.set_yticks(np.arange(len(kinds)) + 0.5, kinds)
    a.set_ylim(len(kinds), 0)
    ax[1].plot(t, d.D['S'], color=cfg.style.raw_color, lw=0.7)
    ax[1].plot(t, d.D['S_s'], color=C_S, lw=1.3)
    if ev is not None:
        _shade(ax[1], ev, cfg)
        _shade(a, ev, cfg, alpha=0.07)
    ax[1].set_ylabel(f'S ({d.units})'); ax[1].set_xlabel('time from encounter (s)')
    ax[1].set_xlim(*(t_range or (t[0], t[-1])))
    fig.suptitle(f'{d.name}: behaviour bouts', fontsize=10)
    return _save(fig, 'bout_raster', cfg, d)


def bout_distributions(B: pd.DataFrame, cfg, d=None):
    """Per bout kind: how long bouts last (top) and the interval from one start to the next (bottom), log axes;
    line = median."""
    plt = _plt()
    kinds = [k for k in EV.KINDS if (B.kind == k).any()]
    fig, ax = plt.subplots(2, len(kinds), figsize=(cfg.style.width, 5.2), squeeze=False, sharex=True)
    bins = np.logspace(np.log10(0.4), np.log10(600), 28)
    for j, k in enumerate(kinds):
        b = B[B.kind == k]
        for i, (c, lab) in enumerate((('dur_s', 'duration (s)'), ('interval_s', 'start → next start (s)'))):
            v = b[c].dropna().to_numpy(float)
            a = ax[i, j]
            a.hist(v, bins=bins, color=EV.COLORS[k])
            if len(v):
                a.axvline(np.median(v), color='k', lw=1.5)
                a.set_title(f'{k}\n{lab.split(" (")[0]}: median {np.median(v):.1f} s (n = {len(v)})' if i == 0 else
                            f'median {np.median(v):.1f} s', fontsize=8)
            a.set_xscale('log')
            if i == 1:
                a.set_xlabel(lab)
    ax[0, 0].set_ylabel('bouts: duration'); ax[1, 0].set_ylabel('bouts: interval')
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'bout durations and inter-bout intervals', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'bout_distributions', cfg, d)


def bout_dose(B: pd.DataFrame, cfg, d=None, x: str = 'dur_s', y: str = 'dS_bout'):
    """Does a longer bout come with a larger change in S? One dot per bout; line = least squares; r in the title."""
    plt = _plt()
    kinds = [k for k in EV.KINDS if (B.kind == k).sum() >= 5]
    lab = {'dur_s': 'bout duration (s)', 'dS_bout': 'change in S over the bout', 'dS_post': 'change in S after onset',
           'distance_um': 'distance travelled (µm)', 'value_mean': 'mean value in bout'}
    fig, ax = _grid(len(kinds), 4, cfg, h=2.8, sharex=False)
    for a, k in zip(ax.ravel(), kinds):
        b = B[(B.kind == k) & B.complete][[x, y]].dropna()
        a.scatter(b[x], b[y], s=10, color=EV.COLORS[k], alpha=0.6)
        if len(b) > 4 and b[x].std() > 0:
            sl, ic = np.polyfit(b[x], b[y], 1)
            xx = np.array([b[x].min(), b[x].max()])
            a.plot(xx, sl * xx + ic, 'k', lw=1)
            a.set_title(f'{k}: r = {np.corrcoef(b[x], b[y])[0, 1]:+.2f} (n = {len(b)})', fontsize=8)
        else:
            a.set_title(f'{k} (n = {len(b)})', fontsize=8)
        a.axhline(0, color='k', lw=0.4)
        a.set_xlabel(lab.get(x, x))
    for a in ax[:, 0]:
        a.set_ylabel(lab.get(y, y))
    fig.suptitle((f'{d.name}: ' if d is not None else '') + f'{lab.get(y, y)} against {lab.get(x, x)}', fontsize=10)
    fig.tight_layout()
    return _save(fig, f'bout_dose_{x}_{y}', cfg, d)


# ============================================================================= 5-6. lags, binned
def lag_grid(tabs: dict, cfg, d=None, name: str = 'lags'):
    """r(tau) per behaviour (columns) for S (top) and dS/dt (bottom). Grey = pointwise chance band, dotted =
    threshold for the whole curve, dot = largest |r|. tau > 0: the behaviour comes after the signal."""
    plt = _plt()
    sigs = list(dict.fromkeys(s for s, _ in tabs))
    cols = list(dict.fromkeys(c for _, c in tabs))
    fig, ax = plt.subplots(len(sigs), len(cols), figsize=(cfg.style.width, 2.7 * len(sigs) + 0.8), squeeze=False,
                           sharex=True, sharey=True)
    for i, s in enumerate(sigs):
        for j, c in enumerate(cols):
            a, T = ax[i, j], tabs.get((s, c))
            if T is None:
                a.axis('off'); continue
            a.fill_between(T.lag_s, T.null_lo, T.null_hi, color='0.85', lw=0)
            a.plot(T.lag_s, T.r, color=SD.info(c)['color'], lw=1.6)
            for sg in (-1, 1):
                a.axhline(sg * T.attrs['fwer'], color='0.4', ls=':', lw=0.8)
            a.axvline(0, color='k', lw=0.5); a.axhline(0, color='k', lw=0.4)
            if np.isfinite(T.r).any():
                k = int(np.nanargmax(np.abs(T.r)))
                a.plot(T.lag_s.iloc[k], T.r.iloc[k], 'o', color='k', ms=4)
                a.set_title(f'{SD.info(c)["short"]}\npeak r = {T.r.iloc[k]:+.2f} at {T.lag_s.iloc[k]:+.0f} s', fontsize=8)
            if j == 0:
                a.set_ylabel(f'r with {"S" if s == "S" else "dS/dt"}')
    for a in ax[-1]:
        a.set_xlabel('lag τ (s): behaviour after signal →')
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'lagged correlations', fontsize=10)
    fig.tight_layout()
    return _save(fig, name, cfg, d)


def binned_grid(items: list, cfg, d=None, name: str = 'binned', ncols: int = 5, labels: dict | None = None):
    """Binned trends: each panel a ``analyses.binned`` dict. Grey dots = volumes, black = mean ± SEM in equal-count
    bins of x, red = least-squares line."""
    plt = _plt()
    L = {'S': f'S ({d.units})' if d is not None else 'S', 'dS': 'dS/dt (units/s)', 'S_s': 'S smoothed'}
    L.update(labels or {})
    lab = lambda c: L.get(c, SD.info(c)['label'])                    # noqa: E731
    fig, ax = _grid(len(items), ncols, cfg, h=2.9, sharex=False)
    for a, bd in zip(ax.ravel(), items):
        a.plot(bd['x'], bd['y'], '.', color='0.8', ms=2, rasterized=True)
        T = bd['bins']
        a.errorbar(T.x, T.y, T['sem'], color='k', marker='o', ms=4, lw=1.2, capsize=2)
        if np.isfinite(bd['line'][0]):
            xx = np.array([np.percentile(bd['x'], 1), np.percentile(bd['x'], 99)])
            a.plot(xx, bd['line'][0] * xx + bd['line'][1], color='r', lw=1)
        a.set_ylim(np.percentile(bd['y'], 1), np.percentile(bd['y'], 99))
        a.set_xlim(np.percentile(bd['x'], 0.5), np.percentile(bd['x'], 99.5))
        a.set_xlabel(lab(bd['xcol']), fontsize=8); a.set_ylabel(lab(bd['ycol']), fontsize=8)
        a.set_title(f'r = {bd["r"]:+.2f}, ρ = {bd["rho"]:+.2f}', fontsize=8)
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'binned trends', fontsize=10)
    fig.tight_layout()
    return _save(fig, name, cfg, d)


# ============================================================================= 7-8. phase plane, cycle
def phase_planes(d, cols, cfg, nbins=None):
    """One panel per behaviour: x = S (smoothed), y = dS/dt, colour = the mean of the behaviour in each cell
    (white = too few volumes). Grey line = the path the signal takes. The signal circles clockwise: rising on top
    (dS/dt > 0), peak on the right, falling at the bottom, trough on the left."""
    plt = _plt()
    fig, ax = _grid(len(cols), 5, cfg, h=3.3, sharex=True, sharey=True, layout='constrained')
    for a, c in zip(ax.ravel(), cols):
        pp = AN.phase_plane(d, c, nbins=nbins)
        I = SD.info(c)
        z = pp['mean']
        if I['signed']:
            v = np.nanpercentile(np.abs(z), 98) if np.isfinite(z).any() else 1
            kw = dict(cmap='RdBu_r', vmin=-v, vmax=v)
        else:
            kw = dict(cmap='viridis', vmin=np.nanpercentile(z, 2) if np.isfinite(z).any() else 0,
                      vmax=np.nanpercentile(z, 98) if np.isfinite(z).any() else 1)
        # a.plot(pp['x'], pp['y'], color='0.7', lw=0.3, zorder=1)
        im = a.pcolormesh(pp['xe'], pp['ye'], z, zorder=2, alpha=0.9, **kw)
        a.axhline(0, color='k', lw=0.5, zorder=3)
        a.set_title(I['label'], fontsize=8)
        fig.colorbar(im, ax=a, shrink=0.8)
    ax[0, 0].set_ylim(pp['ye'].min(), pp['ye'].max())
    for a in ax[-1]:
        a.set_xlabel(f'S smoothed ({d.units})')
    for a in ax[:, 0]:
        a.set_ylabel('dS/dt (units/s)\n↓ falling     rising ↑')
    fig.suptitle(f'{d.name}: phase plane: what the worm does at each point of the signal\'s orbit', fontsize=10)
    return _save(fig, 'phase_planes', cfg, d)


def cycle_grid(res: dict, cfg, d=None, two_cycles: bool = False, show_stats_title=False):
    """Mean behaviour at each phase of the slow cycle of S. Thin = single cycles, thick = mean ±
    SEM over cycles; the title gives the modulation depth against chance."""
    plt = _plt()
    fig, ax = _grid(len(res), 5, cfg, h=3.0, sharex=True)
    
    for a, (c, r) in zip(ax.ravel(), res.items()):
        col = SD.info(c)['color']
        
        # Determine phase array and ticks based on two_cycles flag
        if two_cycles:
            ph = np.r_[r['phase'], r['phase'] + 2 * np.pi]
            xticks_pos = np.r_[PHASE_TICKS[0], np.array(PHASE_TICKS[0][1:]) + 2 * np.pi]
            xticks_lbl = PHASE_TICKS[1] + PHASE_TICKS[1][1:]
        else:
            ph = r['phase']
            xticks_pos = PHASE_TICKS[0]
            xticks_lbl = PHASE_TICKS[1]
            
        # Plot individual cycles
        for row in r['per_cycle']:
            row_data = np.r_[row, row] if two_cycles else row
            a.plot(ph, row_data, color=col, lw=0.4, alpha=0.3)
            
        # Plot mean and SEM
        m = np.r_[r['mean'], r['mean']] if two_cycles else r['mean']
        s = np.r_[r['sem'], r['sem']] if two_cycles else r['sem']
        
        a.fill_between(ph, m - s, m + s, color=col, alpha=0.25, lw=0)
        a.plot(ph, m, color=col, lw=2)
        
        a.set_xticks(xticks_pos, xticks_lbl, rotation=45, fontsize=7)
        a.set_ylabel(SD.info(c)['label'], fontsize=8)
        
        sig = '*' if r['p'] < 0.05 else 'n.s.'
        if show_stats_title:
            a.set_title(f'{SD.info(c)["short"]}\ndepth {r["depth"]:.3g} (chance 95 %: {r["null95"]:.3g}) {sig}, '
                        f'{r["n_cycles"]} cycles', fontsize=8)
        else:
            a.set_title(f'{SD.info(c)["short"]} | ' f'{r["n_cycles"]} cycles', fontsize=8)
                    
    cycle_desc = 'two cycles drawn' if two_cycles else 'single cycle drawn'
    # fig.suptitle((f'{d.name}: ' if d is not None else '') + f'behaviour across the slow cycle of S '
    #              f'(peak → falling → trough → rising → peak) [{cycle_desc}]', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'cycle', cfg, d)


# ============================================================================= 9. integration
def integration_explainer(d, col: str, cfg, taus=None, t_range: tuple | None = None):
    """What "integrating" a behaviour does. Top: the behaviour (grey) and its leaky integral for several time
    constants (longer = smoother and later). Bottom: S next to the integral with the best tau, both z-scored (the
    integral is flipped when the correlation is negative)."""
    plt = _plt()
    from matplotlib import cm
    taus = taus or cfg.an.tau_show
    t = d.t
    w = (t >= t_range[0]) & (t <= t_range[1]) if t_range else np.ones(len(t), bool)
    z = lambda x: (x - np.nanmean(x)) / (np.nanstd(x) or 1)       # noqa: E731
    I = AN.integration(d, col)
    bt = AN.best_tau(I)
    fig, ax = plt.subplots(2, 1, figsize=(cfg.style.width, 6), sharex=True)
    b = d.D[col].to_numpy(float)
    ax[0].plot(t[w], b[w], color='0.7', lw=0.8, label='behaviour (τ = 0)')
    for c, tau in zip(cm.plasma(np.linspace(0.1, 0.8, len(taus))), taus):
        ax[0].plot(t[w], AN.leaky(d, col, tau)[w], color=c, lw=1.5, label=f'leaky integral, τ = {tau:g} s')
    ax[0].set_ylabel(SD.info(col)['label']); ax[0].legend(fontsize=7, ncol=4, loc='upper right')
    sgn = np.sign(bt['r']) or 1
    ax[1].plot(t[w], z(d.D['S'].to_numpy(float))[w], color=C_S, lw=1.4, label='S')
    ax[1].plot(t[w], sgn * z(AN.leaky(d, col, bt['tau']))[w], color=SD.info(col)['color'], lw=1.4,
               label=f'{"−" if sgn < 0 else ""}leaky integral of the behaviour, τ = {bt["tau"]:g} s (r = {bt["r"]:+.2f})')
    ax[1].plot(t[w], sgn * z(b)[w], color='0.75', lw=0.6, zorder=0,
               label=f'{"−" if sgn < 0 else ""}behaviour itself (r = {bt["r_tau0"]:+.2f})')
    ax[1].set_ylabel('z-score'); ax[1].set_xlabel('time from encounter (s)')
    ax[1].legend(fontsize=7, ncol=3, loc='upper right')
    fig.suptitle(f'{d.name}: integrating {SD.info(col)["short"]}', fontsize=10)
    fig.tight_layout()
    return _save(fig, f'integration_explainer_{col}', cfg, d)


def integration_curves(I: dict, Dn: dict, cfg, d=None):
    """Top row: r between S and the leaky integral of each behaviour, against the time constant tau (tau = 0 = the
    behaviour itself). Bottom row: r between the RAW behaviour and the de-integrated signal dS/dt + S/tau (right
    end = dS/dt alone). Grey = chance band. If integration is real, both rows agree on the sign and the top row
    peaks at tau > 0 clearly above its tau = 0 value AND above the band (smoothing alone widens the band too)."""
    plt = _plt()
    cols = list(I)
    fig, ax = plt.subplots(2, len(cols), figsize=(cfg.style.width, 5.6), squeeze=False, sharey='row')
    for j, c in enumerate(cols):
        col = SD.info(c)['color']
        T = I[c]
        a = ax[0, j]
        x = np.arange(len(T))
        a.fill_between(x, T.null_lo, T.null_hi, color='0.85', lw=0)
        a.plot(x, T.r, 'o-', color=col, lw=1.5)
        a.axhline(0, color='k', lw=0.4)
        a.set_xticks(x, [f'{v:g}' for v in T.tau], fontsize=7)
        bt = AN.best_tau(T)
        a.set_title(f'{SD.info(c)["short"]}\nbest τ = {bt["tau"]:g} s: r = {bt["r"]:+.2f} (τ = 0: {bt["r_tau0"]:+.2f})', fontsize=8)
        a.set_xlabel('τ of the leaky integral (s)')
        T2 = Dn[c]
        a = ax[1, j]
        x = np.arange(len(T2))
        a.fill_between(x, T2.null_lo, T2.null_hi, color='0.85', lw=0)
        a.plot(x, T2.r, 's-', color=col, lw=1.5)
        a.axhline(0, color='k', lw=0.4)
        a.set_xticks(x, ['∞' if not np.isfinite(v) else f'{v:g}' for v in T2.tau], fontsize=7)
        a.set_xlabel('τ assumed (s); ∞ = dS/dt alone')
    ax[0, 0].set_ylabel('r(S, integrated behaviour)')
    ax[1, 0].set_ylabel('r(dS/dt + S/τ, raw behaviour)')
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'does S follow the integrated behaviour?', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'integration_curves', cfg, d)


def deintegration_trace(d, col: str, tau: float, cfg, t_range: tuple | None = None):
    """The raw behaviour next to the de-integrated signal dS/dt + S/tau (both z-scored): the integration model
    tested without smoothing the behaviour, so fast variations stay visible."""
    plt = _plt()
    t = d.t
    w = (t >= t_range[0]) & (t <= t_range[1]) if t_range else np.ones(len(t), bool)
    z = lambda x: (x - np.nanmean(x)) / (np.nanstd(x) or 1)       # noqa: E731
    x, b = AN.deintegrated(d, tau), d.D[col].to_numpy(float)
    r = AN._r(x, b)
    sgn = np.sign(r) or 1
    fig, ax = plt.subplots(figsize=(cfg.style.width, 3.2))
    ax.plot(t[w], z(b)[w], color=SD.info(col)['color'], lw=1.2, label=SD.info(col)['short'] + ' (raw)')
    ax.plot(t[w], sgn * z(x)[w], color=C_S, lw=1.2,
            label=f'{"−" if sgn < 0 else ""}(dS/dt + S/τ), τ = {"∞" if not np.isfinite(tau) else f"{tau:g} s"}')
    ax.set_ylabel('z-score'); ax.set_xlabel('time from encounter (s)')
    ax.legend(fontsize=7, ncol=2, loc='upper right')
    ax.set_title(f'{d.name}: de-integrated signal against the raw behaviour: r = {r:+.2f}', fontsize=10)
    fig.tight_layout()
    return _save(fig, f'deintegration_{col}', cfg, d)


# ============================================================================= 10. triggered averages
def triggered_grid(trs: dict, cfg, d=None, labels: dict | None = None, colors: dict | None = None, ylabel: str = '',
                   title: str = '', ncols: int = 4, name: str = 'triggered', zero: str = 'onset',
                   sharey: bool = True, min_events: int | None = None):
    """Event-triggered averages (``analyses.triggered`` dicts): mean ± SEM; grey = range of the mean for the same
    number of random times. Panels with too few events are drawn in grey."""
    me = (cfg.ev.min_events if min_events is None else min_events)
    keys = list(trs)
    fig, ax = _grid(len(keys), ncols, cfg, h=2.6, sharex=True, sharey=sharey)
    for a, k in zip(ax.ravel(), keys):
        tr = trs[k]
        c = (colors or {}).get(k, 'k')
        few = tr['n'] < me
        a.fill_between(tr['t'], tr['null_lo'], tr['null_hi'], color='0.85', lw=0)
        if tr['n']:
            a.fill_between(tr['t'], tr['mean'] - tr['sem'], tr['mean'] + tr['sem'], color=c, alpha=0.25, lw=0)
            a.plot(tr['t'], tr['mean'], color='0.6' if few else c, lw=1.6)
        a.axvline(0, color='k', lw=0.6, ls='--')
        if tr.get('baseline', True):
            a.axhline(0, color='k', lw=0.4)
        a.set_title(f'{(labels or {}).get(k, k)}\nn = {tr["n"]}' + (' (too few)' if few else ''), fontsize=8)
    for a in ax[-1]:
        a.set_xlabel(f'time from {zero} (s)')
    for a in ax[:, 0]:
        a.set_ylabel(ylabel)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, name, cfg, d)


def signal_aligned(d, det, kept, cols, cfg):
    """Each behaviour (rows) around four kinds of signal event (columns): troughs and peaks of S (zigzag extrema),
    and the starts of rises and falls. y = the behaviour itself; grey = random times."""
    plt = _plt()
    sets = {'trough of S': SD.extrema_rows(det, 'trough'), 'peak of S': SD.extrema_rows(det, 'peak'),
            'start of a rise': kept.loc[kept.kind == 'rise', 'i0'].to_numpy(int),
            'start of a fall': kept.loc[kept.kind == 'fall', 'i0'].to_numpy(int)}
    fig, ax = plt.subplots(len(cols), len(sets), figsize=(cfg.style.width, 1.75 * len(cols) + 1.1), squeeze=False,
                           sharex=True, sharey='row')
    out = {}
    for i, c in enumerate(cols):
        for j, (nm, ix) in enumerate(sets.items()):
            tr = AN.triggered(d, ix, c, baseline=False)
            out[(c, nm)] = tr
            a = ax[i, j]
            a.fill_between(tr['t'], tr['null_lo'], tr['null_hi'], color='0.85', lw=0)
            if tr['n']:
                a.fill_between(tr['t'], tr['mean'] - tr['sem'], tr['mean'] + tr['sem'], color=SD.info(c)['color'],
                               alpha=0.25, lw=0)
                a.plot(tr['t'], tr['mean'], color=SD.info(c)['color'], lw=1.5)
            a.axvline(0, color='k', lw=0.6, ls='--')
            if i == 0:
                a.set_title(f'{nm} (n = {tr["n"]})', fontsize=9)
            if j == 0:
                a.set_ylabel(SD.info(c)['label'], fontsize=7)
    for a in ax[-1]:
        a.set_xlabel('time from the signal event (s)')
    fig.suptitle(f'{d.name}: behaviour around the peaks, troughs, rises and falls of S (signal-aligned behaviour)',
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, 'signal_aligned', cfg, d), out


# ============================================================================= 11. slope of S
def excursion_change(d, kept, cols, cfg):
    """Per behaviour: its mean inside each rise (orange) / fall (purple) against its mean in the equally long window
    just before. Dots above the diagonal = the behaviour increased during the event."""
    plt = _plt()
    fig, ax = _grid(len(cols), 5, cfg, h=3.0, sharex=False)
    for a, c in zip(ax.ravel(), cols):
        T = AN.in_excursions(d, kept, c)
        for kind in ('rise', 'fall'):
            b = T[T.kind == kind] if len(T) else T
            col = cfg.style.rise_color if kind == 'rise' else cfg.style.fall_color
            if len(b):
                a.scatter(b.before, b.inside, s=18, color=col, alpha=0.7,
                          label=f'{kind}s: {int((b.change > 0).sum())}/{int(b.change.notna().sum())} up')
        lim = [np.nanmin([a.get_xlim()[0], a.get_ylim()[0]]), np.nanmax([a.get_xlim()[1], a.get_ylim()[1]])]
        a.plot(lim, lim, 'k', lw=0.6)
        a.set_xlabel('just before', fontsize=8); a.set_ylabel('during the rise / fall', fontsize=8)
        a.set_title(SD.info(c)['label'], fontsize=8)
        a.legend(fontsize=7)
    fig.suptitle(f'{d.name}: behaviour during rises and falls of S against just before', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'excursion_change', cfg, d)


def hazard_grid(hz: dict, cfg, d=None, name: str = 'hazard', title: str | None = None):
    """P(a bout starts within the horizon) in bins of the slope of S (falling on the left, rising on the right), of
    its level, or of its phase (whatever ``analyses.hazard`` was given as x). Coloured = data, grey band = the onset
    train shifted in time, dashed = overall probability. The title gives the trend across bins and its shift p
    (for the phase: the depth, highest minus lowest bin, and its p)."""
    keys = list(hz)
    fig, ax = _grid(len(keys), 4, cfg, h=2.9, sharex=True)
    xk = next(iter(hz.values())).attrs.get('x', 'dS') if hz else 'dS'
    for a, k in zip(ax.ravel(), keys):
        T = hz[k]
        a.fill_between(T.x_mid, T.null_lo, T.null_hi, color='0.85', lw=0)
        a.plot(T.x_mid, T.null_mean, color='0.5', lw=0.8)
        a.plot(T.x_mid, T.p_onset, 'o-', color=EV.COLORS.get(k.split(' ')[0], EV.COLORS.get(k, 'k')), lw=1.6)
        a.axhline(T.attrs['chance'], color='k', ls='--', lw=0.7)
        if xk == 'phase':
            _phase_axis(a)
            st = f'depth = {T.attrs["depth"]:.2f}, p = {T.attrs["depth_p"]:.3f}'
        else:
            a.axvline(0, color='k', lw=0.4)
            st = f'trend ρ = {T.attrs["trend"]:+.2f}, p = {T.attrs["trend_p"]:.3f}'
        a.set_title(f'{k} (n = {T.attrs["n_onsets"]})\n{st}', fontsize=8)
    for a in ax[-1]:
        a.set_xlabel(AN.XLABEL.get(xk, xk))
    h = next(iter(hz.values())).attrs['horizon_s'] if hz else 0
    for a in ax[:, 0]:
        a.set_ylabel(f'P(within {h:.0f} s)')
    what = {'dS': 'the slope of S', 'S': 'the level of S', 'phase': 'the phase of the slow cycle of S'}.get(xk, xk)
    fig.suptitle(title or ((f'{d.name}: ' if d is not None else '') + f'how likely a behaviour is to start, by {what}'), fontsize=10)
    fig.tight_layout()
    return _save(fig, name if xk == 'dS' else f'{name}_{xk}', cfg, d)


# ============================================================================= 12. A-P
def kymo_overview(d, det, ev, cols, cfg, t_range: tuple | None = None):
    """The kymograph K(x, t) (anterior at the top) above S and the behaviour traces, same time axis."""
    plt = _plt()
    ky = AP.kymograph(d)
    K, x, t = ky['K'], ky['x'], d.t
    fig, ax = plt.subplots(2 + len(cols), 1, figsize=(cfg.style.width, 3.4 + 1.25 * (1 + len(cols))), sharex=True,
                           height_ratios=[2.6, 1.3] + [1] * len(cols), layout='constrained')
    v = np.nanpercentile(np.abs(K), 98)
    im = ax[0].imshow(K.T, aspect='auto', cmap='RdBu_r', vmin=-v, vmax=v, extent=[t[0], t[-1], x[-1], x[0]],
                      interpolation='nearest')
    ax[0].set_ylabel('µm from the nose\n(anterior at top)')
    fig.colorbar(im, ax=ax[0], label='K − its time mean (pooled SD)', shrink=0.9, pad=0.01)
    ax[1].plot(t, d.D['S'], color=cfg.style.raw_color, lw=0.7)
    ax[1].plot(det['t'], det['s'], color=C_S, lw=1.3)
    _shade(ax[1], ev, cfg)
    ax[1].set_ylabel(f'S ({d.units})')
    for a, c in zip(ax[2:], cols):
        a.plot(t, d.D[c], color=SD.info(c)['color'], lw=0.9)
        if SD.info(c)['signed']:
            a.axhline(0, color='0.5', lw=0.5)
        _shade(a, ev, cfg, alpha=0.07)
        a.set_ylabel(SD.info(c)['label'].replace(' (', '\n('), fontsize=7)
    ax[-1].set_xlabel('time from encounter (s)')
    ax[-1].set_xlim(*(t_range or (t[0], t[-1])))
    fig.suptitle(f'{d.name}: the A-P signal over time, with S and the behaviours', fontsize=10)
    return _save(fig, 'kymo_overview' + ('_zoom' if t_range else ''), cfg, d)


def _map(a, t, x, M, vmax, fwer=None, cmap='RdBu_r'):
    im = a.imshow(M, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax, origin='upper',
                  extent=[t[0], t[-1], x[-1], x[0]], interpolation='nearest')
    if fwer is not None and np.isfinite(fwer) and np.isfinite(M).any() and np.nanmax(np.abs(M)) > fwer:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a.contour(t, x, np.abs(np.nan_to_num(M)), levels=[fwer], colors='k', linewidths=0.7)
    a.axvline(0, color='k', lw=0.6, ls='--')
    return im


def kymo_triggered(tks: dict, cfg, d=None, name: str = 'kymo_triggered', title: str | None = None, ncols: int = 4):
    """Event-triggered kymographs: x = time from the event, y = position (anterior at the top), colour = change from
    just before the event. Black contour = beyond chance anywhere on the map (random event times)."""
    keys = list(tks)
    ok = [np.nanmax(np.abs(tks[k]['mean'])) for k in keys if tks[k]['n'] >= cfg.ev.min_events]
    vmax = float(np.nanpercentile(ok, 90)) if ok else 1.0
    fig, ax = _grid(len(keys), ncols, cfg, h=2.9, sharex=True, sharey=True, layout='constrained')
    im = None
    for a, k in zip(ax.ravel(), keys):
        tk = tks[k]
        few = tk['n'] < cfg.ev.min_events
        if tk['n']:
            im = _map(a, tk['t'], tk['x'], tk['mean'], vmax, None if few else tk['fwer'])
        a.set_title(f'{k}\nn = {tk["n"]}' + (' (too few)' if few else ''), fontsize=8)
    for a in ax[-1]:
        a.set_xlabel('time from the event (s)')
    for a in ax[:, 0]:
        a.set_ylabel('µm from the nose')
    if im is not None:
        fig.colorbar(im, ax=ax, shrink=0.7, label='change from before the event (pooled SD)')
    fig.suptitle(title or ((f'{d.name}: ' if d is not None else '') + 'the A-P signal around events (anterior at the top)'),
                 fontsize=10)
    return _save(fig, name, cfg, d)


def xcorr_maps(maps: dict, cfg, d=None, name: str = 'xcorr_maps', ncols: int = 4, title: str | None = None):
    """r(x, tau) maps: y = position (anterior at the top), x = lag (tau > 0: the signal at that position comes AFTER
    the behaviour). Black contour = beyond chance anywhere on the map."""
    keys = list(maps)
    vmax = max(0.2, float(np.nanmax([np.nanpercentile(np.abs(maps[k]['r']), 99) for k in keys])))
    fig, ax = _grid(len(keys), ncols, cfg, h=3.0, sharex=True, sharey=True, layout='constrained')
    for a, k in zip(ax.ravel(), keys):
        r = maps[k]
        im = _map(a, r['lags_s'], r['x'], r['r'], vmax, r['fwer'], cmap='PuOr_r')
        a.set_title(f'{k}\n{int(r["sig"].sum())}/{len(r["sig"])} positions beyond chance', fontsize=8)
    for a in ax[-1]:
        a.set_xlabel('lag τ (s): signal after behaviour →')
    for a in ax[:, 0]:
        a.set_ylabel('µm from the nose')
    fig.colorbar(im, ax=ax, shrink=0.7, label='r')
    fig.suptitle(title or ((f'{d.name}: ' if d is not None else '') + 'r(x, τ): every A-P position against each behaviour'),
                 fontsize=10)
    return _save(fig, name, cfg, d)


def peak_lags(maps: dict, cfg, d=None, name: str = 'peak_lags'):
    """Along the body: the largest |r| of each position (left) and the lag at which it occurs (right; filled =
    beyond chance and not on the edge of the search window). A slope in the right panel = the relation is earlier
    at one end of the head than the other."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width, 3.8))
    cm_ = plt.get_cmap('tab10')
    for i, (k, r) in enumerate(maps.items()):
        c = cm_(i % 10)
        ax[0].plot(r['x'], r['r_peak'], color=c, lw=1.5, label=k)
        ax[0].axhline(r['fwer'], color=c, ls=':', lw=0.6); ax[0].axhline(-r['fwer'], color=c, ls=':', lw=0.6)
        good = r['sig'] & ~r['at_edge']
        ax[1].plot(r['x'], r['peak_lag'], color=c, lw=0.6, alpha=0.5)
        ax[1].plot(r['x'][good], r['peak_lag'][good], 'o', color=c, ms=4)
    ax[0].axhline(0, color='k', lw=0.4); ax[1].axhline(0, color='k', lw=0.4)
    ax[0].set_xlabel('µm from the nose (anterior → posterior)'); ax[0].set_ylabel('peak r (dotted = chance)')
    ax[1].set_xlabel('µm from the nose (anterior → posterior)'); ax[1].set_ylabel('lag of the peak (s): signal after behaviour ↑')
    ax[0].legend(fontsize=7, ncol=2)
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'strength and timing of the relation along the head', fontsize=10)
    fig.tight_layout()
    return _save(fig, name, cfg, d)


# ----------------------------------------------------------------------------- 12d. the slow cycle of each position
def _phase_axis(a, fontsize=7):
    a.set_xlim(-np.pi, np.pi)
    a.set_xticks(PHASE_TICKS[0], PHASE_TICKS[1], rotation=45, fontsize=fontsize)


def local_phase_check(d, cfg, t_range: tuple | None = None):
    """Where the per-position phase comes from, and how it sits relative to the phase of S.
    Top: K band-passed to the slow cycle at each position. Middle: its phase (cyclic colours: white = peak, black =
    trough), with the phase of S as the strip above; vertical stripes = every position is at the same point of
    the cycle at the same time. Bottom: per position, how far ahead of S it is, how tightly it is locked to S, and
    how large its slow oscillation is."""
    plt = _plt()
    lp = AP.local_phase(d)
    x, t = lp['x'], d.t
    fig = plt.figure(figsize=(cfg.style.width, 8.6), layout='constrained')
    top, bot = fig.subfigures(2, 1, height_ratios=[2.0, 1.0])
    ax = top.subplots(3, 1, sharex=True, height_ratios=[2.2, 0.28, 2.2])
    ext = [t[0], t[-1], x[-1], x[0]]
    v = np.nanpercentile(np.abs(lp['bp']), 98)
    im = ax[0].imshow(lp['bp'].T, aspect='auto', cmap='RdBu_r', vmin=-v, vmax=v, extent=ext, interpolation='nearest')
    top.colorbar(im, ax=ax[0], label='K, slow band (pooled SD)', shrink=0.9, pad=0.01)
    ax[0].set_ylabel('µm from the nose\n(anterior at top)')
    kw = dict(aspect='auto', cmap='twilight_shifted_r', vmin=-np.pi, vmax=np.pi, interpolation='nearest')
    ax[1].imshow(lp['ref'][None, :], extent=[t[0], t[-1], 1, 0], **kw)
    ax[1].set_yticks([0.5], ['S'])
    im = ax[2].imshow(lp['phase'].T, extent=ext, **kw)
    cb = top.colorbar(im, ax=ax[1:], label='phase of the slow cycle', shrink=0.9, pad=0.01)
    cb.set_ticks(PHASE_TICKS[0], labels=PHASE_TICKS[1])
    ax[2].set_ylabel('µm from the nose\n(anterior at top)'); ax[2].set_xlabel('time from encounter (s)')
    ax[2].set_xlim(*(t_range or (t[0], t[-1])))
    b = bot.subplots(1, 3)
    b[0].plot(x, np.degrees(lp['lead_rad']), 'o-', color='k', ms=3, lw=1)
    b[0].axhline(0, color='0.5', lw=0.6)
    b[0].set_ylabel('phase ahead of S (deg)\n↑ the position peaks before S')
    sec = b[0].secondary_yaxis('right', functions=(lambda v_: v_ / 360 * lp['period_S'], lambda v_: v_ * 360 / lp['period_S']))
    sec.set_ylabel('the same in s', fontsize=8)
    b[1].plot(x, lp['lock'], 'o-', color='k', ms=3, lw=1); b[1].set_ylim(0, 1.02)
    b[1].plot(x, lp['lock_null95'], ':', color='0.4', lw=0.9, label='chance (95 %)'); b[1].legend(fontsize=7)
    b[1].set_ylabel('locking to the phase of S\n(1 = fixed offset, 0 = unrelated)')
    b[2].plot(x, lp['amp_med'], 'o-', color='k', ms=3, lw=1); b[2].set_ylim(0, None)
    b[2].set_ylabel('size of the slow oscillation\n(median amplitude, pooled SD)')
    for a in b:
        a.set_xlabel('µm from the nose (anterior → posterior)')
    fig.suptitle(f'{d.name}: the slow cycle at each A-P position (band {tuple(cfg.prep.band_s)} s; cycle of S ≈ '
                 f'{lp["period_S"]:.0f} s)', fontsize=10)
    return _save(fig, 'ap_phase_check' + ('_zoom' if t_range else ''), cfg, d)


def _ridge(a, ph, x, color='w', **kw):
    """Dashed line through the phase ``ph`` (B,) at each position ``x`` (B,), broken where it wraps around ±pi:
    the ridge the plain time offset from S predicts (cycle_tuning['pred_preferred'])."""
    ph, x = np.asarray(ph, float), np.asarray(x, float)
    jump = np.r_[False, np.abs(np.diff(ph)) > np.pi]
    xs, ys = [], []
    for i in range(len(ph)):
        if jump[i]:
            xs.append(np.nan); ys.append(np.nan)
        xs.append(ph[i]); ys.append(x[i])
    a.plot(xs, ys, color=color, ls=(0, (4, 2)), lw=kw.pop('lw', 1.1), **kw)


def ap_cycle_maps(res: dict, cfg, d=None, kind: str = 'mean', ncols: int = 5, show_preferred: bool = True):
    """Behaviour across the slow cycle of each A-P position. One panel per behaviour: x = phase of THAT position's
    signal, y = position (anterior at the top), colour = mean behaviour. The strip above each map is the same
    against the phase of S (the section-8 curve). ◂ at the right edge = the position's depth is beyond chance at
    any position; open circles = the phase at which the behaviour is highest at that position; dashed line = where
    the circles would be if the behaviour followed S only (the plain time offset of each position from S).
    kind='diff': each row minus the S strip (what the position's own phase adds; ◂ = differs from S by more than
    chance)."""
    plt = _plt()
    keys = list(res)
    nc = max(1, min(ncols, len(keys)))
    nr = int(np.ceil(len(keys) / nc))
    fig = plt.figure(figsize=(cfg.style.width, 3.9 * nr + 0.6), layout='constrained')
    gs = fig.add_gridspec(2 * nr, nc, height_ratios=[0.07, 1] * nr)
    for i, c in enumerate(keys):
        r, inf = res[c], SD.info(c)
        a = fig.add_subplot(gs[2 * (i // nc) + 1, i % nc])
        s_ax = fig.add_subplot(gs[2 * (i // nc), i % nc], sharex=a)
        x = r['x']
        if kind == 'diff':
            M = r['diff']
            v = float(np.nanpercentile(np.abs(M), 99)) if np.isfinite(M).any() else 1.0
            kw = dict(cmap='PuOr_r', vmin=-v, vmax=v)
            mark, lab = r['diff_rms'] > r['diff_null95'], 'minus the S strip'
        else:
            M = r['mean']
            both = np.r_[M.ravel(), r['ref_mean']]
            if inf['signed']:
                v = float(np.nanpercentile(np.abs(both), 99))
                kw = dict(cmap='RdBu_r', vmin=-v, vmax=v)
            else:
                kw = dict(cmap='viridis', vmin=float(np.nanpercentile(both, 1)), vmax=float(np.nanpercentile(both, 99)))
            mark, lab = r['sig'], inf['label']
        ext = [-np.pi, np.pi, x[-1] + (x[-1] - x[-2]) / 2, x[0] - (x[1] - x[0]) / 2]
        im = a.imshow(M, aspect='auto', extent=ext, interpolation='nearest', origin='upper', **kw)
        strip = r['ref_mean'][None, :] if kind != 'diff' else np.zeros((1, len(r['phase'])))
        s_ax.imshow(strip, aspect='auto', extent=[-np.pi, np.pi, 1, 0], interpolation='nearest', **kw)
        s_ax.set_yticks([0.5], ['S'], fontsize=7); s_ax.tick_params(labelbottom=False, bottom=False)
        if mark.any():                          # an EMPTY unclipped line collapses constrained layout
            a.plot(np.full(mark.sum(), np.pi * 1.06), x[mark], marker='<', ls='', color='k', ms=3.5, clip_on=False)
        if show_preferred and kind != 'diff' and 'pred_preferred' in r:
            _ridge(a, r['pred_preferred'], x)
        if show_preferred and kind != 'diff':
            a.plot(r['preferred'][r['sig']], x[r['sig']], 'o', mfc='none', mec='w', ms=4, mew=1.0)
            a.plot(r['preferred'][~r['sig']], x[~r['sig']], 'o', mfc='none', mec='w', ms=2.5, mew=0.5, alpha=0.5)
        _phase_axis(a)
        a.set_ylim(ext[2], ext[3])
        a.set_xlabel("phase of the position's own signal", fontsize=8)
        if i % nc == 0:
            a.set_ylabel('µm from the nose (anterior at top)')
        fig.colorbar(im, ax=a, orientation='horizontal', shrink=0.9, pad=0.02, aspect=30).set_label(lab, fontsize=7)
        n_ = int(mark.sum())
        s_ax.set_title(f'{inf["short"]}\n{n_}/{len(x)} positions ' + ('differ from S' if kind == 'diff' else 'beyond chance'),
                       fontsize=8)
    fig.suptitle((f'{d.name}: ' if d is not None else '') + ('behaviour across the slow cycle of each A-P position'
                 if kind != 'diff' else "what the position's own phase adds: map minus the tuning to the phase of S"),
                 fontsize=10)
    return _save(fig, 'ap_cycle_maps' + ('_diff' if kind == 'diff' else ''), cfg, d)


def ap_cycle_profiles(res: dict, cfg, d=None, ncols: int = 5):
    """The maps of ap_cycle_maps read off along the head. Top: modulation depth at each position (dotted = that
    position's chance level, dashed = chance for the largest depth at any position, coloured horizontal line = the
    depth against the phase of S). Bottom: the phase at which the behaviour is highest (filled = beyond chance);
    horizontal line = the same for S; grey crosses = where it WOULD be if the behaviour simply followed S and the
    position ran ahead of / behind S by its measured phase offset."""
    plt = _plt()
    keys = list(res)
    nc = max(1, min(ncols, len(keys)))
    fig, ax = plt.subplots(2, nc, figsize=(cfg.style.width, 6.2), squeeze=False, sharex=True, layout='constrained')
    for j, c in enumerate(keys[:nc]):
        r, inf = res[c], SD.info(c)
        x, col = r['x'], inf['color']
        a = ax[0, j]
        a.plot(x, r['depth'], 'o-', color=col, ms=3, lw=1.2, label='each position')
        a.plot(x, r['null95'], ':', color='0.4', lw=0.9, label='chance (per position)')
        a.axhline(r['fwer'], color='0.4', ls='--', lw=0.9, label='chance (any position)')
        a.axhline(r['ref_depth'], color=col, lw=2.5, alpha=0.35, label='phase of S (section 8)')
        a.set_ylim(0, None)
        a.set_title(inf['short'], fontsize=8)
        a.set_ylabel('depth: ' + inf['label'], fontsize=7)
        b = ax[1, j]
        exp = _wrap(r['ref_preferred'] + r['lead_rad'])
        b.plot(x, exp, 'x', color='0.5', ms=4, label='expected if it follows S')
        b.axhline(r['ref_preferred'], color=col, lw=2.5, alpha=0.35)
        b.plot(x[~r['sig']], r['preferred'][~r['sig']], 'o', mfc='none', mec=col, ms=4)
        b.plot(x[r['sig']], r['preferred'][r['sig']], 'o', color=col, ms=4, label='each position (filled: beyond chance)')
        b.set_ylim(-np.pi * 1.05, np.pi * 1.05)
        b.set_yticks(PHASE_TICKS[0], PHASE_TICKS[1], fontsize=7)
        b.set_xlabel('µm from the nose (anterior → posterior)', fontsize=8)
        if j == 0:
            b.set_ylabel('phase where the behaviour is highest')
            a.legend(fontsize=6, loc='best'); b.legend(fontsize=6, loc='best')
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'strength and preferred phase of the cycle tuning along the head',
                 fontsize=10)
    return _save(fig, 'ap_cycle_profiles', cfg, d)


def ap_cycle_latency(res: dict, cfg, d=None, name: str = 'ap_cycle_latency', color: str = '#7f0000'):
    """When in each position's own slow cycle the onsets happen, in seconds from the start of that cycle
    (``AP.cycle_latency``). One panel per entry of ``res``.

    Each dot = one onset at one position (y = position, anterior at the top; x = seconds since that position's cycle
    started). Black line = the median, shading = the middle half of the onsets (25th-75th percentile). Grey band =
    where the median falls 95 % of the time when every onset is moved by its own random amount of up to one cycle
    (chance). Filled square at the right
    edge = the median is outside that band. Dashed line = the median length of the cycles; dotted = the median time
    of the peak (cycles starting at the trough) or of the trough (cycles starting at the peak). The strip on top is
    the same for the cycles of S."""
    plt = _plt()
    keys = list(res)
    fig = plt.figure(figsize=(cfg.style.width, 6.4), layout='constrained')
    gs = fig.add_gridspec(2, len(keys), height_ratios=[1, 9])
    rng = np.random.default_rng(0)
    for j, k in enumerate(keys):
        r = res[k]
        x = r['x']
        dx = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
        other = 'peak' if r['start'] == 'trough' else 'trough'
        a0 = fig.add_subplot(gs[0, j])
        a = fig.add_subplot(gs[1, j], sharex=a0)
        # S
        a0.axvspan(r['ref_null_lo'], r['ref_null_hi'], color='0.85', lw=0)
        a0.plot(r['ref_lat'], rng.uniform(-0.3, 0.3, len(r['ref_lat'])), '.', color=color, ms=5, alpha=0.6)
        if np.isfinite(r['ref_median']):
            a0.plot([r['ref_q25'], r['ref_q75']], [0, 0], color=color, lw=7, alpha=0.2, solid_capstyle='butt')
            a0.plot([r['ref_median']] * 2, [-0.45, 0.45], color='k', lw=2)
        a0.axvline(r['ref_period'], color='k', ls='--', lw=0.8); a0.axvline(r['ref_mark'], color='k', ls=':', lw=0.8)
        a0.set_ylim(-0.6, 0.6); a0.set_yticks([0]); a0.set_yticklabels(['S'])
        plt.setp(a0.get_xticklabels(), visible=False)
        a0.set_title(f"{k}  ({r['n_onsets']} onsets; cycles start at the {r['start']})\n"
                     f"S: median {r['ref_median']:.0f} s (chance {r['ref_null_med']:.0f} s, p = {r['ref_p']:.2f})",
                     fontsize=8)
        # along the head
        a.fill_betweenx(x, r['null_lo'], r['null_hi'], color='0.85', lw=0, label='chance for the median (95 %)')
        for i, l in enumerate(r['lat']):
            a.plot(l, x[i] + rng.uniform(-0.3, 0.3, len(l)) * dx, '.', color=color, ms=4, alpha=0.7, zorder=3,
                   label='one onset at one position' if i == 0 else None)
        a.fill_betweenx(x, r['q25'], r['q75'], color=color, alpha=0.2, lw=0, label='middle half of the onsets')
        a.plot(r['median'], x, color='k', lw=1.8, label='median', zorder=4)
        a.plot(r['period'], x, color='k', ls='--', lw=0.8, label='median cycle length')
        a.plot(r['mark'], x, color='k', ls=':', lw=0.9, label=f'median time of the {other}')
        sig = r['p'] < 0.05
        xr = np.nanmax(np.r_[np.nanmax(r['period']) if np.isfinite(r['period']).any() else 1.0,
                             np.concatenate(r['lat']) if len(r['lat']) and sum(map(len, r['lat'])) else [1.0]]) * 1.06
        a.plot(np.full(sig.sum(), xr), x[sig], 's', color='k', ms=3, clip_on=False, label='median beyond chance (p < 0.05)')
        a.set_xlim(0, xr); a.set_ylim(x.max() + dx, x.min() - dx)
        a.set_xlabel(f"time since the position's {r['start']} (s)")
        if j == 0:
            a.set_ylabel('µm from the nose (anterior at the top)')
            a.legend(fontsize=6, loc='lower right', framealpha=0.9)
    fig.suptitle((f'{d.name}: ' if d is not None else '') + "when in each position's own slow cycle the onsets happen",
                 fontsize=10)
    return _save(fig, name, cfg, d)


def _wrap(a):
    return np.angle(np.exp(1j * np.asarray(a, float)))


# ============================================================================= 13. across worms
def across(Sm: pd.DataFrame, cfg, value: str = 'r_S', pcol: str | None = 'p_S', key: str = 'behaviour',
           ylabel: str | None = None, name: str | None = None):
    """One dot per worm (sensor green, GFP purple; filled = beyond that worm's own chance level), one group of dots
    per behaviour (or bout kind); bar = median."""
    plt = _plt()
    keys = list(dict.fromkeys(Sm[key]))
    fig, ax = plt.subplots(figsize=(cfg.style.width, 4))
    for i, k in enumerate(keys):
        for j, g in enumerate(('g5ht', 'gfp')):
            R = Sm[(Sm[key] == k) & (Sm.group == g)]
            v = R[value].to_numpy(float)
            if pcol and pcol in R:
                s = R[pcol].to_numpy()
                sig = (s.astype(float) < 0.05) if s.dtype != bool and not pcol.endswith(('chance', 'null')) else s.astype(bool)
            else:
                sig = np.ones(len(v), bool)
            x0 = i + (j - 0.5) * 0.36
            x = x0 + np.random.default_rng(i * 2 + j).normal(0, 0.04, len(v))
            ax.scatter(x[sig], v[sig], s=28, color=GROUP_COLORS[g], label=f'{g}, beyond chance' if i == 0 else None)
            ax.scatter(x[~sig], v[~sig], s=28, facecolors='none', edgecolors=GROUP_COLORS[g],
                       label=f'{g}, within chance' if i == 0 else None)
            if np.isfinite(v).any():
                ax.plot([x0 - 0.13, x0 + 0.13], [np.nanmedian(v)] * 2, 'k', lw=2)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(range(len(keys)), keys, rotation=20, ha='right', fontsize=8)
    ax.set_ylabel(ylabel or value)
    ax.legend(fontsize=7, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return _save(fig, name or f'across_{value}', cfg)


# ============================================================================= 11b. falls and reversals
C_REV = '#7f0000'


def fall_reversal_raster(d, tab, cfg, window=(-20.0, 60.0)):
    """Every fall (left) and rise (right) as one row, aligned on its start. Coloured band = the fall / rise itself
    (its length = its duration), dark red bars = reversal bouts, the square at the left = the row's class.
    Rows are sorted by class, then by duration. Rows with no dark red anywhere near the band are the falls WITHOUT
    a reversal."""
    from . import revfall as RF
    plt = _plt()
    rev = d.D['rev'].to_numpy(float) == 1
    h0, h1 = int(round(window[0] / d.dt)), int(round(window[1] / d.dt))
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width, max(3.0, 0.16 * max(1, (tab.kind.value_counts().max() if len(tab) else 1)) + 1.6)),
                           sharex=True)
    for a, kind in zip(ax, ('fall', 'rise')):
        b = tab[tab.kind == kind].copy()
        col = cfg.style.fall_color if kind == 'fall' else cfg.style.rise_color
        b['_o'] = b.cls.map({c: i for i, c in enumerate(RF.CLASSES)})
        b = b.sort_values(['_o', 'duration_s']).reset_index(drop=True)
        for r, e in enumerate(b.itertuples()):
            a.broken_barh([(0, e.duration_s)], (r - 0.42, 0.84), color=col, alpha=0.3, lw=0)
            j0, j1 = max(0, e.i0 + h0), min(len(rev), e.i0 + h1 + 1)
            segs = [((s + j0 - e.i0) * d.dt, (q - s) * d.dt) for s, q in _runs(rev[j0:j1])]
            if segs:
                a.broken_barh(segs, (r - 0.25, 0.5), color=C_REV, lw=0)
            a.plot(window[0] - 1.5, r, 's', color=RF.CLASS_COLORS[e.cls], ms=4, clip_on=False)
        a.axvline(0, color='k', lw=0.6, ls='--')
        a.set_xlim(*window); a.set_ylim(-0.7, max(0.7, len(b) - 0.3)); a.invert_yaxis(); a.set_yticks([])
        a.set_xlabel(f'time from the start of the {kind} (s)')
        n0 = int((b.cls == 'none').sum())
        a.set_title(f'{len(b)} {kind}s: {len(b) - n0} with a reversal, {n0} without', fontsize=9)
    hd = [plt.Line2D([], [], marker='s', ls='', color=c, label=k) for k, c in RF.CLASS_COLORS.items()]
    hd.append(plt.Line2D([], [], color=C_REV, lw=4, label='reversal bout'))
    ax[1].legend(handles=hd, fontsize=7, loc='lower right', title='class of the row', title_fontsize=7)
    fig.suptitle(f'{d.name}: reversals around every fall and rise of S', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'fall_reversal_raster', cfg, d)


def _runs(mask):
    from ..common.signals import runs
    return runs(mask)


def fall_reversal_summary(sm: pd.DataFrame, loc: pd.DataFrame, cfg, d=None):
    """Left / middle: fraction of falls / rises in each class (bars) against the fraction expected if reversals
    kept their own timing but ignored S (black: mean and 2.5-97.5 % of time-shifted reversals); * = p < 0.05.
    Right: where reversal onsets land (bars) against the fraction of time spent there (black, with the same null)."""
    from . import revfall as RF
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(cfg.style.width, 3.6))
    order = list(RF.CLASSES) + ['any reversal']
    for a, kind in zip(ax[:2], ('fall', 'rise')):
        b = sm[sm.kind == kind].set_index('cls').reindex(order) if len(sm) else pd.DataFrame()
        if len(b) and b.frac.notna().any():
            xs = np.arange(len(order))
            a.bar(xs, b.frac, color=[RF.CLASS_COLORS.get(c, cfg.style.fall_color if kind == 'fall' else cfg.style.rise_color)
                                     for c in order], width=0.7)
            a.errorbar(xs, b.chance, yerr=[b.chance - b.chance_lo, b.chance_hi - b.chance], fmt='_', color='k', ms=12,
                       capsize=3, lw=1.2, label='chance (shifted reversals)')
            for x_, f, p in zip(xs, b.frac, b.p):
                a.text(x_, f + 0.02, f'{f:.2f}' + ('*' if p < 0.05 else ''), ha='center', fontsize=7)
            a.set_xticks(xs, [c.replace(' ', '\n') for c in order], fontsize=7)
            a.set_title(f'{kind}s (n = {int(b.n_events.iloc[0])})', fontsize=9)
            a.legend(fontsize=7)
        a.set_ylim(0, 1.12); a.set_ylabel(f'fraction of {kind}s')
    a = ax[2]
    if len(loc):
        xs = np.arange(len(loc))
        a.bar(xs, loc.frac_onsets, color=[cfg.style.fall_color, cfg.style.rise_color, '0.7'][:len(loc)], width=0.7)
        mid = (loc.chance_lo + loc.chance_hi) / 2
        a.errorbar(xs, mid, yerr=[mid - loc.chance_lo, loc.chance_hi - mid], fmt='none', color='k', capsize=3, lw=1.2)
        a.plot(xs, loc.frac_time, '_', color='k', ms=14, mew=1.5, label='fraction of time')
        for x_, f, p, n in zip(xs, loc.frac_onsets, loc.p, loc.n_onsets):
            a.text(x_, f + 0.02, f'{n}' + ('*' if p < 0.05 else ''), ha='center', fontsize=7)
        a.set_xticks(xs, list(loc.index), fontsize=8); a.legend(fontsize=7)
        a.set_title(f'where the {int(loc.n_onsets.sum())} reversal onsets land', fontsize=9)
    a.set_ylim(0, 1.12); a.set_ylabel('fraction of reversal onsets')
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'falls and rises with a reversal, against chance', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'fall_reversal_summary', cfg, d)


def kymo_compare(cmp: dict, cfg, d, labels=('with a reversal', 'without a reversal'), cols=('S', 'vel_um', 'motion'),
                 zero: str = 'the start of the fall', name: str = 'kymo_compare', title: str | None = None,
                 n_single: int = 4):
    """Top: the A-P signal (anterior at the top; change from just before the event) around events of class a, of
    class b, and a minus b. On the difference map the black contour encloses what is beyond chance anywhere on the
    map when the labels are shuffled. Bottom: S and behaviours around the same events (mean ± SEM; red = class a,
    grey = class b). If a class has fewer than ev.min_events events its mean is a few events only; its single
    events are then drawn in an extra row."""
    plt = _plt()
    me = cfg.ev.min_events
    few = [k for k, n in (('a', cmp['n_a']), ('b', cmp['n_b'])) if 0 < n < me]
    cols = [c for c in cols if c in d.D]
    nc = max(3, len(cols))
    nrow = 2 + bool(few)
    fig = plt.figure(figsize=(cfg.style.width, 3.1 * nrow + 0.6), layout='constrained')
    gs = fig.add_gridspec(nrow, nc)
    t, x = cmp['t'], cmp['x']
    both = [np.nanmax(np.abs(cmp[k])) for k in ('mean_a', 'mean_b') if np.isfinite(cmp[k]).any()]
    vmax = float(np.max(both)) if both else 1.0
    axm = [fig.add_subplot(gs[0, j]) for j in range(3)]
    for a, k, lab, n in zip(axm[:2], ('mean_a', 'mean_b'), labels, (cmp['n_a'], cmp['n_b'])):
        if n:
            im = _map(a, t, x, cmp[k], vmax)
            fig.colorbar(im, ax=a, shrink=0.85, label='change from before (pooled SD)')
        a.set_title(f'{lab}\nn = {n}' + (' (few: see single events)' if 0 < n < me else ''), fontsize=9)
    a = axm[2]
    if np.isfinite(cmp['diff']).any():
        v = float(np.nanpercentile(np.abs(cmp['diff']), 99))
        im = a.imshow(cmp['diff'], aspect='auto', cmap='PuOr_r', vmin=-v, vmax=v, origin='upper',
                      extent=[t[0], t[-1], x[-1], x[0]], interpolation='nearest')
        if np.isfinite(cmp['fwer']) and np.nanmax(np.abs(cmp['z'])) > cmp['fwer']:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                a.contour(t, x, np.abs(np.nan_to_num(cmp['z'])), levels=[cmp['fwer']], colors='k', linewidths=0.8)
        a.axvline(0, color='k', lw=0.6, ls='--')
        fig.colorbar(im, ax=a, shrink=0.85, label='difference (pooled SD)')
        frac = float((np.abs(cmp['z']) > cmp['fwer']).mean()) if np.isfinite(cmp['fwer']) else 0.0
        a.set_title(f'{labels[0]} − {labels[1]}\nwhole map p = {cmp["p_rms"]:.3f}; {100 * frac:.0f} % of the map beyond chance',
                    fontsize=9)
    else:
        a.text(0.5, 0.5, 'needs at least 2 events\nin each class', ha='center', va='center', transform=a.transAxes)
        a.set_title(f'{labels[0]} − {labels[1]}', fontsize=9)
    for a in axm:
        a.set_xlabel(f'time from {zero} (s)')
    axm[0].set_ylabel('µm from the nose (anterior at top)')
    for j, c in enumerate(cols):
        a = fig.add_subplot(gs[1, j])
        for ix, colr, lab in ((cmp['idx_a'], C_REV, labels[0]), (cmp['idx_b'], '0.35', labels[1])):
            if len(ix):
                tr = AN.triggered(d, ix, c, baseline=(c == 'S'))
                a.fill_between(tr['t'], tr['mean'] - tr['sem'], tr['mean'] + tr['sem'], color=colr, alpha=0.2, lw=0)
                a.plot(tr['t'], tr['mean'], color=colr, lw=1.6, label=f'{lab} (n = {len(ix)})')
        a.axvline(0, color='k', lw=0.6, ls='--'); a.axhline(0, color='k', lw=0.4)
        a.set_ylabel(('ΔS (' + d.units + ')') if c == 'S' else SD.info(c)['label'], fontsize=8)
        a.set_xlabel(f'time from {zero} (s)')
        if j == 0:
            a.legend(fontsize=7)
    if few:
        k = few[-1]
        A = cmp[f'A_{k}']
        for j in range(min(nc, n_single, len(A))):
            a = fig.add_subplot(gs[2, j])
            _map(a, t, x, A[j].T, vmax)
            a.set_title(f'{labels[0 if k == "a" else 1]}: single event at t = {d.t[cmp[f"idx_{k}"][j]]:.0f} s', fontsize=8)
            a.set_xlabel(f'time from {zero} (s)')
    fig.suptitle(title or f'{d.name}: the A-P signal around falls {labels[0]} and {labels[1]}', fontsize=10)
    return _save(fig, name, cfg, d)


# ============================================================================= 11c-f. hazard maps
def _log2ratio(R):
    with np.errstate(all='ignore'):
        return np.log2(np.where(R > 0, R, np.nan))


RATIO_TICKS = ([-2, -1, 0, 1, 2], ['¼', '½', '1', '2', '4'])


def _bin_labels(r):
    if r['x'] == 'phase':
        return [AN.phase_names().get(float(np.round(v / (np.pi / 2)) * np.pi / 2) if abs(v) < 3 else np.pi, '')
                if abs(v / (np.pi / 2) - np.round(v / (np.pi / 2))) < 0.3 else '' for v in r['x_mid']]
    return [f'{v:+.2f}' for v in r['x_mid']]


def hazard_heatmap(hm: dict, cfg, d=None, name: str = 'hazard_map', title: str | None = None, ncols: int = 4,
                   colors: dict | None = None):
    """Hazard maps (``analyses.hazard_map``), one panel per entry. Rows = equal-count bins of x (lowest at the
    bottom; the labels are the mean x of each bin), columns = time windows. Colour = P(onset) in that cell divided
    by the overall P for that window (1 = no information; red = more onsets than usual, blue = fewer; cells with
    no onsets at all are drawn at the blue end). ● = beyond chance anywhere on the map (onsets shifted in time)."""
    keys = list(hm)
    fig, ax = _grid(len(keys), ncols, cfg, h=3.0, sharex=False, layout='constrained')
    im = None
    for a, k in zip(ax.ravel(), keys):
        r = hm[k]
        L = np.where(r['ratio'] == 0, -2.0, _log2ratio(r['ratio']))
        nb, nw = L.shape
        im = a.imshow(L, aspect='auto', origin='lower', cmap='RdBu_r', vmin=-2, vmax=2, interpolation='nearest',
                      extent=[-0.5, nw - 0.5, -0.5, nb - 0.5])
        if np.isfinite(r['fwer']):
            yy, xx = np.nonzero(np.abs(np.nan_to_num(r['z'])) > r['fwer'])
            a.plot(xx, yy, 'o', color='k', ms=3.5)
        a.set_yticks(range(nb), _bin_labels(r), fontsize=7)
        if r['kind'] == 'horizons':
            a.set_xticks(range(nw), [f'{w:g}' for w in r['w']], fontsize=7); a.set_xlabel('an onset within the next … s', fontsize=8)
        elif r['kind'] == 'intervals':
            a.set_xticks(range(nw), [f'{lo:g}–{hi:g}' for lo, hi in zip(r['w_lo'], r['w_hi'])], fontsize=6, rotation=45)
            a.set_xlabel('an onset between … s from now', fontsize=8)
        else:
            step = max(1, nw // 8)
            a.set_xticks(range(0, nw, step), [f'{w:.0f}' for w in r['w'][::step]], fontsize=7)
            z0 = np.interp(0.0, r['w'], np.arange(nw))
            a.axvline(z0, color='k', lw=0.8, ls='--')
            a.set_xlabel('← onset BEFORE | onset AFTER →  (s)', fontsize=8)
        a.set_title(f'{k}\n{r["n_onsets"]} onsets', fontsize=8, color=(colors or {}).get(k, 'k'))
    for a in ax[:, 0]:
        a.set_ylabel('bin of x (mean value)\n← low | high →', fontsize=8)
    if im is not None:
        cb = fig.colorbar(im, ax=ax, shrink=0.8, ticks=RATIO_TICKS[0], label='P(onset) / overall P')
        cb.ax.set_yticklabels(RATIO_TICKS[1])
    fig.suptitle(title or ((f'{d.name}: ' if d is not None else '') + 'hazard maps'), fontsize=10)
    return _save(fig, name, cfg, d)


def hazard_joint_grid(hj: dict, cfg, d=None, name: str = 'hazard_joint', ncols: int = 4):
    """P(onset within the horizon) / overall P in cells of (S, dS/dt): x = level of S (low → high), y = slope
    (falling at the bottom, rising at the top), so going round the panel clockwise from the top left is
    rising → peak → falling → trough. ● = beyond chance anywhere on the map; empty = too few volumes."""
    keys = list(hj)
    fig, ax = _grid(len(keys), ncols, cfg, h=3.2, sharex=False, layout='constrained')
    im = None
    for a, k in zip(ax.ravel(), keys):
        r = hj[k]
        L = np.where(r['ratio'] == 0, -2.0, _log2ratio(r['ratio']))
        nb = L.shape[0]
        im = a.imshow(L, aspect='auto', origin='lower', cmap='RdBu_r', vmin=-2, vmax=2, interpolation='nearest',
                      extent=[-0.5, nb - 0.5, -0.5, nb - 0.5])
        if np.isfinite(r['fwer']):
            yy, xx = np.nonzero(np.abs(np.nan_to_num(r['z'])) > r['fwer'])
            a.plot(xx, yy, 'o', color='k', ms=3.5)
        a.set_xticks(range(nb), [f'{v:+.1f}' for v in r['x_mid']], fontsize=7)
        a.set_yticks(range(nb), [f'{v:+.2f}' for v in r['y_mid']], fontsize=7)
        a.set_xlabel('S (pooled SD): low → high', fontsize=8)
        a.set_title(f'{k}\n{r["n_onsets"]} onsets, overall P = {r["chance"]:.2f} within {r["horizon_s"]:.0f} s', fontsize=8)
    for a in ax[:, 0]:
        a.set_ylabel('dS/dt (units/s)\n← falling | rising →', fontsize=8)
    if im is not None:
        cb = fig.colorbar(im, ax=ax, shrink=0.8, ticks=RATIO_TICKS[0], label='P(onset) / overall P')
        cb.ax.set_yticklabels(RATIO_TICKS[1])
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'where on the orbit of S the behaviour starts', fontsize=10)
    return _save(fig, name, cfg, d)


# ============================================================================= 12e. hazard along the head
def _hidx(r, horizon_s):
    return int(np.argmin(np.abs(r['horizons_s'] - horizon_s))) if horizon_s else len(r['horizons_s']) // 2


def ap_hazard_maps(res: dict, cfg, d=None, horizon_s: float | None = None, kind: str = 'ratio', ncols: int = 4,
                   name: str = 'ap_hazard_maps'):
    """Hazard along the head (``ap.hazard``), one panel per entry: y = position (anterior at the top), x = bin of
    THAT position's own signal (lowest fifth of its values on the left, highest on the right), colour =
    P(onset within the horizon) / overall P. The strip above = the same for S. ◂ at the right edge = the
    position's high-minus-low difference is beyond chance at any position.
    kind='diff': each row minus the S strip, in units of the overall P (◂ = differs from S by more than chance)."""
    plt = _plt()
    keys = list(res)
    nc = max(1, min(ncols, len(keys)))
    nr = int(np.ceil(len(keys) / nc))
    fig = plt.figure(figsize=(cfg.style.width, 3.9 * nr + 0.6), layout='constrained')
    gs = fig.add_gridspec(2 * nr, nc, height_ratios=[0.07, 1] * nr)
    for i, k in enumerate(keys):
        r = res[k]
        h = _hidx(r, horizon_s)
        x, nb = r['x'], r['nbins']
        a = fig.add_subplot(gs[2 * (i // nc) + 1, i % nc])
        s_ax = fig.add_subplot(gs[2 * (i // nc), i % nc], sharex=a)
        if kind == 'diff':
            M, strip = r['diff'][h] / r['chance'][h], np.zeros((1, nb))
            v = float(np.nanpercentile(np.abs(M), 99)) if np.isfinite(M).any() else 1.0
            kw, mark, lab = dict(cmap='PuOr_r', vmin=-v, vmax=v), r['diff_rms'][h] > r['diff_null95'][h], 'P − P for S (in overall P)'
        else:
            f = lambda P: np.where(P == 0, -2.0, _log2ratio(P / r['chance'][h]))             # noqa: E731
            M, strip = f(r['p'][h]), f(r['ref_p'][h])[None]
            kw, mark, lab = dict(cmap='RdBu_r', vmin=-2, vmax=2), r['sig'][h], 'P(onset) / overall P'
        ext = [-0.5, nb - 0.5, x[-1] + (x[-1] - x[-2]) / 2, x[0] - (x[1] - x[0]) / 2]
        im = a.imshow(M, aspect='auto', extent=ext, interpolation='nearest', origin='upper', **kw)
        s_ax.imshow(strip, aspect='auto', extent=[-0.5, nb - 0.5, 1, 0], interpolation='nearest', **kw)
        s_ax.set_yticks([0.5], ['S'], fontsize=7); s_ax.tick_params(labelbottom=False, bottom=False)
        a.plot(np.full(int(mark.sum()), nb - 0.5 + 0.03 * nb), x[mark], marker='<', ls='', color='k', ms=3.5, clip_on=False)
        a.set_xlim(-0.5, nb - 0.5); a.set_ylim(ext[2], ext[3])
        a.set_xticks(range(nb), ['lowest'] + [''] * (nb - 2) + ['highest'], fontsize=7)
        a.set_xlabel("bin of the position's own " + ('slope' if r['deriv'] else 'signal'), fontsize=8)
        if i % nc == 0:
            a.set_ylabel('µm from the nose (anterior at top)')
        cb = fig.colorbar(im, ax=a, orientation='horizontal', shrink=0.9, pad=0.02, aspect=30,
                          ticks=RATIO_TICKS[0] if kind != 'diff' else None)
        if kind != 'diff':
            cb.ax.set_xticklabels(RATIO_TICKS[1])
        cb.set_label(lab, fontsize=7)
        s_ax.set_title(f'{k}\n{r["n_onsets"]} onsets, within {r["horizons_s"][h]:.0f} s; {int(mark.sum())}/{len(x)} positions '
                       + ('differ from S' if kind == 'diff' else 'beyond chance'), fontsize=8)
    fig.suptitle((f'{d.name}: ' if d is not None else '') + ('hazard by the signal at each A-P position' if kind != 'diff'
                 else "what the position's own signal adds: hazard map minus the hazard by S"), fontsize=10)
    return _save(fig, name + ('_diff' if kind == 'diff' else ''), cfg, d)


def ap_hazard_profile(res: dict, cfg, d=None, horizon_s: float | None = None, ncols: int = 4, name: str = 'ap_hazard_profile'):
    """Top: depth along the head for every horizon. Depth = (P when the position's signal is in its highest bin −
    P when in its lowest bin) / overall P: red = onsets more likely when the local signal is high, blue = when it
    is low. Strip = the same for S; ● = beyond chance at any position. Bottom: the same at one horizon as a line
    (dotted = each position's own 95 % chance level, dashed = chance for the largest value at any position, thick
    pale line = S)."""
    plt = _plt()
    keys = list(res)[:ncols]
    fig = plt.figure(figsize=(cfg.style.width, 6.6), layout='constrained')
    gs = fig.add_gridspec(3, len(keys), height_ratios=[0.07, 1, 0.8])
    for j, k in enumerate(keys):
        r = res[k]
        h = _hidx(r, horizon_s)
        x, hs = r['x'], r['horizons_s']
        a, s_ax = fig.add_subplot(gs[1, j]), fig.add_subplot(gs[0, j])
        v = float(np.nanpercentile(np.abs(np.r_[r['depth'].ravel(), r['ref_depth']]), 99)) or 1.0
        kw = dict(cmap='RdBu_r', vmin=-v, vmax=v, aspect='auto', interpolation='nearest')
        im = a.imshow(r['depth'].T, origin='upper', extent=[-0.5, len(hs) - 0.5, x[-1] + (x[-1] - x[-2]) / 2,
                                                            x[0] - (x[1] - x[0]) / 2], **kw)
        s_ax.imshow(r['ref_depth'][None], extent=[-0.5, len(hs) - 0.5, 1, 0], **kw)
        s_ax.set_yticks([0.5], ['S'], fontsize=7); s_ax.set_xticks([])
        hh, bb = np.nonzero(r['sig'])
        a.plot(hh, x[bb], 'o', color='k', ms=3)
        a.set_xticks(range(len(hs)), [f'{q:g}' for q in hs], fontsize=7)
        a.set_xlabel('an onset within the next … s', fontsize=8)
        if j == 0:
            a.set_ylabel('µm from the nose (anterior at top)')
        fig.colorbar(im, ax=a, shrink=0.8, label='depth (in overall P)')
        s_ax.set_title(f'{k} ({r["n_onsets"]} onsets)', fontsize=8)
        b = fig.add_subplot(gs[2, j])
        b.plot(x, r['depth'][h], 'o-', color='k', ms=3, lw=1.2, label='each position')
        for sgn in (1, -1):
            b.plot(x, sgn * r['depth_null95'][h], ':', color='0.4', lw=0.9, label='chance (per position)' if sgn > 0 else None)
            b.axhline(sgn * r['depth_fwer'][h], color='0.4', ls='--', lw=0.9, label='chance (any position)' if sgn > 0 else None)
        b.axhline(r['ref_depth'][h], color=C_S, lw=2.5, alpha=0.4, label='S')
        b.axhline(0, color='k', lw=0.4)
        b.set_xlabel('µm from the nose (anterior → posterior)', fontsize=8)
        b.set_title(f'within {hs[h]:.0f} s', fontsize=8)
        if j == 0:
            b.set_ylabel('depth (in overall P)'); b.legend(fontsize=6)
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'does a high or a low local signal precede the behaviour? '
                 'depth of the hazard along the head', fontsize=10)
    return _save(fig, name, cfg, d)


# ============================================================================= 8b. coherence
def coherence_grid(co: dict, cfg, d=None, ncols: int = 5):
    """Top: squared coherence of S with each behaviour against the period (long periods on the right). Grey =
    95 % chance level at each period (behaviour shifted in time), dashed = chance for the highest value anywhere.
    The vertical band = the slow cycle of S (its strongest period ± the frequency resolution). Bottom: the phase
    lag where the coherence is above the per-period chance level: > 0 = the behaviour changes AFTER S, ±180° =
    opposite (one is high when the other is low)."""
    plt = _plt()
    keys = [k for k in co if len(co[k]['f'])]
    nc = max(1, min(ncols, len(keys)))
    fig, ax = plt.subplots(2, nc, figsize=(cfg.style.width, 5.6), squeeze=False, sharex=True, layout='constrained')
    for j, c in enumerate(keys[:nc]):
        r, inf = co[c], SD.info(c)
        P = r['period_s']
        band = (1 / (r['f_osc'] + r['bw_hz']), 1 / max(r['f_osc'] - r['bw_hz'], 1e-6))
        for a in ax[:, j]:
            a.axvspan(band[0], min(band[1], P.max()), color=C_S, alpha=0.12, lw=0)
        a = ax[0, j]
        a.fill_between(P, 0, r['null95'], color='0.85', lw=0)
        a.axhline(r['fwer'], color='0.4', ls='--', lw=0.9)
        a.plot(P, r['coh'], color=inf['color'], lw=1.6)
        a.set_xscale('log'); a.set_ylim(0, 1.02)
        a.set_title(f'{inf["short"]}\nat the slow cycle ({r["period_osc"]:.0f} s): coherence {r["coh_osc"]:.2f}, p = {r["p_osc"]:.3f}',
                    fontsize=8)
        b = ax[1, j]
        ok = r['coh'] > r['null95']
        b.plot(P[~ok], np.degrees(r['phase'][~ok]), '.', color='0.8', ms=4)
        b.plot(P[ok], np.degrees(r['phase'][ok]), 'o', color=inf['color'], ms=4)
        b.set_ylim(-185, 185); b.set_yticks([-180, -90, 0, 90, 180]); b.axhline(0, color='k', lw=0.4)
        b.set_xlabel('period (s)', fontsize=8)
        b.set_title(f'at the slow cycle: {np.degrees(r["phase_osc"]):+.0f}° = {r["lag_osc"]:+.0f} s', fontsize=8)
    ax[0, 0].set_ylabel('squared coherence with S')
    ax[1, 0].set_ylabel('phase lag (deg)\nbehaviour after S ↑')
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'coherence of S with each behaviour, period by period', fontsize=10)
    return _save(fig, 'coherence', cfg, d)


# ============================================================================= 13. pooled
def pooled_falls(T: pd.DataFrame, cfg, cls: str = 'any reversal'):
    """One dot per worm. Left / middle: fraction of falls / rises with a reversal (y) against the fraction expected
    from time-shifted reversals (x); above the diagonal = more than chance; filled = that worm's p < 0.05.
    Right: number of falls with (dark) and without (light) a reversal in every worm."""
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(cfg.style.width, 3.9), width_ratios=[1, 1, 1.5])
    for a, kind in zip(ax[:2], ('fall', 'rise')):
        b = T[(T.kind == kind) & (T.cls == cls)]
        for g, R in b.groupby('group'):
            c = GROUP_COLORS.get(g, 'k')
            s = (R.p < 0.05).to_numpy()
            a.scatter(R.chance[s], R.frac[s], s=30, color=c, label=f'{g}: beyond chance')
            a.scatter(R.chance[~s], R.frac[~s], s=30, facecolors='none', edgecolors=c, label=f'{g}: within chance')
        a.plot([0, 1], [0, 1], 'k', lw=0.6)
        a.set_xlim(0, 1.03); a.set_ylim(0, 1.03)
        a.set_xlabel('expected by chance'); a.set_ylabel(f'fraction of {kind}s with a reversal')
        a.set_title(f'{kind}s', fontsize=9); a.legend(fontsize=6)
    b = T[(T.kind == 'fall') & (T.cls == 'none')].sort_values(['group', 'worm'])
    a = ax[2]
    xs = np.arange(len(b))
    a.bar(xs, b.n_events - b.n, color=[GROUP_COLORS.get(g, 'k') for g in b.group], label='with a reversal')
    a.bar(xs, b.n, bottom=b.n_events - b.n, color=[GROUP_COLORS.get(g, 'k') for g in b.group], alpha=0.3, label='without')
    a.set_xticks(xs, b.worm, rotation=60, ha='right', fontsize=7); a.set_ylabel('falls'); a.legend(fontsize=7)
    a.set_title(f'falls without a reversal (pale): {int(b.n.sum())} of {int(b.n_events.sum())} over all worms', fontsize=9)
    fig.tight_layout()
    return _save(fig, 'pooled_falls', cfg)


def pooled_hazard(res: dict, cfg, title: str = '', name: str = 'pooled_hazard'):
    """A hazard map averaged over worms, one panel per group. Colour = mean over worms of (P − chance) / overall P
    (0 = chance; +1 = one overall probability more). Rows = each worm's own equal-count bins (lowest at the bottom).
    ● = the mean differs from 0 across worms beyond the sign-flip threshold for the whole map."""
    from . import pooled as PL
    plt = _plt()
    gs_ = [g for g in PL.GROUPS if g in res]
    fig, ax = plt.subplots(1, max(1, len(gs_)), figsize=(cfg.style.width, 3.6), squeeze=False, layout='constrained')
    im = None
    for a, g in zip(ax[0], gs_):
        r = res[g]
        M = r['mean']
        nb, nw = M.shape
        im = a.imshow(M, aspect='auto', origin='lower', cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest',
                      extent=[-0.5, nw - 0.5, -0.5, nb - 0.5])
        yy, xx = np.nonzero(r['sig'])
        a.plot(xx, yy, 'o', color='k', ms=4)
        w = res.get('w')
        if res['kind'] == 'joint':
            a.set_xlabel('bin of S: low → high'); a.set_ylabel('bin of dS/dt: falling → rising')
        else:
            if w is not None and len(w) == nw:
                step = max(1, nw // 8)
                a.set_xticks(range(0, nw, step), [f'{q:.0f}' for q in np.asarray(w)[::step]], fontsize=7)
                if res['kind'] == 'lags':
                    a.axvline(np.interp(0.0, w, np.arange(nw)), color='k', lw=0.8, ls='--')
            a.set_xlabel({'horizons': 'an onset within the next … s', 'intervals': 'an onset up to … s from now',
                          'lags': '← onset BEFORE | onset AFTER →  (s)', 'phase': ''}.get(res['kind'], ''))
            a.set_ylabel(f'bin of {"dS/dt" if res["x"] == "dS" else res["x"]}: low → high' if res['kind'] != 'phase'
                         else 'phase bin: trough → rising → peak → falling → trough')
        a.set_title(f'{g}: {len(r["worms"])} worms (smallest possible p = {r["p_min"]:.3f})', fontsize=9)
    if im is not None:
        fig.colorbar(im, ax=ax, shrink=0.8, label='(P − chance) / overall P, mean over worms')
    fig.suptitle(title or f'{res["event"]} onsets by {res["x"]} ({res["kind"]}), pooled over worms', fontsize=10)
    return _save(fig, name, cfg)


def pooled_profile(res: dict, cfg, name: str = 'pooled_ap_hazard'):
    """Depth of the A-P hazard along the head: thin = each worm, thick = mean ± SEM, ● = beyond the sign-flip
    threshold; thick horizontal line = the mean depth for S."""
    from . import pooled as PL
    plt = _plt()
    gs_ = [g for g in PL.GROUPS if g in res]
    fig, ax = plt.subplots(1, max(1, len(gs_)), figsize=(cfg.style.width, 3.4), squeeze=False, sharey=True)
    for a, g in zip(ax[0], gs_):
        r, x, c = res[g], res['x'], GROUP_COLORS.get(g, 'k')
        a.plot(x, r['W'].T, color=c, lw=0.6, alpha=0.5)
        a.fill_between(x, r['mean'] - r['sem'], r['mean'] + r['sem'], color=c, alpha=0.25, lw=0)
        a.plot(x, r['mean'], color=c, lw=2)
        a.plot(x[r['sig']], r['mean'][r['sig']], 'o', color='k', ms=4)
        a.axhline(np.nanmean(r['ref']), color=c, lw=3, alpha=0.3)
        a.axhline(0, color='k', lw=0.5)
        a.set_xlabel('µm from the nose (anterior → posterior)')
        a.set_title(f'{g}: {len(r["worms"])} worms', fontsize=9)
    ax[0, 0].set_ylabel('depth: (P high − P low) / overall P')
    fig.suptitle(f'{res["event"]} onsets within {res["horizon_s"]:g} s by the local ' + ('slope' if res['deriv'] else 'signal')
                 + ' at each A-P position', fontsize=10)
    fig.tight_layout()
    return _save(fig, name, cfg)


def pooled_kymo(res: dict, cfg, name: str = 'pooled_kymo'):
    """Per group: the A-P signal around falls with a reversal, without, and the difference (mean over worms of each
    worm's own difference). Black contour on the difference = beyond chance anywhere when the labels are shuffled
    within each worm."""
    from . import pooled as PL
    plt = _plt()
    gs_ = [g for g in PL.GROUPS if g in res]
    fig, ax = plt.subplots(max(1, len(gs_)), 3, figsize=(cfg.style.width, 3.1 * max(1, len(gs_)) + 0.5), squeeze=False,
                           sharex=True, sharey=True, layout='constrained')
    t, x = res['t'], res['x']
    for row, g in zip(ax, gs_):
        r = res[g]
        vmax = float(np.nanmax(np.abs([r['mean_with'], r['mean_without']])))
        for a, k, lab in zip(row[:2], ('mean_with', 'mean_without'), ('with a reversal', 'without a reversal')):
            im = _map(a, t, x, r[k], vmax)
            n = sum(r['n_with'] if k == 'mean_with' else r['n_without'])
            a.set_title(f'{g}: falls {lab}\n{len(r["worms"])} worms, {n} falls', fontsize=8)
        fig.colorbar(im, ax=row[1], shrink=0.85, label='change from before (pooled SD)')
        v = float(np.nanpercentile(np.abs(r['diff']), 99))
        im = row[2].imshow(r['diff'], aspect='auto', cmap='PuOr_r', vmin=-v, vmax=v, origin='upper',
                           extent=[t[0], t[-1], x[-1], x[0]], interpolation='nearest')
        if np.isfinite(r['fwer']) and np.nanmax(np.abs(r['z'])) > r['fwer']:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                row[2].contour(t, x, np.abs(np.nan_to_num(r['z'])), levels=[r['fwer']], colors='k', linewidths=0.8)
        row[2].axvline(0, color='k', lw=0.6, ls='--')
        row[2].set_title(f'with − without\nlargest |z| = {np.nanmax(np.abs(r["z"])):.2f}, threshold {r["fwer"]:.2f}', fontsize=8)
        fig.colorbar(im, ax=row[2], shrink=0.85, label='difference (pooled SD)')
        row[0].set_ylabel('µm from the nose (anterior at top)')
    for a in ax[-1]:
        a.set_xlabel('time from the start of the fall (s)')
    return _save(fig, name, cfg)


def onset_model(T: pd.DataFrame, cfg, name: str = 'onset_model'):
    """One dot per left-out worm: how much better (> 0) or worse (< 0) its reversal onsets are predicted when the
    covariate is added to the base model (own rate + time since the last reversal), in bits per onset. Bar = mean."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(cfg.style.width, 4))
    models = list(dict.fromkeys(T.model)) if len(T) else []
    groups = [g for g in ('g5ht', 'gfp') if len(T) and (T.group == g).any()]
    for i, m in enumerate(models):
        for j, g in enumerate(groups):
            v = T[(T.model == m) & (T.group == g)].dbits.to_numpy(float)
            x0 = i + (j - (len(groups) - 1) / 2) * 0.36
            ax.scatter(x0 + np.random.default_rng(i * 2 + j).normal(0, 0.04, len(v)), v, s=28, color=GROUP_COLORS.get(g, 'k'),
                       label=g if i == 0 else None)
            if len(v):
                ax.plot([x0 - 0.13, x0 + 0.13], [v.mean()] * 2, 'k', lw=2)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(range(len(models)), models, fontsize=8)
    ax.set_ylabel('gain over the base model (bits per onset)\nleft-out worm')
    ax.legend(fontsize=7)
    fig.suptitle('predicting reversal onsets in worms the model has not seen', fontsize=10)
    fig.tight_layout()
    return _save(fig, name, cfg)


# ============================================================================= 2f. motion energy
def _state_ribbon(a, t, lab, MO):
    for s in MO.STATES:
        a.fill_between(t, 0, 1, where=lab == s, color=MO.STATE_COLORS[s], lw=0, step='mid', label=s)
    a.set_yticks([]); a.set_ylim(0, 1)
    a.set_ylabel('state\n(colours: right)', rotation=0, ha='right', va='center', fontsize=7)


def motion_diagnostic(d, X: dict, cfg, t0: float | None = None, dur: float = 60.0,
                      show=('default', 'time: instantaneous (v, speed)', 'scale: min-max, no glitch clipping',
                            'scale: mad', 'combine: max')):
    """Section 2f in one figure. Left column, a ``dur``-second stretch at 20 Hz: the raw inputs with what is made of
    them (glitch-cleaned v_posture, its envelope, averaged speed), the two normalised terms, candidate motion
    energies, and the behaviour labels. Right column, the whole recording: the (posture, translation) plane with
    the labels and lines of equal energy, the energy in each labelled state, and the scores of every candidate.
    ``X`` = motion.explore(d)."""
    from . import motion as MO
    plt = _plt()
    kin, base, cand, lab, dg = d.extra['kin'], X['base'], X['cand'], X['lab'], X['diag']
    t0 = busiest(d, dur)[0] if t0 is None else t0
    w = (kin.t >= t0) & (kin.t <= t0 + dur)
    t = kin.t[w]
    cp, cs, cE = SD.BEH['vpost_up']['color'], SD.BEH['speed_um']['color'], SD.BEH['motion']['color']
    fig = plt.figure(figsize=(cfg.style.width, 11.5))
    gs = fig.add_gridspec(6, 3, height_ratios=[1.25, 1.25, 1.1, 1.6, 0.22, 2.4], hspace=0.55, wspace=0.32, top=0.93,
                          bottom=0.07, left=0.07, right=0.98)
    gr = gs[0:4, 2].subgridspec(2, 1, hspace=0.42)
    a = fig.add_subplot(gs[0, :2])
    a.plot(t, kin.v_post[w], color='#fc8d59', lw=0.9, label='v_posture, raw (20 Hz)')
    a.plot(t, base['v_clip'][w], color='0.3', lw=0.5, label='glitches removed')
    a.plot(t, base['up'][w], color=cp, lw=1.6, label=f'upper envelope ({base["win_s"]:g} s)')
    a.axhline(base['scale']['up'], color=cp, lw=0.7, ls=':')
    a.set_ylim(0, min(np.nanmax(kin.v_post[w]), 1.6 * np.nanmax(base['up'][w])) * 1.05)
    a.set_ylabel('v_posture (rad/s)'); a.legend(fontsize=6.5, ncol=3, loc='upper right')
    a.set_title(f'inputs, {dur:g} s close-up (dotted: the 95th percentile that becomes 1)', fontsize=9, loc='left')
    a1 = fig.add_subplot(gs[1, :2], sharex=a)
    a1.plot(t, base['speed'][w], color='0.7', lw=0.6, label='speed, raw (20 Hz)')
    a1.plot(t, base['speed_s'][w], color=cs, lw=1.6, label=f'average over {base["win_s"]:g} s')
    a1.axhline(base['scale']['speed_s'], color=cs, lw=0.7, ls=':')
    a1.set_ylabel('speed (µm/s)'); a1.legend(fontsize=6.5, ncol=2, loc='upper right')
    a2 = fig.add_subplot(gs[2, :2], sharex=a)
    a2.plot(t, base['post'][w], color=cp, lw=1.2, label='posture term P')
    a2.plot(t, base['trans'][w], color=cs, lw=1.2, label='translation term T')
    a2.plot(t, base['E'][w], color=cE, lw=2, label='motion energy E')
    a2.set_ylabel('normalised'); a2.legend(fontsize=6.5, ncol=3, loc='upper right')
    a2.set_title('the two terms on a common scale, and their combination', fontsize=9, loc='left')
    a3 = fig.add_subplot(gs[3, :2], sharex=a)
    cols = [cE, '0.6', '#d95f02', '#e7298a', '#1b9e77', '#a6761d']
    for i, k in enumerate([k for k in show if k in cand]):
        y = cand[k]['E'][w]
        sc = np.nanpercentile(cand[k]['E'], 95) - (np.nanpercentile(cand[k]['E'], 5) if k == 'scale: mad' else 0)
        a3.plot(t, y / sc if sc else y, color=cols[i % len(cols)], lw=2 if k == 'default' else 0.9,
                zorder=5 if k == 'default' else 2, label=k)
    a3.set_ylabel('E / its 95th pct'); a3.legend(fontsize=6.5, ncol=3, loc='upper right')
    a3.set_title('candidate formulations (each divided by its own 95th percentile, to compare shapes)', fontsize=9, loc='left')
    a4 = fig.add_subplot(gs[4, :2], sharex=a)
    _state_ribbon(a4, t, lab[w], MO)
    a4.set_xlabel('time from encounter (s)'); a4.set_xlim(t0, t0 + dur)
    for x in (a, a1, a2, a3):
        plt.setp(x.get_xticklabels(), visible=False)
    # the plane
    b = fig.add_subplot(gr[0])
    P, T = base['post'], base['trans']
    rng = np.random.default_rng(0)
    for s in MO.STATES:
        i = np.where((lab == s) & np.isfinite(P) & np.isfinite(T))[0]
        i = rng.choice(i, min(len(i), 1500), replace=False) if len(i) else i
        b.plot(P[i], T[i], '.', ms=2, alpha=0.35, color=MO.STATE_COLORS[s])
        if len(i):
            b.plot(np.median(P[i]), np.median(T[i]), 'o', ms=8, mec='k', mew=0.8, color=MO.STATE_COLORS[s], label=s)
    th = np.linspace(0, np.pi / 2, 60)
    wp, ws = base['weights']
    for e in (0.25, 0.5, 0.75, 1.0, 1.25):
        b.plot(e * np.cos(th) / np.sqrt(wp), e * np.sin(th) / np.sqrt(ws), color='k', lw=0.5, ls='--')
        b.text(e / np.sqrt(wp), 0.02, f'{e:g}', fontsize=6, ha='center', va='bottom')
    lim = 1.9
    b.set_xlim(0, lim); b.set_ylim(0, lim); b.set_aspect('equal')
    b.set_xlabel('posture term P'); b.set_ylabel('translation term T')
    b.legend(fontsize=6.5, loc='upper right'); b.set_title('where the states sit (dashed: equal E)', fontsize=9, loc='left')
    # E by state
    c = fig.add_subplot(gr[1])
    E = cand['default']['E']
    data = [E[(lab == s) & np.isfinite(E)] for s in MO.STATES]
    keep = [i for i, x in enumerate(data) if len(x) > 20]
    if keep:
        vp = c.violinplot([data[i] for i in keep], positions=range(len(keep)), showmedians=True, showextrema=False, widths=0.85)
        for body, i in zip(vp['bodies'], keep):
            body.set_facecolor(MO.STATE_COLORS[MO.STATES[i]]); body.set_alpha(0.7)
        vp['cmedians'].set_color('k')
        c.set_xticks(range(len(keep)))
        c.set_xticklabels([f'{MO.STATES[i]}\n{len(data[i]) / max(1, np.isfinite(E).sum()):.0%}' for i in keep], fontsize=7)
    c.set_ylabel('motion energy E'); c.set_title('E in each labelled state (% of time)', fontsize=9, loc='left')
    # scores
    g = fig.add_subplot(gs[5, :])
    names = [n for n in dg.index if n not in ('scale: p95', 'combine: quad')]
    fam_col = {'default': cE, 'scaling': '#d95f02', 'weights': '#1b9e77', 'time scale': '#7570b3', 'input': '0.5'}
    x = np.arange(len(names))
    g.bar(x - 0.2, dg.loc[names, 'auc_min'], 0.38, color=[fam_col[f] for f in dg.loc[names, 'family']],
          label='worst separation from quiescent (AUC; 0.5 = none)')
    g.bar(x + 0.2, dg.loc[names, 'share_posture'], 0.38, color=[fam_col[f] for f in dg.loc[names, 'family']], alpha=0.4,
          hatch='//', label='share of E² from posture (0.5 = balanced)')
    g.axhline(0.5, color='k', lw=0.6, ls=':'); g.axhline(1.0, color='k', lw=0.4)
    g.set_xticks(x); g.set_xticklabels([n.replace(': ', ':\n').replace(', no', ',\nno').replace(' (', '\n(').replace(' of v', '\nof v')
                       .replace('term alone', 'term\nalone') for n in names], fontsize=6.5)
    g.set_ylim(0, 1.12); g.legend(fontsize=7, ncol=2, loc='upper right')
    g.set_title('every candidate, this recording (solid: state separation; hatched: balance of the two terms)',
                fontsize=9, loc='left')
    fig.suptitle(f'{d.name}: motion energy = sqrt({wp:.2g}·P² + {ws:.2g}·T²), P = v_posture envelope / '
                 f'{base["scale"]["up"]:.1f} rad/s, T = speed / {base["scale"]["speed_s"]:.0f} µm/s', fontsize=10, y=0.975)
    return _save(fig, 'motion_diagnostic', cfg, d)


def motion_distributions(d, X: dict, cfg):
    """How each scaling places the two inputs on a common axis (whole recording, 20 Hz, envelope and averaged
    speed). A good scaling puts both distributions over the same range, keeps stillness at 0, and does not let a
    handful of extreme samples set the range. The last panel: glitch dependence of each scale."""
    from . import motion as MO
    plt = _plt()
    base, G = X['base'], X['glitch']
    kin = d.extra['kin']
    ins = X['inside']
    from . import envelope as EN
    up_raw = EN.envelope(kin.v_post, kin.fs, base['win_s'], 'rolling', cfg.kin.max_gap_s)[0][ins]
    sp = base['speed_s'][ins]
    fig, ax = plt.subplots(1, len(MO.NORMS) + 1, figsize=(cfg.style.width, 2.9))
    cp, cs = SD.BEH['vpost_up']['color'], SD.BEH['speed_um']['color']
    for a, how in zip(ax, MO.NORMS):
        p, s = MO.normalise(up_raw, how)[0], MO.normalise(sp, how)[0]
        lo, hi = np.nanpercentile(np.r_[p, s], [0.5, 99.5])
        bins = np.linspace(min(lo, 0), hi, 50)
        a.hist(p[np.isfinite(p)], bins, color=cp, alpha=0.55, density=True, label='posture')
        a.hist(s[np.isfinite(s)], bins, color=cs, alpha=0.55, density=True, label='translation')
        a.axvline(0, color='k', lw=0.5)
        a.set_title(f"{how}\nmedians {np.nanmedian(p):.2f} / {np.nanmedian(s):.2f}", fontsize=8)
        a.set_yticks([]); a.set_xlabel('normalised value')
    ax[0].legend(fontsize=6.5)
    a = ax[-1]
    x = np.arange(len(MO.NORMS))
    for k, (tag, c) in enumerate((('unclipped', '0.6'), ('clipped', SD.BEH['motion']['color']))):
        a.bar(x + (k - 0.5) * 0.38, [abs(G.loc[(tag, h), 'change']) * 100 for h in MO.NORMS], 0.38, color=c,
              label='raw v_posture' if tag == 'unclipped' else 'glitches removed')
    a.set_xticks(x); a.set_xticklabels(MO.NORMS, fontsize=7, rotation=30)
    a.set_ylabel('% change of the posture scale\nwhen glitch frames are left out')
    a.legend(fontsize=6.5); a.set_title(f'glitch frames: {G.glitch_frac.iloc[0]:.2%}', fontsize=8)
    fig.suptitle(f'{d.name}: the two terms under each scaling (envelope of the raw v_posture, no glitch removal)',
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, 'motion_distributions', cfg, d)


def motion_across(T: pd.DataFrame, cfg, cols=('auc_min', 'share_posture', 'still_level', 'range_used', 'r_held_out')):
    """Scores of every candidate in every recording (one dot per worm, bar = median): ``T`` = the pooled
    <worm>_motion.csv tables. Titles say what a good value is."""
    plt = _plt()
    good = {'auc_min': 'worst separation from quiescent\n(AUC; higher is better)',
            'share_posture': 'share of E² from posture\n(0.5 = balanced)',
            'still_level': 'E when quiescent / median E\n(lower = closer to a true zero)',
            'range_used': '99th pct / maximum of E\n(near 1 = no extreme samples)',
            'r_held_out': 'rank correlation with held-out\nmovement features'}
    names = [n for n in dict.fromkeys(T.candidate) if n not in ('scale: p95', 'combine: quad')]
    fig, ax = plt.subplots(1, len(cols), figsize=(cfg.style.width, 0.27 * len(names) + 1.6), sharey=True)
    y = np.arange(len(names))[::-1]
    for a, c in zip(ax, cols):
        for yi, n in zip(y, names):
            sub = T[T.candidate == n]
            for g, s in sub.groupby('group'):
                a.plot(s[c], np.full(len(s), yi) + (0.12 if g == 'gfp' else -0.12), '.', ms=5,
                       color=GROUP_COLORS.get(g, '0.4'), alpha=0.8)
            a.plot([np.nanmedian(sub[c])] * 2, [yi - 0.35, yi + 0.35], color='k', lw=1.6)
        if c in ('auc_min', 'share_posture'):
            a.axvline(0.5, color='k', lw=0.5, ls=':')
        a.set_title(good.get(c, c), fontsize=8)
        a.set_yticks(y); a.set_yticklabels(names, fontsize=7)
        a.axhspan(y[0] - 0.5, y[0] + 0.5, color=SD.BEH['motion']['color'], alpha=0.08, lw=0)
    fig.suptitle(f'motion-energy candidates across {T.worm.nunique()} recordings (dot = one recording; '
                 'bar = median)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'motion_across', cfg)


# ============================================================================= 12f. the A-P signal in one figure
def ap_story(d, det, apc: dict, lat: dict, cfg, cols=None, t_range: tuple | None = None, color_onset: str = '#7f0000'):
    """One recording, everything about position along the head, time and phase of the slow cycle, and behaviour.
    Data only: no chance levels, no significance marks.

    Top block (shared time axis): S with reversals shaded; the kymograph K(x, t); its slow band; the phase of the
    slow cycle at every position.
    Bottom block (shared position axis, anterior at the top): per position, the size and length of its slow cycle,
    how many seconds it runs ahead of S and how tightly it is locked to S; then one map per behaviour (mean of the
    behaviour at each phase of that position's cycle; strip on top = against the phase of S); then when in each
    position's cycle (seconds from its trough) the onsets in ``lat`` happen (dots = onsets, line = median,
    shading = middle half, dotted = when that position peaks).
    ``apc`` = {column: AP.cycle_tuning(...)}, ``lat`` = AP.cycle_latency(d, onsets, start='trough')."""
    plt = _plt()
    lp, ky = AP.local_phase(d), AP.kymograph(d)
    x, t = lp['x'], d.t
    dx = float(np.median(np.diff(x)))
    ylim = (x[-1] + dx / 2, x[0] - dx / 2)
    cols = [c for c in (cols or list(apc)) if c in apc]
    fig = plt.figure(figsize=(cfg.style.width, 15), layout='constrained')
    top, bot = fig.subfigures(2, 1, height_ratios=[1.12, 1.0], hspace=0.03)
    # ---- time
    gt = top.add_gridspec(4, 2, height_ratios=[0.8, 2, 2, 2], width_ratios=[1, 0.012])
    ax = [top.add_subplot(gt[0, 0])]
    ax += [top.add_subplot(gt[k, 0], sharex=ax[0]) for k in (1, 2, 3)]
    for a in ax[:-1]:
        plt.setp(a.get_xticklabels(), visible=False)
    a = ax[0]
    rev = (d.D['rev'].to_numpy(float) == 1) if 'rev' in d.D else np.zeros(len(t), bool)
    # a.fill_between(t, 0, 1, where=rev, transform=a.get_xaxis_transform(), color=color_onset, alpha=0.18, lw=0,
    #                step='mid', label='reversal')
    a.plot(det['t'], det['s'], color=C_S, lw=1.4, label='S')
    a.set_ylabel(f'S\n({d.units})'); a.legend(fontsize=7, ncol=2, loc='upper right', frameon=False)
    a.spines[['top', 'right']].set_visible(False)
    ext = [t[0], t[-1], ylim[0], ylim[1]]
    panels = (('S(ap, t)', ky['K'], 'zscore', 'RdBu_r', None),
              ('slow band of K', lp['bp'], 'pooled SD', 'RdBu_r', None),
              ('phase of the slow cycle at each position', lp['phase'], '', 'twilight_shifted_r', np.pi))
    for k, (a, (title, M, unit, cmap, vfix)) in enumerate(zip(ax[1:], panels), start=1):
        v = vfix or float(np.nanpercentile(np.abs(M), 98))
        im = a.imshow(M.T, aspect='auto', cmap=cmap, vmin=-v, vmax=v, extent=ext, interpolation='nearest')
        cb = top.colorbar(im, cax=top.add_subplot(gt[k, 1]))
        if vfix:
            cb.set_ticks(PHASE_TICKS[0], labels=PHASE_TICKS[1])
        else:
            cb.set_label(unit, fontsize=8)
        a.set_title(title, fontsize=9, loc='left', pad=3)
        a.set_ylabel('AP (um)')
    ax[-1].set_xlabel('time from encounter (s)')
    ax[1].set_xlabel('time from encounter (s)')
    ax[-1].set_xlim(*(t_range or (t[0], t[-1])))
    top.align_ylabels(ax)
    # ---- position
    prof = (('size of the\nslow cycle', lp['amp_med'], 'pooled SD', None),
            ('cycle\nlength', lp['period_s'], 's', None),
            ('ahead of S', lp['lead_s'], 's', 0.0),
            ('locking\nto S', lp['lock'], '0–1', None))
    wr = [0.55] * len(prof) + [0.12] + [1.0] * len(cols) + [0.12, 1.7]
    gs = bot.add_gridspec(3, len(wr), height_ratios=[0.05, 1, 0.025], width_ratios=wr)
    first = None
    for j, (title, y, unit, ref) in enumerate(prof):
        a = bot.add_subplot(gs[1, j], sharey=first)
        first = first or a
        if ref is not None:
            a.axvline(ref, color='0.6', lw=0.7)
        a.plot(y, x, color='k', lw=1.4)
        h = bot.add_subplot(gs[0, j]); h.axis('off'); h.set_title(title, fontsize=8)
        a.set_xlabel(unit, fontsize=8)
        a.tick_params(axis='x', labelsize=7)
        a.spines[['top', 'right']].set_visible(False)
        if title.startswith('locking'):
            a.set_xlim(0, 1.02)
        elif ref is None:
            a.set_xlim(0, None)
        if j:
            plt.setp(a.get_yticklabels(), visible=False)
        else:
            a.set_ylabel('AP (um)')
    k0 = len(prof) + 1
    for j, c in enumerate(cols):
        r, inf = apc[c], SD.info(c)
        a = bot.add_subplot(gs[1, k0 + j], sharey=first)
        s_ax = bot.add_subplot(gs[0, k0 + j], sharex=a)
        both = np.r_[r['mean'].ravel(), r['ref_mean']]
        if inf['signed']:
            v = float(np.nanpercentile(np.abs(both), 99))
            kw = dict(cmap='RdBu_r', vmin=-v, vmax=v)
        else:
            kw = dict(cmap='viridis', vmin=float(np.nanpercentile(both, 1)), vmax=float(np.nanpercentile(both, 99)))
        im = a.imshow(r['mean'], aspect='auto', extent=[-np.pi, np.pi, ylim[0], ylim[1]], interpolation='nearest',
                      origin='upper', **kw)
        if 'pred_preferred' in r:
            _ridge(a, r['pred_preferred'], x)
        s_ax.imshow(r['ref_mean'][None, :], aspect='auto', extent=[-np.pi, np.pi, 1, 0], interpolation='nearest', **kw)
        s_ax.set_yticks([0.5], ['S'] if j == 0 else [''], fontsize=7); s_ax.tick_params(labelbottom=False, bottom=False, left=False)
        s_ax.set_title(inf['short'].replace(' (', '\n('), fontsize=8)
        a.set_xticks(PHASE_TICKS[0], PHASE_TICKS[1], fontsize=6.5, rotation=45)
        plt.setp(a.get_yticklabels(), visible=False)
        cb = bot.colorbar(im, cax=bot.add_subplot(gs[2, k0 + j]), orientation='horizontal')
        cb.set_label(inf['label'][inf['label'].rfind('('):] if '(' in inf['label'] else '', fontsize=7)
        cb.ax.tick_params(labelsize=6.5); cb.ax.locator_params(nbins=4)
    # latency from the trough
    a = bot.add_subplot(gs[1, -1], sharey=first)
    s_ax = bot.add_subplot(gs[0, -1], sharex=a)
    rng = np.random.default_rng(0)
    for i, l in enumerate(lat['lat']):
        a.plot(l, lat['x'][i] + rng.uniform(-0.3, 0.3, len(l)) * dx, '.', color=color_onset, ms=4, alpha=0.65)
    a.fill_betweenx(lat['x'], lat['q25'], lat['q75'], color=color_onset, alpha=0.15, lw=0)
    a.plot(lat['median'], lat['x'], color='k', lw=1.8)
    a.plot(lat['mark'], lat['x'], color='k', lw=1.0, ls=':')
    a.set_xlim(0, None)
    a.set_xlabel(f"time since the position's {lat['start']} (s)\nline: median · shading: middle half · dotted: its peak", fontsize=8)
    a.spines[['top', 'right']].set_visible(False)
    plt.setp(a.get_yticklabels(), visible=False)
    s_ax.plot(lat['ref_lat'], np.zeros(len(lat['ref_lat'])), '|', color=color_onset, ms=9, mew=1.4)
    s_ax.set_ylim(-1, 1); s_ax.set_yticks([]); s_ax.tick_params(labelbottom=False, bottom=False)
    for sp in s_ax.spines.values():
        sp.set_visible(False)
    s_ax.set_title(f"when reversals start in each position's cycle\n({lat['n_onsets']} onsets; top: in the cycle of S)", fontsize=8)
    first.set_ylim(*ylim)
    # fig.suptitle(f'{d.name}: the signal along the head, its slow cycle, and behaviour (cycle of S ≈ {lp["period_S"]:.0f} s)',
    #              fontsize=11)
    return _save(fig, 'ap_story' + ('_zoom' if t_range else ''), cfg, d)


def motion_course(d, cfg, kept=None, t_range: tuple | None = None, title: str | None = None):
    """Section 2f over time: the motion energy (top, with its 'moving' threshold) above speed, the v_posture
    upper envelope, velocity and the global signal S, on one time axis. Faint shading = rises / falls of S."""
    plt = _plt()
    D, t = d.D, d.t
    t0, t1 = t_range or (float(t[0]), float(t[-1]))
    pct = float(cfg.ev.move_pct)
    thr = float(np.nanpercentile(D['motion'], pct))
    rows = [('motion', 'motion energy\n', 1.7), ('speed_um', 'speed\n(µm/s)', 1.0),
            ('vpost_up', 'v_posture\nenvelope (rad/s)', 1.0), ('vel_um', 'velocity\n(µm/s)', 1.0), ('S', f'S\n({d.units})', 1.2)]
    fig, ax = plt.subplots(len(rows), 1, figsize=(cfg.style.width, 1.35 * len(rows) + 1.0), sharex=True,
                           height_ratios=[r[2] for r in rows], layout='constrained')
    for a, (c, lab, _) in zip(ax, rows):
        col = C_S if c == 'S' else SD.BEH[c]['color']
        y = D[c].to_numpy(float)
        # if c == 'motion':
        #     a.fill_between(t, 0, y, color=col, alpha=0.25, lw=0)
        #     a.fill_between(t, thr, y, where=y >= thr, color=col, alpha=0.35, lw=0)
        #     a.axhline(thr, color='k', ls=':', lw=0.8)
        #     a.text(0.002, thr, f' "moving" above the {pct:g}th percentile', transform=a.get_yaxis_transform(),
        #            fontsize=6.5, va='bottom', ha='left')
        #     a.set_ylim(0, None)
        a.plot(t, y, color=col, lw=1.4 if c == 'motion' else 1.0)
        if c == 'vel_um':
            a.axhline(0, color='0.5', lw=0.5)
        elif c in ('speed_um', 'vpost_up'):
            a.set_ylim(0, None)
        a.set_ylabel(lab)
        a.margins(x=0)
        if kept is not None:
            _shade(a, kept, cfg, alpha=0.08)
        a.spines[['top', 'right']].set_visible(False)
    ax[-1].set_xlabel('time from encounter (s)')
    ax[-1].set_xlim(t0, t1)
    fig.suptitle(title or f'{d.name}: motion energy with speed, v_posture, velocity and the global signal '
                          f'(orange / purple shading = rises / falls of S)', fontsize=10)
    return _save(fig, 'motion_course' + ('_zoom' if t_range else ''), cfg, d)


# ============================================================================= 7b. S against the motion energy
def _clean(a):
    a.spines[['top', 'right']].set_visible(False)


def _pct_axis(a, label=True):
    a.set_xlim(0, 100)
    a.set_xticks([0, 20, 40, 60, 80, 100])
    if label:
        a.set_xlabel('motion energy percentile\n(0 = stillest, 100 = most vigorous)')


def s_motion(X: dict, cfg, d=None):
    """Section 7b, one recording. ``X`` = smotion.explore(...).

    (a) level of S, (b) change of S over the h s before / after, by the motion percentile at t (chance bands grey);
    (c) split at each threshold: P(S rises over the next h s) above vs below it; (d) P(S rising at t + lag) for the
    stillest and the most vigorous volumes; (e) mean dS/dt at t + lag for every motion bin; (f) percentile -> energy."""
    from . import smotion as SM
    plt = _plt()
    R, h = X['curves'], X['horizon_s']
    cE, cr, cf = SD.BEH['motion']['color'], cfg.style.rise_color, cfg.style.fall_color
    fig, ax = plt.subplots(2, 3, figsize=(cfg.style.width, 7.6), layout='constrained')
    x = R['pct']

    def band_line(a, b, c, ls='-', lab=None, mk='o'):
        a.fill_between(x, b['mean_lo'], b['mean_hi'], color=c, alpha=0.12, lw=0)
        a.errorbar(x, b['mean'], b['sem'], color=c, ls=ls, marker=mk, ms=4, lw=1.6, capsize=0, label=lab)

    # (a) level
    a = ax[0, 0]
    k = R['level']
    band_line(a, k['bins'], C_S)
    a.axhline(0, color='k', lw=0.6)
    if np.isfinite(k['x_mean']):
        a.axvline(k['x_mean'], color='k', ls=':', lw=0.8)
        a.text(k['x_mean'], a.get_ylim()[1], f" {k['x_mean']:.0f}th pct", fontsize=7, va='top')
    a.set_ylabel(f'S − its median ({d.units if d is not None else "S units"})')
    a.set_title(f'(a) level of S\nrank corr. {k["rho"]:+.2f}, p = {k["p"]:.3f}', fontsize=9, loc='left')
    _pct_axis(a); _clean(a)
    # (b) change before / after
    a = ax[0, 1]
    for kind, c, ls, mk in (('prev', cf, '--', 's'), ('next', cr, '-', 'o')):
        k = R[kind]
        band_line(a, k['bins'], c, ls, f'{"before" if kind == "prev" else "after"}: {k["units"]}  '
                                       f'(ρ {k["rho"]:+.2f}, p {k["p"]:.3f})', mk)
    a.axhline(0, color='k', lw=0.6)
    xn = R['next']['x_mean']
    if np.isfinite(xn):
        a.axvline(xn, color=cr, ls=':', lw=0.9)
        a.text(xn, a.get_ylim()[0], f" after: S rises\n above {xn:.0f}th pct", fontsize=7, va='bottom', color=cr)
    a.set_ylabel(f'change of S over {h:g} s')
    a.legend(fontsize=6.5, loc='upper left', frameon=False)
    a.set_title(f'(b) change of S before / after the moment t\nshading = chance (motion shifted in time)',
                fontsize=9, loc='left')
    _pct_axis(a); _clean(a)
    # (c) threshold sweep
    a = ax[0, 2]
    W = X['sweep']['next']
    t = W.threshold.to_numpy()
    a.plot(t, W.above, color=cE, lw=1.8, marker='o', ms=3.5, label='motion ≥ threshold')
    a.plot(t, W.below, color='0.45', lw=1.8, marker='o', ms=3.5, label='motion < threshold')
    a.axhline(R['next']['p_all'], color='k', lw=0.6, ls='--', label=f'whole recording ({R["next"]["p_all"]:.2f})')
    sig = W.beyond.to_numpy()
    if sig.any():
        a.plot(t[sig], np.full(sig.sum(), 0.02), 's', color='k', ms=3.5, label='difference beyond chance')
    b = W[W.best]
    if len(b):
        a.axvline(float(b.threshold.iloc[0]), color=cE, ls=':', lw=0.9)
    a.set_ylim(0, 1)
    a.set_ylabel(f'P(S rises over the next {h:g} s)')
    a.legend(fontsize=6.5, loc='upper left', frameon=False)
    a.set_title(f'(c) split the recording at a threshold\nbest split: {float(b.threshold.iloc[0]):.0f}th pct '
                f'(Δ = {float(b["diff"].iloc[0]):+.2f})' if len(b) else '(c) split at a threshold', fontsize=9, loc='left')
    a.set_xlim(0, 100); a.set_xlabel('threshold (motion energy percentile)'); _clean(a)
    # (d) lag curves
    a = ax[1, 0]
    L = X['lag_curves']
    q = L.attrs.get('q', SM.Q)
    a.axvspan(L.lag_s.min(), 0, color=cf, alpha=0.05, lw=0)
    a.axvspan(0, L.lag_s.max(), color=cr, alpha=0.05, lw=0)
    a.plot(L.lag_s, L.still, color='0.45', lw=1.8, label=f'stillest {q:g} % of moments')
    a.plot(L.lag_s, L.vigorous, color=cE, lw=1.8, label=f'most vigorous {q:g} %')
    sig = L.beyond.to_numpy()
    if sig.any():
        a.plot(L.lag_s[sig], np.full(sig.sum(), 0.02), 's', color='k', ms=2.5, label='difference beyond chance')
    a.axvline(0, color='k', lw=0.6)
    a.set_ylim(0, 1); a.set_xlim(L.lag_s.min(), L.lag_s.max())
    a.set_xlabel('lag (s):  ← S before the moment | S after →')
    a.set_ylabel('P(S rising at t + lag)')
    a.legend(fontsize=6.5, loc='upper left', frameon=False)
    a.set_title('(d) when is S rising, relative to movement?', fontsize=9, loc='left'); _clean(a)
    # (e) lag map
    a = ax[1, 1]
    Lm = X['lag_map']
    M = Lm['mean']
    v = np.nanpercentile(np.abs(M), 98)
    im = a.imshow(M, origin='lower', aspect='auto', cmap='PuOr_r', vmin=-v, vmax=v,
                  extent=(0, 100, Lm['lags'][0] - 0.5, Lm['lags'][-1] + 0.5), interpolation='nearest')
    a.axhline(0, color='k', lw=0.6)
    fig.colorbar(im, ax=a, shrink=0.85, label='mean dS/dt at t + lag\n(purple falling, orange rising)')
    a.set_ylabel('lag (s):  ↓ before | after ↑')
    a.set_title('(e) slope of S around moments of each motion level', fontsize=9, loc='left')
    _pct_axis(a)
    # (f) percentile -> energy
    a = ax[1, 2]
    qq = X['quantiles']
    a.plot(qq.index, qq.values, color=cE, lw=1.8, marker='o', ms=4)
    for kk, c, lab in (('level', C_S, 'S below its median'), ('next', cr, f'S rises over the next {h:g} s')):
        xm = R[kk]['x_mean']
        if np.isfinite(xm):
            e = float(np.interp(xm, qq.index, qq.values))
            a.plot([xm, xm, 0], [0, e, e], color=c, ls=':', lw=1)
            a.annotate(f'{lab}\nabove the {xm:.0f}th pct (E ≈ {e:.2f})', (xm, e), xytext=(xm + 8, e * (0.45 if kk == 'level' else 0.15)),
                       color=c, fontsize=7, arrowprops=dict(arrowstyle='-', color=c, lw=0.6))
    a.set_ylim(0, None)
    a.set_ylabel('motion energy E (1 = vigorous)')
    a.set_title('(f) what the percentiles mean in this recording', fontsize=9, loc='left')
    _pct_axis(a); _clean(a)
    fig.suptitle(f'{d.name if d is not None else ""}: the global signal S and the motion energy', fontsize=10)
    return _save(fig, 's_motion', cfg, d)


def s_motion_across(A: dict, cfg):
    """Section 7b across recordings. ``A`` = smotion.across(). Thin lines = one recording, thick = group mean."""
    from ..common.style import GLAB
    from . import smotion as SM
    plt = _plt()
    grp, x, h = A['group'], A['pct'], A['horizon_s']
    S = A['summary']
    fig, ax = plt.subplots(1, 4, figsize=(cfg.style.width, 3.6), layout='constrained',
                           width_ratios=[1, 1, 1.15, 0.85])
    col = lambda g: GROUP_COLORS.get(g, '0.55')                                          # noqa: E731
    lab = lambda g: GLAB.get(g, g)                                                       # noqa: E731

    def lines(a, Y, xx):
        for g in dict.fromkeys(grp):
            sel = grp == g
            for y in Y[sel]:
                a.plot(xx, y, color=col(g), lw=0.6, alpha=0.45)
            if sel.sum() > 1:
                m = np.nanmean(Y[sel], 0)
                se = np.nanstd(Y[sel], 0, ddof=1) / np.sqrt(np.isfinite(Y[sel]).sum(0))
                a.fill_between(xx, m - se, m + se, color=col(g), alpha=0.2, lw=0)
                a.plot(xx, m, color=col(g), lw=2.4, label=f'{lab(g)} (n = {sel.sum()})')
        a.axhline(0, color='k', lw=0.6)
        _clean(a)

    a = ax[0]
    lines(a, A['mean']['level'], x)
    a.set_ylabel('S − its median'); _pct_axis(a)
    a.set_title('(a) level of S', fontsize=9, loc='left')
    a.legend(fontsize=6.5, frameon=False, loc='lower left')
    a = ax[1]
    lines(a, A['mean']['next'], x)
    a.set_ylabel(f'change of S over the next {h:g} s'); _pct_axis(a)
    a.set_title(f'(b) change of S after the moment', fontsize=9, loc='left')
    a = ax[2]
    lines(a, A['lag_diff'], A['lags'])
    a.axvline(0, color='k', lw=0.6)
    a.set_xlim(A['lags'][0], A['lags'][-1])
    a.set_xlabel('lag (s):  ← S before the moment | S after →')
    a.set_ylabel(f'P(S rising): most vigorous − stillest {SM.Q:g} %')
    a.set_title('(c) when is S rising, relative to movement?', fontsize=9, loc='left')
    a = ax[3]
    gs = list(dict.fromkeys(grp))
    for i, g in enumerate(gs):
        sub = S[S.group == g]
        for _, r in sub.iterrows():
            a.plot([i - 0.18, i + 0.18], [r.next_still, r.next_vigorous], color=col(g), lw=0.8, alpha=0.7, marker='o', ms=3)
        if len(sub) > 1:
            a.plot([i - 0.18, i + 0.18], [sub.next_still.mean(), sub.next_vigorous.mean()], color=col(g), lw=2.6)
    a.set_xticks(range(len(gs)))
    a.set_xticklabels([f'{lab(g)}\nstill → vigorous' for g in gs], fontsize=7)
    a.set_xlim(-0.6, len(gs) - 0.4); a.set_ylim(0, 1)
    a.axhline(0.5, color='k', lw=0.5, ls=':')
    a.set_ylabel(f'P(S rises over the next {h:g} s)')
    a.set_title(f'(d) stillest vs most vigorous {SM.Q:g} %', fontsize=9, loc='left'); _clean(a)
    fig.suptitle(f'S and the motion energy across {len(S)} recordings (thin = one recording, thick = group mean ± SEM)',
                 fontsize=10)
    return _save(fig, 's_motion_across', cfg)


def s_motion_compare(X: dict, A: dict, cfg, d=None, groups=('g5ht', 'gfp')):
    """Section 7b: this recording (top row, with its chance band) against the recordings of each group pooled (one
    row per group: thin = one recording, thick = mean ± SEM over recordings, the worm being the unit). Same columns
    and y-axes in every row: (a) level of S, (b) change of S over the h s before / after, (c) P(S rising at t + lag)
    for the stillest and most vigorous moments. ``X`` = smotion.explore(table(d)); ``A`` = smotion.across()."""
    from ..common.style import GLAB
    from . import smotion as SM
    plt = _plt()
    R, h, x, lags = X['curves'], X['horizon_s'], A['pct'], A['lags']
    cE, cr, cf = SD.BEH['motion']['color'], cfg.style.rise_color, cfg.style.fall_color
    grp, T = A['group'], A['tests']
    groups = [g for g in groups if (grp == g).any()]
    rows = 1 + len(groups)
    fig, ax = plt.subplots(rows, 3, figsize=(cfg.style.width, 2.9 * rows + 0.6), sharex='col', sharey='col',
                           layout='constrained')

    def mean_se(Y):
        with np.errstate(all='ignore'):
            return np.nanmean(Y, 0), np.nanstd(Y, 0, ddof=1) / np.sqrt(np.isfinite(Y).sum(0))

    def draw(a, xx, y, se, c, ls='-', lab=None, thin=None):
        for yy in (thin if thin is not None else []):
            a.plot(xx, yy, color=c, lw=0.5, alpha=0.3, ls=ls)
        a.fill_between(xx, y - se, y + se, color=c, alpha=0.18, lw=0)
        a.plot(xx, y, color=c, lw=2, ls=ls, label=lab)

    def test(g, kind):
        r = T[(T.group == g) & (T.what_S_does == SM.LABEL[kind].format(h=h))]
        return r.iloc[0] if len(r) else None

    for i in range(rows):
        one = i == 0
        g = None if one else groups[i - 1]
        sel = None if one else grp == g
        name = (d.name if d is not None else 'this recording') if one else f'{GLAB.get(g, g)}, {int(sel.sum())} recordings pooled'
        # (a) level
        a = ax[i, 0]
        if one:
            b = R['level']['bins']
            a.fill_between(x, b.mean_lo, b.mean_hi, color='0.85', lw=0, label='chance (motion shifted)')
            draw(a, x, b['mean'].to_numpy(), b['sem'].to_numpy(), C_S, lab='mean ± SEM')
            info = f'rank corr. {R["level"]["rho"]:+.2f}, p = {R["level"]["p"]:.3f}'
        else:
            Y = A['mean']['level'][sel]
            draw(a, x, *mean_se(Y), C_S, thin=Y)
            t = test(g, 'level')
            info = (f'{int(t.n_rho_positive)}/{int(t.n_worms)} worms ρ > 0, mean ρ {t.rho_mean:+.2f}, p = {t.p_rho:.3f}'
                    if t is not None else '')
        a.axhline(0, color='k', lw=0.6)
        a.set_ylabel(f'{name}\n\nS − its median')
        a.set_title(f'(a) level of S · {info}', fontsize=8, loc='left')
        if one:
            a.legend(fontsize=6.5, frameon=False, loc='upper right')
        _clean(a)
        # (b) change before / after
        a = ax[i, 1]
        for kind, c, ls in (('prev', cf, '--'), ('next', cr, '-')):
            lab = f'{"previous" if kind == "prev" else "next"} {h:g} s'
            if one:
                b = R[kind]['bins']
                a.fill_between(x, b.mean_lo, b.mean_hi, color=c, alpha=0.08, lw=0)
                draw(a, x, b['mean'].to_numpy(), b['sem'].to_numpy(), c, ls, lab)
            else:
                Y = A['mean'][kind][sel]
                draw(a, x, *mean_se(Y), c, ls, lab, thin=Y)
        if one:
            info = f'next {h:g} s: ρ {R["next"]["rho"]:+.2f}, p = {R["next"]["p"]:.3f}'
        else:
            t = test(g, 'next')
            info = (f'next {h:g} s: {int(t.n_rho_positive)}/{int(t.n_worms)} worms ρ > 0, p = {t.p_rho:.3f}'
                    if t is not None else '')
        a.axhline(0, color='k', lw=0.6)
        a.set_ylabel('change of S')
        a.set_title(f'(b) change of S before / after · {info}', fontsize=8, loc='left')
        a.legend(fontsize=6.5, frameon=False, loc='upper left')
        _clean(a)
        # (c) lag curves
        a = ax[i, 2]
        if one:
            L = X['lag_curves']
            st, vg = L.still.to_numpy(), L.vigorous.to_numpy()
            draw(a, lags, st, 0 * st, '0.45', lab=f'stillest {SM.Q:g} %')
            draw(a, lags, vg, 0 * vg, cE, lab=f'most vigorous {SM.Q:g} %')
            sig = L.beyond.to_numpy()
            if sig.any():
                a.plot(lags[sig], np.full(sig.sum(), 0.03), 's', color='k', ms=2.2, label='difference beyond chance')
        else:
            draw(a, lags, *mean_se(A['lag_still'][sel]), '0.45', lab=f'stillest {SM.Q:g} %')
            draw(a, lags, *mean_se(A['lag_vig'][sel]), cE, lab=f'most vigorous {SM.Q:g} %')
        a.axvline(0, color='k', lw=0.6)
        a.set_ylim(0, 1); a.set_xlim(lags[0], lags[-1])
        a.set_ylabel('P(S rising at t + lag)')
        a.set_title('(c) when is S rising, relative to movement?', fontsize=8, loc='left')
        a.legend(fontsize=6.5, frameon=False, loc='upper left')
        _clean(a)
    for a in ax[-1, :2]:
        _pct_axis(a)
    ax[-1, 2].set_xlabel('lag (s):  ← S before the moment | S after →')
    fig.suptitle(f'S and the motion energy: {d.name if d is not None else "this recording"} against the groups pooled '
                 '(pooled rows: thin = one recording, thick = mean ± SEM over recordings)', fontsize=10)
    return _save(fig, 's_motion_compare', cfg, d)


# ============================================================================= 12d2. one clock for every position
PHASE_TICKS2 = (np.arange(-np.pi, 3 * np.pi + 0.01, np.pi / 2),
                ['trough', 'rising', 'peak', 'falling', 'trough', 'rising', 'peak', 'falling', 'trough'])


def _two_cycles(M, ph):
    """Tile a (rows, nb) phase map over two cycles: (M2, phase2), phase from -pi to 3 pi."""
    return np.concatenate([M, M], 1), np.r_[ph, ph + 2 * np.pi]


def _xedges(x):
    dx = float(np.median(np.diff(x)))
    return x[-1] + dx / 2, x[0] - dx / 2


def ap_phase_kymo(d, PK: dict, PKd: dict, cfg, cols=('vel_um', 'rev')):
    """12d2: the kymograph on ONE clock, the phase of S, drawn over two cycles (time runs left to right).
    (1) mean signal at each position; ▲ = where each row peaks. (2) its slope: orange = rising, purple = falling;
    ▼ = where each row falls fastest. (3) the behaviours on the same clock. Right of (1): seconds each position runs
    ahead of S (+ = earlier; from the ▲). A vertical line through all panels = one moment of S's cycle."""
    plt = _plt()
    x = PK['x']
    y0, y1 = _xedges(x)
    nr = 2 + len([c for c in cols if c in PK['beh']])
    fig = plt.figure(figsize=(cfg.style.width, 2.4 * 2 + 1.25 * (nr - 2) + 1.2), layout='constrained')
    gs = fig.add_gridspec(nr, 3, height_ratios=[2.2, 2.2] + [1] * (nr - 2), width_ratios=[1, 0.16, 0.025])
    ax0 = fig.add_subplot(gs[0, 0])
    axs = [ax0] + [fig.add_subplot(gs[i, 0], sharex=ax0) for i in range(1, nr)]
    ext = lambda ph: [ph[0] - (ph[1] - ph[0]) / 2, ph[-1] + (ph[1] - ph[0]) / 2, y0, y1]          # noqa: E731
    for i, (R, cmap, lab, mk, key) in enumerate(((PK, 'RdBu_r', 'mean K (pooled SD)', '^', 'hi'),
                                                (PKd, 'PuOr_r', 'mean dK/dt (pooled SD / s)\npurple falling · orange rising', 'v', 'lo'))):
        a = axs[i]
        M2, ph2 = _two_cycles(R['mean'], R['phase'])
        v = float(np.nanpercentile(np.abs(M2), 98)) or 1.0
        im = a.imshow(M2, aspect='auto', cmap=cmap, vmin=-v, vmax=v, extent=ext(ph2), interpolation='nearest', origin='upper')
        fig.colorbar(im, cax=fig.add_subplot(gs[i, 2])).set_label(lab, fontsize=7)
        for off in (0, 2 * np.pi):
            a.plot(np.mod(R[key] + np.pi, 2 * np.pi) - np.pi + off, x, mk, color='k', mfc='w', ms=4, mew=0.7)
        a.set_ylim(y0, y1)
        a.set_ylabel('µm from the nose\n(anterior at top)')
    axs[0].set_title('(1) the signal at each position, at each moment of the cycle of S   (▲ = where that row peaks)',
                     fontsize=9, loc='left')
    axs[1].set_title('(2) is each position rising or falling at that moment?   (▼ = where that row falls fastest)',
                     fontsize=9, loc='left')
    # profile: seconds ahead of S
    b = fig.add_subplot(gs[0:2, 1])
    b.plot(PK['ahead_s'], x, 'o-', color='k', ms=3, lw=1.1)
    b.axvline(0, color='0.5', lw=0.6)
    b.set_ylim(y0, y1); b.set_xlabel('s the position runs\nahead of S (+ = earlier)', fontsize=8)
    b.tick_params(labelleft=False); b.spines[['top', 'right']].set_visible(False)
    names = {'vel_um': ('velocity (µm/s)', SD.BEH['vel_um']['color']), 'rev': ('P(reversing)', EV.COLORS['reversal'])}
    i = 2
    for c in cols:
        if c not in PK['beh']:
            continue
        a = axs[i]
        m, se = PK['beh'][c]
        m2, ph2 = _two_cycles(m[None], PK['phase'])
        s2 = _two_cycles(se[None], PK['phase'])[0][0]
        lab, col = names.get(c, (SD.info(c)['label'] if c in SD.BEH else c, '0.3'))
        a.fill_between(ph2, m2[0] - s2, m2[0] + s2, color=col, alpha=0.2, lw=0)
        a.plot(ph2, m2[0], color=col, lw=1.6)
        if c == 'vel_um':
            a.axhline(0, color='0.5', lw=0.6)
        if c == 'rev':
            a.set_ylim(0, 1)
        a.set_ylabel(lab, fontsize=8)
        a.spines[['top', 'right']].set_visible(False)
        i += 1
    axs[2].set_title('(3) what the worm does at the same moments (mean ± SEM)', fontsize=9, loc='left')
    for a in axs:
        for off in (0, 2 * np.pi):
            a.axvline(off, color='k', lw=0.5, ls=':')
        a.set_xlim(-np.pi, 3 * np.pi)
    for a in axs[:-1]:
        plt.setp(a.get_xticklabels(), visible=False)
    axs[-1].set_xticks(PHASE_TICKS2[0], PHASE_TICKS2[1], fontsize=7.5)
    axs[-1].set_xlabel('phase of S (one clock for every position; time runs left → right, drawn twice)')
    fig.suptitle(f'{d.name}: the signal along the head on the clock of S (cycle of S ≈ {PK["period_S"]:.0f} s; dotted = '
                 'peak of S)', fontsize=10)
    return _save(fig, 'ap_phase_kymo', cfg, d)


def ap_phase_kymo_split(splits: list, cfg, d=None):
    """12d2: the one-clock kymograph for two classes of moments (e.g. outside / inside reversals) and their
    difference. One row per entry of ``splits`` (AP.phase_kymo_split results, e.g. absolute and relative K). Bars on
    top = volumes of each class in each phase bin (cells where either has too few are blank). Difference: black
    outline = beyond the map-wide chance level (class labels shifted in time)."""
    plt = _plt()
    nr = len(splits)
    fig = plt.figure(figsize=(cfg.style.width, 3.3 * nr + 0.8), layout='constrained')
    gs = fig.add_gridspec(2 * nr, 3, height_ratios=[0.35, 2] * nr)
    for i, sp in enumerate(splits):
        x, ph = sp['x'], sp['phase']
        y0, y1 = _xedges(x)
        w = ph[1] - ph[0]
        ext = [-np.pi, np.pi, y0, y1]
        what = ('dK/dt (pooled SD / s)' if sp['deriv'] else 'K (pooled SD)') + \
               (', minus its A-P mean (shape only)' if sp['relative'] else '')
        both = np.r_[sp['a'].ravel(), sp['b'].ravel()]
        v = float(np.nanpercentile(np.abs(both[np.isfinite(both)]), 98)) if np.isfinite(both).any() else 1.0
        vd = float(np.nanpercentile(np.abs(sp['diff'][np.isfinite(sp['diff'])]), 98)) if np.isfinite(sp['diff']).any() else 1.0
        vd = max(vd, sp['fwer'] if np.isfinite(sp['fwer']) else 0)
        for j, (M, title, kw) in enumerate(((sp['a'], sp['names'][0], dict(cmap='RdBu_r', vmin=-v, vmax=v)),
                                            (sp['b'], sp['names'][1], dict(cmap='RdBu_r', vmin=-v, vmax=v)),
                                            (sp['diff'], f'{sp["names"][1]} − {sp["names"][0]}', dict(cmap='PuOr_r', vmin=-vd, vmax=vd)))):
            a = fig.add_subplot(gs[2 * i + 1, j])
            h = fig.add_subplot(gs[2 * i, j], sharex=a)
            im = a.imshow(M, aspect='auto', extent=ext, interpolation='nearest', origin='upper', **kw)
            if j == 2 and sp['sig'].any():
                a.contour(ph, x, sp['sig'].astype(float), levels=[0.5], colors='k', linewidths=1.0)
            fig.colorbar(im, ax=a, shrink=0.85, pad=0.01).set_label(what if j < 2 else 'difference', fontsize=7)
            if j < 2:
                n = sp['n_a'] if j == 0 else sp['n_b']
                h.bar(ph, n, width=w * 0.9, color='0.5')
            else:
                h.bar(ph - w * 0.2, sp['n_a'], width=w * 0.4, color='0.75', label=sp['names'][0])
                h.bar(ph + w * 0.2, sp['n_b'], width=w * 0.4, color='0.3', label=sp['names'][1])
                h.legend(fontsize=6, frameon=False, ncol=2, loc='upper right')
            h.set_ylabel('volumes', fontsize=7); h.tick_params(labelbottom=False, labelsize=6)
            h.spines[['top', 'right']].set_visible(False)
            h.set_title(title + (f'   (outlined: beyond chance, |diff| > {sp["fwer"]:.2f})' if j == 2 else ''),
                        fontsize=8.5, loc='left')
            _phase_axis(a)
            a.set_ylim(y0, y1)
            a.set_xlabel('phase of S (same clock for every position)', fontsize=8)
            if j == 0:
                a.set_ylabel('µm from the nose\n(anterior at top)')
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'the signal along the head at the same phase of S, for two '
                 'kinds of moments', fontsize=10)
    return _save(fig, f'ap_phase_kymo_split_{splits[0]["how"]}', cfg, d)


def ap_cycle_explain(res: dict, cfg, d=None, cols=None):
    """12d2: is a slant in the 12d maps more than the time offset between positions and S? One row per behaviour:
    (1) the map (each position on its own clock; circles = where it is highest), (2) what the map would look like if
    the behaviour followed the phase of S only (dashed = its ridge, also drawn on (1)), (3) the difference, on a scale
    of ± half the range of (1). ◂ = the residual at that position is beyond chance at any position."""
    plt = _plt()
    cols = [c for c in (cols or list(res)) if c in res and 'pred' in res[c]]
    fig, ax = plt.subplots(len(cols), 3, figsize=(max(cfg.style.width, 12), 2.6 * len(cols) + 1.0), layout='constrained',
                           squeeze=False, sharey=True)
    for i, c in enumerate(cols):
        r, inf = res[c], SD.info(c)
        x = r['x']
        y0, y1 = _xedges(x)
        ext = [-np.pi, np.pi, y0, y1]
        both = np.r_[r['mean'].ravel(), r['pred'].ravel()]
        both = both[np.isfinite(both)]
        if inf['signed']:
            v = float(np.nanpercentile(np.abs(both), 99))
            kw = dict(cmap='RdBu_r', vmin=-v, vmax=v)
            half = v
        else:
            lo_, hi_ = np.nanpercentile(both, [1, 99])
            kw = dict(cmap='viridis', vmin=float(lo_), vmax=float(hi_))
            half = float(hi_ - lo_) / 2
        heads = ('the map (each position on its own clock)', 'if the behaviour followed the phase of S only',
                 'map − "S only" = what the position adds')
        for j, M in enumerate((r['mean'], r['pred'], r['resid'])):
            title = heads[j] if i == 0 else ''
            a = ax[i, j]
            k_ = kw if j < 2 else dict(cmap='PuOr_r', vmin=-half, vmax=half)
            im = a.imshow(M, aspect='auto', extent=ext, interpolation='nearest', origin='upper', **k_)
            if j < 2:
                _ridge(a, r['pred_preferred'], x)
            if j == 0:
                a.plot(r['preferred'], x, 'o', mfc='none', mec='w', ms=3.5, mew=0.9)
            if j == 2:
                m = r['resid_sig']
                if m.any():                     # an EMPTY unclipped line collapses constrained layout
                    a.plot(np.full(m.sum(), np.pi * 1.06), x[m], marker='<', ls='', color='k', ms=3.5, clip_on=False)
                a.text(0.02, 0.03, f'{int(m.sum())}/{len(x)} positions beyond chance', transform=a.transAxes,
                       fontsize=7, bbox=dict(fc='w', ec='none', alpha=0.8, pad=1.5))
            cb = fig.colorbar(im, ax=a, shrink=0.85, pad=0.01)
            cb.ax.tick_params(labelsize=6.5)
            if j == 0:
                cb.set_label(inf['label'][inf['label'].rfind('('):] if '(' in inf['label'] else '', fontsize=7)
            if title:
                a.set_title(title, fontsize=9, loc='left')
            _phase_axis(a)
            a.set_ylim(y0, y1)
            if j == 0:
                a.set_ylabel(f'{inf["short"]}\n\nµm from the nose', fontsize=8)
            if i == len(cols) - 1:
                a.set_xlabel("phase of the position's own signal", fontsize=8)
    fig.suptitle((f'{d.name}: ' if d is not None else '') + 'is the slant more than the time offset of each position '
                 'from S?  (dashed = the ridge the offset alone predicts)', fontsize=10)
    return _save(fig, 'ap_cycle_explain', cfg, d)


def ap_meeting(d, apc: dict, PK: dict, cfg, cols=('vel_um', 'motion'), picks=None,
               pick_colors=('#1b9e77', '#d95f02', '#7570b3')):
    """12d for a talk: the behaviour x own-phase A-P maps with what is needed to read them.

    Left column (shared position axis): how many s each position's slow cycle runs ahead of S (the cause of any
    slant). Per behaviour (one row each): (A) the 12d map, each position on its own clock, dashed = where the ridge
    sits if the behaviour followed S only; (B) three example rows of that map as curves (nose / the position furthest
    ahead / back) next to the same curve against the phase of S; (C) what is left at each position once the time
    offset is removed, against chance. Top row: the SIGNAL itself on one clock (the phase of S) at every position,
    ▲ = where each row peaks: the spread in timing along the head that tilts the behaviour maps. Bottom: ONE clock, the phase of S: the signal at the three example positions
    (who peaks first), and the behaviours at the same moments.
    ``apc`` = {col: AP.cycle_tuning(d, col)}; ``PK`` = AP.phase_kymo(d, cols=cols)."""
    plt = _plt()
    lp = AP.local_phase(d)
    cols = [c for c in cols if c in apc]
    x = lp['x']
    y0, y1 = _xedges(x)
    lead = lp['lead_s']
    if picks is None:
        picks = [0, int(np.nanargmax(lead)), len(x) - 1]
    print(picks)
    names = ['nose end', 'furthest ahead', 'back end']
    fig = plt.figure(figsize=(max(cfg.style.width, 15), 4.0 * (len(cols) + 1) + 4.2), layout='constrained')
    gs = fig.add_gridspec(len(cols) + 2, 5, width_ratios=[0.42, 1.25, 0.03, 1.1, 0.55],
                          height_ratios=[1] * (len(cols) + 1) + [1.05])
    def smooth(y, k=3):                                   # circular running mean, for the example curves only
        y = np.asarray(y, float)
        return np.nanmean(np.stack([np.roll(y, s_) for s_ in range(-(k // 2), k // 2 + 1)]), 0)

    def lead_panel(row, title):
        a0 = fig.add_subplot(gs[row, 0])
        a0.plot(lead, x, 'o-', color='k', ms=3, lw=1.2)
        a0.axvline(0, color='0.5', lw=0.7)
        for p, c in zip(picks, pick_colors):
            a0.plot(lead[p], x[p], 'o', color=c, ms=8, zorder=5)
        a0.set_ylim(y0, y1)
        a0.set_ylabel('µm from the nose\n(anterior at top)')
        a0.set_xlabel('s the position runs\nahead of S (+ = earlier)', fontsize=8)
        a0.set_title(title, fontsize=9, loc='left')
        a0.spines[['top', 'right']].set_visible(False)
        return a0

    # ---- top row: the signal itself, on ONE clock (the phase of S)
    a0 = lead_panel(0, 'how far each position\nruns ahead of S')
    a = fig.add_subplot(gs[0, 1], sharey=a0)
    Ks = PK['mean']
    vk = float(np.nanpercentile(np.abs(Ks[np.isfinite(Ks)]), 98)) if np.isfinite(Ks).any() else 1.0
    w = PK['phase'][1] - PK['phase'][0]
    im = a.imshow(Ks, aspect='auto', cmap='RdBu_r', vmin=-vk, vmax=vk, interpolation='nearest', origin='upper',
                  extent=[PK['phase'][0] - w / 2, PK['phase'][-1] + w / 2, y0, y1])
    a.plot(PK['hi'], x, '^', color='k', mfc='w', ms=4, mew=0.7, label='peak')
    a.axvline(0, color='k', lw=0.6, ls=':')
    for p, c in zip(picks, pick_colors):
        a.plot(np.pi * 1.04, x[p], marker='<', color=c, ms=7, clip_on=False)
    fig.colorbar(im, cax=fig.add_subplot(gs[0, 2])).set_label('signal K (pooled SD)', fontsize=8)
    _phase_axis(a, fontsize=8)
    a.set_ylim(y0, y1)
    a.tick_params(labelleft=False)
    a.set_xlabel('phase of global S (same for all rows)', fontsize=8)
    a.legend(fontsize=7, loc='upper left', framealpha=0.85)
    a.set_title('the signal along the head on one clock: ▲ = when each position peaks\n'
                '(▲ left of the dotted line = earlier than S); this timing spread tilts the maps below',
                fontsize=9, loc='left')
    a = fig.add_subplot(gs[0, 3])
    for p, c, nm in zip(picks, pick_colors, names):
        a.plot(PK['phase'], smooth(PK['mean'][p]), color=c, lw=1.8, label=f'{nm} ({x[p]:.0f} µm, {lead[p]:+.0f} s)')
    a.axvline(0, color='k', lw=0.6, ls=':')
    a.axhline(0, color='0.6', lw=0.6)
    _phase_axis(a, fontsize=8)
    a.set_ylabel('signal K (pooled SD)', fontsize=8)
    a.set_xlabel('phase of S; running mean over 3 bins', fontsize=8)
    a.legend(fontsize=7, frameon=False, loc='best')
    a.set_title('three rows of the signal map: each position\npeaks at a different moment of the cycle of S',
                fontsize=9, loc='left')
    a.spines[['top', 'right']].set_visible(False)
    a = fig.add_subplot(gs[0, 4], sharey=a0)
    a.plot(lp['amp_med'], x, color='k', lw=1.6)
    a.set_xlim(0, None); a.set_ylim(y0, y1)
    a.tick_params(labelleft=False)
    a.set_xlabel('median amplitude\n(pooled SD)', fontsize=8)
    a.set_title('size of the slow cycle\n(small = its phase,\nand its row, is noisier)', fontsize=9, loc='left')
    a.spines[['top', 'right']].set_visible(False)

    for i, col in enumerate(cols):
        r, inf = apc[col], SD.info(col)
        i += 1                                            # row 0 = the signal
        a0 = lead_panel(i, 'why the map slants:\npositions are offset\nin time from S')
        # (A) the map
        a = fig.add_subplot(gs[i, 1], sharey=a0)
        both = np.r_[r['mean'].ravel(), r['ref_mean']]
        both = both[np.isfinite(both)]
        if inf['signed']:
            v = float(np.nanpercentile(np.abs(both), 99))
            kw = dict(cmap='RdBu_r', vmin=-v, vmax=v)
        else:
            kw = dict(cmap='viridis', vmin=float(np.nanpercentile(both, 1)), vmax=float(np.nanpercentile(both, 99)))
        im = a.imshow(r['mean'], aspect='auto', extent=[-np.pi, np.pi, y0, y1], interpolation='nearest', origin='upper', **kw)
        _ridge(a, r['pred_preferred'], x)
        for p, c in zip(picks, pick_colors):
            a.plot(np.pi * 1.04, x[p], marker='<', color=c, ms=7, clip_on=False)
        fig.colorbar(im, cax=fig.add_subplot(gs[i, 2])).set_label(inf['label'], fontsize=8)
        _phase_axis(a, fontsize=8)
        a.set_ylim(y0, y1)
        a.tick_params(labelleft=False)
        a.set_xlabel("phase of that position's own signal", fontsize=8)
        a.set_title(f'(A) {inf["short"]}: one row per position, each on its own clock\n'
                    'dashed = where the ridge would be if it followed S only', fontsize=9, loc='left')
        # (B) example rows
        a = fig.add_subplot(gs[i, 3])
        a.plot(r['phase'], smooth(r['ref_mean']), color='k', lw=2.4, ls='--', label='against the phase of S')
        for p, c, nm in zip(picks, pick_colors, names):
            a.plot(r['phase'], smooth(r['mean'][p]), color=c, lw=1.6, label=f'{nm} ({x[p]:.0f} µm, {lead[p]:+.0f} s)')
        if inf['signed']:
            a.axhline(0, color='0.6', lw=0.6)
        _phase_axis(a, fontsize=8)
        a.set_ylabel(inf['label'], fontsize=8)
        a.set_xlabel('phase (of that position, or of S); running mean over 3 bins', fontsize=8)
        a.legend(fontsize=7, frameon=False, loc='best')
        a.set_title('(B) three rows of (A): the same curve, shifted by\nhow far the position runs ahead of / behind S',
                    fontsize=9, loc='left')
        a.spines[['top', 'right']].set_visible(False)
        # (C) residual
        a = fig.add_subplot(gs[i, 4], sharey=a0)
        a.plot(r['diff_rms'], x, color='0.65', lw=1.2, label='map − S curve,\nunshifted (old)')
        a.plot(r['resid_rms'], x, color='k', lw=1.6, label='map − "S only"')
        a.axvline(r['resid_fwer'], color='k', ls='--', lw=0.9, label='chance, any position')
        a.set_ylim(y0, y1); a.set_xlim(0, None)
        a.tick_params(labelleft=False)
        a.set_xlabel(f'RMS difference\n{inf["label"][inf["label"].rfind("("):] if "(" in inf["label"] else ""}', fontsize=8)
        a.legend(fontsize=6.5, frameon=False, loc='lower right')
        a.set_title(f'(C) left over after\nremoving the offset:\n{int(r["resid_sig"].sum())}/{len(x)} positions beyond chance',
                    fontsize=9, loc='left')
        a.spines[['top', 'right']].set_visible(False)
    # bottom: one clock
    sub = gs[len(cols) + 1, :].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.05)
    a1 = fig.add_subplot(sub[0])
    a2 = fig.add_subplot(sub[1], sharex=a1)
    ph2 = np.r_[PK['phase'], PK['phase'] + 2 * np.pi]
    for p, c, nm in zip(picks, pick_colors, names):
        a1.plot(ph2, np.r_[PK['mean'][p], PK['mean'][p]], color=c, lw=1.8, label=f'signal at {nm} ({x[p]:.0f} µm)')
    a1.set_ylabel('K (pooled SD)', fontsize=8)
    a1.legend(fontsize=7, frameon=False, ncol=3, loc='upper right')
    a1.set_title('ONE clock for everything, the phase of S (time runs left → right, two cycles): who peaks first, and '
                 'what the worm does at those moments', fontsize=9, loc='left')
    tw = a2.twinx()
    for c, ax_, ls in zip(cols, (a2, tw), ('-', '-')):
        if c in PK['beh']:
            m, se = PK['beh'][c]
            colr = SD.BEH[c]['color']
            m2, s2 = np.r_[m, m], np.r_[se, se]
            ax_.fill_between(ph2, m2 - s2, m2 + s2, color=colr, alpha=0.18, lw=0)
            ax_.plot(ph2, m2, color=colr, lw=1.8, ls=ls)
            ax_.set_ylabel(SD.info(c)['label'], color=colr, fontsize=8)
    a2.axhline(0, color='0.6', lw=0.6)
    for a_ in (a1, a2):
        for off in (0, 2 * np.pi):
            a_.axvline(off, color='k', lw=0.5, ls=':')
        a_.set_xlim(-np.pi, 3 * np.pi)
        a_.spines[['top']].set_visible(False)
    plt.setp(a1.get_xticklabels(), visible=False)
    a2.set_xticks(PHASE_TICKS2[0], PHASE_TICKS2[1], fontsize=8)
    a2.set_xlabel('phase of S (dotted = peak of S)')
    fig.suptitle(f'{d.name}: behaviour across the slow cycle of each position along the head, and how to read it '
                 f'(cycle of S ≈ {lp["period_S"]:.0f} s)', fontsize=11)
    return _save(fig, 'ap_meeting', cfg, d)


# ============================================================================= 12g. the A-P structure from the ground up
def _wcol(name, i):
    """Sensor = green, GFP control = purple (by name), else a neutral sequence."""
    if str(name).startswith('ctrl'):
        return GROUP_COLORS['gfp']
    return GROUP_COLORS['g5ht'] if i == 0 else ('0.35', '#b35806')[i % 2]


def _domain_lines(a, X, orient='h', **kw):
    x = X['x']
    for j in X['domains']:
        v = (x[j] + x[j + 1]) / 2
        (a.axhline if orient == 'h' else a.axvline)(v, color=kw.get('color', '0.4'), lw=kw.get('lw', 0.8),
                                                   ls=kw.get('ls', (0, (3, 2))), alpha=kw.get('alpha', 0.8))


def ap_structure(Xs: dict, cfg):
    """Section 12g: three figures, every recording in ``Xs`` (apstruct.explore) side by side (sensor | GFP).
    1. the data, and how the positions relate to each other; 2. each position on its own; 3. behaviour -> each
    position (encoding), beyond the common mode. Returns [fig1, fig2, fig3]."""
    plt = _plt()
    names = list(Xs)
    nw = len(names)
    cols_ = {n: _wcol(n, i) for i, n in enumerate(names)}
    figs = []

    def yaxis(a, X, label=True):
        y0, y1 = _xedges(X['x'])
        a.set_ylim(y0, y1)
        if label:
            a.set_ylabel('µm from the nose\n(anterior at top)', fontsize=8)

    # ------------------------------------------------------------------ 1. the data and how positions relate
    fig = plt.figure(figsize=(max(cfg.style.width, 16), 14), layout='constrained')
    gs = fig.add_gridspec(4, 2 * nw, height_ratios=[1.5, 0.5, 1.5, 1.3])
    for i, n in enumerate(names):
        X = Xs[n]
        t, x = X['t'], X['x']
        y0, y1 = _xedges(x)
        a = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        v = float(np.nanpercentile(np.abs(X['K']), 98))
        im = a.imshow(X['K'].T, aspect='auto', cmap='RdBu_r', vmin=-v, vmax=v, extent=[t[0], t[-1], y1, y0][:2] + [y0, y1],
                      interpolation='nearest')
        _domain_lines(a, X)
        fig.colorbar(im, ax=a, pad=0.01, shrink=0.9).set_label('K (pooled SD)', fontsize=8)
        yaxis(a, X)
        a.set_title(f'{n}: the signal along the head K(x, t)\n(colour scale per recording; dashed = domain '
                    f'boundaries, from the residual matrix)', fontsize=9, loc='left')
        a.tick_params(labelbottom=False)
        b = fig.add_subplot(gs[1, 2 * i:2 * i + 2], sharex=a)
        for c, ls in zip(X['cols'], ('-', '-')):
            z = X['beh'][c]
            b.plot(t, (z - np.nanmean(z)) / np.nanstd(z), color=SD.BEH.get(c, {}).get('color', '0.3'), lw=0.9,
                   label=SD.info(c)['short'])
        b.axhline(0, color='0.6', lw=0.5)
        b.set_ylabel('behaviour\n(z)', fontsize=8)
        b.set_xlabel('time from encounter (s)', fontsize=8)
        b.legend(fontsize=7, ncol=2, frameon=False, loc='upper right')
        b.set_xlim(t[0], t[-1]); b.spines[['top', 'right']].set_visible(False)
        for j, (M, title) in enumerate(((X['C'], 'correlation of positions (K)'),
                                        (X['Cres'], 'without the common mode (R)'))):
            a = fig.add_subplot(gs[2, 2 * i + j])
            im = a.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1, extent=[y1, y0, y0, y1], interpolation='nearest')
            _domain_lines(a, X, 'h'); _domain_lines(a, X, 'v')
            a.set_title(f'{n}: {title}', fontsize=8.5, loc='left')
            a.set_xlabel('µm from the nose', fontsize=8)
            if j == 0:
                a.set_ylabel('µm from the nose', fontsize=8)
            if i == nw - 1 and j == 1:
                fig.colorbar(im, ax=a, pad=0.01, shrink=0.9).set_label('Pearson r', fontsize=8)
    # bottom row: distance decay, residual spectrum, residual modes, residual mode 1 vs dm/dt
    sub = gs[3, :].subgridspec(1, 4, width_ratios=[1, 0.8, 1, 1.4])
    a = fig.add_subplot(sub[0])
    for n in names:
        X = Xs[n]
        a.plot(X['dist'], X['c_dist'], color=cols_[n], lw=1.8, label=f'{n}: K')
        a.plot(X['dist'], X['cres_dist'], color=cols_[n], lw=1.4, ls='--', label=f'{n}: R (no common mode)')
    a.axhline(0, color='0.6', lw=0.5)
    a.set_xlabel('distance between two positions (µm)', fontsize=8); a.set_ylabel('mean correlation', fontsize=8)
    a.set_title('how far does shared signal reach?', fontsize=9, loc='left')
    a.legend(fontsize=6.5, frameon=False); a.spines[['top', 'right']].set_visible(False)
    a = fig.add_subplot(sub[1])
    k = np.arange(1, 7)
    for i, n in enumerate(names):
        a.bar(k + (i - (nw - 1) / 2) * 0.8 / nw, Xs[n]['share_R'][:6], width=0.8 / nw, color=cols_[n], label=n)
    a.set_xticks(k); a.set_xlabel('residual mode', fontsize=8); a.set_ylabel('share of the variance of R', fontsize=8)
    a.set_title('how many patterns beyond\nthe common mode?', fontsize=9, loc='left')
    a.legend(fontsize=7, frameon=False); a.spines[['top', 'right']].set_visible(False)
    a = fig.add_subplot(sub[2])
    for n in names:
        X = Xs[n]
        for j, ls in enumerate(('-', ':')):
            a.plot(X['modes'][j], X['x'], color=cols_[n], ls=ls, lw=1.6,
                   label=f'{n}: mode {j + 1} ({X["share_R"][j]:.0%}; |r| with dm/dt {abs(X["r_mode_dm"][j]):.2f})')
    a.axvline(0, color='0.6', lw=0.5)
    yaxis(a, Xs[names[0]])
    a.set_xlabel('loading', fontsize=8)
    a.set_title('where the residual patterns are', fontsize=9, loc='left')
    a.legend(fontsize=6.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=1)
    a.spines[['top', 'right']].set_visible(False)
    a = fig.add_subplot(sub[3])
    X = Xs[names[0]]
    sc, dm = X['scores'][0], X['dm']
    a.plot(X['t'], sc / np.nanstd(sc), color=cols_[names[0]], lw=1.1, label='residual mode 1 (time course)')
    sgn = np.sign(X['r_mode_dm'][0]) or 1
    a.plot(X['t'], sgn * dm / np.nanstd(dm), color='k', lw=0.9, alpha=0.7, label='slope of the common mode dm/dt'
           + (' (sign flipped)' if sgn < 0 else ''))
    a.set_xlabel('time from encounter (s)', fontsize=8); a.set_ylabel('z', fontsize=8)
    a.set_title(f'{names[0]}: is residual mode 1 a timing pattern? r = {X["r_mode_dm"][0]:+.2f}\n'
                '(running ahead of the common mode leaves R ∝ lead × dm/dt)', fontsize=9, loc='left')
    a.legend(fontsize=6.5, frameon=False, loc='upper right'); a.spines[['top', 'right']].set_visible(False)
    fig.suptitle('1 · the signal along the head, and how the positions relate to each other', fontsize=11)
    figs.append(_save(fig, 'ap_structure_1', cfg))

    # ------------------------------------------------------------------ 2. each position on its own
    prof = (('gain on the common mode β', 'beta', None, 'K per unit of m'),
            ('share of its variance\nfrom the common mode', 'share_common', (0, 1.02), '0–1'),
            ('runs ahead of S', 'lead_s', None, 's (+ = earlier)'),
            ('locking to S\n(dotted = chance)', 'lock', (0, 1.02), '0–1'),
            ('size (SD)', 'amp', None, 'pooled SD'),
            ('fastest rise (solid)\nfastest fall (dashed)', None, None, 'per s, in units of its SD'),
            ('rise / fall', 'ratio', None, '> 1 = rises faster'))
    fig, ax = plt.subplots(1, len(prof), figsize=(max(cfg.style.width, 16), 5.2), sharey=True, layout='constrained')
    for a, (title, key, lim, unit) in zip(ax, prof):
        for n in names:
            X = Xs[n]
            c = cols_[n]
            if key is None:
                a.plot(X['rise'], X['x'], color=c, lw=1.6, label=n)
                a.plot(X['fall'], X['x'], color=c, lw=1.4, ls='--')
            elif key == 'ratio':
                a.plot(X['rise'] / X['fall'], X['x'], color=c, lw=1.6, label=n)
                a.axvline(1, color='0.6', lw=0.6)
            else:
                a.plot(X[key], X['x'], color=c, lw=1.6, marker='o', ms=2.5, label=n)
                if key == 'lock':
                    a.plot(X['lock_null95'], X['x'], color=c, lw=0.8, ls=':')
                if key == 'lead_s':
                    a.axvline(0, color='0.6', lw=0.6)
        _domain_lines(a, Xs[names[0]], color=cols_[names[0]], alpha=0.5)
        if lim:
            a.set_xlim(*lim)
        a.set_title(title, fontsize=9, loc='left'); a.set_xlabel(unit, fontsize=8)
        a.spines[['top', 'right']].set_visible(False)
    yaxis(ax[0], Xs[names[0]])
    ax[0].legend(fontsize=7, frameon=False, loc='lower left')
    fig.suptitle('2 · each position on its own (dashed horizontal = domain boundaries of '
                 f'{names[0]})', fontsize=11)
    figs.append(_save(fig, 'ap_structure_2', cfg))

    # ------------------------------------------------------------------ 3. behaviour -> each position
    bcols = Xs[names[0]]['cols']
    fig = plt.figure(figsize=(max(cfg.style.width, 16), 13), layout='constrained')
    gs = fig.add_gridspec(3, len(bcols) * nw, height_ratios=[1, 1, 1.15])
    for r_, (kk, what) in enumerate((('kern', 'K'), ('kern_R', 'R (beyond the common mode)'))):
        for j, c in enumerate(bcols):
            vmax = max([float(np.nanmax(np.abs(Xs[n][kk][c]))) for n in names if c in Xs[n][kk]] or [1.0]) or 1.0
            for i, n in enumerate(names):
                X = Xs[n]
                a = fig.add_subplot(gs[r_, j * nw + i])
                if c not in X[kk]:                        # this recording was run without that behaviour
                    a.axis('off')
                    continue
                L = X['lags_s']
                w = L[1] - L[0]
                y0, y1 = _xedges(X['x'])
                im = a.imshow(X[kk][c], aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='nearest',
                              extent=[L[0] - w / 2, L[-1] + w / 2, y1, y0][:2] + [y0, y1])
                a.axvline(0, color='k', lw=0.6)
                _domain_lines(a, X)
                yaxis(a, X, label=(j == 0 and i == 0))
                a.set_title(f'{n}: {SD.info(c)["short"]} → {what}', fontsize=8.5, loc='left')
                a.set_xlabel('s the behaviour comes BEFORE the signal', fontsize=8)
                if i == nw - 1:
                    fig.colorbar(im, ax=a, pad=0.01, shrink=0.9).set_label('K per SD of behaviour', fontsize=7)
    sub = gs[2, :].subgridspec(1, nw + 1, width_ratios=[1] * nw + [1.3])
    for i, n in enumerate(names):
        X = Xs[n]
        a = fig.add_subplot(sub[i])
        x = X['x']
        h = float(np.median(np.diff(x))) * 0.85
        com = np.clip(X['r2_m'], 0, 1)
        uni = np.clip(X['unique'], 0, None)
        a.barh(x, com, height=h, color='0.6', label='common mode (lags of m)')
        a.barh(x, uni, left=com, height=h, color=cols_[n], label='behaviour beyond it')
        a.barh(x, np.clip(1 - com - uni, 0, 1), left=com + uni, height=h, color='0.92', label='not explained')
        a.plot(np.clip(X['r2_beh'], 0, 1), x, 'k.', ms=4, label='behaviour alone')
        m = X['unique_sig']
        if m.any():
            a.plot(np.full(m.sum(), 1.04), x[m], '<', color='k', ms=5, clip_on=False)
        _domain_lines(a, X)
        yaxis(a, X, label=(i == 0))
        a.set_xlim(0, 1); a.set_xlabel('held-out R² of K(x)', fontsize=8)
        a.set_title(f'{n}: what explains each position\n◂ = behaviour beyond the common mode, beyond chance '
                    f'({int(m.sum())}/{len(x)})', fontsize=8.5, loc='left')
        if i == 0:
            a.legend(fontsize=6.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2)
    a = fig.add_subplot(sub[nw])
    for n in names:
        X = Xs[n]
        a.fill_betweenx(X['x'], X['unique_lo'], X['unique_hi'], color=cols_[n], alpha=0.15, lw=0)
        a.plot(X['unique'], X['x'], color=cols_[n], lw=1.6, label=f'{n} (band: behaviour shifted)')
        a.axvline(X['unique_fwer'], color=cols_[n], ls='--', lw=0.8)
    a.axvline(0, color='0.6', lw=0.6)
    yaxis(a, Xs[names[0]], label=False)
    a.set_xlabel('ΔR²: common mode + behaviour − common mode', fontsize=8)
    a.set_title('behaviour beyond the common mode, per position\n(dashed = chance for the largest at any position)',
                fontsize=8.5, loc='left')
    a.legend(fontsize=6.5, frameon=False); a.spines[['top', 'right']].set_visible(False)
    fig.suptitle('3 · behaviour → each position: what the past and future of velocity and motion energy account for',
                 fontsize=11)
    figs.append(_save(fig, 'ap_structure_3', cfg))
    return figs
