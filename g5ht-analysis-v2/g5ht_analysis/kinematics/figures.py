"""Figures of notebook 16. Every function takes ``cfg`` (``kinematics.config.Config``) for sizes / colours and
returns the figure; with ``cfg.style.save`` it is also written to ``figures/kinematics/<worm>_<name>.<fmt>``.

Basis:      basis_modes, basis_compare, reconstruction
Posture:    toy_vposture, alpha_zoom, vpost_trace, deriv_sweep, vpost_modes, validity
Eigenworms on the body / video: mode_regions, region_r2, mode_postures, mode_overlay, mode_change_frames, movement_frames
Movement:   move_trace, move_dist
Relations:  overview, lagged, binned, triggered, excursion_pmove
A-P:        kymo, xcorr_map, xcorr_curves, peak_profile, map_compare
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.style import STATE_COLORS_BY_NAME, savefig
from ..global1d.figures import apply_style  # noqa: F401  (re-exported for the notebook)
from . import posture as P
from .data import FEATURE_LABELS, align

UM = 1000.0
C_VPOST = '#01665e'      # teal
C_PMOVE = '#b35806'      # burnt orange
C_CURV = '#762a83'       # purple
C_SPEED = '#2166ac'      # blue
C_S = '#1b7837'          # sensor green
MODE_COLORS = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d', '#666666']


def _save(fig, name, cfg, d=None):
    if cfg.style.save:
        savefig(fig, f'{d.name}_{name}' if d is not None else name, 'kinematics', formats=tuple(cfg.style.formats))
    return fig


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _states(ax, D, col='state'):
    t = D['t'].to_numpy(float)
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        ax.fill_between(t, 0, 1, where=(D[col] == k).to_numpy(), color=STATE_COLORS_BY_NAME[name], lw=0,
                        step='mid', label=name)
    ax.set_yticks([])
    ax.set_ylim(0, 1)


def _moving_raster(ax, D, col, color, label):
    t = D['t'].to_numpy(float)
    ax.fill_between(t, 0, 1, where=(D[col] == 1).to_numpy(), color=color, lw=0, step='mid', label=label)
    ax.set_yticks([])
    ax.set_ylim(0, 1)


def frame_state(kin, d) -> np.ndarray:
    """(N,) velocity state of the volume each 20 Hz frame falls in (NaN outside the loaded window)."""
    j = align(pd.DataFrame(dict(t=kin.t)), d.D[['t']], d.dt)
    st = d.D['state'].to_numpy(float)
    return np.where(j >= 0, st[np.clip(j, 0, None)], np.nan)


# ----------------------------------------------------------------------------- §1 basis
def basis_modes(basis: dict, cfg, own: dict | None = None, n_show: int = 6):
    """Mode shapes e_i(s) along the body and the cumulative variance explained."""
    plt = _plt()
    C = basis['components']
    n_show = min(n_show, len(C))
    s = _s_um(basis, cfg.kin)
    fig, ax = plt.subplots(1, 3, figsize=(cfg.style.width, 3.4), gridspec_kw={'width_ratios': [2, 2, 1.4]})
    for i in range(n_show):
        a = ax[0] if i < cfg.kin.n_modes else ax[1]
        a.plot(s, C[i], color=MODE_COLORS[i % 8], lw=2, label=f'e{i + 1} ({basis["evr"][i]:.0%})')
    for a, title in ((ax[0], f'modes used in v_posture (n_modes = {cfg.kin.n_modes})'), (ax[1], 'further modes')):
        a.axhline(0, color='0.7', lw=0.8)
        a.set_xlabel('µm from the nose')
        a.set_ylabel('mode weight (unit vector)')
        a.set_title(title)
        if a.lines[1:]:
            a.legend(fontsize=8, ncol=2)
    ev = basis.get('evr_all', basis['evr'])
    k = np.arange(1, min(10, len(ev)) + 1)
    ax[2].plot(k, np.cumsum(ev)[:k.size], 'o-', color='k', label=f'{basis.get("kind", "pooled")} basis')
    if own is not None and own.get('evr') is not None and len(own['evr']):
        ax[2].plot(np.arange(1, len(own['evr']) + 1), np.cumsum(own['evr']), 's--', color='0.5',
                   label="this worm's own PCA")
    ax[2].axvline(cfg.kin.n_modes, color=C_VPOST, ls=':', label='n_modes')
    ax[2].set_xlabel('number of modes')
    ax[2].set_ylabel('cumulative variance explained')
    ax[2].set_ylim(0, 1)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, 'basis_modes', cfg)


def basis_compare(cmp: dict, cfg, name: str = ''):
    """|cos| between pooled modes (rows) and this worm's own PCA modes (columns)."""
    plt = _plt()
    M = cmp['cos']
    fig, ax = plt.subplots(figsize=(4 + 0.4 * M.shape[1], 3 + 0.3 * M.shape[0]))
    im = ax.imshow(M, vmin=0, vmax=1, cmap='Greys')
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', color='w' if v > 0.6 else 'k', fontsize=8)
    ax.set_xticks(range(M.shape[1]), [f'own {j + 1}' for j in range(M.shape[1])])
    ax.set_yticks(range(M.shape[0]), [f'pooled {i + 1}' for i in range(M.shape[0])])
    fig.colorbar(im, ax=ax, label='|cos| (1 = same shape)')
    ax.set_title(f'{name}: pooled vs own eigenworms\nprincipal angles '
                 + ', '.join(f'{a:.0f}°' for a in cmp['angles_deg']), fontsize=9)
    fig.tight_layout()
    return _save(fig, 'basis_compare', cfg)


def reconstruction(kin, cfg, d=None, max_modes: int = 8, n_sample: int = 3000, seed: int = 0):
    """How much of each frame's angle profile the first n modes reproduce (R² per frame)."""
    plt = _plt()
    rng = np.random.default_rng(seed)
    C, mu = kin.basis['components'], kin.basis['mean']
    idx = np.flatnonzero(kin.valid)
    idx = rng.choice(idx, min(n_sample, idx.size), replace=False)
    ns = np.arange(1, min(max_modes, len(C)) + 1)
    R = [P.reconstruction_r2(kin.angles[idx], C, mu, n) for n in ns]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.boxplot([r[np.isfinite(r)] for r in R], positions=ns, showfliers=False)
    ax.axvline(cfg.kin.n_modes, color=C_VPOST, ls=':', label='n_modes')
    ax.set_xlabel('modes used')
    ax.set_ylabel('R² per frame\n(angle variance reproduced)')
    ax.set_ylim(min(0, np.nanpercentile(R[0], 5)), 1)
    ax.set_title(f'{kin.name}: reconstruction with the {kin.basis["kind"]} basis ({idx.size} frames)')
    ax.legend()
    fig.tight_layout()
    return _save(fig, 'reconstruction', cfg, d)


# ----------------------------------------------------------------------------- §2 posture velocity
def toy_trace(fs: float = 20.0, dur: float = 40.0, noise: float = 0.05, seed: int = 0) -> dict:
    """Synthetic eigenworm amplitudes: still (jitter only) for 0-15 s, a travelling body wave (alpha1, alpha2 in
    quadrature, 0.5 Hz, amplitude 4 rad) for 15-30 s, still again."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / fs)
    on = ((t >= 15) & (t < 30)).astype(float)
    env = np.convolve(on, np.hanning(int(fs)) / np.hanning(int(fs)).sum(), mode='same')
    w = 2 * np.pi * 0.5
    a_true = np.column_stack([4 * env * np.cos(w * t) + 1.0, 4 * env * np.sin(w * t) - 0.5])
    da_true = np.gradient(a_true, 1 / fs, axis=0)
    a = a_true + noise * rng.standard_normal(a_true.shape)
    return dict(t=t, fs=fs, a=a, a_true=a_true, v_true=np.sqrt((da_true ** 2).sum(1)))


def toy_vposture(cfg, window_s: float | None = None):
    """Didactic: v_posture of a worm that is still (but bent), then undulates, then is still; plain central
    difference vs Savitzky-Golay derivative of jittery eigenworm amplitudes."""
    plt = _plt()
    T = toy_trace()
    w = window_s or cfg.kin.sg_window_s
    ok = np.ones(len(T['t']), bool)
    v_grad = P.v_posture(P.derivative(T['a'], ok, T['fs'], 'gradient'), 2)
    v_sg = P.v_posture(P.derivative(T['a'], ok, T['fs'], 'savgol', w, cfg.kin.sg_order), 2)
    fig, ax = plt.subplots(3, 1, figsize=(cfg.style.width * 0.8, 6.5), sharex=True)
    for i in range(2):
        ax[0].plot(T['t'], T['a'][:, i], color=MODE_COLORS[i], lw=0.8, label=f'α{i + 1} (measured, with jitter)')
        ax[0].plot(T['t'], T['a_true'][:, i], color=MODE_COLORS[i], lw=2, alpha=0.4)
    ax[0].set_ylabel('α (rad)')
    ax[0].legend(fontsize=8, loc='upper left')
    ax[0].set_title('toy worm: still but bent (α ≠ 0), undulating 15-30 s, still again')
    ax[1].plot(T['t'], v_grad, color='0.6', lw=0.8, label='central difference (frame to frame)')
    ax[1].plot(T['t'], v_sg, color=C_VPOST, lw=1.5, label=f'Savitzky-Golay, {w:g} s window')
    ax[1].plot(T['t'], T['v_true'], 'k--', lw=1, label='truth')
    ax[1].set_ylabel('v_posture (rad/s)')
    ax[1].legend(fontsize=8, loc='upper left')
    still = (T['t'] < 14) | (T['t'] > 31)
    ax[2].bar(['central diff.', f'SG {w:g} s'], [np.median(v_grad[still]), np.median(v_sg[still])],
              color=['0.6', C_VPOST])
    ax[2].set_ylabel('median v_posture\nwhile still (rad/s)')
    ax[2].set_title('noise floor: what jitter alone reports (lower = better)', fontsize=9)
    ax[2].set_xlabel('')
    fig.tight_layout()
    return _save(fig, 'toy_vposture', cfg)


def alpha_zoom(kin, d, cfg, t0: float | None = None, dur: float = 30.0):
    """20 Hz close-up: alpha_i, d alpha_i/dt, v_posture (with its volume average) and frame validity."""
    plt = _plt()
    n = cfg.kin.n_modes
    if t0 is None:
        t0 = float(d.t[0] + 0.25 * (d.t[-1] - d.t[0]))
    m = kin.window(t0, t0 + dur)
    t = kin.t[m]
    fig, ax = plt.subplots(4, 1, figsize=(cfg.style.width, 8), sharex=True,
                           gridspec_kw={'height_ratios': [2, 2, 2, 0.4]})
    for i in range(n):
        if kin.alpha_raw is not None:
            ax[0].plot(t, kin.alpha_raw[m, i], color='0.75', lw=0.6)
        ax[0].plot(t, kin.alpha[m, i], color=MODE_COLORS[i], lw=1, label=f'α{i + 1}')
        ax[1].plot(t, kin.dalpha[m, i], color=MODE_COLORS[i], lw=1, label=f'dα{i + 1}/dt')
    ax[0].set_ylabel('eigenworm amplitude\nα (rad; grey = before despiking)')
    ax[1].set_ylabel('dα/dt (rad/s)')
    ax[0].legend(fontsize=8, ncol=n, loc='upper right')
    ax[2].plot(t, kin.v_post[m], color=C_VPOST, lw=1, label='v_posture, 20 Hz')
    Dm = d.D[(d.D.t >= t0) & (d.D.t <= t0 + dur)]
    ax[2].step(Dm.t, Dm.v_post, where='mid', color='k', lw=1.5, label='volume mean (used downstream)')
    ax[2].set_ylabel('v_posture (rad/s)')
    ax[2].legend(fontsize=8, loc='upper right')
    ax[3].fill_between(t, 0, 1, where=~kin.valid[m], color='r', step='mid', lw=0, label='no centreline')
    ax[3].set_yticks([])
    ax[3].set_xlabel('time from encounter (s)')
    ax[3].legend(fontsize=7, loc='upper right')
    ax[0].set_title(f'{kin.name}: {dur:g} s at 20 Hz ({kin.basis["kind"]} basis, derivative {cfg.kin.deriv}'
                    + (f' {cfg.kin.sg_window_s:g} s' if cfg.kin.deriv == 'savgol' else '') + ')')
    fig.tight_layout()
    return _save(fig, 'alpha_zoom', cfg, d)


def vpost_trace(kin, d, cfg):
    """Whole window: v_posture (20 Hz and volume mean), |kappa|, NIR speed, velocity states."""
    plt = _plt()
    D = d.D
    m = kin.window(d.t[0], d.t[-1])
    fig, ax = plt.subplots(4, 1, figsize=(cfg.style.width, cfg.style.row_h * 3.6), sharex=True,
                           gridspec_kw={'height_ratios': [2, 1.3, 1.3, 0.35]})
    ax[0].plot(kin.t[m], kin.v_post[m], color='0.75', lw=0.4, label='20 Hz')
    ax[0].plot(D.t, D.v_post, color=C_VPOST, lw=1, label='volume mean')
    ax[0].set_ylabel('v_posture\n(rad/s)')
    ax[0].set_ylim(0, np.nanpercentile(kin.v_post[m], 99.5))
    ax[0].legend(fontsize=8, loc='upper right')
    ax[1].plot(D.t, D.curv, color=C_CURV, lw=1)
    ax[1].set_ylabel('|κ|\n(rad/mm)')
    ax[2].plot(D.t, D.k_speed * UM, color=C_SPEED, lw=1, label='NIR speed (volume mean)')
    ax[2].set_ylabel('speed\n(µm/s)')
    _states(ax[3], D)
    ax[3].legend(fontsize=7, ncol=3, loc='upper right', bbox_to_anchor=(1, 3.2))
    ax[3].set_xlabel('time from encounter (s)')
    ax[0].set_title(f'{d.name}: posture velocity over the window (states: |vel_lp| > {d.cfg.prep.v_thresh} mm/s)')
    fig.tight_layout()
    return _save(fig, 'vpost_trace', cfg, d)


def deriv_table(kin, d, windows=(0.25, 0.5, 1.0, 2.0)) -> pd.DataFrame:
    """For the plain gradient and each Savitzky-Golay window: median v_posture while paused (noise floor), while
    moving, their ratio (contrast), and the correlation of the volume mean with the default setting."""
    st = frame_state(kin, d)
    kc = d.cfg.kin
    rows = []
    ref = None
    for meth, w in [('gradient', np.nan)] + [('savgol', w) for w in windows]:
        da = P.derivative(kin.alpha, kin.valid, kin.fs, meth, w if meth == 'savgol' else 0.5, kc.sg_order, kc.max_gap_s)
        v = P.v_posture(da, kc.n_modes)
        vv = P.to_volumes(v, kin.vol, kin.T)[0]
        if meth == kc.deriv and (meth == 'gradient' or np.isclose(w, kc.sg_window_s)):
            ref = vv
        still = st == 0
        mov = (st == 1) | (st == -1)
        rows.append(dict(method=meth, window_s=w, still_median=np.nanmedian(v[still]),
                         moving_median=np.nanmedian(v[mov]), _vv=vv))
    out = pd.DataFrame(rows)
    out['contrast'] = out.moving_median / out.still_median
    if ref is not None:
        out['r_with_default'] = [np.corrcoef(*[a[np.isfinite(a) & np.isfinite(ref)] for a in (vv, ref)])[0, 1]
                                 for vv in out._vv]
    return out.drop(columns='_vv')


def deriv_sweep(tab: pd.DataFrame, cfg, d=None):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    lab = [('grad.' if m == 'gradient' else f'SG {w:g} s') for m, w in zip(tab.method, tab.window_s)]
    x = np.arange(len(tab))
    ax[0].plot(x, tab.still_median, 'o-', color=STATE_COLORS_BY_NAME['pause'], label='paused frames')
    ax[0].plot(x, tab.moving_median, 'o-', color=C_VPOST, label='moving frames')
    ax[0].set_yscale('log')
    ax[0].set_ylabel('median v_posture (rad/s)')
    ax[0].legend(fontsize=8)
    ax[1].plot(x, tab.contrast, 'o-', color='k')
    ax[1].set_ylabel('moving / paused\n(contrast)')
    for a in ax:
        a.set_xticks(x, lab, rotation=30)
    ax[0].set_title('derivative setting: noise floor vs signal', fontsize=9)
    fig.tight_layout()
    return _save(fig, 'deriv_sweep', cfg, d)


def vpost_modes(kin, d, cfg, max_modes: int | None = None):
    """v_posture with 1, 2, ... modes: how much do the higher modes add?"""
    plt = _plt()
    K = max_modes or kin.alpha.shape[1]
    V = np.column_stack([P.to_volumes(P.v_posture(kin.dalpha, n), kin.vol, kin.T)[0] for n in range(1, K + 1)])
    ref = V[:, cfg.kin.n_modes - 1]
    r = [np.corrcoef(*[a[np.isfinite(a) & np.isfinite(ref)] for a in (V[:, k], ref)])[0, 1] for k in range(K)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        share = [np.nanmedian(V[:, k] / V[:, K - 1]) for k in range(K)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot(range(1, K + 1), r, 'o-', color=C_VPOST)
    ax[0].set_ylabel(f'r with v_posture (n = {cfg.kin.n_modes})')
    ax[1].plot(range(1, K + 1), share, 'o-', color='k')
    ax[1].set_ylabel(f'median v_posture(n) / v_posture({K})')
    for a in ax:
        a.set_xlabel('modes included (n)')
        a.axvline(cfg.kin.n_modes, color=C_VPOST, ls=':')
    fig.suptitle(f'{kin.name}: sensitivity of v_posture to n_modes (volume means)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'vpost_modes', cfg, d)


def validity(kin, d, cfg):
    """Where the NIR data are missing: centreline, locomotion, and the per-volume valid fraction."""
    plt = _plt()
    m = kin.window(d.t[0], d.t[-1])
    fig, ax = plt.subplots(3, 1, figsize=(cfg.style.width, 2.8), sharex=True, gridspec_kw={'height_ratios': [1, 1, 2]})
    ax[0].fill_between(kin.t[m], 0, 1, where=~kin.valid[m], color='r', step='mid', lw=0)
    ax[0].set_ylabel('no\ncentreline', rotation=0, ha='right', va='center', fontsize=8)
    ax[1].fill_between(kin.t[m], 0, 1, where=~kin.loco_valid[m], color='orange', step='mid', lw=0)
    ax[1].set_ylabel('no\nlocomotion', rotation=0, ha='right', va='center', fontsize=8)
    for a in ax[:2]:
        a.set_yticks([])
    ax[2].plot(d.D.t, d.D.kin_frac, color='k', lw=1)
    ax[2].axhline(cfg.kin.min_valid_frac, color='r', ls=':', lw=1, label='min_valid_frac')
    ax[2].set_ylabel('valid fraction\nper volume')
    ax[2].set_ylim(-0.05, 1.05)
    ax[2].set_xlabel('time from encounter (s)')
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, 'validity', cfg, d)


# ----------------------------------------------------------------------------- §3 movement probability
C_PHEAD = '#c51b7d'      # magenta
REGION_COLORS = {'head': '#fde0ef', 'neck': '#e6f5d0', 'mid-body': '#f7f7f7', 'posterior': '#deebf7'}
REGION_LINE = {'head': C_PHEAD, 'neck': '#4d9221', 'mid-body': 'y', 'posterior': '#2166ac'}


def regions(kc, arc: float | None = None) -> dict:
    """Body regions in µm from the nose: head = kc.head_um (nose to ~grinder), neck = as long again, then the
    analysed stretch split at 72 % into mid-body and posterior."""
    h = kc.head_um[1]
    arc = arc or kc.arc_um or 800.0
    return {'head': (0.0, h), 'neck': (h, 2 * h), 'mid-body': (2 * h, 0.72 * arc), 'posterior': (0.72 * arc, arc)}


# ----------------------------------------------------------------------------- §1 eigenworms on the body and video
def _s_um(basis, kc):
    C = basis['components']
    if 's_um' in basis:
        return np.asarray(basis['s_um'], float)
    arc = kc.arc_um or 800.0
    return (np.arange(C.shape[1]) + 0.5) * arc / C.shape[1]


def mode_regions(basis: dict, cfg, n_show: int = 8):
    """Left: each mode's weight e_i(s) along the body (µm from the nose) with the body regions shaded. Right: the
    share of each mode's weight (sum of e_i(s)^2, which is 1 per mode) that falls in each region."""
    plt = _plt()
    C = basis['components'][:n_show]
    s = _s_um(basis, cfg.kin)
    R = regions(cfg.kin, s[-1] + (s[1] - s[0]) / 2)
    share = np.array([[np.sum(c[(s >= a) & (s < b)] ** 2) for a, b in R.values()] for c in C])
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width, 3.8), gridspec_kw={'width_ratios': [2.2, 1]})
    for r, (a, b) in R.items():
        ax[0].axvspan(a, b, color=REGION_COLORS[r], zorder=0)
        ax[0].text((a + b) / 2, 1.0, r, transform=ax[0].get_xaxis_transform(), ha='center', va='bottom', fontsize=8)
    for i in range(min(cfg.kin.n_modes, len(C))):
        ax[0].plot(s, C[i], color=MODE_COLORS[i], lw=2, label=f'e{i + 1}')
    ax[0].axhline(0, color='0.6', lw=0.8)
    ax[0].set_xlabel('µm from the nose')
    ax[0].set_ylabel('mode weight e_i(s)')
    ax[0].legend(fontsize=8, ncol=4)
    im = ax[1].imshow(share, cmap='Greys', vmin=0, vmax=max(0.6, share.max()), aspect='auto')
    for (i, j), v in np.ndenumerate(share):
        ax[1].text(j, i, f'{v:.0%}', ha='center', va='center', fontsize=8, color='w' if v > 0.4 else 'k')
    ax[1].set_xticks(range(len(R)), list(R), rotation=30)
    ax[1].set_yticks(range(len(C)), [f'e{i + 1}' + (' ✓' if i < cfg.kin.n_modes else '') for i in range(len(C))])
    L = s[-1] + (s[1] - s[0]) / 2
    ax[1].set_title('share of each mode in each region\n(uniform = ' + ', '.join(
        f'{(b - a) / L:.0%}' for a, b in R.values()) + ')', fontsize=9)
    fig.colorbar(im, ax=ax[1], fraction=0.05)
    fig.tight_layout()
    return _save(fig, 'mode_regions', cfg)


def region_r2(kin, cfg, d=None, max_modes: int = 8, n_sample: int = 4000, seed: int = 0):
    """How much of the bending at each body position the first n modes reproduce (variance across frames).
    Head bends that the modes miss do not reach v_posture / P(move)."""
    plt = _plt()
    rng = np.random.default_rng(seed)
    C, mu = kin.basis['components'], kin.basis['mean']
    idx = np.flatnonzero(kin.valid)
    idx = rng.choice(idx, min(n_sample, idx.size), replace=False)
    A = kin.angles[idx] - mu[None]
    A = A - A.mean(0)
    ns = np.arange(1, min(max_modes, len(C)) + 1)
    R = np.array([1 - ((A - (A @ C[:k].T) @ C[:k]) ** 2).sum(0) / (A ** 2).sum(0) for k in ns])
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width, 3.6), gridspec_kw={'width_ratios': [2, 1]})
    s = kin.s_um
    ext = s[-1] + (s[1] - s[0]) / 2
    im = ax[0].imshow(R, aspect='auto', cmap='viridis', vmin=0, vmax=1, origin='lower',
                      extent=(0, ext, ns[0] - 0.5, ns[-1] + 0.5))
    ax[0].axhline(cfg.kin.n_modes, color='w', ls=':', lw=1)
    ax[0].set_xlabel('µm from the nose')
    ax[0].set_ylabel('modes used')
    fig.colorbar(im, ax=ax[0], label='R² of the bending\nat that position')
    for r, (a, b) in regions(cfg.kin, ext).items():
        m = (s >= a) & (s < b)
        ax[1].plot(ns, R[:, m].mean(1), 'o-', label=r, color='k' if r == 'mid-body' else REGION_LINE[r])
    ax[1].axvline(cfg.kin.n_modes, color='0.5', ls=':')
    ax[1].set_xlabel('modes used')
    ax[1].set_ylabel('mean R² in region')
    ax[1].set_ylim(0, 1)
    ax[1].legend(fontsize=8)
    ax[0].set_title(f'{kin.name}: bending captured along the body ({kin.basis["kind"]} basis)', fontsize=9)
    fig.tight_layout()
    return _save(fig, 'region_r2', cfg, d)


def _xy(theta, length):
    """Centreline (x, y) from tangent angles (nose at the origin)."""
    ds = length / len(theta)
    return np.r_[0, np.cumsum(np.cos(theta)) * ds], np.r_[0, np.cumsum(np.sin(theta)) * ds]


def mode_postures(kin, cfg, d=None, n_sd=(-2, -1, 0, 1, 2)):
    """What each mode does to the body: mean shape + a·SD(alpha_i)·e_i for a in n_sd, drawn as centrelines
    (dot = nose). Everything else held at the mean."""
    plt = _plt()
    from matplotlib import cm
    C, mu = kin.basis['components'], kin.basis['mean']
    L = float(cfg.kin.arc_um or np.nanmedian(kin.length_um))
    n = cfg.kin.n_modes
    sd = np.nanstd(kin.alpha[kin.valid], 0)
    cols = cm.coolwarm(np.linspace(0, 1, len(n_sd)))
    fig, ax = plt.subplots(1, n, figsize=(cfg.style.width, 3.4))
    for i in range(n):
        a = ax[i]
        for c, k in zip(cols, n_sd):
            x, y = _xy(mu + k * sd[i] * C[i], L)
            a.plot(x, y, color=c, lw=2, label=f'{k:+d} SD' if i == 0 else None)
            a.plot(x[0], y[0], 'o', color=c, ms=4)
        a.set_aspect('equal')
        a.set_title(f'e{i + 1}: α{i + 1} = mean ± {sd[i]:.2f} rad/SD', fontsize=9)
        a.set_xlabel('µm')
    ax[0].legend(fontsize=7, loc='best')
    fig.suptitle(f'{kin.name}: body shapes along each eigenworm, first {L:.0f} µm (nose = dot)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'mode_postures', cfg, d)


def _crop(img, pts, margin=40):
    r0 = int(max(0, np.nanmin(pts[..., 0]) - margin))
    r1 = int(min(img.shape[0], np.nanmax(pts[..., 0]) + margin))
    c0 = int(max(0, np.nanmin(pts[..., 1]) - margin))
    c1 = int(min(img.shape[1], np.nanmax(pts[..., 1]) + margin))
    return img[r0:r1, c0:c1], (r0, c0)


def pick_frame(kin, d, t: float | None = None) -> int:
    """A valid 20 Hz frame inside the loaded window (nearest to t; default the middle of the window)."""
    t = float(np.median(d.t)) if t is None else t
    ok = kin.valid & (kin.t >= d.t[0]) & (kin.t <= d.t[-1])
    if kin.splines is not None:
        ok &= np.isfinite(kin.splines).all((1, 2))
    cand = np.flatnonzero(ok)
    return int(cand[np.argmin(np.abs(kin.t[cand] - t))])


def mode_overlay(kin, d, cfg, k: int | None = None):
    """A real NIR frame with its centreline coloured by each mode's weight e_i(s) (red +, blue −): where on the
    body each mode acts. First panel: the frame with the body regions."""
    plt = _plt()
    k = pick_frame(kin, d) if k is None else k
    img = kin.images([k])[0]
    spl = kin.splines[k]
    crop, (r0, c0) = _crop(img, spl)
    C = kin.basis['components']
    n = cfg.kin.n_modes
    j = kin.arc_index(k)
    pos = np.arange(len(spl)) * kin.length_um[k] / (len(spl) - 1)
    asp = crop.shape[0] / crop.shape[1]
    fig, ax = plt.subplots(1, n + 1, figsize=(cfg.style.width, cfg.style.width / (n + 1) * asp + 1.0),
                           layout='constrained')
    ax[0].imshow(crop, cmap='gray')
    for r, (a, b) in regions(cfg.kin).items():
        m = (pos >= a) & (pos <= b)
        ax[0].plot(spl[m, 1] - c0, spl[m, 0] - r0, lw=3, label=r, color=REGION_LINE[r])
    ax[0].plot(spl[0, 1] - c0, spl[0, 0] - r0, 'wo', ms=5)
    ax[0].legend(fontsize=6, loc='lower right')
    ax[0].set_title(f'frame t = {kin.t[k]:.1f} s', fontsize=9)
    v = np.abs(C[:n]).max()
    inside = j >= 0
    for i in range(n):
        a = ax[i + 1]
        a.imshow(crop, cmap='gray')
        a.plot(spl[~inside, 1] - c0, spl[~inside, 0] - r0, color='0.6', lw=1)
        sc = a.scatter(spl[inside, 1] - c0, spl[inside, 0] - r0, c=C[i][j[inside]], cmap='RdBu_r', vmin=-v, vmax=v,
                       s=10)
        a.plot(spl[0, 1] - c0, spl[0, 0] - r0, 'wo', ms=5)
        a.set_title(f'e{i + 1} weight (α{i + 1} = {kin.alpha[k, i]:+.2f} rad)', fontsize=9)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.colorbar(sc, ax=list(ax), fraction=0.015, label='e_i(s)')
    fig.suptitle(f'{kin.name}: the eigenworms on a real frame (white dot = nose; grey = beyond the analysed '
                 f'{cfg.kin.arc_um:g} µm)', fontsize=10)
    return _save(fig, 'mode_overlay', cfg, d)


def biggest_change(kin, d, i: int, span_s: float = 1.0) -> int:
    """Start frame of the span_s window inside the loaded window where alpha_i changes most: the 5-frame median at
    the end minus the one at the start, every frame of the window (and 3 on each side) valid, so a sustained shape
    change is picked, not a one-frame tracking glitch."""
    from scipy.ndimage import median_filter
    m = int(round(span_s * kin.fs))
    ok = kin.valid & (kin.t >= d.t[0]) & (kin.t <= d.t[-1])
    if kin.splines is not None:
        ok &= np.isfinite(kin.splines).all((1, 2))
    a = median_filter(np.nan_to_num(kin.alpha[:, i]), size=5, mode='nearest')
    c = np.r_[0, np.cumsum(~ok)]
    j = np.arange(3, len(a) - m - 3)
    full = (c[j + m + 4] - c[j - 3]) == 0                  # frames j-3 .. j+m+3 all valid
    ch = np.full(len(a), -np.inf)
    ch[j[full]] = np.abs(a[j[full] + m] - a[j[full]])
    return int(np.argmax(ch))


def mode_change_frames(kin, d, cfg, modes=None, n_frames: int = 5, span_s: float = 1.0):
    """For each mode: the moment its amplitude alpha_i changes most within span_s, as video frames. Each panel
    shows the frame, its centreline coloured by e_i(s), and the first frame's centreline (dashed) for comparison;
    the last column is alpha_i over time with the frames marked."""
    plt = _plt()
    modes = list(range(cfg.kin.n_modes)) if modes is None else list(modes)
    C = kin.basis['components']
    v = np.abs(C[:max(modes) + 1]).max()
    picks = {i: biggest_change(kin, d, i, span_s) for i in modes}
    m_ = int(round(span_s * kin.fs))
    asp = np.median([np.ptp(kin.splines[k:k + m_ + 1, :, 0]) + 80 for k in picks.values()]) / \
        np.median([np.ptp(kin.splines[k:k + m_ + 1, :, 1]) + 80 for k in picks.values()])
    row_h = max(1.6, cfg.style.width / (n_frames + 1.6) * asp + 0.6)
    fig, ax = plt.subplots(len(modes), n_frames + 1, figsize=(cfg.style.width, row_h * len(modes)), squeeze=False,
                           gridspec_kw={'width_ratios': [1] * n_frames + [1.6]})
    for row, i in enumerate(modes):
        k0 = picks[i]
        ks = np.linspace(k0, k0 + int(round(span_s * kin.fs)), n_frames).round().astype(int)
        imgs = kin.images(ks)
        allpts = kin.splines[ks]
        for col, (k, img) in enumerate(zip(ks, imgs)):
            a = ax[row, col]
            crop, (r0, c0) = _crop(img, allpts)
            a.imshow(crop, cmap='gray')
            s0 = kin.splines[ks[0]]
            a.plot(s0[:, 1] - c0, s0[:, 0] - r0, '--', color='w', lw=0.8, alpha=0.7)
            spl = kin.splines[k]
            w = kin.arc_index(k)
            ins = w >= 0
            a.plot(spl[~ins, 1] - c0, spl[~ins, 0] - r0, color='0.6', lw=0.8)
            a.scatter(spl[ins, 1] - c0, spl[ins, 0] - r0, c=C[i][w[ins]], cmap='RdBu_r', vmin=-v, vmax=v, s=6)
            a.plot(spl[0, 1] - c0, spl[0, 0] - r0, 'wo', ms=4)
            a.set_title(f'{kin.t[k] - kin.t[ks[0]]:.2f} s · α{i + 1} {kin.alpha[k, i]:+.2f}', fontsize=8)
            a.set_xticks([])
            a.set_yticks([])
        a = ax[row, -1]
        w = kin.window(kin.t[k0] - 3, kin.t[k0] + span_s + 3)
        a.plot(kin.t[w] - kin.t[k0], kin.alpha[w, i], color=MODE_COLORS[i], lw=1)
        a.plot(kin.t[ks] - kin.t[k0], kin.alpha[ks, i], 'ko', ms=4)
        a.set_ylabel(f'α{i + 1} (rad)')
        a.set_xlabel('s from first frame')
        ax[row, 0].set_ylabel(f'mode {i + 1}', fontsize=10)
    fig.suptitle(f'{kin.name}: the largest {span_s:g} s change of each eigenworm amplitude, in the video '
                 '(colour = mode weight; dashed = first frame)', fontsize=10)
    fig.tight_layout()
    return _save(fig, 'mode_change_frames', cfg, d)


def movement_frames(kin, d, cfg, col: str = 'p_move', pcts=(5, 50, 95), trail_s: float = 0.5, cmap='turbo'):
    """Video check of a 0-1 movement metric: at its low / median / high moments, the frame with the centrelines of
    the surrounding trail_s overlaid (colour = time). Still worm: the lines sit on top of each other; moving: they
    fan out. For P(move_head) the view is cropped to the head."""
    plt = _plt()
    from matplotlib import cm
    D = d.D
    p = D[col].to_numpy(float)
    head = col == 'p_head'
    fig, ax = plt.subplots(1, len(pcts), figsize=(cfg.style.width * (0.7 if head else 1), 3.8))
    half = int(round(trail_s * kin.fs / 2))
    for a, q in zip(ax, pcts):
        target = np.nanpercentile(p, q)
        order = np.argsort(np.abs(np.nan_to_num(p, nan=9) - target))
        for j in order[:50]:
            k = pick_frame(kin, d, D.t.iloc[j])
            ks = np.arange(k - half, k + half + 1)
            if ks[0] >= 0 and ks[-1] < len(kin.t) and kin.valid[ks].all() and np.isfinite(kin.splines[ks]).all():
                break
        img = kin.images([k])[0]
        pts = kin.splines[ks]
        npts = pts.shape[1]
        if head:
            pos = np.arange(npts) * float(np.nanmedian(kin.length_um[ks])) / (npts - 1)
            sub = pts[:, pos <= 1.3 * cfg.kin.head_um[1]]
        else:
            sub = pts
        crop, (r0, c0) = _crop(img, sub, margin=25 if head else 40)
        a.imshow(crop, cmap='gray')
        cmap = plt.get_cmap(cmap)
        cols = cmap(np.linspace(0, 1, len(ks)))
        # cols = cm.coolwarm(np.linspace(0, 1, len(ks)))
        for c, s_ in zip(cols, sub):
            a.plot(s_[:, 1] - c0, s_[:, 0] - r0, color=c, lw=1)
        a.plot(sub[half, 0, 1] - c0, sub[half, 0, 0] - r0, 'wo', ms=4)
        a.set_title(f'{q}th pct: {D.loc[D.index[j], col]:.2f} ({kin.t[k]:.0f} s)', fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    lab = 'P(move_head)' if head else 'P(move)'
    fig.suptitle(f'{kin.name}: {lab} in the video, centrelines over {trail_s:g} s (purple → yellow = time)',
                 fontsize=10)
    fig.tight_layout()
    return _save(fig, f'frames_{col}', cfg, d)


# ----------------------------------------------------------------------------- §3 P(move), P(move_head)
def move_trace(d, cfg):
    """Velocity, speed, P(move) with its source (v_posture), P(move_head) with its source, velocity states."""
    plt = _plt()
    D, mv = d.D, d.extra['move']
    fig, ax = plt.subplots(5, 1, figsize=(cfg.style.width, cfg.style.row_h * 4.2), sharex=True,
                           gridspec_kw={'height_ratios': [1.1, 1, 1.4, 1.4, 0.3]})
    ax[0].plot(D.t, D.velocity * UM, color='0.7', lw=0.5)
    ax[0].plot(D.t, D.vel_lp * UM, color='k', lw=1)
    ax[0].axhline(0, color='0.5', lw=0.5)
    ax[0].set_ylabel('velocity\n(µm/s)')
    ax[1].plot(D.t, D.k_speed * UM, color=C_SPEED, lw=1)
    ax[1].set_ylabel('NIR speed\n(µm/s)')
    for i, (col, c) in ((2, ('p_move', C_PMOVE)), (3, ('p_head', C_PHEAD))):
        r = mv[col]
        b = ax[i].twinx()
        b.plot(D.t, D[r['source']], color='0.75', lw=0.6)
        b.set_ylabel(r['unit'], fontsize=7, color='0.5')
        b.axhline(r['lo_raw'], color='0.6', ls=':', lw=0.8)
        b.axhline(r['hi_raw'], color='0.6', ls=':', lw=0.8)
        ax[i].plot(D.t, D[col], color=c, lw=1.3)
        ax[i].set_zorder(b.get_zorder() + 1)
        ax[i].patch.set_visible(False)
        ax[i].set_ylim(-0.03, 1.03)
        ax[i].set_ylabel(r['label'])
    _states(ax[4], D)
    ax[4].set_ylabel('velocity\nstate', rotation=0, ha='right', va='center', fontsize=8)
    ax[4].legend(fontsize=7, ncol=3, loc='upper left', bbox_to_anchor=(0, -0.6))
    ax[4].set_xlabel('time from encounter (s)')
    ax[0].set_title(f'{d.name}: P(move) (eigenworm posture velocity) and P(move_head) (head shape), 0-1; grey = '
                    'the raw source, dotted = where 0 and 1 sit')
    fig.tight_layout()
    return _save(fig, 'move_trace', cfg, d)


def move_dist(d, cfg):
    """P(move) and P(move_head) per velocity state, their joint distribution, and how all movement measures agree."""
    plt = _plt()
    from .movement import agreement
    D = d.D
    fig, ax = plt.subplots(1, 3, figsize=(cfg.style.width, 3.8), gridspec_kw={'width_ratios': [1.2, 1, 1.2]})
    bins = np.linspace(0, 1, 21)
    for col, ls in (('p_move', '-'), ('p_head', '--')):
        for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
            x = D.loc[D.state == k, col].dropna()
            if len(x) > 5:
                ax[0].hist(x, bins=bins, density=True, histtype='step', lw=1.6, ls=ls,
                           color=STATE_COLORS_BY_NAME[name], label=f'{col.replace("p_", "P(")}) · {name}'
                           .replace('P(head)', 'P(move_head)'))
    ax[0].set_xlabel('value (solid P(move), dashed P(move_head))')
    ax[0].set_ylabel('density')
    ax[0].legend(fontsize=6)
    for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
        m = D.state == k
        ax[1].scatter(D.p_move[m], D.p_head[m], s=4, color=STATE_COLORS_BY_NAME[name], label=name, alpha=0.6)
    ax[1].set_xlabel('P(move)')
    ax[1].set_ylabel('P(move_head)')
    ax[1].legend(fontsize=7, markerscale=3)
    A = agreement(d)
    im = ax[2].imshow(A.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
    for (i, j), v in np.ndenumerate(A.to_numpy()):
        ax[2].text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7)
    ax[2].set_xticks(range(len(A)), A.columns, rotation=45, ha='right', fontsize=7)
    ax[2].set_yticks(range(len(A)), A.index, fontsize=7)
    ax[2].set_title('Spearman ρ between movement measures', fontsize=9)
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    fig.tight_layout()
    return _save(fig, 'move_dist', cfg, d)


# ----------------------------------------------------------------------------- §4 relations with S
def overview(d, cfg):
    plt = _plt()
    D = d.D
    head = 'p_head' in D
    fig, ax = plt.subplots(5 if head else 4, 1, figsize=(cfg.style.width, cfg.style.row_h * (4.3 if head else 3.6)),
                           sharex=True, gridspec_kw={'height_ratios': [1.6, 1.2, 1.2] + ([1.2] if head else []) + [0.3]})
    ax[0].plot(D.t, D.S, color='0.7', lw=0.6)
    ax[0].plot(D.t, D.S_s, color=C_S, lw=1.4)
    ax[0].set_ylabel(f'S\n[{d.units_label}]', fontsize=8)
    ax[1].plot(D.t, D.v_post, color=C_VPOST, lw=1)
    ax[1].set_ylabel('v_posture\n(rad/s)')
    ax[2].plot(D.t, D.p_move, color=C_PMOVE, lw=1.2)
    ax[2].set_ylim(-0.03, 1.03)
    ax[2].set_ylabel('P(move)')
    if head:
        ax[3].plot(D.t, D.p_head, color=C_PHEAD, lw=1.2)
        ax[3].set_ylim(-0.03, 1.03)
        ax[3].set_ylabel('P(move_head)')
    _states(ax[-1], D)
    ax[-1].set_xlabel('time from encounter (s)')
    ax[-1].legend(fontsize=7, ncol=3, loc='upper left', bbox_to_anchor=(0, -0.6))
    ax[0].set_title(f'{d.name}: global signal and the kinematic metrics')
    fig.tight_layout()
    return _save(fig, 'overview', cfg, d)


def lagged(tabs: list, cfg, d=None):
    """r(tau) panels with the pointwise shift band and the map-wide (max |r|) threshold."""
    plt = _plt()
    from .relate import LABELS
    n = len(tabs)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(min(cfg.style.width, 4.4 * ncol), 3.4 * nrow), sharey=True,
                           squeeze=False)
    for a in ax.flat[n:]:
        a.axis('off')
    ax = ax.flat
    for a, T in zip(ax, tabs):
        a.fill_between(T.lag_s, T.null_lo, T.null_hi, color='0.85', label='shift null 95 %')
        a.plot(T.lag_s, T.r, color='k', lw=1.5)
        for s in (-1, 1):
            a.axhline(s * T.attrs['fwer'], color='r', ls=':', lw=0.8)
        a.axhline(0, color='0.5', lw=0.5)
        a.axvline(0, color='0.5', lw=0.5)
        a.set_xlabel(f'lag τ (s)  [τ > 0: {LABELS.get(T.attrs["y"], T.attrs["y"]).split(" (")[0]} follows]')
        a.set_title(f'{LABELS.get(T.attrs["x"], T.attrs["x"])} vs {LABELS.get(T.attrs["y"], T.attrs["y"])}',
                    fontsize=9)
    ax[0].set_ylabel('r(τ)')
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, 'lagged', cfg, d)


def binned(items: list, cfg, d=None, ylabel: str = 'S'):
    """``items`` = [(relate.binned dict, x label)]: scatter, quantile-bin means +- SEM, kernel smoother, line."""
    plt = _plt()
    n = len(items)
    fig, ax = plt.subplots(1, n, figsize=(min(cfg.style.width, 4.4 * n), 3.6), sharey=True)
    ax = np.atleast_1d(ax)
    for a, (b, xl) in zip(ax, items):
        a.scatter(b['x'], b['y'], s=3, color='0.75', rasterized=True)
        a.errorbar(b['bins']['x'], b['bins']['y'], b['bins']['sem'], fmt='o', color='k', ms=4, label='quantile bins ± SEM')
        a.plot(b['grid'], b['kernel'], color='r', lw=1.5, label='kernel smoother')
        s, c = b['line']
        a.plot(b['grid'], s * b['grid'] + c, 'b--', lw=1, label='line')
        a.set_xlabel(xl)
    ax[0].set_ylabel(ylabel)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, 'binned', cfg, d)


def triggered(trigs: dict, cfg, d=None, ylabel: str = 'S − baseline'):
    """``trigs`` = {title: relate.triggered dict}: single events (thin), mean +- SEM, random-time band."""
    plt = _plt()
    n = len(trigs)
    fig, ax = plt.subplots(1, n, figsize=(min(cfg.style.width, 5 * n), 3.6), sharey=True)
    ax = np.atleast_1d(ax)
    for a, (title, R) in zip(ax, trigs.items()):
        if R['n']:
            for row in R['M']:
                a.plot(R['t'], row, color='0.8', lw=0.5)
            a.fill_between(R['t'], R['null_lo'], R['null_hi'], color='C0', alpha=0.15, label='random times 95 %')
            a.fill_between(R['t'], R['mean'] - R['sem'], R['mean'] + R['sem'], color='k', alpha=0.25)
            a.plot(R['t'], R['mean'], color='k', lw=2, label='mean ± SEM')
        a.axvline(0, color='r', lw=0.8)
        a.axhline(0, color='0.5', lw=0.5)
        a.set_title(f'{title} (n = {R["n"]})', fontsize=9)
        a.set_xlabel('time from transition (s)')
    ax[0].set_ylabel(ylabel)
    for a in ax:
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
            break
    fig.tight_layout()
    return _save(fig, 'triggered', cfg, d)


def excursion_pmove(tab: pd.DataFrame, cfg, d=None, col_label: str = 'P(move)'):
    """Mean P(move) before vs inside every rise / fall of S (paired lines)."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for i, (kind, c) in enumerate((('rise', cfg.style.rise_color), ('fall', cfg.style.fall_color))):
        T = tab[tab.kind == kind]
        for r in T.itertuples():
            ax[0].plot([3 * i, 3 * i + 1], [r.before, r.inside], color=c, alpha=0.4, lw=0.8)
        ax[0].boxplot([T.before.dropna(), T.inside.dropna()], positions=[3 * i, 3 * i + 1], widths=0.5,
                      showfliers=False)
        ax[1].hist(T.change.dropna(), bins=15, alpha=0.5, color=c, label=f'{kind}s (n = {len(T)})')
    ax[0].set_xticks([0, 1, 3, 4], ['before', 'during\nrise', 'before', 'during\nfall'])
    ax[0].set_ylabel(f'mean {col_label}')
    ax[1].axvline(0, color='k', lw=0.8)
    ax[1].set_xlabel(f'{col_label}: during − before')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, 'excursion_pmove', cfg, d)


# ----------------------------------------------------------------------------- §5 A-P cross-correlation
def kymo(d, res: dict, cfg):
    """The kymograph used (positions x time, anterior at the top) above the reference trace."""
    plt = _plt()
    from ..common.signals import lims
    K, x = res['K'], res['x']
    fig, ax = plt.subplots(2, 1, figsize=(cfg.style.width, 5), sharex=True, gridspec_kw={'height_ratios': [2.2, 1]},
                           layout='constrained')
    vmin, vmax = lims(K, 98, signed=True)
    dx = np.median(np.diff(x)) if len(x) > 1 else 1
    im = ax[0].imshow(K.T, aspect='auto', cmap='RdBu_r', vmin=vmin, vmax=vmax, origin='upper', interpolation='none',
                      extent=(d.t[0], d.t[-1], x[-1] + dx / 2, x[0] - dx / 2))
    ax[0].set_ylabel('A-P position\n(µm from nose)')
    fig.colorbar(im, ax=list(ax), label='K − time mean\n' + ('d/dt ' if res['deriv'] else '') + '(pooled SD of m0)',
                 pad=0.01, fraction=0.03)
    ref = res['ref']
    if ref.ndim == 2:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            ref = np.nanmean(ref, 1)
    ax[1].plot(d.t, ref, color=C_S, lw=1)
    ax[1].set_ylabel(f'reference\n{res["reference"]}' + (' (d/dt)' if res['deriv'] else ''))
    ax[1].set_xlabel('time from encounter (s)')
    return _save(fig, 'kymo', cfg, d)


def xcorr_map(res: dict, cfg, d=None, ax=None, title: str | None = None, vlim: float | None = None):
    """r(x, tau): y = A-P position (anterior at the top), x = lag, colour = r. Black contours: |r| above the
    map-wide null threshold; dots: peak lag of each significant position."""
    plt = _plt()
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure
    r, lags, x = res['r'], res['lags_s'], res['x']
    v = vlim or float(np.nanmax(np.abs(r)))
    pc = ax.pcolormesh(lags, x, r, cmap='RdBu_r', vmin=-v, vmax=v, shading='nearest')
    if np.isfinite(r).any() and len(x) > 1:
        ax.contour(lags, x, np.abs(np.nan_to_num(r)), levels=[res['fwer']], colors='k', linewidths=0.8)
    s = res['sig']
    ax.plot(res['peak_lag'][s], x[s], 'k.', ms=5)
    ax.axvline(0, color='0.4', lw=0.6)
    ax.set_ylim(x[-1] + 1, x[0] - 1)
    ax.set_xlabel('lag τ (s)  [τ > 0: position follows reference]')
    ax.set_ylabel('A-P position (µm from nose)')
    ax.set_title(title or f'r(x, τ) vs {res["reference"]}' + (' (d/dt)' if res['deriv'] else '')
                 + f'; map-wide |r| > {res["fwer"]:.2f}', fontsize=9)
    fig.colorbar(pc, ax=ax, label='r(τ)', pad=0.01)
    if own:
        fig.tight_layout()
        _save(fig, f'xcorr_map_{res["reference"]}', cfg, d)
    return fig


def xcorr_curves(res: dict, idx: list, cfg, d=None, names=('anterior', 'mid', 'posterior')):
    plt = _plt()
    fig, ax = plt.subplots(1, len(idx), figsize=(min(cfg.style.width, 4.4 * len(idx)), 3.4), sharey=True)
    ax = np.atleast_1d(ax)
    for a, i, nm in zip(ax, idx, list(names) + [''] * len(idx)):
        a.fill_between(res['lags_s'], res['null_lo'][i], res['null_hi'][i], color='0.85', label='shift null 95 %')
        a.plot(res['lags_s'], res['r'][i], color='k', lw=1.5)
        for s_ in (-1, 1):
            a.axhline(s_ * res['fwer'], color='r', ls=':', lw=0.8)
        a.axvline(0, color='0.5', lw=0.5)
        a.axhline(0, color='0.5', lw=0.5)
        if np.isfinite(res['peak_lag'][i]):
            a.axvline(res['peak_lag'][i], color=C_PMOVE, lw=1, ls='--', label=f'peak {res["peak_lag"][i]:+.1f} s')
        a.set_title(f'{nm} x = {res["x"][i]:.0f} µm', fontsize=9)
        a.set_xlabel('lag τ (s)')
        a.legend(fontsize=7)
    ax[0].set_ylabel(f'r(τ) with {res["reference"]}')
    fig.tight_layout()
    return _save(fig, f'xcorr_curves_{res["reference"]}', cfg, d)


def peak_profile(res: dict, cfg, d=None):
    """Peak lag and peak r along the body; the line is the propagation fit over significant positions."""
    plt = _plt()
    x, s = res['x'], res['sig']
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(x, res['peak_lag'], 'o', mfc='none', color='0.6', label='all positions')
    ax[0].plot(x[s], res['peak_lag'][s], 'o', color='k', label='|r| above map-wide null')
    e = res['at_edge']
    if e.any():
        ax[0].plot(x[e], res['peak_lag'][e], 'x', color='r', ms=8, label='peak on the search edge (unresolved)')
    pr = res['prop']
    if np.isfinite(pr.get('slope', np.nan)):
        xx = np.array([x.min(), x.max()])
        b = np.nanmean(res['peak_lag'][s]) - pr['slope'] * np.nanmean(x[s])
        ax[0].plot(xx, pr['slope'] * xx + b, 'r-', lw=1,
                   label=f'slope {pr["slope"] * 1000:.1f} ms/µm (r = {pr["r_fit"]:.2f})')
    ax[0].axhline(0, color='0.5', lw=0.5)
    ax[0].set_xlabel('A-P position (µm from nose)')
    ax[0].set_ylabel('peak lag (s)\n> 0: position follows')
    ax[0].legend(fontsize=7)
    ax[1].plot(x, res['r_peak'], 'o-', color='k')
    ax[1].axhline(res['fwer'], color='r', ls=':', lw=0.8)
    ax[1].axhline(-res['fwer'], color='r', ls=':', lw=0.8)
    ax[1].set_xlabel('A-P position (µm from nose)')
    ax[1].set_ylabel('r at the peak')
    fig.tight_layout()
    return _save(fig, f'peak_profile_{res["reference"]}', cfg, d)


def map_compare(results: dict, cfg, d=None):
    """Several r(x, tau) maps side by side on one colour scale (``results`` = {title: xcorr dict})."""
    plt = _plt()
    n = len(results)
    v = max(float(np.nanmax(np.abs(r['r']))) for r in results.values())
    fig, ax = plt.subplots(1, n, figsize=(min(cfg.style.width, 5.2 * n), 4.4))
    ax = np.atleast_1d(ax)
    for a, (title, r) in zip(ax, results.items()):
        xcorr_map(r, cfg, ax=a, title=f'{title}\n|r| > {r["fwer"]:.2f} map-wide', vlim=v)
    fig.tight_layout()
    return _save(fig, 'map_compare', cfg, d)
