"""Figures of the flow-dynamics notebook (20). Every function takes the flow bundle ``B`` and / or the analysis dict
``A`` (``run_flowdyn.analyze``) and the Config, and returns a Figure (saved to figures/flowdyn/ if cfg.style.save).

Conventions: A-P position in µm from the nose (anterior at the top of kymographs), u_x > 0 = towards the tail (red),
u_x < 0 = towards the nose (blue); rises orange, falls purple; source ▲ green, sink ▼ red.
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from ..common.style import STATE_COLORS, cmaps, savefig, set_style
from . import kinetics as KI
from . import project as P
from . import release as RL
from .config import PX_UM, Config

CM = cmaps()
EVENT_LABELS = {'rise': 'rise start', 'fall': 'fall start (= peak)', 'peak': 'peak', 'trough': 'trough',
                'encounter': 'food encounter', 'reverse_on': 'reversal onset', 'reverse_off': 'reversal end',
                'forward_on': 'forward onset', 'forward_off': 'forward end', 'pump_on': 'pumping bout onset',
                'bend': 'head-bend peak'}
MODEL_COLORS = {'separable': '#4575b4', 'uniform': '#91bfdb', 'local': '#d73027', 'local_cv': '#fc8d59'}
EST_LABELS = {'x_flow': 'u_x sign flip', 'x_focus': '2-D focus', 'x_div': 'divergence extremum', 'x_inc': 'ΔS peak',
              'x_onset': 'earliest onset', 'x_dec': 'lost-signal peak', 'x_peak0': 'S peak (start)', 'x_peak1': 'S peak (end)'}


def apply_style(cfg: Config):
    set_style(cfg.style.preset, cfg.style.font)


def _save(fig, name: str, cfg: Config, B=None):
    if cfg.style.save:
        savefig(fig, f"{B['name']}_{name}" if B is not None else name, 'flowdyn', formats=tuple(cfg.style.formats))
    return fig


def _nanmean(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _ulim(K, cfg, q=98):
    if cfg.style.u_lim:
        return float(cfg.style.u_lim)
    v = np.abs(K[np.isfinite(K)])
    return float(np.percentile(v, q)) if v.size else 1.0


AP_MAJOR, AP_MINOR, DV_MAJOR = 50, 10, 25      # µm: the same ticks on every A-P (and D-V) axis


def _ap(ax, x, axis='y', label=True):
    """One A-P axis for every plot: the full range of the head, µm from the nose, ticks every 50 µm (minor 10).
    As a y axis the nose is at the top (kymographs); as an x axis it is on the left (images, profiles)."""
    lo, hi = float(x[0]), float(x[-1])
    a = ax.yaxis if axis == 'y' else ax.xaxis
    (ax.set_ylim(hi, lo) if axis == 'y' else ax.set_xlim(lo, hi))
    a.set_major_locator(MultipleLocator(AP_MAJOR))
    a.set_minor_locator(MultipleLocator(AP_MINOR))
    if label:
        (ax.set_ylabel if axis == 'y' else ax.set_xlabel)('A-P (µm)')


def _extent(B):
    """imshow extent of an (H, W) image in µm: A-P along x (as in the kymographs), D-V along y (top of the image up)."""
    x, y = B['x_um'], B['y_um']
    hx, hy = 0.5 * (x[1] - x[0]), 0.5 * (y[1] - y[0])
    return [x[0] - hx, x[-1] + hx, y[-1] + hy, y[0] - hy]


def _space(ax, B, xlabel=True, ylabel=True):
    """Axes of an image of the head: A-P (µm from the nose) and D-V (µm), same ticks as every other A-P axis."""
    e = _extent(B)
    ax.set_xlim(e[0], e[1])
    ax.set_ylim(e[2], e[3])
    ax.set_aspect('equal')
    ax.xaxis.set_major_locator(MultipleLocator(AP_MAJOR))
    ax.xaxis.set_minor_locator(MultipleLocator(AP_MINOR))
    ax.yaxis.set_major_locator(MultipleLocator(DV_MAJOR))
    ax.tick_params(labelsize=plt.rcParams['font.size'] - 2)
    ax.set_xlabel('A-P (µm)' if xlabel else '')
    ax.set_ylabel('D-V (µm)' if ylabel else '')


def _kymo(ax, K, t, x, cmap, vmin=None, vmax=None, label=None, cbar=True):
    """K (T, W) as A-P (rows, anterior on top) × time."""
    im = ax.imshow(np.asarray(K, float).T, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest',
                   extent=[t[0], t[-1], x[-1], x[0]])
    _ap(ax, x, 'y')
    if cbar:
        cb = plt.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
        if label:
            cb.set_label(label)
    return im


def _shade_events(ax, EV, cfg, alpha=0.18, ids=False, y=None):
    for e in EV['used'].itertuples():
        ax.axvspan(e.t0, e.t1, color=cfg.style.rise_color if e.kind == 'rise' else cfg.style.fall_color, alpha=alpha, lw=0)
        if ids and y is not None:
            ax.text(0.5 * (e.t0 + e.t1), y, e.id, ha='center', va='top', fontsize=7,
                    color=cfg.style.rise_color if e.kind == 'rise' else cfg.style.fall_color)


def _event_lines(ax, EV, cfg, lw=0.6):
    for e in EV['used'].itertuples():
        ax.axvline(e.t0, color=cfg.style.rise_color if e.kind == 'rise' else cfg.style.fall_color, lw=lw, alpha=0.8)


def _quiver(ax, B, ux, uy, step=5, color='#b9f5c9', scale=None, width=0.004):
    """Arrows on a grid of ``step`` px, drawn in µm coordinates (``scale`` = µm/s per pixel of arrow length)."""
    H, W = ux.shape
    ys, xs = np.mgrid[step // 2:H:step, step // 2:W:step]
    bx = np.full(ys.shape, np.nan)
    by = np.full(ys.shape, np.nan)
    h = step // 2
    for i in range(ys.shape[0]):
        for j in range(ys.shape[1]):
            a = ux[max(0, ys[i, j] - h):ys[i, j] + h + 1, max(0, xs[i, j] - h):xs[i, j] + h + 1]
            b = uy[max(0, ys[i, j] - h):ys[i, j] + h + 1, max(0, xs[i, j] - h):xs[i, j] + h + 1]
            if np.isfinite(a).mean() >= 0.3:
                bx[i, j], by[i, j] = np.nanmean(a), np.nanmean(b)
    ok = np.isfinite(bx)
    if not ok.any():
        return None
    if scale is None:
        scale = max(np.nanpercentile(np.hypot(bx[ok], by[ok]), 95), 1e-6) / (1.6 * step)
    q = ax.quiver(B['x_um'][xs[ok]], B['y_um'][ys[ok]], bx[ok] / scale * PX_UM, by[ok] / scale * PX_UM, angles='xy', scale_units='xy', scale=1, color=color,
                  width=width, edgecolor='k', linewidth=0.4, headwidth=4, headlength=4.5)
    return scale


def _image(ax, img, B, cmap=None, vmin=None, vmax=None, auto=False, **axkw):
    """An (H, W) image of the head in µm coordinates (default colours: the signal map on the display range;
    ``auto``: matplotlib's own limits unless vmin / vmax are given)."""
    if not auto:
        vmin, vmax = (B['s_lo'] if vmin is None else vmin), (B['s_hi'] if vmax is None else vmax)
    im = ax.imshow(img, cmap=cmap or CM['signal'], vmin=vmin, vmax=vmax, interpolation='nearest', extent=_extent(B))
    _space(ax, B, **axkw)
    return im


# ============================================================================= 1. input and method
def fig_input(B: dict, cfg: Config, frame: int | None = None):
    """The estimator's input: a frame, the support, the signal gate at that frame, and the fraction with an estimate."""
    apply_style(cfg)
    from . import estimate as E
    if frame is None:
        g = np.where(B['ok'], _nanmean(B['X'][:, B['mask']], 1), -np.inf)
        frame = int(np.argmax(g))
    gate = E.signal_gate(B['X'][frame:frame + 1], B['support'], B['s_lo'], B['s_hi'], cfg.flow.gate_frac, cfg.flow.gate_feather_px)[0]
    fig, ax = plt.subplots(1, 4, figsize=(cfg.style.width, 2.6))
    _image(ax[0], B['X'][frame], B)
    ax[0].set_title(f"input frame (t = {B['t'][frame]:.0f} s)")
    _image(ax[1], B['support'].astype(int) + B['mask'].astype(int), B, cmap='Greys', auto=True, ylabel=False)
    ax[1].set_title('support (grey) / eroded (black)')
    _image(ax[2], gate, B, cmap='viridis', vmin=0, vmax=1, ylabel=False)
    ax[2].set_title('signal gate (weight of each pixel)')
    frac = np.isfinite(B['u']['u_x']).mean(0)
    im = _image(ax[3], np.where(B['mask'], frac, np.nan), B, cmap='magma', auto=True, ylabel=False)
    ax[3].set_title('fraction of frames with an estimate')
    plt.colorbar(im, ax=ax[3], fraction=0.03)
    fig.tight_layout()
    return _save(fig, 'input', cfg, B)


def fig_synthetic(cfg: Config, kinds=('stationary_bump', 'baseline_shift', 'hetero_decay', 'true_contraction'), T: int = 330):
    """Ground truth through the estimator: signal and u_x kymographs of four synthetic movies. The first three have
    zero transport, yet every one shows flow out of a point during the rise and back into a point during the decay."""
    apply_style(cfg)
    from . import synthetic as SY
    titles = {'stationary_bump': 'bump rising and decaying in place\n(no transport)',
              'baseline_shift': 'same, on a standing profile peaked elsewhere\n(no transport)',
              'hetero_decay': 'decay rate varying along A-P\n(no transport)',
              'true_contraction': 'release, then advection into a sink\n(real transport)', 'translate': 'translating bump'}
    fig, ax = plt.subplots(2, len(kinds), figsize=(cfg.style.width, 5.2), sharex=True, sharey=True, squeeze=False)
    for j, kind in enumerate(kinds):
        Bs = SY.bundle(kind, cfg, T=T)
        K = P.kymos(Bs, cfg)
        _kymo(ax[0, j], K['S'], K['t'], K['x'], CM['signal'], cbar=False)
        lim = _ulim(K['ux'], cfg)
        _kymo(ax[1, j], K['ux'], K['t'], K['x'], CM['fluc'], -lim, lim, cbar=(j == len(kinds) - 1), label='u_x (µm/s)')
        ax[0, j].set_title(titles.get(kind, kind), fontsize=cfg.style.font)
        ax[1, j].set_xlabel('time (s)')
        for a in ax[:, j]:
            a.set_xlim(20, min(K['t'][-1], 170))
        if j:
            ax[0, j].set_ylabel('')
            ax[1, j].set_ylabel('')
    ax[0, 0].set_ylabel('signal\nA-P (µm)')
    ax[1, 0].set_ylabel('apparent u_x\nA-P (µm)')
    fig.tight_layout()
    return _save(fig, 'synthetic', cfg)


# ============================================================================= 2. overview
def fig_overview(B: dict, A: dict, cfg: Config):
    """Time series: the global signal with its rises / falls, locomotion, flow speed, moving fraction, and the
    spreading (+) / converging (−) index."""
    apply_style(cfg)
    t, ser, EV = B['t'], A['ser'], A['EV']
    D = B['D']
    fig, ax = plt.subplots(5, 1, figsize=(cfg.style.width, 5 * 1.45), sharex=True)
    ax[0].plot(t, ser['signal'], color='0.6', lw=0.8)
    a2 = ax[0].twinx()
    a2.plot(t, EV['S'], color='#1b7837', lw=1.3)
    a2.set_ylabel('S (zigzag input)')
    a2.spines['right'].set_visible(True)
    ax[0].set_ylabel('mean ΔR/R₀')
    if 'velocity' in D:
        ax[1].plot(t, D['velocity'] * 1e3, color='k', lw=0.7)
        if 'state' in D:
            st = D['state'].to_numpy(float)
            for sv in (1, -1):
                m = st == sv
                ax[1].fill_between(t, 0, 1, where=m, transform=ax[1].get_xaxis_transform(), color=STATE_COLORS[sv], alpha=0.15, lw=0)
    ax[1].set_ylabel('velocity (µm/s)')
    ax[2].plot(t, ser['speed_q50'], color='k', lw=0.8, label='median')
    ax[2].plot(t, ser['speed_q90'], color='0.6', lw=0.6, label='90th pct')
    ax[2].set_ylabel('flow speed (µm/s)')
    ax[2].legend(loc='upper right', ncol=2)
    ax[3].plot(t, ser['frac_active'], color='k', lw=0.8)
    ax[3].set_ylabel(f'fraction > {cfg.eta.active_speed} µm/s')
    ax[4].plot(t, ser['out_ap'], color='k', lw=0.8)
    ax[4].axhline(0, color='0.5', lw=0.6)
    ax[4].set_ylabel('spreading (+) /\nconverging (−) (µm/s)')
    ax[4].set_xlabel('time from the food encounter (s)')
    for a in ax:
        _shade_events(a, EV, cfg)
    ax[0].set_xlim(t[0], t[-1])
    fig.tight_layout()
    return _save(fig, 'overview', cfg, B)


def fig_snapshots(B: dict, cfg: Config, frames=None, n: int = 8, which: str = 'u'):
    """Signal frames with the field drawn on top (arrow length ∝ speed, one scale for all panels)."""
    apply_style(cfg)
    if frames is None:
        act = np.isfinite(B[which]['u_x']).reshape(B['T'], -1).mean(1)
        cand = np.flatnonzero(act > np.percentile(act, 70))
        frames = cand[np.linspace(0, cand.size - 1, n).round().astype(int)]
    frames = list(frames)
    nc = min(4, len(frames))
    nr = int(np.ceil(len(frames) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(cfg.style.width, nr * cfg.style.width / nc * 66 / 166 * 1.6), squeeze=False)
    sp = np.hypot(B[which]['u_x'][frames], B[which]['u_y'][frames])
    scale = max(np.nanpercentile(sp, 95), 1e-6) / 8 if np.isfinite(sp).any() else 1.0
    for a in ax.ravel():
        a.axis('off')
    for a, f in zip(ax.ravel(), frames):
        _image(a, B['X'][f], B)
        _quiver(a, B, B[which]['u_x'][f], B[which]['u_y'][f], scale=scale)
        a.set_title(f"t = {B['t'][f]:.0f} s", fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, 'snapshots', cfg, B)


def fig_kymos(B: dict, A: dict, cfg: Config, which: str = 'u', t_lim=None, marks: bool = True):
    """A-P × time kymographs of the signal, u_x, u_y and the divergence; vertical lines = rise (orange) and fall
    (purple) starts; ▲ source and ▼ sink positions of each event."""
    apply_style(cfg)
    K = A['K'] if which == 'u' else A['Kc']
    t, x = K['t'], K['x']
    fig, ax = plt.subplots(4, 1, figsize=(cfg.style.width, 4 * cfg.style.row_h), sharex=True)
    _kymo(ax[0], K['S'], t, x, CM['signal'], B['s_lo'], B['s_hi'], 'ΔR/R₀')
    lim = _ulim(K['ux'], cfg)
    _kymo(ax[1], K['ux'], t, x, CM['fluc'], -lim, lim, 'u_x (µm/s)\n+ = to the tail')
    limy = _ulim(K['uy'], cfg)
    _kymo(ax[2], K['uy'], t, x, CM['fluc'], -limy, limy, 'u_y (µm/s)\n+ = image-down')
    ld = _ulim(K['div'], cfg)
    _kymo(ax[3], K['div'], t, x, CM['div'], -ld, ld, 'divergence (1/s)\n+ = spreading')
    for a in ax:
        _event_lines(a, A['EV'], cfg)
    if marks:
        if len(A['R']):
            ax[1].plot(A['R']['t0'] + 0.5 * A['R']['duration_s'], A['R']['x_flow'], '^', color=cfg.style.source_color, mec='k', mew=0.5, ms=6)
        if len(A['F']):
            ax[1].plot(B['t'][A['F']['f0']] + 0.5 * (B['t'][A['F']['fw']] - B['t'][A['F']['f0']]), A['F']['x_flow'], 'v',
                       color=cfg.style.sink_color, mec='k', mew=0.5, ms=6)
    ax[0].set_title(f"{B['name']}: {'centred' if which == 'u' else 'past-only'} field")
    ax[-1].set_xlabel('time from the food encounter (s)')
    if t_lim:
        ax[0].set_xlim(*t_lim)
    fig.tight_layout()
    return _save(fig, f'kymos_{which}', cfg, B)


def fig_kymo_strips(B: dict, A: dict, cfg: Config, t_lim=None):
    """u_x kymographs of the D-V strips (top, middle, bottom of the image) and u_y against D-V position."""
    apply_style(cfg)
    K = A['K']
    n = K['ux_strip'].shape[0]
    fig, ax = plt.subplots(n + 1, 1, figsize=(cfg.style.width, (n + 1) * cfg.style.row_h * 0.85), sharex=True)
    lim = _ulim(K['ux'], cfg)
    for i in range(n):
        _kymo(ax[i], K['ux_strip'][i], K['t'], K['x'], CM['fluc'], -lim, lim, 'u_x (µm/s)')
        ax[i].set_title(f'D-V strip {i + 1} / {n}', loc='left', fontsize=cfg.style.font)
        _event_lines(ax[i], A['EV'], cfg)
    limy = _ulim(K['uy_dv'], cfg)
    im = ax[n].imshow(K['uy_dv'].T, aspect='auto', cmap=CM['fluc'], vmin=-limy, vmax=limy, interpolation='nearest',
                      extent=[K['t'][0], K['t'][-1], K['y'][-1], K['y'][0]])
    plt.colorbar(im, ax=ax[n], pad=0.01, fraction=0.025).set_label('u_y (µm/s)')
    ax[n].set_ylabel('D-V (µm)')
    ax[n].yaxis.set_major_locator(MultipleLocator(DV_MAJOR))
    ax[n].set_title('u_y against D-V position', loc='left', fontsize=cfg.style.font)
    _event_lines(ax[n], A['EV'], cfg)
    ax[n].set_xlabel('time from the food encounter (s)')
    if t_lim:
        ax[0].set_xlim(*t_lim)
    fig.tight_layout()
    return _save(fig, 'kymo_strips', cfg, B)


# ============================================================================= 3. events
def fig_events(B: dict, A: dict, cfg: Config):
    """The zigzag rises (orange) and falls (purple) on the smoothed global signal; ▲ peaks, ▼ troughs; grey = events
    dropped as short or incomplete."""
    apply_style(cfg)
    EV = A['EV']
    det = EV['det']
    fig, ax = plt.subplots(figsize=(cfg.style.width, 2.8))
    ax.plot(det['t'], det['y'], color='0.7', lw=0.7, label='S')
    ax.plot(det['t'], det['s'], color='#1b7837', lw=1.4, label=f"smoothed ({cfg.events.smooth_s:g} s)")
    for e in EV['ev'].itertuples():
        col = (cfg.style.rise_color if e.kind == 'rise' else cfg.style.fall_color) if e.used else '0.8'
        ax.axvspan(e.t0, e.t1, color=col, alpha=0.22, lw=0)
        if e.used:
            ax.text(0.5 * (e.t0 + e.t1), ax.get_ylim()[1], e.id, ha='center', va='top', fontsize=7, color=col)
    ex = EV['extrema']
    for typ, mk in (('peak', '^'), ('trough', 'v')):
        m = ex['type'] == typ
        ax.plot(ex.loc[m, 't'], ex.loc[m, 'y'], mk, color='k', ms=4)
    ax.set_xlabel('time from the food encounter (s)')
    ax.set_ylabel('S (pooled SD)')
    n = EV['used'].kind.value_counts()
    ax.set_title(f"{B['name']}: {n.get('rise', 0)} rises, {n.get('fall', 0)} falls used (zigzag, Δ = {EV['delta']:.2f})")
    ax.legend(loc='lower right', ncol=2)
    ax.set_xlim(det['t'][0], det['t'][-1])
    fig.tight_layout()
    return _save(fig, 'events', cfg, B)


def fig_eta(B: dict, A: dict, cfg: Config, kind: str = 'rise', which: str = 'u', n_shift: int | None = None, plot_contour: bool | False = False):
    """Event-triggered average around one trigger: kymographs of the signal change, u_x, u_y and divergence
    (black contour: outside the 95 % band of circularly shifted event times), and traces with the null band."""
    apply_style(cfg)
    ons = A['frames'].get(kind, np.array([], int))
    K = A['K'] if which == 'u' else A['Kc']
    ec = cfg.eta
    ns = ec.n_shift if n_shift is None else n_shift
    valid = (B['t'] >= 0) if (B.get('enc') is not None and kind != 'encounter') else None
    fig = plt.figure(figsize=(cfg.style.width, 6.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.5, 1])
    if not len(ons):
        fig.suptitle(f'{EVENT_LABELS.get(kind, kind)}: no events')
        return fig
    specs = (('S', 'Δ signal (ΔR/R₀)', CM['fluc'], ec.base_s), ('ux', 'u_x (µm/s)', CM['fluc'], None),
             ('uy', 'u_y (µm/s)', CM['fluc'], None), ('div', 'divergence (1/s)', CM['div'], None))
    for j, (key, lab, cmap, base) in enumerate(specs):
        r = P.eta(K[key], ons, B['dt'], ec.win_s, base, ns if len(ons) > 1 else 0, ec.min_shift_s, valid)
        ax = fig.add_subplot(gs[0, j])
        lim = np.nanpercentile(np.abs(r['mean']), 99) if np.isfinite(r['mean']).any() else 1
        ax.imshow(r['mean'].T, aspect='auto', cmap=cmap, vmin=-lim, vmax=lim, extent=[r['t'][0], r['t'][-1], K['x'][-1], K['x'][0]])
        if r['null_lo'] is not None and plot_contour:
            sig = ((r['mean'] > r['null_hi']) | (r['mean'] < r['null_lo'])).astype(float)
            ax.contour(r['t'], K['x'], sig.T, levels=[0.5], colors='k', linewidths=0.5)
        ax.axvline(0, color='k', lw=0.6, ls='--')
        ax.set_title(lab, fontsize=cfg.style.font)
        ax.set_xlabel('time from event (s)')
        _ap(ax, K['x'], 'y', label=(j == 0))
    ser = A['ser'] if which == 'u' else P.series(B, K, which, cfg.eta.active_speed)
    for j, (col, lab, base) in enumerate((('signal', 'Δ mean signal', ec.base_s), ('out_ap', 'spreading (+) / converging (−)', None),
                                          ('speed_q50', 'median speed (µm/s)', None), ('frac_active', 'moving fraction', None))):
        r = P.eta(ser[col].to_numpy(float), ons, B['dt'], ec.win_s, base, ns if len(ons) > 1 else 0, ec.min_shift_s, valid)
        ax = fig.add_subplot(gs[1, j])
        if r['null_lo'] is not None:
            ax.fill_between(r['t'], r['null_lo'], r['null_hi'], color='0.85', lw=0, label='shift null')
        ax.fill_between(r['t'], r['mean'] - r['sem'], r['mean'] + r['sem'], color='k', alpha=0.2, lw=0)
        ax.plot(r['t'], r['mean'], color='k', lw=1.3)
        ax.axvline(0, color='k', lw=0.6, ls='--')
        ax.axhline(0, color='0.5', lw=0.5)
        ax.set_title(lab, fontsize=cfg.style.font)
        ax.set_xlabel('time from event (s)')
    fig.suptitle(f"{B['name']}: {EVENT_LABELS.get(kind, kind)} (n = {len(ons)})", y=1.0)
    fig.tight_layout()
    return _save(fig, f'eta_{kind}', cfg, B)


def fig_rise_fall(B: dict, A: dict, cfg: Config):
    """Rises and falls on a time-normalised axis (0 = start, 1 = end of each event), so short and long events
    overlay: signal change, u_x and divergence against A-P position, and the per-event spreading index."""
    apply_style(cfg)
    K, ev = A['K'], A['EV']['used']
    fig, ax = plt.subplots(2, 4, figsize=(cfg.style.width, 6.0))
    for i, kind in enumerate(('rise', 'fall')):
        e = ev[ev.kind == kind]
        col = cfg.style.rise_color if kind == 'rise' else cfg.style.fall_color
        S0 = P.eta_norm(K['S'], e['f0'], e['f1'], cfg.eta.n_norm)
        dS = S0['ev'] - S0['ev'][:, :1] if len(S0['ev']) else S0['ev']
        mats = ((_nanmean(dS, 0) if len(dS) else S0['mean'], 'Δ signal since the start', CM['fluc']),
                (P.eta_norm(K['ux'], e['f0'], e['f1'], cfg.eta.n_norm)['mean'], 'u_x (µm/s)', CM['fluc']),
                (P.eta_norm(K['div'], e['f0'], e['f1'], cfg.eta.n_norm)['mean'], 'divergence (1/s)', CM['div']))
        for j, (M, lab, cmap) in enumerate(mats):
            lim = np.nanpercentile(np.abs(M), 99) if np.isfinite(M).any() else 1
            im = ax[i, j].imshow(M.T, aspect='auto', cmap=cmap, vmin=-lim, vmax=lim, extent=[0, 1, K['x'][-1], K['x'][0]])
            plt.colorbar(im, ax=ax[i, j], fraction=0.04, pad=0.02)
            ax[i, j].set_title(f'{kind}s: {lab}', fontsize=cfg.style.font)
            ax[i, j].set_xlabel(f'progress through the {kind}')
            _ap(ax[i, j], K['x'], 'y', label=(j == 0))
        o = P.eta_norm(A['ser']['out_ap'].to_numpy(float), e['f0'], e['f1'], cfg.eta.n_norm)
        for row in o['ev']:
            ax[i, 3].plot(o['p'], row, color=col, lw=0.6, alpha=0.5)
        ax[i, 3].plot(o['p'], o['mean'], color=col, lw=2.2)
        ax[i, 3].axhline(0, color='0.5', lw=0.6)
        ax[i, 3].set_title(f'{kind}s (n = {len(e)}): spreading (+) / converging (−)', fontsize=cfg.style.font)
        ax[i, 3].set_xlabel(f'progress through the {kind}')
        ax[i, 3].set_ylabel('µm/s')
    fig.tight_layout()
    return _save(fig, 'rise_fall', cfg, B)


def fig_cycles(B: dict, A: dict, cfg: Config, pad_s: float = 10.0, max_n: int = 12):
    """Every rise → fall cycle: the u_x kymograph with signal contours, the signal-profile peak (black line), the
    source ▲ (rise) and sink ▼ (fall) positions with their bootstrap intervals; dashed line = the signal peak in time."""
    apply_style(cfg)
    K, cyc = A['K'], A['cyc'].head(max_n)
    n = len(cyc)
    if not n:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, 'no rise → fall cycles', ha='center')
        return fig
    nc = min(4, n)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(cfg.style.width, nr * 2.9), squeeze=False)
    lim = _ulim(K['ux'], cfg)
    R, Fa = A['R'].set_index('id'), A['F'].set_index('id')
    pad = int(round(pad_s / B['dt']))
    nw = int(round(cfg.release.sink_win_s / B['dt']))
    for a in axs.ravel():
        a.axis('off')
    for a, c in zip(axs.ravel(), cyc.itertuples()):
        a.axis('on')
        f0, f1 = max(0, c.f0 - pad), min(B['T'] - 1, min(c.f1, c.fp + 2 * nw) + pad)
        tt = K['t'][f0:f1 + 1] - c.tp
        a.imshow(K['ux'][f0:f1 + 1].T, aspect='auto', cmap=CM['fluc'], vmin=-lim, vmax=lim, extent=[tt[0], tt[-1], K['x'][-1], K['x'][0]])
        Ss = RL.smooth_profile(K['S'][f0:f1 + 1], cfg.release.smooth_um)
        if np.isfinite(Ss).any():
            a.contour(tt, K['x'], Ss.T, levels=np.linspace(np.nanpercentile(Ss, 50), np.nanpercentile(Ss, 99), 5), colors='k', linewidths=0.4, alpha=0.6)
        tr = A['tracks'][c.rise]
        a.plot(tr['t'] - c.tp, tr['x_peak'], color='k', lw=1.0)
        a.axvline(0, color='k', lw=0.7, ls='--')
        if c.rise in R.index and np.isfinite(R.loc[c.rise, 'x_flow']):
            r = R.loc[c.rise]
            a.errorbar(0.5 * (c.t0 - c.tp), r.x_flow, yerr=[[r.x_flow - r.x_flow_lo], [r.x_flow_hi - r.x_flow]], fmt='^', color=cfg.style.source_color,
                       mec='k', mew=0.5, ms=7, ecolor='k', elinewidth=0.8)
        if c.fall in Fa.index and np.isfinite(Fa.loc[c.fall, 'x_flow']):
            r = Fa.loc[c.fall]
            a.errorbar(0.5 * (B['t'][int(r.fw)] - c.tp), r.x_flow, yerr=[[r.x_flow - r.x_flow_lo], [r.x_flow_hi - r.x_flow]], fmt='v',
                       color=cfg.style.sink_color, mec='k', mew=0.5, ms=7, ecolor='k', elinewidth=0.8)
        a.set_title(f'{c.rise} → {c.fall}  (peak at {c.tp:.0f} s)', fontsize=cfg.style.font)
        a.set_xlabel('time from the signal peak (s)')
        _ap(a, K['x'], 'y')
    fig.tight_layout()
    return _save(fig, 'cycles', cfg, B)


def fig_event_quivers(B: dict, A: dict, cfg: Config, kind: str = 'rise', lags_s=(-5, 2, 6, 10, 15, 25), which: str = 'u'):
    """Mean 2-D field at successive lags after a trigger, on the mean signal change since the trigger."""
    apply_style(cfg)
    ons = A['frames'].get(kind, np.array([], int))
    EF = P.event_fields(B, ons, lags_s, which)
    base = P.event_fields(B, ons, (0.0,), which)['S'][0] if len(ons) else None
    fig, ax = plt.subplots(2, int(np.ceil(len(lags_s) / 2)), figsize=(cfg.style.width, 2 * cfg.style.width / np.ceil(len(lags_s) / 2) * 66 / 166 * 1.6), squeeze=False)
    sp = np.hypot(EF['u_x'], EF['u_y'])
    scale = max(np.nanpercentile(sp, 97), 1e-6) / 8 if np.isfinite(sp).any() else 1.0
    d = EF['S'] - base[None] if base is not None else EF['S']
    lim = np.nanpercentile(np.abs(d), 99.5) if np.isfinite(d).any() else 1
    for a, k in zip(ax.ravel(), range(len(lags_s))):
        _image(a, d[k], B, cmap=CM['fluc'], vmin=-lim, vmax=lim)
        _quiver(a, B, EF['u_x'][k], EF['u_y'][k], scale=scale, color='k', width=0.005)
        a.set_title(f'{lags_s[k]:+g} s', fontsize=cfg.style.font)
    fig.suptitle(f"{B['name']}: mean field around {EVENT_LABELS.get(kind, kind)} (n = {len(ons)}); colour = signal change since the event", y=1.0)
    fig.tight_layout()
    return _save(fig, f'quivers_{kind}', cfg, B)


# ============================================================================= 4. behaviour and geometry
def fig_state_speed(B: dict, A: dict, cfg: Config):
    """Flow speed by behaviour state and A-P third, and the direction of flow during rises, falls and each state."""
    apply_style(cfg)
    T = P.speed_by_state(B)
    fig = plt.figure(figsize=(cfg.style.width, 3.4))
    gs = fig.add_gridspec(1, 6)
    ax = fig.add_subplot(gs[0, :2])
    if len(T):
        regs = ['all', 'anterior', 'middle', 'posterior']
        for i, (sname, sv) in enumerate((('forward', 1), ('pause', 0), ('reverse', -1))):
            d = T[T.state == sname].set_index('region').reindex(regs)
            ax.bar(np.arange(len(regs)) + (i - 1) * 0.27, d['speed_q50'], 0.25, color=STATE_COLORS[sv] if sv else '0.6', label=f"{sname} ({int(d['n_frames'].iloc[0])} fr)")
        ax.set_xticks(range(len(regs)))
        ax.set_xticklabels(regs)
        ax.legend()
    ax.set_ylabel('median flow speed (µm/s)')
    ev = A['EV']['used']
    sets = {}
    for kind in ('rise', 'fall'):
        fr = np.concatenate([np.arange(e.f0, e.f1 + 1) for e in ev[ev.kind == kind].itertuples()]) if (ev.kind == kind).any() else np.array([], int)
        sets[f'{kind}s'] = (fr, cfg.style.rise_color if kind == 'rise' else cfg.style.fall_color)
    if 'state' in B['D']:
        st = B['D']['state'].to_numpy(float)
        sets['forward'] = (np.flatnonzero((st == 1) & (B['t'] >= 0)), STATE_COLORS[1])
        sets['reverse'] = (np.flatnonzero((st == -1) & (B['t'] >= 0)), STATE_COLORS[-1])
    for j, (name, (fr, col)) in enumerate(sets.items()):
        a = fig.add_subplot(gs[0, 2 + j], projection='polar')
        if len(fr):
            th, h = P.direction_hist(B, fr)
            a.bar(th, h, width=2 * np.pi / th.size, color=col, alpha=0.8)
        a.set_theta_direction(-1)
        a.set_yticklabels([])
        a.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
        a.set_xticklabels(['tail', 'down', 'nose', 'up'], fontsize=cfg.style.font - 2)
        a.set_title(name, fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, 'state_speed', cfg, B)


def fig_extent_speed(B: dict, A: dict, cfg: Config):
    """A-P extent of the moving region and median speed against time from rise starts and from peaks."""
    apply_style(cfg)
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width * 0.7, 3.0))
    for kind, col in (('rise', cfg.style.rise_color), ('fall', cfg.style.fall_color)):
        ons = A['frames'].get(kind, np.array([], int))
        if not len(ons):
            continue
        r = P.extent(B, ons, cfg)
        ax[0].fill_between(r['t'], r['mean'] - r['sem'], r['mean'] + r['sem'], color=col, alpha=0.2, lw=0)
        ax[0].plot(r['t'], r['mean'], color=col, lw=1.6, label=EVENT_LABELS[kind])
        r = P.eta(A['ser']['speed_q50'].to_numpy(float), ons, B['dt'], cfg.eta.win_s)
        ax[1].fill_between(r['t'], r['mean'] - r['sem'], r['mean'] + r['sem'], color=col, alpha=0.2, lw=0)
        ax[1].plot(r['t'], r['mean'], color=col, lw=1.6)
    ax[0].set_ylabel(f'A-P extent moving > {cfg.eta.active_speed} µm/s (µm)')
    ax[1].set_ylabel('median flow speed (µm/s)')
    for a in ax:
        a.axvline(0, color='k', lw=0.6, ls='--')
        a.set_xlabel('time from event (s)')
    ax[0].legend()
    fig.tight_layout()
    return _save(fig, 'extent_speed', cfg, B)


def fig_tracers(B: dict, A: dict, cfg: Config, cycle: int = 0, which: str = 'u'):
    """Passive tracers advected through the apparent field during one rise (left) and the following fall (right):
    start ○, end ●. They show where the apparent flow points, not that material moved."""
    apply_style(cfg)
    fig, ax = plt.subplots(1, 2, figsize=(cfg.style.width, cfg.style.width / 2 * 66 / 166 * 1.5))
    if not len(A['cyc']):
        return fig
    c = A['cyc'].iloc[min(cycle, len(A['cyc']) - 1)]
    nw = int(round(cfg.release.sink_win_s / B['dt']))
    for a, (f0, f1, lab, col) in zip(ax, ((c.f0, c.fp, f'rise {c.rise}', cfg.style.rise_color),
                                           (c.fp, min(c.f1, c.fp + nw), f'fall {c.fall} (first {cfg.release.sink_win_s:g} s)', cfg.style.fall_color))):
        tr = P.tracers(B, int(f0), int(f1 - f0), which=which)
        tr = np.stack([B['x_um'][0] + tr[..., 0] * PX_UM, (tr[..., 1] + 0.5) * PX_UM], -1)       # px -> µm
        _image(a, B['X'][int(f1)], B)
        moved = np.hypot(*(tr[-1] - tr[0]).T) > 0.3 * PX_UM
        for k in np.flatnonzero(moved):
            a.plot(tr[:, k, 0], tr[:, k, 1], color='w', lw=0.9)
        a.plot(tr[0, moved, 0], tr[0, moved, 1], 'o', mfc='none', mec='w', ms=3, mew=0.6)
        a.plot(tr[-1, moved, 0], tr[-1, moved, 1], 'o', color=col, mec='w', ms=3.5, mew=0.4)
        a.set_title(lab, fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, f'tracers_{cycle}', cfg, B)


# ============================================================================= 5. source and sink
def _profiles(ax, K, T, f1col, cfg, col):
    x = K['x']
    for e in T.itertuples():
        u = RL.smooth_profile(_nanmean(K['ux'][int(e.f0):int(getattr(e, f1col)) + 1], 0), cfg.release.smooth_um)
        ax.plot(x, u, color=col, lw=0.7, alpha=0.6)
        if np.isfinite(e.x_flow):
            ax.plot(e.x_flow, 0, '|', color='k', ms=9, mew=1.2)
    ax.axhline(0, color='0.5', lw=0.6)
    _ap(ax, x, 'x')


def fig_release(B: dict, A: dict, cfg: Config):
    """Where each rise starts. (A) mean u_x(x) during each rise: the source is the − → + flip (ticks). (B) the rise
    increment ΔS(x) of each rise. (C) onset latency: when each position has done 10 % of its own rise. (D) source
    position by every estimator, one dot per rise. (E) mean field of all rises on the mean increment, foci ▲."""
    apply_style(cfg)
    K, R, x = A['K'], A['R'], A['K']['x']
    fig = plt.figure(figsize=(cfg.style.width, 7.2))
    gs = fig.add_gridspec(2, 6)
    a = fig.add_subplot(gs[0, :2])
    _profiles(a, K, R, 'f1', cfg, cfg.style.rise_color)
    a.set_ylabel('mean u_x during the rise (µm/s)')
    a.set_title('A  flow: − in front, + behind = source', loc='left', fontsize=cfg.style.font)
    b = fig.add_subplot(gs[0, 2:4])
    c = fig.add_subplot(gs[0, 4:])
    for e in R.itertuples():
        inc = RL.increment(K['S'], int(e.f0), int(e.f1), x, cfg.release)
        b.plot(x, inc['profile'], color=cfg.style.rise_color, lw=0.8, alpha=0.7)
        ol = RL.onset_latency(K['S'], int(e.f0), int(e.f1), B['dt'], x, cfg.release)
        c.plot(x, RL.smooth_profile(ol['lat'], cfg.release.smooth_um), color=cfg.style.rise_color, lw=0.8, alpha=0.7)
    _ap(b, x, 'x')
    b.set_ylabel('ΔS(x) = S(peak) − S(trough)')
    b.set_title('B  signal: where the rise is largest', loc='left', fontsize=cfg.style.font)
    _ap(c, x, 'x')
    c.set_ylabel('time to 10 % of the local rise (s)')
    c.set_title('C  signal: where the rise starts first', loc='left', fontsize=cfg.style.font)
    d = fig.add_subplot(gs[1, :3])
    cols = ['x_flow', 'x_focus', 'x_div', 'x_inc', 'x_onset', 'x_peak0', 'x_peak1']
    rng = np.random.default_rng(0)
    for i, cname in enumerate(cols):
        v = R[cname].to_numpy(float) if len(R) else np.array([])
        d.plot(v, i + rng.uniform(-0.15, 0.15, v.size), 'o', color=cfg.style.source_color if i < 3 else '0.35', ms=5, alpha=0.8)
        if np.isfinite(v).any():
            d.plot(np.nanmedian(v), i, '|', color='k', ms=18, mew=2)
    d.set_yticks(range(len(cols)))
    d.set_yticklabels([EST_LABELS[k].replace('(start)', '(trough)').replace('(end)', '(peak)') for k in cols])
    d.invert_yaxis()
    _ap(d, x, 'x')
    d.set_title('D  source position by estimator (green: from the flow; grey: from the signal alone)', loc='left', fontsize=cfg.style.font)
    e_ax = fig.add_subplot(gs[1, 3:])
    _mean_field(e_ax, B, A, cfg, 'rise')
    e_ax.set_title('E  mean field of all rises on the mean increment', loc='left', fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, 'release', cfg, B)


def _mean_field(ax, B, A, cfg, kind):
    T = A['R'] if kind == 'rise' else A['F']
    f1c = 'f1' if kind == 'rise' else 'fw'
    if not len(T):
        return
    fr = np.concatenate([np.arange(int(e.f0), int(getattr(e, f1c)) + 1) for e in T.itertuples()])
    d = _nanmean(np.stack([KI._level(B['X'], int(getattr(e, f1c)), 2) - KI._level(B['X'], int(e.f0), 2) for e in T.itertuples()]), 0)
    lim = np.nanpercentile(np.abs(d), 99.5)
    _image(ax, d, B, cmap=CM['fluc'], vmin=-lim, vmax=lim)
    _quiver(ax, B, _nanmean(B['u']['u_x'][fr], 0), _nanmean(B['u']['u_y'][fr], 0), color='k', width=0.005)
    ok = np.isfinite(T['x_focus']) & np.isfinite(T['y_focus']) & T['y_focus'].between(B['y_um'][0], B['y_um'][-1])
    ax.plot(T.loc[ok, 'x_focus'], T.loc[ok, 'y_focus'], '^' if kind == 'rise' else 'v',
            color=cfg.style.source_color if kind == 'rise' else cfg.style.sink_color, mec='k', mew=0.6, ms=8)
    for xv in T['x_flow'].dropna():
        ax.axvline(xv, color=cfg.style.source_color if kind == 'rise' else cfg.style.sink_color, lw=0.6, alpha=0.6)
    _space(ax, B)


def fig_sink(B: dict, A: dict, cfg: Config):
    """Where the flow converges after each peak, and how that differs from the source. (A) mean u_x(x) over the sink
    window of each fall (+ → − flip = sink). (B) mean field of all falls on the mean signal lost. (C) source and
    sink of each cycle joined by a line, per estimator. (D) sink − source offsets and sink − signal-peak."""
    apply_style(cfg)
    K, Fa, C = A['K'], A['F'], A['C']
    fig = plt.figure(figsize=(cfg.style.width, 7.2))
    gs = fig.add_gridspec(2, 6)
    a = fig.add_subplot(gs[0, :2])
    _profiles(a, K, Fa, 'fw', cfg, cfg.style.fall_color)
    a.set_ylabel(f'mean u_x, first {cfg.release.sink_win_s:g} s of the fall (µm/s)')
    a.set_title('A  flow: + in front, − behind = sink', loc='left', fontsize=cfg.style.font)
    b = fig.add_subplot(gs[0, 2:])
    _mean_field(b, B, A, cfg, 'fall')
    b.set_title('B  mean field of all falls on the mean signal change', loc='left', fontsize=cfg.style.font)
    c = fig.add_subplot(gs[1, :3])
    pairs = (('x_source', 'x_sink', 'u_x sign flip'), ('x_source_focus', 'x_sink_focus', '2-D focus'), ('x_inc', 'x_dec', 'ΔS peak (signal only)'),
             ('x_peak_peak', 'x_peak_after', 'S-profile peak: at the peak → after'))
    if len(C):
        for i, (s, k, lab) in enumerate(pairs):
            for r in C.itertuples():
                xs, xk = getattr(r, s), getattr(r, k)
                c.plot([xs, xk], [i - 0.18, i + 0.18], color='0.6', lw=0.8)
            c.plot(C[s], np.full(len(C), i - 0.18), '^', color=cfg.style.source_color, mec='k', mew=0.4, ms=6)
            c.plot(C[k], np.full(len(C), i + 0.18), 'v', color=cfg.style.sink_color, mec='k', mew=0.4, ms=6)
        c.set_yticks(range(len(pairs)))
        c.set_yticklabels([p[2] for p in pairs])
        c.invert_yaxis()
    _ap(c, K['x'], 'x')
    c.set_title('C  ▲ source (rise) → ▼ sink (following fall), each cycle', loc='left', fontsize=cfg.style.font)
    d = fig.add_subplot(gs[1, 3:])
    cols = (('offset_flow', 'sink − source\n(u_x flip)'), ('offset_focus', 'sink − source\n(2-D focus)'), ('offset_signal', 'lost − gained\npeak (signal)'),
            ('peak_drift', 'S-peak drift\nduring fall'), ('src_minus_inc', 'source −\nΔS peak'), ('sink_minus_peak', 'sink −\nS peak'))
    rng = np.random.default_rng(0)
    if len(C):
        for i, (cn, lab) in enumerate(cols):
            v = C[cn].to_numpy(float)
            d.plot(i + rng.uniform(-0.12, 0.12, v.size), v, 'o', color='0.3', ms=5, alpha=0.8)
            s = RL.paired_stats(v)
            d.errorbar(i + 0.3, s['median'], yerr=[[s['median'] - s['lo']], [s['hi'] - s['median']]] if np.isfinite(s['lo']) else None,
                       fmt='s', color='k', ms=5, capsize=3)
        d.set_xticks(range(len(cols)))
        d.set_xticklabels([c_[1] for c_ in cols], fontsize=cfg.style.font - 2)
    d.axhline(0, color='0.5', lw=0.6)
    d.set_ylabel('µm (+ = posterior)')
    d.set_title('D  paired differences (■ median, 95 % bootstrap CI)', loc='left', fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, 'sink', cfg, B)


def fig_tracks(B: dict, A: dict, cfg: Config):
    """Through every cycle, aligned to the signal peak. (A) position of the dominant u_x sign flip (▲ green when it
    is a source, ▼ red when a sink) and of the signal-profile maximum (black). (B) the spreading / converging index:
    its zero crossing against the signal peak (0 s). (C) flip position against the signal-profile peak."""
    apply_style(cfg)
    fig, ax = plt.subplots(1, 3, figsize=(cfg.style.width, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1.2, 1]))
    xs, ys = [], []
    for c in A['cyc'].itertuples():
        tr = A['tracks'][c.rise]
        tt = tr['t'] - c.tp
        ax[0].plot(tt, tr['x_peak'], color='k', lw=0.6, alpha=0.6)
        for kind, mk, col in ((1, '^', cfg.style.source_color), (-1, 'v', cfg.style.sink_color)):
            m = tr['kind'] == kind
            ax[0].plot(tt[m], tr.loc[m, 'x_flip'], mk, color=col, ms=2.5, alpha=0.6)
        ax[1].plot(tt, tr['out'], color='0.4', lw=0.7, alpha=0.7)
        xs.append(tr['x_peak'].to_numpy(float))
        ys.append(tr['x_flip'].to_numpy(float))
    ax[0].axvline(0, color='k', lw=0.6, ls='--')
    ax[0].set_xlabel('time from the signal peak (s)')
    _ap(ax[0], A['K']['x'], 'y')
    ax[0].set_xlim(-30, 45)
    ax[0].set_title('A  sign flip of u_x (▲ source, ▼ sink) and S-profile peak (line)', loc='left', fontsize=cfg.style.font)
    ax[1].axvline(0, color='k', lw=0.6, ls='--')
    ax[1].axhline(0, color='0.5', lw=0.6)
    ax[1].set_xlim(-30, 45)
    ax[1].set_xlabel('time from the signal peak (s)')
    ax[1].set_ylabel('spreading (+) / converging (−) (µm/s)')
    lat = A['latency']['latency_s'].dropna()
    ax[1].set_title(f"B  flips {lat.median():+.1f} s from the peak (median, n = {len(lat)})" if len(lat) else 'B', loc='left', fontsize=cfg.style.font)
    if xs:
        X, Y = np.concatenate(xs), np.concatenate(ys)
        ok = np.isfinite(X) & np.isfinite(Y)
        ax[2].plot(X[ok], Y[ok], '.', color='0.3', ms=2, alpha=0.4)
        lo, hi = np.nanpercentile(np.r_[X[ok], Y[ok]], [1, 99]) if ok.any() else (0, 1)
        ax[2].plot([lo, hi], [lo, hi], color='k', lw=0.7)
        if ok.sum() > 5:
            ax[2].set_title(f'C  r = {np.corrcoef(X[ok], Y[ok])[0, 1]:.2f}, median |Δ| = {np.median(np.abs(X[ok] - Y[ok])):.1f} µm', loc='left', fontsize=cfg.style.font)
    ax[2].set_xlabel('S-profile peak (µm)')
    ax[2].set_ylabel('u_x sign flip (µm)')
    fig.tight_layout()
    return _save(fig, 'tracks', cfg, B)


# ============================================================================= 6. kinetics
def fig_rates(B: dict, A: dict, cfg: Config):
    """Per-position kinetics. (A) decay rate λ(x) of each fall (thin) and the median (thick). (B) model-free
    half-time of each fall. (C) half-time of each rise. (D) decay-rate map (median over falls) and (E) the mean
    amplitude map, for reference. (F) example log-decays at five positions of the largest fall."""
    apply_style(cfg)
    K, FR, RR, FRc, het = A['K'], A['FR'], A['RR'], A['FRc'], A['het']
    x, xc = K['x'], FRc['x']
    fig = plt.figure(figsize=(cfg.style.width, 7.4))
    gs = fig.add_gridspec(2, 6)
    a = fig.add_subplot(gs[0, :2])
    for row in FRc['lam']:
        a.plot(xc, row, color=cfg.style.fall_color, lw=0.7, alpha=0.5)
    a.plot(xc, het['profile'], color='k', lw=2.2)
    a.axhline(0, color='0.5', lw=0.6)
    _ap(a, x, 'x')
    a.set_ylabel('decay rate λ (1/s)')
    a.set_title(f"A  falls: split-half r = {het['split_r']:.2f}, p = {het['p']:.3g}", loc='left', fontsize=cfg.style.font)
    b = fig.add_subplot(gs[0, 2:4])
    for row in FRc['t_half']:
        b.plot(xc, row, color=cfg.style.fall_color, lw=0.7, alpha=0.5)
    b.plot(xc, np.nanmedian(FRc['t_half'], 0) if np.isfinite(FRc['t_half']).any() else np.full(xc.size, np.nan), color='k', lw=2.2)
    _ap(b, x, 'x')
    b.set_ylabel('time to half amplitude (s)')
    b.set_title('B  falls: half-time (no model)', loc='left', fontsize=cfg.style.font)
    c = fig.add_subplot(gs[0, 4:])
    th, xr = KI.coarsen(RR['t_half'], x, cfg.kin.coarse)
    for row in th:
        c.plot(xr, row, color=cfg.style.rise_color, lw=0.7, alpha=0.5)
    if np.isfinite(th).any():
        c.plot(xr, np.nanmedian(th, 0), color='k', lw=2.2)
    _ap(c, x, 'x')
    c.set_ylabel('time to half of the local rise (s)')
    c.set_title('C  rises: half-time', loc='left', fontsize=cfg.style.font)
    PR = A['PR']
    d = fig.add_subplot(gs[1, :2])
    lm = np.where(PR['n'] >= max(2, int(0.4 * PR['lam'].shape[0])), PR['lam_map'], np.nan)
    v = lm[np.isfinite(lm)]
    im = _image(d, lm, B, cmap='viridis', vmin=np.percentile(v, 2) if v.size else 0, vmax=np.percentile(v, 98) if v.size else 1)
    plt.colorbar(im, ax=d, fraction=0.03).set_label('λ (1/s)')
    d.set_title('D  decay rate per pixel (median over falls)', loc='left', fontsize=cfg.style.font)
    e = fig.add_subplot(gs[1, 2:4])
    am = _nanmean(PR['amp'], 0)
    im = _image(e, np.where(B['mask'], am, np.nan), B, auto=True, ylabel=False)
    plt.colorbar(im, ax=e, fraction=0.03).set_label('amplitude above floor')
    e.set_title('E  mean signal above the floor at the peaks', loc='left', fontsize=cfg.style.font)
    f = fig.add_subplot(gs[1, 4:])
    falls = A['EV']['used'][A['EV']['used'].kind == 'fall']
    if len(falls):
        ev = falls.sort_values('amp').iloc[-1]
        Ss = RL.smooth_profile(K['S'], cfg.release.smooth_um)
        Y = Ss[int(ev.f0):int(ev.f1) + 1] - FR['floor'][None]
        amp = FR['amp'][list(FR['ids']).index(ev.id)]
        good = np.flatnonzero(np.isfinite(amp) & (amp >= cfg.kin.min_amp_frac * np.nanmax(amp)))
        if good.size:
            pick = good[np.linspace(0, good.size - 1, 5).round().astype(int)]
            tt = np.arange(Y.shape[0]) * B['dt']
            for j, col in zip(pick, plt.cm.viridis(np.linspace(0, 0.9, pick.size))):
                with np.errstate(invalid='ignore', divide='ignore'):
                    f.plot(tt, np.log(np.where(Y[:, j] > 0, Y[:, j], np.nan) / amp[j]), color=col, lw=1.2, label=f'{x[j]:.0f} µm')
            f.legend(title='A-P', fontsize=cfg.style.font - 2)
        f.set_title(f'F  {ev.id}: ln of the signal above floor', loc='left', fontsize=cfg.style.font)
    f.set_xlabel('time from the peak (s)')
    f.set_ylabel('ln (S − b) / A')
    fig.tight_layout()
    return _save(fig, 'rates', cfg, B)


def fig_profiles(B: dict, A: dict, cfg: Config, max_n: int = 8, n_t: int = 6):
    """Shape of the A-P signal profile through each fall, at six times through the sink window (dark → light).

    What is plotted is the part of the signal that this fall removes: the profile minus the profile at the trough
    that ends the fall (so a standing background, or a bright region that does not take part, drops out).
    For every fall, two panels. Top: that profile in signal units, so you see it shrink. Bottom: the
    same profiles each divided by its own maximum, so only the *shape* is left: curves that lie on top of each other
    = the shape did not change (same decay rate everywhere); later curves wider = the peak is losing signal faster
    than the flanks; later curves narrower = the flanks are losing faster than the peak, or signal is being carried
    towards the peak. The title gives the width at half maximum at the start and at the end; the red line is the
    sink of the apparent flow. Maximum and width are those of the bump the sink sits on (``release.near``)."""
    apply_style(cfg)
    K, Fa = A['K'], A['F'].head(max_n)
    x = K['x']
    n = max(len(Fa), 1)
    nc = min(4, n)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(2 * nr, nc, figsize=(cfg.style.width, nr * 4.4), squeeze=False, sharex=True)
    Ss = RL.smooth_profile(K['S'], cfg.release.smooth_um)
    for a in axs.ravel():
        a.axis('off')
    for k, e in enumerate(Fa.itertuples()):
        top, bot = axs[2 * (k // nc), k % nc], axs[2 * (k // nc) + 1, k % nc]
        fs = int(min(e.fw, e.f0 + 0.6 * (e.f1 - e.f0)))            # stay clear of the end, where little is left
        fr = np.linspace(int(e.f0), fs, n_t).round().astype(int)
        ws = []
        ref = e.x_flow if np.isfinite(e.x_flow) else A.get('x_ref')
        win = cfg.release.peak_win_um
        b = KI._level(Ss, int(e.f1), cfg.kin.pad_frames)            # the profile at the trough that ends this fall
        for f, col in zip(fr, plt.cm.plasma(np.linspace(0, 0.85, n_t))):
            p = Ss[f] - b
            pn = RL.near(p, x, ref, win)                    # the bump next to the sink
            lab = f"{(f - e.f0) * B['dt']:.0f} s"
            top.plot(x, p, color=col, lw=1.2, label=lab)
            bot.plot(x, p / np.nanmax(pn), color=col, lw=1.2, label=lab)
            ws.append(RL.half_width(pn, x))
        for a in (top, bot):
            a.axis('on')
            _ap(a, x, 'x', label=False)
            if np.isfinite(e.x_flow):
                a.axvline(e.x_flow, color=cfg.style.sink_color, lw=0.8)
        bot.set_ylim(0, 1.4)
        bot.axhline(0.5, color='0.7', lw=0.6, ls=':')
        d = ws[-1] - ws[0]
        word = 'broadens' if d > 3 else ('narrows' if d < -3 else 'keeps its shape')
        top.set_title(f'{e.id}: width {ws[0]:.0f} → {ws[-1]:.0f} µm ({word})', fontsize=cfg.style.font)
        if k % nc == 0:
            top.set_ylabel('signal still to be lost')
            bot.set_ylabel('same, ÷ its maximum')
        if k // nc == nr - 1 or k + nc >= len(Fa):
            bot.set_xlabel('A-P (µm)')
    axs[0, 0].legend(fontsize=cfg.style.font - 3, title='after the peak', ncol=2)
    fig.tight_layout()
    return _save(fig, 'profiles', cfg, B)


def scenario_table(fc=None, kinds=None, win_s: float = 20.0):
    """What each scenario of ``synthetic.SCENARIOS`` does over the first ``win_s`` seconds, in the same terms as the
    measurements on the recording: where the apparent flow puts its sink (or source) relative to the starting peak,
    how far the signal maximum moves, the change of width at half maximum, the fractional rate of change at the
    sink and in its flanks (20–40 µm away), whether any position gains signal, and the change of the total signal."""
    import pandas as pd
    from . import estimate as E_
    from . import synthetic as SY
    from .config import ReleaseCfg
    rc = ReleaseCfg()
    rows = []
    for kind in (kinds or SY.SCENARIOS):
        sc = SY.scenario_1d(kind)
        S, x, t = sc['S'], sc['x'], sc['t']
        dt = t[1] - t[0]
        n = int(round(win_s / dt))
        u = E_.flow_1d(S, dt, fc)
        um = _nanmean(u[:n + 1], 0)
        snk, src = RL.step_locate(um, x, -1, rc), RL.step_locate(um, x, +1, rc)
        kind_flow = 'sink' if np.nan_to_num(snk['score'], nan=-1) >= np.nan_to_num(src['score'], nan=-1) else 'source'
        xs = snk['x'] if kind_flow == 'sink' else src['x']
        if max(np.nan_to_num(snk['score'], nan=0), np.nan_to_num(src['score'], nan=0)) < 0.2:      # no sign flip to speak of
            kind_flow, xs = 'one-way flow', RL.peak_pos(S[n // 2], x)
        with np.errstate(invalid='ignore', divide='ignore'):
            rate = np.gradient(S, axis=0) / dt / S
        r = np.nanmean(rate[:n + 1], 0)
        near, fl = np.abs(x - xs) <= 8, (np.abs(x - xs) >= 20) & (np.abs(x - xs) <= 40)
        rows.append({'scenario': sc['label'].replace('\n', ' '), 'apparent flow shows a': kind_flow,
                     'its position − starting peak (µm)': xs - sc['x0'], 'signal maximum moves by (µm)': RL.peak_pos(S[n], x) - RL.peak_pos(S[0], x),
                     'width change (%)': 100 * (RL.half_width(S[n], x) / RL.half_width(S[0], x) - 1),
                     'rate at the sink / maximum (1/s)': float(np.nanmean(r[near])), 'rate in the flanks (1/s)': float(np.nanmean(r[fl])),
                     'some position gains signal': bool((S[n] - S[0]).max() > 0.01 * S[0].max()),
                     'total signal change (%)': 100 * (S[n].sum() / S[0].sum() - 1)})
    return pd.DataFrame(rows)


def fig_scenarios(cfg: Config, kinds=None, win_s: float = 20.0):
    """Atlas: one column per scenario, all starting from the same bump that is brightest at 75 µm. Rows: (1) what was
    put in: the loss rate λ(x) (purple) and the transport velocity u(x) (orange); (2) the signal; (3) the apparent
    flow u_x the estimator reports, with its sink ▼ or source ▲; (4) the fractional rate of change (dS/dt)/S;
    (5) the profile at six times over the first 20 s, each divided by its own maximum (the plot of §9b)."""
    apply_style(cfg)
    from . import estimate as E_
    from . import synthetic as SY
    kinds = list(kinds or SY.SCENARIOS)
    fig, ax = plt.subplots(5, len(kinds), figsize=(cfg.style.width, 10.5), squeeze=False)
    tab = scenario_table(cfg.flow, kinds, win_s).set_index(np.arange(len(kinds)))
    for j, kind in enumerate(kinds):
        sc = SY.scenario_1d(kind)
        S, x, t = sc['S'], sc['x'], sc['t']
        dt = t[1] - t[0]
        n = int(round(win_s / dt))
        a = ax[0, j]
        a.plot(x, sc['lam'], color=cfg.style.fall_color, lw=1.6)
        a.set_ylim(-0.005, 0.13)
        a2 = a.twinx()
        a2.plot(x, sc['u'], color=cfg.style.rise_color, lw=1.6)
        a2.set_ylim(-0.75, 0.75)
        a2.axhline(0, color='0.8', lw=0.5)
        a.axvline(sc['x0'], color='k', lw=0.6, ls=':')
        _ap(a, x, 'x', label=False)
        a.set_title(sc['label'], fontsize=cfg.style.font - 1)
        if j == 0:
            a.set_ylabel('loss rate λ (1/s)', color=cfg.style.fall_color)
        else:
            a.set_yticklabels([])
        if j == len(kinds) - 1:
            a2.set_ylabel('velocity u (µm/s)', color=cfg.style.rise_color)
        else:
            a2.set_yticklabels([])
        u = E_.flow_1d(S, dt, cfg.flow)
        with np.errstate(invalid='ignore', divide='ignore'):
            rate = np.where(S >= 0.15 * S.max(), np.gradient(S, axis=0) / dt / S, np.nan)
        for row, (M, cmap, v0, v1) in enumerate(((S, CM['signal'], 0, 1), (u, CM['fluc'], -0.8, 0.8), (rate, CM['div'], -0.1, 0.1)), 1):
            im = ax[row, j].imshow(M.T, aspect='auto', cmap=cmap, vmin=v0, vmax=v1, extent=[t[0], t[-1], x[-1], x[0]])
            _ap(ax[row, j], x, 'y', label=(j == 0))
            ax[row, j].axhline(sc['x0'], color='k' if row > 1 else 'w', lw=0.5, ls=':')
            if j:
                ax[row, j].set_yticklabels([])
            if j == len(kinds) - 1:
                plt.colorbar(im, ax=ax[row, j], fraction=0.08, pad=0.04).set_label(('', 'signal', 'apparent u_x (µm/s)', 'rate (1/s)')[row])
            ax[row, j].set_xticklabels([])
        r = tab.loc[j]
        xs = r['its position − starting peak (µm)'] + sc['x0']
        if np.isfinite(xs) and r['apparent flow shows a'] != 'one-way flow':
            ax[2, j].plot(0.5 * win_s, xs, 'v' if r['apparent flow shows a'] == 'sink' else '^', mec='k', mew=0.5, ms=7,
                          color=cfg.style.sink_color if r['apparent flow shows a'] == 'sink' else cfg.style.source_color)
        ax[3, j].set_xticklabels(ax[3, j].get_xticks().astype(int))
        ax[3, j].set_xlabel('time (s)')
        a = ax[4, j]
        for f, col in zip(np.linspace(0, n, 6).round().astype(int), plt.cm.plasma(np.linspace(0, 0.85, 6))):
            a.plot(x, S[f] / S[f].max(), color=col, lw=1.1)
        a.axvline(sc['x0'], color='k', lw=0.6, ls=':')
        a.axhline(0.5, color='0.7', lw=0.6, ls=':')
        _ap(a, x, 'x')
        a.set_xlim(20, 130)
        w = r['width change (%)']
        a.set_title(f"width {w:+.0f} %" + ('  (broadens)' if w > 5 else '  (narrows)' if w < -5 else '  (same shape)'), fontsize=cfg.style.font - 1)
        if j == 0:
            a.set_ylabel('profile ÷ its maximum')
        else:
            a.set_yticklabels([])
    ax[1, 0].set_ylabel('signal\nA-P (µm)')
    ax[2, 0].set_ylabel('apparent flow u_x\nA-P (µm)')
    ax[3, 0].set_ylabel('rate of change\nA-P (µm)')
    fig.tight_layout()
    return _save(fig, 'scenarios', cfg)


def fig_models(B: dict, A: dict, cfg: Config, cycle: int | None = None, pad_s: float = 8.0):
    """Measured u_x of one cycle next to the apparent flow of each no-transport model through the same estimator
    (top), and the residual measured − model (bottom). Default cycle: the largest rise."""
    apply_style(cfg)
    K, KM, cyc = A['K'], A['KM'], A['cyc']
    names = [k for k in KI.MODELS if k in KM]
    fig, ax = plt.subplots(2, len(names) + 1, figsize=(cfg.style.width, 5.6), sharex=True, sharey=True, squeeze=False)
    if not len(cyc) or not names:
        return fig
    c = cyc.sort_values('rise_amp').iloc[-1] if cycle is None else cyc.iloc[cycle]
    pad = int(round(pad_s / B['dt']))
    nw = int(round(2 * cfg.release.sink_win_s / B['dt']))
    f0, f1 = max(0, int(c.f0) - pad), min(B['T'] - 1, min(int(c.f1), int(c.fp) + nw) + pad)
    tt = K['t'][f0:f1 + 1] - c.tp
    ext = [tt[0], tt[-1], K['x'][-1], K['x'][0]]
    lim = _ulim(K['ux'][f0:f1 + 1], cfg)
    ax[0, 0].imshow(K['ux'][f0:f1 + 1].T, aspect='auto', cmap=CM['fluc'], vmin=-lim, vmax=lim, extent=ext)
    ax[0, 0].set_title('measured u_x', fontsize=cfg.style.font)
    Ss = RL.smooth_profile(K['S'][f0:f1 + 1], cfg.release.smooth_um)
    ax[1, 0].imshow(Ss.T, aspect='auto', cmap=CM['signal'], extent=ext)
    ax[1, 0].set_title('signal', fontsize=cfg.style.font)
    cmp = A['cmp']
    for j, name in enumerate(names, 1):
        M = KM[name]['ux'][f0:f1 + 1]
        ax[0, j].imshow(M.T, aspect='auto', cmap=CM['fluc'], vmin=-lim, vmax=lim, extent=ext)
        rr = cmp[(cmp.model == name) & (cmp.id.isin([c.rise, c.fall]))].set_index('kind')['r2']
        ax[0, j].set_title(f"{name}\nR²: rise {rr.get('rise', np.nan):.2f}, fall {rr.get('fall', np.nan):.2f}", fontsize=cfg.style.font)
        im = ax[1, j].imshow((K['ux'][f0:f1 + 1] - M).T, aspect='auto', cmap=CM['fluc'], vmin=-lim, vmax=lim, extent=ext)
        ax[1, j].set_title('measured − model', fontsize=cfg.style.font)
    for a in ax.ravel():
        a.axvline(0, color='k', lw=0.6, ls='--')
    for a in ax[1]:
        a.set_xlabel('time from the signal peak (s)')
    for a in ax.ravel():
        _ap(a, K['x'], 'y', label=False)
    for a in ax[:, 0]:
        a.set_ylabel('A-P (µm)')
    plt.colorbar(im, ax=ax[:, -1], fraction=0.04, pad=0.02).set_label('u_x (µm/s)')
    fig.suptitle(f"{B['name']}: cycle {c.rise} → {c.fall}", y=1.0)
    return _save(fig, 'models', cfg, B)


def fig_model_scores(B: dict, A: dict, cfg: Config):
    """(A) fraction of the measured u_x kymograph each no-transport model reproduces, per event (dots) and pooled
    (bars). (B) sink / source position in each model's apparent flow against the measured one."""
    apply_style(cfg)
    cmp, MS = A['cmp'], A['MS']
    fig, ax = plt.subplots(1, 3, figsize=(cfg.style.width, 3.6), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    names = [k for k in KI.MODELS if len(cmp) and k in set(cmp.model)]
    rng = np.random.default_rng(0)
    for i, name in enumerate(names):
        for k, kind in enumerate(('rise', 'fall')):
            d = cmp[(cmp.model == name) & (cmp.kind == kind)]
            xpos = i + (k - 0.5) * 0.4
            pooled = d[d.id == 'pooled']['r2']
            ax[0].bar(xpos, float(pooled.iloc[0]) if len(pooled) else np.nan, 0.36, color=cfg.style.rise_color if kind == 'rise' else cfg.style.fall_color,
                      alpha=0.45, label=f'{kind}s' if i == 0 else None)
            v = d[d.id != 'pooled']['r2'].to_numpy(float)
            ax[0].plot(xpos + rng.uniform(-0.1, 0.1, v.size), np.clip(v, -0.5, 1), 'o', color='k', ms=3, alpha=0.7)
    ax[0].set_xticks(range(len(names)))
    ax[0].set_xticklabels(names)
    ax[0].axhline(1, color='0.5', lw=0.6, ls=':')
    ax[0].axhline(0, color='0.5', lw=0.6)
    ax[0].set_ylim(-0.55, 1.05)
    ax[0].set_ylabel('R² of measured u_x (vs "no flow")')
    ax[0].legend()
    ax[0].set_title('A  how much of the flow no-transport models reproduce', loc='left', fontsize=cfg.style.font)
    for a, kind, lab in ((ax[1], 'fall', 'sink'), (ax[2], 'rise', 'source')):
        if len(MS):
            for name in names:
                d = MS[(MS.model == name) & (MS.kind == kind)]
                a.plot(d['x_obs'], d['x_model'], 'o', color=MODEL_COLORS.get(name, 'k'), ms=4.5, alpha=0.8, label=name)
            v = MS[MS.kind == kind][['x_obs', 'x_model']].to_numpy(float)
            if np.isfinite(v).any():
                lo, hi = np.nanmin(v) - 3, np.nanmax(v) + 3
                a.plot([lo, hi], [lo, hi], color='k', lw=0.7)
        a.set_xlabel(f'measured {lab} (µm)')
        a.set_ylabel(f"model's {lab} (µm)")
        a.set_title(f"{'B' if kind == 'fall' else 'C'}  {lab} position", loc='left', fontsize=cfg.style.font)
    ax[1].legend(fontsize=cfg.style.font - 2)
    fig.tight_layout()
    return _save(fig, 'model_scores', cfg, B)


def fig_signatures(B: dict, A: dict, cfg: Config):
    """What local loss cannot produce. (A) redistribution index of each fall (0 = every position loses). (B) relative
    rate at the sink against the flanks (above the diagonal = the sink loses more slowly). (C) convergence speed of
    fine structure against the flow's own convergence speed (on the diagonal = structure moves with the flow).
    (D) width of the profile against its amplitude through each fall (arrow = time)."""
    apply_style(cfg)
    SG, K = A['SG'], A['K']
    fig, ax = plt.subplots(1, 4, figsize=(cfg.style.width, 3.5))
    if not len(SG):
        return fig
    ax[0].bar(range(len(SG)), SG['index'], color=cfg.style.fall_color, alpha=0.7)
    ax[0].set_xticks(range(len(SG)))
    ax[0].set_xticklabels(SG['id'], rotation=90, fontsize=cfg.style.font - 2)
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel('redistribution index')
    ax[0].set_title('A  gains cancelling losses', loc='left', fontsize=cfg.style.font)
    ax[1].plot(SG['rate_flank'], SG['rate_sink'], 'o', color=cfg.style.fall_color, mec='k', mew=0.4)
    v = SG[['rate_flank', 'rate_sink']].to_numpy(float)
    if np.isfinite(v).any():
        lo, hi = np.nanmin(v) * 1.15, max(np.nanmax(v), 0) + 0.005
        ax[1].plot([lo, hi], [lo, hi], color='k', lw=0.7)
    ax[1].axhline(0, color='0.5', lw=0.6)
    ax[1].set_xlabel('relative rate in the flanks (1/s)')
    ax[1].set_ylabel('relative rate at the sink (1/s)')
    ax[1].set_title('B  does the sink gain?', loc='left', fontsize=cfg.style.font)
    ax[2].plot(SG['u_conv'], SG['feat_conv'], 'o', color=cfg.style.fall_color, mec='k', mew=0.4)
    hi = np.nanmax(np.abs(SG[['u_conv', 'feat_conv']].to_numpy(float))) * 1.15 if np.isfinite(SG['u_conv']).any() else 1
    ax[2].plot([0, hi], [0, hi], color='k', lw=0.7)
    ax[2].axhline(0, color='0.5', lw=0.6)
    ax[2].set_xlabel('flow convergence (µm/s)')
    ax[2].set_ylabel('fine-structure convergence (µm/s)')
    ax[2].set_title('C  does structure move?', loc='left', fontsize=cfg.style.font)
    b = A['FR']['floor']
    for e in A['F'].itertuples():
        fs = int(min(e.fw, e.f0 + 0.6 * (e.f1 - e.f0)))
        b_ev = KI._level(RL.smooth_profile(K['S'], cfg.release.smooth_um), int(e.f1), cfg.kin.pad_frames)
        wa = KI.width_amp(K['S'], b_ev, int(e.f0), fs, K['x'], cfg.release.smooth_um, e.x_flow, cfg.release.peak_win_um)
        ax[3].plot(wa['amp'], wa['width'], color=cfg.style.fall_color, lw=0.9, alpha=0.7)
        ax[3].plot(wa['amp'].iloc[0], wa['width'].iloc[0], 'o', color='k', ms=3)
    ax[3].set_xlabel('amplitude above the trough profile')
    ax[3].set_ylabel('width at half maximum (µm)')
    ax[3].invert_xaxis()
    ax[3].set_title('D  width as it decays (● = peak)', loc='left', fontsize=cfg.style.font)
    fig.tight_layout()
    return _save(fig, 'signatures', cfg, B)


# ============================================================================= 7. u_x, sources / sinks and the local rate, side by side
def _rate_of(B, A, cfg):
    if 'RK' not in A:
        A['RK'] = KI.rate_kymo(A['K']['S'], B['dt'], B['ok'], cfg.kin.floor_pct, cfg.release.smooth_um, cfg.flow.sigma_w_t,
                               cfg.kin.min_amp_frac)
    return A['RK']


def _marks(ax, B, A, cfg, ms=6):
    """▲ source of each rise and ▼ sink of each fall, at the middle of the window they were measured over."""
    R_, F_ = A['R'], A['F']
    if len(R_):
        ax.plot(R_['t0'] + 0.5 * R_['duration_s'], R_['x_flow'], '^', color=cfg.style.source_color, mec='k', mew=0.5, ms=ms)
    if len(F_):
        ax.plot(B['t'][F_['f0']] + 0.5 * (B['t'][F_['fw']] - B['t'][F_['f0']]), F_['x_flow'], 'v', color=cfg.style.sink_color,
                mec='k', mew=0.5, ms=ms)


def fig_rate_kymo(B: dict, A: dict, cfg: Config, t_lim=None, r_lim: float | None = None, d_lim: float | None = None):
    """Four kymographs on one time axis: the signal; u_x; the rate of change of the signal as a fraction of the
    signal, (dS/dt)/(S − b) (red = growing, blue = decaying; decay rate = −value); and the plain dS/dt. ▲ source and
    ▼ sink of each event are drawn on every panel; the black line is the A-P position of the signal maximum."""
    apply_style(cfg)
    K, RK = A['K'], _rate_of(B, A, cfg)
    t, x = K['t'], K['x']
    fig, ax = plt.subplots(4, 1, figsize=(cfg.style.width, 4 * cfg.style.row_h), sharex=True)
    _kymo(ax[0], K['S'], t, x, CM['signal'], B['s_lo'], B['s_hi'], 'ΔR/R₀')
    lim = _ulim(K['ux'], cfg)
    _kymo(ax[1], K['ux'], t, x, CM['fluc'], -lim, lim, 'u_x (µm/s)\n+ = to the tail')
    rl = r_lim or (np.nanpercentile(np.abs(RK['rate']), 98) if np.isfinite(RK['rate']).any() else 0.1)
    _kymo(ax[2], RK['rate'], t, x, CM['div'], -rl, rl, 'rate (1/s)\n+ grows, − decays')
    dl = d_lim or (np.nanpercentile(np.abs(RK['dSdt']), 99.5) if np.isfinite(RK['dSdt']).any() else 1)
    _kymo(ax[3], RK['dSdt'], t, x, CM['div'], -dl, dl, 'dS/dt (ΔR/R₀ per s)')
    xp = np.array([RL.profile_peak(K['S'], f, x, cfg.release, pad=3, x_ref=A.get('x_ref')) for f in range(B['T'])])
    xp[~np.isfinite(RK['rate']).any(1)] = np.nan
    for a, title in zip(ax, ('signal', 'apparent flow u_x  (▲ source, ▼ sink)', 'rate of change as a fraction of the signal: (dS/dt) / (S − b)',
                             'rate of change in signal units: dS/dt')):
        _event_lines(a, A['EV'], cfg)
        _marks(a, B, A, cfg)
        a.set_title(title, loc='left', fontsize=cfg.style.font)
    # for a in ax[1:]:
    #     a.plot(t, xp, color='k', lw=0.7)
    ax[-1].set_xlabel('time from the food encounter (s)')
    if t_lim:
        ax[0].set_xlim(*t_lim)
    fig.tight_layout()
    return _save(fig, 'rate_kymo', cfg, B)


def fig_cycles_rate(B: dict, A: dict, cfg: Config, pad_s: float = 10.0, max_n: int = 8, r_lim: float | None = None):
    """Every rise → fall cycle, time from the signal peak (dashed line): u_x (top of each pair) and the fractional
    rate of change (bottom), with the source ▲, the sink ▼ and the signal maximum (black line) on both."""
    apply_style(cfg)
    K, RK, cyc = A['K'], _rate_of(B, A, cfg), A['cyc'].head(max_n)
    n = len(cyc)
    if not n:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, 'no rise → fall cycles', ha='center')
        return fig
    nc = min(4, n)
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(2 * nr, nc, figsize=(cfg.style.width, nr * 4.6), squeeze=False)
    lim = _ulim(K['ux'], cfg)
    rl = r_lim or (np.nanpercentile(np.abs(RK['rate']), 98) if np.isfinite(RK['rate']).any() else 0.1)
    R_, F_ = A['R'].set_index('id'), A['F'].set_index('id')
    pad = int(round(pad_s / B['dt']))
    nw = int(round(cfg.release.sink_win_s / B['dt']))
    for a in axs.ravel():
        a.axis('off')
    for k, c in enumerate(cyc.itertuples()):
        f0, f1 = max(0, c.f0 - pad), min(B['T'] - 1, min(c.f1, c.fp + 2 * nw) + pad)
        tt = K['t'][f0:f1 + 1] - c.tp
        ext = [tt[0], tt[-1], K['x'][-1], K['x'][0]]
        tr = A['tracks'][c.rise]
        for row, (M, cmap, v, lab) in enumerate(((K['ux'], CM['fluc'], lim, 'u_x (µm/s)'), (RK['rate'], CM['div'], rl, 'rate (1/s)'))):
            a = axs[2 * (k // nc) + row, k % nc]
            a.axis('on')
            im = a.imshow(M[f0:f1 + 1].T, aspect='auto', cmap=cmap, vmin=-v, vmax=v, extent=ext)
            a.plot(tr['t'] - c.tp, tr['x_peak'], color='k', lw=0.9)
            a.axvline(0, color='k', lw=0.7, ls='--')
            if c.rise in R_.index and np.isfinite(R_.loc[c.rise, 'x_flow']):
                a.plot(0.5 * (c.t0 - c.tp), R_.loc[c.rise, 'x_flow'], '^', color=cfg.style.source_color, mec='k', mew=0.5, ms=7)
            if c.fall in F_.index and np.isfinite(F_.loc[c.fall, 'x_flow']):
                a.plot(0.5 * (B['t'][int(F_.loc[c.fall, 'fw'])] - c.tp), F_.loc[c.fall, 'x_flow'], 'v', color=cfg.style.sink_color, mec='k', mew=0.5, ms=7)
            _ap(a, K['x'], 'y', label=(k % nc == 0))
            if k % nc == nc - 1 or k == n - 1:
                plt.colorbar(im, ax=a, fraction=0.05, pad=0.02).set_label(lab)
            if row == 0:
                a.set_title(f'{c.rise} → {c.fall}', fontsize=cfg.style.font)
                a.set_xticklabels([])
            else:
                a.set_xlabel('time from the signal peak (s)')
    fig.tight_layout()
    return _save(fig, 'cycles_rate', cfg, B)
