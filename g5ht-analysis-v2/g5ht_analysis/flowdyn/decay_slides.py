"""Presentation versions of the decay figures (notebook 20 §14). Same numbers as §13 (``D = decay.analyze(...)``),
fewer marks: one line per quantity (median over decays with its 95 % bootstrap band), one sink position (the median
over decays, red dashed line with ▼), no per-decay traces.

Every figure is drawn on the same canvas: three columns of panels with fixed sizes and positions in inches, and one
common A-P range. A panel in column 1 of one figure therefore has exactly the same box and x axis as a panel in
column 1 of any other, images included (their height follows from the D-V extent of the head), so the figures can be
stacked or placed side by side on a slide. ``render`` shows them without cropping (the notebook's default cropping
would break the alignment) and optionally writes them to ``figures/flowdyn/``.

    fig_maps       mean signal during decays | decay rate per pixel
    fig_profiles   decay rate λ(x) | time to half amplitude | u_x | |u_x|
    fig_frames     rows: all decay frames, then each third of the decays; columns: signal | decay rate | flow
    fig_sink       decay rate against distance from the sink | signal at the peak, 33 % and 67 % through the decay |
                   the same ÷ the signal at the sink
    fig_readings   the flow during decays and the two readings of the loss (§13i), profiles then maps
"""
from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from . import release as RL
from .config import Config
from .decay_figures import RATE_CMAP, READ_COLORS, _band, _cmap, _empty, _landmarks, _plim
from .figures import AP_MAJOR, AP_MINOR, CM, DV_MAJOR, MODEL_COLORS, _quiver, apply_style

# ---- the canvas (inches)
NCOL = 3
PW, PH = 3.5, 2.35                 # panel width; height of a profile panel
ML, MR, MT, MB = 0.95, 0.75, 0.5, 0.95
GW = 1.2                           # gap between columns (room for the next y label)
GH_PROF, GH_IMG, GH_TIGHT = 0.95, 1.25, 0.14
CB_OFF, CB_H = 0.52, 0.09          # horizontal colour bar: distance below its panel, thickness
PHASE_COLORS = ('#1a1a1a', '#d95f02', '#7570b3')
PHASE_LABELS = ('at the peak', '33 % through the decay', '67 % through the decay')


def _xlim(B, pad_um=5.0):
    cols = np.flatnonzero(B['mask'].any(0))
    x = B['x_um']
    return float(x[cols[0]] - pad_um), float(x[cols[-1]] + pad_um)


def _ylim(B, pad_um=5.0):
    rows = np.flatnonzero(B['mask'].any(1))
    y = B['y_um']
    return float(y[rows[-1]] + pad_um), float(y[rows[0]] - pad_um)        # D-V runs downwards, as in every image


def _img_h(B):
    (x0, x1), (y1, y0) = _xlim(B), _ylim(B)
    return PW * (y1 - y0) / (x1 - x0)


def _canvas(heights, gaps=None, ncols=NCOL):
    """A figure with len(heights) rows × ``ncols`` columns of axes at fixed positions (inches). ``gaps[i]`` = space
    under row i. The width is always that of NCOL columns. Returns (fig, axes[row][col])."""
    n = len(heights)
    gaps = list(gaps) if gaps is not None else [GH_PROF] * (n - 1)
    W = ML + NCOL * PW + (NCOL - 1) * GW + MR
    H = MT + sum(heights) + sum(gaps) + MB
    fig = plt.figure(figsize=(W, H))
    axes, top = [], H - MT
    for i, h in enumerate(heights):
        axes.append([fig.add_axes([(ML + c * (PW + GW)) / W, (top - h) / H, PW / W, h / H]) for c in range(ncols)])
        top -= h + (gaps[i] if i < n - 1 else 0)
    return fig, axes


def _cbar(fig, ax, im, label):
    W, H = fig.get_size_inches()
    p = ax.get_position()
    cax = fig.add_axes([p.x0 + 0.1 * p.width, p.y0 - CB_OFF / H, 0.8 * p.width, CB_H / H])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_label(label)
    cb.ax.tick_params(labelsize=plt.rcParams['font.size'] - 2)
    return cb


def _sink_x(D):
    xs = D['falls']['x_flow'].to_numpy(float)
    return float(np.nanmedian(xs)) if np.isfinite(xs).any() else np.nan


def _mark_sink(ax, D, cfg):
    xs = _sink_x(D)
    if np.isfinite(xs):
        ax.axvline(xs, color=cfg.style.sink_color, lw=1.0, ls=(0, (4, 2)), zorder=5)
        ax.plot(xs, 1.0, 'v', color=cfg.style.sink_color, ms=6, transform=ax.get_xaxis_transform(), clip_on=False, zorder=6)


def _ap_axis(ax, B, D, cfg, label=True, ticklabels=True, sink=True):
    """The one A-P axis of every panel: same limits, ticks every 50 µm (minor 10), the median sink, landmarks."""
    ax.set_xlim(*_xlim(B))
    ax.xaxis.set_major_locator(MultipleLocator(AP_MAJOR))
    ax.xaxis.set_minor_locator(MultipleLocator(AP_MINOR))
    ax.set_xlabel('A-P (µm from the nose)' if label else '')
    if not ticklabels:
        ax.set_xticklabels([])
    if sink:
        _mark_sink(ax, D, cfg)
    _landmarks(ax, cfg, 'x', labels=False)


def _title(ax, t):
    ax.set_title(t, loc='left', fontsize=plt.rcParams['font.size'], pad=9)


def _head(ax, B, D, cfg, img, cmap, vmin, vmax, label=True, ticklabels=True, ylabel='D-V (µm)', alpha=1.0):
    """An (H, W) map of the head on the common A-P axis; light grey = inside the head but no value."""
    ext = [B['x_um'][0], B['x_um'][-1], B['y_um'][-1], B['y_um'][0]]
    ax.imshow(np.where(B['mask'], 1.0, np.nan), cmap='Greys', vmin=0, vmax=6, interpolation='nearest', extent=ext, aspect='auto')
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest', extent=ext, aspect='auto', alpha=alpha)
    ax.set_ylim(*_ylim(B))
    ax.yaxis.set_major_locator(MultipleLocator(DV_MAJOR))
    ax.set_ylabel(ylabel)
    _ap_axis(ax, B, D, cfg, label=label, ticklabels=ticklabels)
    return im


def _smooth(prof, cfg):
    return tuple(RL.smooth_profile(v, cfg.release.smooth_um) * np.where(np.isfinite(v), 1, np.nan) for v in prof)


def _off(axes):
    for a in axes:
        a.axis('off')


# ============================================================================= 1. maps
def fig_maps(B: dict, A: dict, D: dict, cfg: Config):
    """Mean signal over all decay frames, and the decay rate per pixel, −⟨dS/dt⟩ / ⟨S − b⟩ (1/s), where b is the
    floor of that pixel (its ``kin.floor_pct`` = 2nd percentile over time). Light grey = in the head but too dim to
    form the ratio. Red dashed line with ▼ = the median sink."""
    apply_style(cfg)
    if not D['frames'].size:
        return _empty()
    M = D['maps']
    fig, ax = _canvas([_img_h(B)])
    im = _head(ax[0][0], B, D, cfg, M['S'], CM['signal'], B['s_lo'], B['s_hi'])
    _cbar(fig, ax[0][0], im, 'mean signal during decays (ΔR/R₀)')
    _title(ax[0][0], 'signal')
    im = _head(ax[0][1], B, D, cfg, M['k_inplace_all'], RATE_CMAP, 0, _plim(M['k_inplace_all'], 98, 0.1))
    _cbar(fig, ax[0][1], im, 'decay rate −⟨dS/dt⟩ / ⟨S − b⟩ (1/s)')
    _title(ax[0][1], 'decay rate per pixel')
    _off(ax[0][2:])
    return fig


# ============================================================================= 2. A-P profiles
def fig_profiles(B: dict, A: dict, D: dict, cfg: Config):
    """Four A-P profiles during decays, each the median over decays with its 95 % bootstrap band: the fitted decay
    rate λ(x); the time to half amplitude (no fit); the apparent flow u_x (+ = towards the tail); the flow speed
    |u_x|. The flow panels are shorter because the flow is only estimated on bright signal."""
    apply_style(cfg)
    if not len(D['falls']):
        return _empty()
    x, P_, RF = D['x'], D['prof'], D['rate_flow']
    fig, ax = _canvas([PH, PH])
    a = ax[0][0]
    _band(a, x, P_['lam'], 'k')
    a.set_ylim(0, None)
    a.set_ylabel('decay rate λ (1/s)')
    _title(a, 'decay rate')
    a = ax[0][1]
    _band(a, x, P_['t_half'], 'k')
    a.set_ylim(0, None)
    a.set_ylabel('time to half amplitude (s)')
    _title(a, 'half-time')
    a = ax[1][0]
    _band(a, x, _smooth(P_['ux'], cfg), '#2c7bb6')
    a.axhline(0, color='0.5', lw=0.6)
    a.set_ylabel('u_x (µm/s), + = to the tail')
    _title(a, 'flow along A-P')
    a = ax[1][1]
    _band(a, x, _smooth(RF['prof']['speed'], cfg), '#2c7bb6')
    a.set_ylim(0, None)
    a.set_ylabel('|u_x| (µm/s)')
    _title(a, 'flow speed')
    for r in (0, 1):
        for a in ax[r][:2]:
            _ap_axis(a, B, D, cfg)
        _off(ax[r][2:])
    return fig


# ============================================================================= 3. mean frames
def fig_frames(B: dict, A: dict, D: dict, cfg: Config, step: int = 4):
    """Mean frames during decays. Rows: all decay frames, then the first, middle and last third of each decay.
    Columns: mean signal; decay rate −⟨dS/dt⟩ / ⟨S − b⟩ (1/s; b = the pixel's floor, its 2nd percentile over time);
    mean flow (arrows) on the mean u_x (colour). Light grey = in the head, no value."""
    apply_style(cfg)
    if not D['frames'].size:
        return _empty()
    M = D['maps']
    rows = [dict(M, label='all decay frames')] + list(D['phases'])
    names = ['all decay frames'] + [f'{("first", "middle", "last")[i]} third' if len(D['phases']) == 3 else p['label'].replace('\n', ' ')
                                     for i, p in enumerate(D['phases'])]
    nr = len(rows)
    fig, ax = _canvas([_img_h(B)] * nr, [GH_TIGHT] * (nr - 1))
    kl = _plim(np.stack([r['k_inplace_all'] for r in rows]), 98, 0.1)
    ul = _plim(np.stack([r['ux'] for r in rows]), 98, 0.1)
    sp = np.hypot(M['ux'], M['uy'])
    scale = max(np.nanpercentile(sp, 95), 1e-6) / (1.6 * step) if np.isfinite(sp).any() else None
    ims = [None] * 3
    for i, r in enumerate(rows):
        last = i == nr - 1
        ims[0] = _head(ax[i][0], B, D, cfg, r['S'], CM['signal'], B['s_lo'], B['s_hi'], label=last, ticklabels=last, ylabel=f'{names[i]}\nD-V (µm)')
        ims[1] = _head(ax[i][1], B, D, cfg, r['k_inplace_all'], RATE_CMAP, 0, kl, label=last, ticklabels=last)
        ims[2] = _head(ax[i][2], B, D, cfg, r['ux'], CM['fluc'], -ul, ul, label=last, ticklabels=last, alpha=0.6)
        _quiver(ax[i][2], B, r['ux'], r['uy'], step=step, color='k', scale=scale, width=0.004)
        if not np.isfinite(r['ux']).any():
            ax[i][2].text(0.5, 0.5, 'no flow estimate', transform=ax[i][2].transAxes, ha='center', va='center', fontsize=plt.rcParams['font.size'] - 2, color='0.3')
    for j, (t, lab) in enumerate((('signal', 'mean signal (ΔR/R₀)'), ('decay rate', 'decay rate −⟨dS/dt⟩ / ⟨S − b⟩ (1/s)'),
                                  ('flow', 'mean u_x (µm/s), + = to the tail; arrows = mean flow'))):
        _title(ax[0][j], t)
        _cbar(fig, ax[-1][j], ims[j], lab)
    return fig


# ============================================================================= 4. around the sink
def fig_sink(B: dict, A: dict, D: dict, cfg: Config):
    """Each decay aligned on its own sink (0 = the sink, + = posterior), median over decays with a 95 % band.
    Left: decay rate as a multiple of the decay's own median rate (1 = average; a peak at 0 would mean faster decay
    at the sink). Middle: the signal profile at the peak of the decay, and 33 % and 67 % of the way through it. Right: the same
    three profiles, each divided by its own value at the sink (all pass through 1 at 0), so the shape of the profile
    around the sink can be compared as the signal decays."""
    apply_style(cfg)
    if not len(D['falls']):
        return _empty()
    SK = D['sink']
    d, P_ = SK['d'], SK['prof']
    fig, ax = _canvas([PH])
    a = ax[0][0]
    _band(a, d, P_['lam_rel'], 'k')
    a.axhline(1, color='0.5', lw=0.6, ls=':')
    a.set_ylim(0, None)
    a.set_ylabel("decay rate ÷ the decay's median rate")
    _title(a, 'decay rate around the sink')
    a = ax[0][1]
    for key, col, lab in zip(('S_peak', 'S_33', 'S_67'), PHASE_COLORS, PHASE_LABELS):
        _band(a, d, P_[key], col, lab, alpha=0.16)
    a.set_ylim(0, None)
    a.set_ylabel('signal (ΔR/R₀)')
    _title(a, 'signal around the sink')
    a = ax[0][2]
    for key, col, lab in zip(('S_peak_rel', 'S_33_rel', 'S_67_rel'), PHASE_COLORS, PHASE_LABELS):
        _band(a, d, P_[key], col, lab, alpha=0.16)
    a.axhline(1, color='0.5', lw=0.6, ls=':')
    top = np.nanmax(np.r_[[np.nanmax(P_[k_][0]) for k_ in ('S_peak_rel', 'S_33_rel', 'S_67_rel') if np.isfinite(P_[k_][0]).any()], 1.0])
    a.set_ylim(0, 1.45 * top)
    a.set_ylabel('signal ÷ signal at the sink')
    a.legend(fontsize=plt.rcParams['font.size'] - 2.5, loc='upper left', frameon=False)
    _title(a, 'signal around the sink, relative to the sink')
    for a in ax[0]:
        a.axvline(0, color=cfg.style.sink_color, lw=1.0, ls=(0, (4, 2)), zorder=5)
        a.plot(0, 1.0, 'v', color=cfg.style.sink_color, ms=6, transform=a.get_xaxis_transform(), clip_on=False, zorder=6)
        a.set_xlim(d[0], d[-1])
        a.xaxis.set_major_locator(MultipleLocator(20))
        a.set_xlabel('distance from the sink (µm), + = posterior')
    return fig


# ============================================================================= 5. the two readings
def fig_readings(B: dict, A: dict, D: dict, cfg: Config, step: int = 4):
    """The content of §13i. Top row, along A-P (median over decays, 95 % band): the flow u_x during decays with the
    apparent flow of two no-transport models (movies in which every pixel only dims); where the signal is removed,
    as a share of the head's loss per µm, under each reading (grey = mean signal, scaled); the loss rate k each
    reading requires. Bottom row, per pixel: k if nothing moves; k if the flow is real (same colour scale; blue =
    signal would have to be added there); the mean flow on the mean signal."""
    apply_style(cfg)
    if not len(D['falls']):
        return _empty()
    x, P_, M = D['x'], D['prof'], D['maps']
    cI, cT = READ_COLORS['inplace'], READ_COLORS['transport']
    fs = plt.rcParams['font.size'] - 2.5
    fig, ax = _canvas([PH, _img_h(B)], [GH_IMG])
    a = ax[0][0]
    _band(a, x, _smooth(P_['ux'], cfg), 'k', 'measured')
    for name in ('separable', 'local'):
        if name in D['ux_models']:
            a.plot(x, RL.smooth_profile(D['ux_models'][name], cfg.release.smooth_um), color=MODEL_COLORS[name], lw=1.5, label=f'nothing moves ({name} model)')
    a.axhline(0, color='0.5', lw=0.6)
    a.set_ylabel('u_x (µm/s), + = to the tail')
    a.legend(fontsize=fs, loc='best', frameon=False)
    _title(a, 'flow during decays')
    b = ax[0][1]
    amp = P_['amp'][0]
    top = np.nanmax(np.r_[P_['share_inplace_all'][0], P_['share_transport'][0]]) if np.isfinite(P_['share_inplace_all'][0]).any() else 1.0
    if np.isfinite(amp).any():
        b.fill_between(x, 0, np.nan_to_num(amp) / np.nanmax(amp) * top, color='0.9', lw=0)
    _band(b, x, P_['share_inplace_all'], cI, 'nothing moves, whole head', lw=1.3, ls=':', alpha=0.12)
    _band(b, x, P_['share_inplace'], cI, 'nothing moves, where flow is estimated')
    _band(b, x, P_['share_transport'], cT, 'flow is real')
    b.axhline(0, color='0.5', lw=0.6)
    b.set_ylabel("share of the head's loss (per µm)")
    b.set_ylim(None, 1.45 * top)
    b.legend(fontsize=fs, loc='upper left', frameon=False)
    _title(b, 'where the signal is removed')
    c = ax[0][2]
    _band(c, x, P_['k_inplace'], cI, 'nothing moves')
    _band(c, x, P_['k_transport'], cT, 'flow is real')
    c.axhline(0, color='0.5', lw=0.6)
    c.set_ylabel('loss rate k required (1/s)')
    c.legend(fontsize=fs, loc='best', frameon=False)
    _title(c, 'uptake rate each reading needs')
    for a_ in ax[0]:
        _ap_axis(a_, B, D, cfg)
    kl = _plim(np.stack([M['k_inplace'], M['k_transport']]), 98, 0.1)
    im = _head(ax[1][0], B, D, cfg, M['k_inplace'], CM['div'], -kl, kl)
    _cbar(fig, ax[1][0], im, 'k if nothing moves (1/s); red = removed')
    _title(ax[1][0], 'loss rate if nothing moves')
    im = _head(ax[1][1], B, D, cfg, M['k_transport'], CM['div'], -kl, kl)
    _cbar(fig, ax[1][1], im, 'k if the flow is real (1/s); red = removed')
    _title(ax[1][1], 'loss rate if the flow is real')
    im = _head(ax[1][2], B, D, cfg, M['S'], CM['signal'], B['s_lo'], B['s_hi'])
    _quiver(ax[1][2], B, M['ux'], M['uy'], step=step, color='w', width=0.004)
    _cbar(fig, ax[1][2], im, 'mean signal (ΔR/R₀); arrows = mean flow')
    _title(ax[1][2], 'mean flow during decays')
    return fig


# ============================================================================= all of them
FIGS = (('maps', fig_maps), ('profiles', fig_profiles), ('frames', fig_frames), ('sink', fig_sink), ('readings', fig_readings))


def render(B: dict, A: dict, D: dict, cfg: Config, which=None, save: bool | None = None, formats=('png', 'pdf'), dpi: int = 110, show: bool = True) -> dict:
    """Draw the §14 figures (all, or the names in ``which``) and return {name: figure}.

    They are shown at their full canvas, uncropped, so that panels line up from one figure to the next. With
    ``save`` (default ``cfg.style.save``) each is also written to ``figures/flowdyn/<worm>_decay_slide_<name>.<fmt>``,
    again uncropped (PDF / SVG stay editable)."""
    out = {}
    save = cfg.style.save if save is None else save
    for name, fn in FIGS:
        if which is not None and name not in which:
            continue
        fig = fn(B, A, D, cfg)
        out[name] = fig
        if save:
            from ..common.style import savefig
            savefig(fig, f"{B['name']}_decay_slide_{name}", 'flowdyn', formats=tuple(formats), bbox_inches=None, dpi=200)
        if show:
            try:
                from IPython.display import Image, display
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=dpi, bbox_inches=None)
                display(Image(buf.getvalue()))
                plt.close(fig)
            except ImportError:
                pass
    return out
