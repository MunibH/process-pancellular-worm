"""Movies of the flow-dynamics study.

``SideMovie``: the signal next to the signal with the field drawn on it (described below).
``TrioMovie``: signal | rate of change ∂S/∂t (decays outlined) | flow arrows, stacked, dark theme (``render_trio``).

SideMovie
---------

Below the two panels: the global signal with the zigzag rises (orange) and falls (purple) and a cursor. On the lower
edge of the right panel, an A-P ruler marks the current event's source (▲ green, during a rise) or sink (▼ red,
during the first seconds of a fall), from ``release.rise_table`` / ``fall_table``.

By default the past-only field is drawn (it uses no future frames, so nothing appears before it happens; it lags by
``B['lag_s']``); ``causal=False`` draws the centred field used in the analyses.

    mv = SideMovie(B, A, cfg); mv.update(300); mv.fig        # one frame, in a notebook
    render_all(B, A, cfg)                                     # full movie + one clip per cycle -> movies/flowdyn/
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from ..common.paths import movie_dir
from ..common.style import cmaps
from . import data as DA
from .config import Config


class SideMovie:
    def __init__(self, B: dict, A: dict, cfg: Config | None = None, causal: bool = True, speed_colors: bool = False,
                 step: int = 5, trace_span_s: float = 150.0, figsize=(11.0, 4.9), dpi: int = 110, field: dict | None = None,
                 title: str | None = None):
        self.B, self.A, self.cfg = B, A, Config() if cfg is None else cfg
        self.U = field if field is not None else (B['uc'] if causal else B['u'])       # field: any dict(u_x, u_y)
        self.causal, self.step, self.span = causal, step, trace_span_s
        cm = cmaps()
        st = self.cfg.style
        H, W = B['mask'].shape
        self.fig = plt.figure(figsize=figsize, dpi=dpi)
        gs = self.fig.add_gridspec(2, 2, height_ratios=[3.0, 1.0], hspace=0.32, wspace=0.03, left=0.055, right=0.99, top=0.94, bottom=0.1)
        self.axL, self.axR = self.fig.add_subplot(gs[0, 0]), self.fig.add_subplot(gs[0, 1])
        self.axT = self.fig.add_subplot(gs[1, :])
        blank = np.full((H, W), np.nan)
        from matplotlib.ticker import MultipleLocator
        from .config import PX_UM
        x_um, y_um = B['x_um'], B['y_um']
        ext = [x_um[0] - PX_UM / 2, x_um[-1] + PX_UM / 2, y_um[-1] + PX_UM / 2, y_um[0] - PX_UM / 2]
        kw = dict(cmap=cm['signal'], vmin=B['s_lo'], vmax=B['s_hi'], interpolation='nearest', extent=ext)
        self.imL, self.imR = self.axL.imshow(blank, **kw), self.axR.imshow(blank, **kw)
        self.y_ruler = ext[2] + 2.0 * PX_UM                      # the source / sink markers sit just below the image
        for a in (self.axL, self.axR):                           # same A-P / D-V axes (µm) as the figures
            a.set_xlim(ext[0], ext[1])
            a.set_ylim(ext[2] + 4.0 * PX_UM, ext[3])
            a.set_aspect('equal')
            a.xaxis.set_major_locator(MultipleLocator(50))
            a.xaxis.set_minor_locator(MultipleLocator(10))
            a.yaxis.set_major_locator(MultipleLocator(25))
            a.tick_params(labelsize=7)
            a.set_xlabel('A-P (µm)', fontsize=8, labelpad=1)
        self.axL.set_ylabel('D-V (µm)', fontsize=8)
        self.axR.set_yticklabels([])
        self.axL.set_title('signal (z-max ΔR/R₀)', fontsize=10)
        self.axR.set_title(title or f"apparent flow ({'past-only' if causal else 'centred'} field)", fontsize=10)
        # arrows on a fixed grid
        ys, xs = np.mgrid[step // 2:H:step, step // 2:W:step]
        self.ys, self.xs = ys, xs
        sp = np.hypot(self.U['u_x'], self.U['u_y'])
        self.vmax = float(np.nanpercentile(sp, 97)) if np.isfinite(sp).any() else 1.0
        self.scale = self.vmax / (1.6 * step * PX_UM)             # µm/s per µm of arrow length
        z = np.zeros(xs.shape)
        xq, yq = x_um[xs], y_um[ys]
        qkw = dict(angles='xy', scale_units='xy', scale=1, width=0.0045, headwidth=4, headlength=4.5, edgecolor='k', linewidth=0.4)
        if speed_colors:
            self.q = self.axR.quiver(xq, yq, z, z, z, cmap=cm['speed'], clim=(0, self.vmax), **qkw)
        else:
            self.q = self.axR.quiver(xq, yq, z, z, color='#b9f5c9', **qkw)
        self.speed_colors = speed_colors
        self.axR.quiverkey(self.q, 0.9, 0.94, self.vmax / self.scale, f'{self.vmax:.1f} µm/s', labelpos='W', coordinates='axes', fontproperties=dict(size=7))
        # A-P ruler markers
        self.src, = self.axR.plot([], [], '^', color=st.source_color, mec='k', mew=0.6, ms=9, clip_on=False)
        self.snk, = self.axR.plot([], [], 'v', color=st.sink_color, mec='k', mew=0.6, ms=9, clip_on=False)
        self.srcl = self.axR.axvline(np.nan, color=st.source_color, lw=0.8, alpha=0.7)
        self.snkl = self.axR.axvline(np.nan, color=st.sink_color, lw=0.8, alpha=0.7)
        self.txt = self.axL.text(0.01, 0.97, '', transform=self.axL.transAxes, va='top', ha='left', fontsize=9, color='w')
        self.evt = self.axR.text(0.01, 0.97, '', transform=self.axR.transAxes, va='top', ha='left', fontsize=9, color='w')
        # trace
        t, EV = B['t'], A['EV']
        g = DA.global_trace(B)
        self.axT.plot(t, g, color='0.6', lw=0.8)
        self.axT.set_ylabel('mean ΔR/R₀', fontsize=8)
        ax2 = self.axT.twinx()
        ax2.plot(t, EV['S'], color='#1b7837', lw=1.2)
        ax2.set_yticks([])
        for e in EV['used'].itertuples():
            self.axT.axvspan(e.t0, e.t1, color=st.rise_color if e.kind == 'rise' else st.fall_color, alpha=0.2, lw=0)
        self.cur = self.axT.axvline(t[0], color='k', lw=1.0)
        self.axT.set_xlabel('time from the food encounter (s)', fontsize=8)
        self.axT.tick_params(labelsize=7)
        for sp_ in ('top', 'right'):
            self.axT.spines[sp_].set_visible(False)
            ax2.spines[sp_].set_visible(False)
        # event → marker lookup per frame
        T = B['T']
        self.src_x, self.snk_x = np.full(T, np.nan), np.full(T, np.nan)
        self.label = np.full(T, '', dtype=object)
        for r in A['R'].itertuples():
            self.label[int(r.f0):int(r.f1) + 1] = f'rise {r.id}'
            if np.isfinite(r.x_flow):
                self.src_x[int(r.f0):int(r.f1) + 1] = r.x_flow
        for r in A['F'].itertuples():
            self.label[int(r.f0) + 1:int(r.f1) + 1] = f'fall {r.id}'
            if np.isfinite(r.x_flow):
                self.snk_x[int(r.f0) + 1:int(r.fw) + 1] = r.x_flow
        self.H = H

    def update(self, i: int):
        B = self.B
        i = int(np.clip(i, 0, B['T'] - 1))
        self.imL.set_data(B['X'][i])
        self.imR.set_data(B['X'][i])
        ux, uy = self.U['u_x'][i], self.U['u_y'][i]
        h = self.step // 2
        bx, by = np.zeros(self.xs.shape), np.zeros(self.xs.shape)
        for a in range(self.ys.shape[0]):
            for b in range(self.ys.shape[1]):
                y, x = self.ys[a, b], self.xs[a, b]
                px = ux[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1]
                if np.isfinite(px).mean() >= 0.3:
                    bx[a, b] = np.nanmean(px)
                    by[a, b] = np.nanmean(uy[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1])
        sp = np.hypot(bx, by)
        f = np.minimum(1.0, 2 * self.vmax / np.maximum(sp, 1e-9))          # clip very long arrows
        if self.speed_colors:
            self.q.set_UVC(bx * f / self.scale, by * f / self.scale, sp)
        else:
            self.q.set_UVC(bx * f / self.scale, by * f / self.scale)
        for mk, ln, xv in ((self.src, self.srcl, self.src_x[i]), (self.snk, self.snkl, self.snk_x[i])):
            if np.isfinite(xv):
                mk.set_data([xv], [self.y_ruler])
                ln.set_xdata([xv, xv])
            else:
                mk.set_data([], [])
                ln.set_xdata([np.nan, np.nan])
        t = B['t'][i]
        self.txt.set_text(f't = {t:.1f} s' + ('' if B['ok'][i] else '  (frame excluded)'))
        self.evt.set_text(self.label[i])
        self.cur.set_xdata([t, t])
        self.axT.set_xlim(max(B['t'][0], t - self.span / 2), max(B['t'][0], t - self.span / 2) + self.span)
        return self

    def to_array(self) -> np.ndarray:
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def close(self):
        plt.close(self.fig)


def render(mv: SideMovie, frames, out_path: str, fps: float = 10.0, quality: int = 8) -> str:
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with imageio.get_writer(out_path, fps=fps, codec='libx264', quality=quality, pixelformat='yuv420p', macro_block_size=2) as w:
        for i in frames:
            a = mv.update(i).to_array()
            w.append_data(a[:a.shape[0] // 2 * 2, :a.shape[1] // 2 * 2])
    return out_path


def clip_windows(B: dict, A: dict, pre_s: float = 12.0, post_s: float = 40.0) -> list:
    """(label, first frame, last frame) of one clip per rise → fall cycle: ``pre_s`` before the rise start to
    ``post_s`` after the signal peak."""
    out = []
    for c in A['cyc'].itertuples():
        a = max(0, int(c.f0 - round(pre_s / B['dt'])))
        b = min(B['T'] - 1, int(c.fp + round(post_s / B['dt'])))
        out.append((f'{c.rise}_{c.fall}', a, b))
    return out


def render_all(B: dict, A: dict, cfg: Config | None = None, out_dir: str | None = None, full: bool = True, clips: bool = True,
               causal: bool = True, speed_colors: bool = False, t0: int | None = None, t1: int | None = None, fps: float = 10.0,
               max_clips: int | None = None, log=print) -> list:
    """Full side-by-side movie (``<worm>_side.mp4``, frames t0 … t1) and one clip per cycle (``clips/<worm>_<ids>.mp4``)."""
    import matplotlib
    cfg = Config() if cfg is None else cfg
    out_dir = out_dir or movie_dir(DA.STUDY)
    backend = matplotlib.get_backend()
    plt.switch_backend('Agg')
    paths = []
    try:
        mv = SideMovie(B, A, cfg, causal=causal, speed_colors=speed_colors)
        tag = '' if causal else '_centred'
        if full:
            a, b = (0 if t0 is None else int(t0)), (B['T'] - 1 if t1 is None else int(t1))
            name = f"{B['name']}_side{tag}" + ('' if t0 is None and t1 is None else f'_{a}-{b}')
            paths.append(render(mv, range(a, b + 1), os.path.join(out_dir, name + '.mp4'), fps))
            if log:
                log(f'[flowdyn] {paths[-1]}')
        if clips:
            for lab, a, b in clip_windows(B, A)[:max_clips]:
                paths.append(render(mv, range(a, b + 1), os.path.join(out_dir, 'clips', f"{B['name']}_{lab}{tag}.mp4"), fps))
                if log:
                    log(f'[flowdyn] {paths[-1]}')
        mv.close()
    finally:
        plt.switch_backend(backend)
    return paths


# ----------------------------------------------------------------------------- signal | rate of change | flow
DARK = dict(bg='#0d0f14', panel='#0d0f14', fg='#e6e8ee', dim='#8a90a0', outline='#5b6272', decay='#7fe3ff',
            arrow_bg=(0.07, 0.62))            # grey levels of the faded signal under the arrows


def rate_of_change(B: dict, sigma_s: float = 1.5, sigma_px: float = 1.5, mode: str = 'abs', floor_pct: float = 2.0,
                   min_amp_frac: float = 0.15) -> np.ndarray:
    """∂S/∂t of the bundle's frames (T, H, W), NaN outside the support.

    The frames are smoothed first (Gaussian, ``sigma_s`` seconds × ``sigma_px`` pixels, NaN-aware; excluded frames
    carry no weight, so they are bridged) and differentiated with a centred difference: no lag.

    mode 'abs'   ∂S/∂t in signal units per second (ΔR/R₀ / s)
         'frac'  (∂S/∂t) / (S − b), a fraction per second, b = the ``floor_pct`` percentile over time per pixel (the
                 floor of notebook 21). A signal that only fades in place has the same value everywhere. Blank where
                 S − b is below ``min_amp_frac`` of the display range (the ratio is meaningless there)."""
    from scipy import ndimage
    X, sup = B['X'], B['support']
    w = (np.isfinite(X) & sup[None] & B['ok'][:, None, None]).astype(np.float32)
    sig = (sigma_s / B['dt'], sigma_px, sigma_px)
    num = ndimage.gaussian_filter(np.where(w > 0, X, 0).astype(np.float32), sig, mode='nearest', truncate=3.0)
    den = ndimage.gaussian_filter(w, sig, mode='nearest', truncate=3.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        F = np.where(den >= 0.3, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)
    R = (np.gradient(F, axis=0) / B['dt']).astype(np.float32)
    if mode == 'frac':
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            amp = F - np.nanpercentile(F[B['ok']], floor_pct, axis=0)[None]
        with np.errstate(invalid='ignore', divide='ignore'):
            R = np.where(amp >= min_amp_frac * (B['s_hi'] - B['s_lo']), R / amp, np.nan).astype(np.float32)
    elif mode != 'abs':
        raise ValueError("mode is 'abs' or 'frac'")
    R[:, ~sup] = np.nan
    return R


def _rate_cmap():
    """Diverging map with a dark centre (no change = background): decay → bright blue, rise → bright red."""
    try:
        import cmcrameri.cm as cc
        return cc.berlin
    except Exception:  # noqa: BLE001
        from matplotlib.colors import LinearSegmentedColormap
        return LinearSegmentedColormap.from_list('rate', ['#9eb0ff', '#3a6fb5', '#0d0f14', '#b5533a', '#ffad9e'])


class TrioMovie:
    """Three views of the same instant, stacked, over a scrolling trace:

        1  the signal (z-max ΔR/R₀)
        2  its rate of change ∂S/∂t: blue = decaying, red = rising, dark = not changing; the cyan outline encloses
           the pixels that decay faster than ``decay_frac`` × the colour limit
        3  the optical-flow field: arrows coloured by speed over the faded signal

    Bottom: the mean signal (line) and the mean ∂S/∂t (filled: blue below zero), zigzag rises / falls shaded.

    The rate panel has separate colour limits for decays and rises (99th percentile of each; the colour bar shows
    both), because decays are several times slower than rises and stay dark on a symmetric scale;
    ``symmetric_rate=True`` uses one limit.

    ``causal=False`` (default) draws the centred field, so all three panels describe the same instant; ``True`` draws
    the past-only field of ``SideMovie`` (lags by ``B['lag_s']``). ``field`` = any dict(u_x, u_y), e.g. the fit with a
    rate term of notebook 21 (``S['G']['mult']``). ``rate`` = 'abs' | 'frac' (see ``rate_of_change``).

        mv = TrioMovie(B, EV, cfg); mv.update(600); mv.fig
        render_trio(B, EV, cfg)                     # full movie + one clip per cycle -> movies/flowdyn/
    """

    def __init__(self, B: dict, EV: dict | None = None, cfg: Config | None = None, causal: bool = False,
                 field: dict | None = None, flow_title: str | None = None, rate: str = 'abs', rate_sigma_s: float = 1.5,
                 rate_sigma_px: float = 1.5, decay_frac: float = 0.3, symmetric_rate: bool = False, step: int = 3, trace_span_s: float = 150.0,
                 width: float = 9.6, dpi: int = 120, pad_px: int = 4):
        from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

        from .config import PX_UM
        self.B, self.cfg = B, Config() if cfg is None else cfg
        if EV is not None and 'EV' in EV:                         # an analysis dict A is accepted too
            EV = EV['EV']
        self.U = field if field is not None else (B['uc'] if causal else B['u'])
        self.step, self.span = int(step), float(trace_span_s)
        st, cm, D = self.cfg.style, cmaps(), DARK
        sup, mask, ok = B['support'], B['mask'], B['ok']
        # ---- data shown
        self.R = rate_of_change(B, rate_sigma_s, rate_sigma_px, rate)
        v = self.R[ok][:, mask]
        v = v[np.isfinite(v)]
        # separate colour limits for decays and rises: decays are slower, and would stay dark on a symmetric scale
        self.r_neg = float(np.percentile(-v[v < 0], 99)) if (v < 0).any() else 1.0
        self.r_pos = float(np.percentile(v[v > 0], 99)) if (v > 0).any() else 1.0
        if symmetric_rate:
            self.r_neg = self.r_pos = max(self.r_neg, self.r_pos)
        self.r_thr = -decay_frac * self.r_neg
        sp = np.hypot(self.U['u_x'], self.U['u_y'])
        self.vmax = float(np.nanpercentile(sp, 97)) if np.isfinite(sp).any() else 1.0
        del sp, v
        # ---- crop to the head
        H, W = sup.shape
        ys, xs = np.where(sup)
        y0, y1 = max(0, ys.min() - pad_px), min(H, ys.max() + pad_px + 1)
        x0, x1 = max(0, xs.min() - pad_px), min(W, xs.max() + pad_px + 1)
        self.sl = (slice(y0, y1), slice(x0, x1))
        x_um, y_um = B['x_um'][x0:x1], B['y_um'][y0:y1]
        ext = [x_um[0] - PX_UM / 2, x_um[-1] + PX_UM / 2, y_um[-1] + PX_UM / 2, y_um[0] - PX_UM / 2]
        h, w = y1 - y0, x1 - x0
        # ---- figure
        left, right, cb_w = 0.065, 0.905, 0.012
        pw = right - left                                           # panel width (figure fraction)
        ph_in = pw * width * h / w                                  # panel height (inches) at equal aspect
        gap, top, trace_h, bottom = 0.34, 0.72, 1.25, 0.5           # inches
        height = top + 3 * ph_in + 3 * gap + trace_h + bottom
        self.fig = plt.figure(figsize=(width, height), dpi=dpi, facecolor=D['bg'])
        blank = np.full((h, w), np.nan)
        grey = LinearSegmentedColormap.from_list('faded', [str(D['arrow_bg'][0]), str(D['arrow_bg'][1])])
        specs = [('signal', cm['signal'], (B['s_lo'], B['s_hi'])),
                 ('rate', _rate_cmap(), (-self.r_neg, self.r_pos)),
                 ('flow', grey, (B['s_lo'], B['s_hi']))]
        r_unit = '1/s' if rate == 'frac' else 'ΔR/R₀ per s'
        lag = f"past-only field, lags {B['lag_s']:.1f} s" if (causal and field is None) else 'same instant as above'
        titles = ['signal  ·  z-max ΔR/R₀',
                  ('fractional rate of change  ·  (∂S/∂t) / (S − floor)' if rate == 'frac' else 'rate of change  ·  ∂S/∂t'),
                  flow_title or f'apparent flow of the signal  ·  optical flow ({lag})']
        self.ax, self.im = [], []
        for k, (name, cmap, (lo, hi)) in enumerate(specs):
            y_in = bottom + trace_h + gap + (2 - k) * (ph_in + gap)
            a = self.fig.add_axes([left, y_in / height, pw, ph_in / height], facecolor=D['panel'])
            cmap = cmap.copy() if hasattr(cmap, 'copy') else plt.get_cmap(cmap).copy()
            cmap.set_bad(D['panel'])
            norm = TwoSlopeNorm(0.0, lo, hi) if name == 'rate' else Normalize(lo, hi)
            im = a.imshow(blank, cmap=cmap, norm=norm, extent=ext, interpolation='nearest', aspect='equal')
            a.contour(x_um, y_um, sup[self.sl].astype(float), levels=[0.5], colors=[D['outline']], linewidths=0.7)
            a.set_xlim(ext[0], ext[1])
            a.set_ylim(ext[2], ext[3])
            a.set_xticks([])
            a.set_yticks([])
            for s_ in a.spines.values():
                s_.set_visible(False)
            a.text(0.0, 1.02, titles[k], transform=a.transAxes, ha='left', va='bottom', fontsize=10.5, color=D['fg'])
            self.ax.append(a)
            self.im.append(im)
        axS, axR, axF = self.ax
        # scale bar + orientation, once
        xb, yb = ext[1] - 6, ext[2] - 3
        axS.plot([xb - 20, xb], [yb, yb], color=D['fg'], lw=2.2, solid_capstyle='butt')
        axS.text(xb - 10, yb - 1.5, '20 µm', color=D['fg'], fontsize=8, ha='center', va='bottom')
        axS.text(0.005, 0.03, '◀ anterior', transform=axS.transAxes, color=D['dim'], fontsize=8, ha='left', va='bottom')
        self.txt = self.fig.text(right, 1 - 0.16 / height, '', ha='right', va='top', fontsize=11, color=D['fg'],
                                 family='monospace')
        self.fig.text(left, 1 - 0.16 / height, f"{B['name']}", ha='left', va='top', fontsize=11, color=D['dim'])

        def cbar(a, mappable, label, ticks=None):
            p = a.get_position()
            c = self.fig.add_axes([right + 0.012, p.y0 + 0.06 * p.height, cb_w, 0.88 * p.height])
            cb = self.fig.colorbar(mappable, cax=c, ticks=ticks)
            cb.outline.set_visible(False)
            c.tick_params(colors=D['dim'], labelsize=7.5, length=2, width=0.6)
            cb.set_label(label, color=D['dim'], fontsize=8.5)
            return cb
        cbar(axS, self.im[0], 'ΔR/R₀')
        cb = cbar(axR, self.im[1], f'{r_unit}   (blue: decaying · red: rising)')
        cb.ax.axhline(self.r_thr, color=D['decay'], lw=1.4)
        axR.plot([], [], color=D['decay'], lw=1.2, label=f'decaying faster than {abs(self.r_thr):.2g} {r_unit}')
        axR.legend(loc='lower left', fontsize=7.5, frameon=False, labelcolor=D['dim'], handlelength=1.6,
                   borderaxespad=0.2)
        self._cs = None
        self.xg, self.yg = x_um, y_um
        # ---- arrows on a fixed grid (binned means of the field)
        gy, gx = np.mgrid[y0 + step // 2:y1:step, x0 + step // 2:x1:step]
        self.gy, self.gx = gy, gx
        self.scale = self.vmax / (1.7 * step * PX_UM)               # µm/s per µm of arrow length
        z = np.zeros(gx.shape)
        self.q = axF.quiver(B['x_um'][gx], B['y_um'][gy], z, z, z, cmap=cm['speed'], clim=(0, self.vmax), angles='xy',
                            scale_units='xy', scale=1, width=0.0026, headwidth=3.6, headlength=4.2, headaxislength=3.8,
                            minlength=0.0, pivot='tail')
        cbar(axF, self.q, 'speed (µm/s)')
        axF.quiverkey(self.q, 0.955, 0.1, self.vmax / self.scale, f'{self.vmax:.2g} µm/s', labelpos='W', coordinates='axes',
                      color=D['fg'], labelcolor=D['fg'], fontproperties=dict(size=8))
        # ---- trace
        from matplotlib.ticker import MaxNLocator
        t = B['t']
        self.axT = aT = self.fig.add_axes([left, bottom / height, pw, trace_h / height], facecolor=D['panel'])
        g = DA.global_trace(B)
        with np.errstate(invalid='ignore'):
            r = np.nanmean(self.R[:, mask], axis=1)
        r = np.where(np.isfinite(r), r, 0.0)
        aR = aT.twinx()
        cR = _rate_cmap()
        aR.fill_between(t, r, 0, where=r < 0, color=cR(0.12), alpha=0.75, lw=0, interpolate=True)
        aR.fill_between(t, r, 0, where=r > 0, color=cR(0.88), alpha=0.75, lw=0, interpolate=True)
        rl = float(np.nanpercentile(np.abs(r), 99.8)) or 1.0
        aR.set_ylim(-1.15 * rl, 3.2 * rl)                           # the rate sits in the lower part of the strip
        aR.set_yticks([])
        aT.set_zorder(aR.get_zorder() + 1)
        aT.patch.set_visible(False)
        aR.patch.set_facecolor(D['panel'])
        aT.plot(t, g, color=D['fg'], lw=1.3)
        gl, gh = np.nanmin(g), np.nanmax(g)
        aT.set_ylim(gl - 0.75 * (gh - gl), gh + 0.08 * (gh - gl))   # ... the signal in the upper part
        aT.set_yticks([y_ for y_ in MaxNLocator(4).tick_values(gl, gh) if gl - 0.05 * (gh - gl) <= y_ <= gh])
        if EV is not None:
            for e in EV['used'].itertuples():
                aR.axvspan(e.t0, e.t1, color=st.rise_color if e.kind == 'rise' else st.fall_color, alpha=0.22, lw=0, zorder=0)
        self.cur = aT.axvline(t[0], color=D['fg'], lw=1.0, alpha=0.9)
        aT.set_xlabel('time from the food encounter (s)' if B.get('enc') is not None else 'time (s)', fontsize=9, color=D['dim'])
        aT.set_ylabel('mean ΔR/R₀', fontsize=8.5, color=D['dim'])
        aT.tick_params(colors=D['dim'], labelsize=8, length=3, width=0.6)
        for a in (aT, aR):
            for k_, s_ in a.spines.items():
                s_.set_visible(a is aT and k_ in ('left', 'bottom'))
                s_.set_color(D['outline'])
        aT.text(1.012, 0.86, 'mean\nsignal', transform=aT.transAxes, fontsize=7.5, color=D['fg'], va='center')
        aT.text(1.012, 0.2, 'mean\n∂S/∂t', transform=aT.transAxes, fontsize=7.5, color=D['dim'], va='center')
        if EV is not None:
            aT.text(0.0, 1.03, 'rise', transform=aT.transAxes, fontsize=8, color=st.rise_color, va='bottom')
            aT.text(0.045, 1.03, 'fall', transform=aT.transAxes, fontsize=8, color='#a58be0', va='bottom')
        # event label per frame
        self.label = np.full(B['T'], '', dtype=object)
        if EV is not None:
            for e in EV['used'].itertuples():
                self.label[int(e.f0) + (e.kind == 'fall'):int(e.f1) + 1] = f'{e.kind} {e.id}'

    def _arrows(self, i: int):
        from scipy import ndimage
        ux, uy = self.U['u_x'][i], self.U['u_y'][i]
        fin = np.isfinite(ux) & np.isfinite(uy)
        n = ndimage.uniform_filter(fin.astype(np.float32), self.step, mode='constant')
        with np.errstate(invalid='ignore', divide='ignore'):
            bx = ndimage.uniform_filter(np.where(fin, ux, 0).astype(np.float32), self.step, mode='constant') / n
            by = ndimage.uniform_filter(np.where(fin, uy, 0).astype(np.float32), self.step, mode='constant') / n
        keep = n[self.gy, self.gx] >= 0.3
        bx, by = np.where(keep, bx[self.gy, self.gx], 0.0), np.where(keep, by[self.gy, self.gx], 0.0)
        sp = np.hypot(bx, by)
        f = np.minimum(1.0, 2 * self.vmax / np.maximum(sp, 1e-9)) / self.scale       # clip very long arrows
        return bx * f, by * f, np.ma.masked_where(~keep, sp)

    def update(self, i: int):
        B = self.B
        i = int(np.clip(i, 0, B['T'] - 1))
        X, R = B['X'][i][self.sl], self.R[i][self.sl]
        if not B['ok'][i]:
            R = np.full_like(R, np.nan)
        self.im[0].set_data(X)
        self.im[1].set_data(R)
        self.im[2].set_data(X)
        if self._cs is not None:
            self._cs.remove()
            self._cs = None
        Rz = np.nan_to_num(R, nan=0.0)
        if Rz.min() < self.r_thr:
            self._cs = self.ax[1].contour(self.xg, self.yg, Rz, levels=[self.r_thr], colors=[DARK['decay']], linewidths=1.0,
                                           linestyles='solid')
        u, v, sp = self._arrows(i)
        self.q.set_UVC(u, v, sp)
        t = B['t'][i]
        lab = self.label[i] if B['ok'][i] else 'frame excluded'
        self.txt.set_text(f'{lab + "   " if lab else ""}t = {t:7.1f} s')
        self.cur.set_xdata([t, t])
        a = np.clip(t - self.span / 2, B['t'][0], max(B['t'][0], B['t'][-1] - self.span))
        self.axT.set_xlim(a, a + self.span)
        return self

    def to_array(self) -> np.ndarray:
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def close(self):
        plt.close(self.fig)


def render_trio(B: dict, EV: dict | None = None, cfg: Config | None = None, out_dir: str | None = None, full: bool = True,
                clips: bool = True, t0: int | None = None, t1: int | None = None, fps: float = 10.0,
                max_clips: int | None = None, suffix: str = '', log=print, **movie_kw) -> list:
    """Full three-panel movie (``<worm>_trio.mp4``, frames t0 … t1) and one clip per rise → fall cycle
    (``clips/<worm>_<ids>_trio.mp4``). ``movie_kw`` goes to ``TrioMovie`` (causal, field, rate, ...); ``suffix`` is
    appended to the file names (e.g. '_rate' for the field of notebook 21)."""
    import matplotlib
    cfg = Config() if cfg is None else cfg
    if EV is None:
        EV = DA.events(B, cfg)
    elif 'EV' in EV:
        EV = EV['EV']
    out_dir = out_dir or movie_dir(DA.STUDY)
    backend = matplotlib.get_backend()
    plt.switch_backend('Agg')
    paths = []
    tag = '_trio' + ('_pastonly' if movie_kw.get('causal') else '') + ('_frac' if movie_kw.get('rate') == 'frac' else '') + suffix
    try:
        mv = TrioMovie(B, EV, cfg, **movie_kw)
        if full:
            a, b = (0 if t0 is None else int(t0)), (B['T'] - 1 if t1 is None else int(t1))
            name = f"{B['name']}{tag}" + ('' if t0 is None and t1 is None else f'_{a}-{b}')
            paths.append(render(mv, range(a, b + 1), os.path.join(out_dir, name + '.mp4'), fps))
            if log:
                log(f'[flowdyn] {paths[-1]}')
        if clips:
            for lab, a, b in clip_windows(B, dict(cyc=DA.cycles(EV)))[:max_clips]:
                paths.append(render(mv, range(a, b + 1), os.path.join(out_dir, 'clips', f"{B['name']}_{lab}{tag}.mp4"), fps))
                if log:
                    log(f'[flowdyn] {paths[-1]}')
        mv.close()
    finally:
        plt.switch_backend(backend)
    return paths
