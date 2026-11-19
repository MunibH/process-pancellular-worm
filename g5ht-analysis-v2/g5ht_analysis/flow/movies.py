"""Movies of the data and its flow field (reads only the notebooks/flow.py caches; no NIR / zarr access).

One movie frame per volume. Every arrow / streamline / HSV panel shows the *time-integrated* field: the WINDOW_S
vector mean of the reliable lag-k flow (flow.lag_fields: u_x_w, u_y_w), arrows only where the directional coherence
C ≥ COH_MIN — so the field no longer flickers with per-frame noise. ``instant=True`` restores the per-pair arrows.
Panels (default): signal + arrows | RFP + its arrows (registration null) | streamlines of the window-mean flow;
direction/speed image (colour wheel) | divergence (window mean) | front velocity of the raw ΔR/R₀ (arrows = how
the iso-contours move: outward on a spreading release, inward on a decay); strips with a cursor: global signal with
event markers, locomotion velocity with state shading, median speed (per-pair and window-mean, sensor vs RFP vs the
noise controls), coherent fraction (sensor, RFP, noise-sequence null). ``panels`` swaps 'FRONT' for 'CURL'.
Rendered with imageio/libx264 as in g5ht_movies/movie_utils.render_movie. Run via run_flow.py --stage movie.
"""
from __future__ import annotations

import os
import warnings

import numpy as np

from . import figures as ff
from . import flow as fl

BG, FG = 'black', '#dddddd'
SIG_COLOR, RFP_COLOR, VEL_COLOR, NOISE_COLOR = '#41AF5B', '#e07070', '#6fa8dc', '#999999'
running_mean = fl.running_mean
DEFAULT_PANELS = ('S', 'R', 'ST', 'HSV', 'DIV', 'FRONT')


def auto_limits(F: dict, L: dict, Lr: dict | None, Lf: dict | None = None) -> dict:
    ok = F['prep']['ok_frame']
    lim = dict(s_lo=float(np.nanpercentile(F['Ss'][ok], 1)), s_hi=float(np.nanpercentile(F['Ss'][ok], 99.7)),
               vmax=ff.display_scale(L), div=float(np.nanpercentile(np.abs(running_mean(L['div'], L.get('n_w', 19))), 97)),
               curl=float(np.nanpercentile(np.abs(L['curl']), 97)))
    if Lr is not None:
        lim['r_lo'], lim['r_hi'] = (float(np.nanpercentile(Lr['S'][ok], 1)), float(np.nanpercentile(Lr['S'][ok], 99.7)))
        lim['vmax'] = max(lim['vmax'], ff.display_scale(Lr))
    if Lf is not None:
        okf = np.isfinite(Lf['fx_w']) & np.isfinite(Lf['fy_w'])
        v = np.hypot(Lf['fx_w'][okf], Lf['fy_w'][okf])
        lim['fmax'] = float(max(np.nanpercentile(v, 95), 1e-6)) if v.size else lim['vmax']
        lim['f_lo'], lim['f_hi'] = (float(np.nanpercentile(Lf['S'][ok], 1)), float(np.nanpercentile(Lf['S'][ok], 99.7)))
    return lim


def _front_fields(Fraw: dict, n: int) -> dict:
    """Window-mean front-velocity vectors of the raw-signal cache (lag-free), plus its smoothed frames."""
    fr = Fraw['front']
    return dict(fx_w=running_mean(fr['fx'], n), fy_w=running_mean(fr['fy'], n), S=Fraw['Ss'], mask=Fraw['support_er'])


class FlowMovie:
    def __init__(self, F: dict, E: dict | None = None, Frfp: dict | None = None, k: int = fl.LAG_PRIMARY,
                 lim: dict | None = None, figsize=(15, 9.2), dpi: int = 100, window_s: float | None = None,
                 trace_span_s: float | None = None, Fraw: dict | None = None, panels=DEFAULT_PANELS, instant: bool = False):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.F, self.E, self.k, self.instant = F, E, k, instant
        self._Frfp = Frfp
        self.panels = tuple(panels)
        self.L = fl.lag_fields(F, k, continuity=False)
        self.Lr = fl.lag_fields(Frfp, k, continuity=False) if Frfp is not None else None
        self.window_s = float(window_s or self.L.get('window_s', fl.WINDOW_S))
        n = max(3, int(round(self.window_s / F['dt'])))
        self.L['n_w'] = n
        self.Lf = _front_fields(Fraw, n) if (Fraw is not None and 'front' in Fraw and 'FRONT' in self.panels) else None
        if 'FRONT' in self.panels and self.Lf is None:
            self.panels = tuple('CURL' if p_ == 'FRONT' else p_ for p_ in self.panels)
        self.lim = lim or auto_limits(F, self.L, self.Lr, self.Lf)
        self.div_rm = running_mean(self.L['div'], n)
        self.S_rm = running_mean(F['Ss'], n)
        self.t = F['t']
        self.trace_span_s = trace_span_s
        H, W = self.L['mask'].shape
        self.H, self.W = H, W
        self.ext = ff.extent_um(H, W)
        self.X, self.Y = ff.x_um(W), (np.arange(H) + 0.5) * fl.PX_UM
        self.fig = Figure(figsize=figsize, dpi=dpi, facecolor=BG)
        FigureCanvasAgg(self.fig)
        gs = self.fig.add_gridspec(6, 3, height_ratios=[1.6, 1.6, 0.6, 0.5, 0.6, 0.5], left=0.055, right=0.965, top=0.915,
                                   bottom=0.06, hspace=0.45, wspace=0.08)
        slots = dict(S=(0, 0), R=(0, 1), ST=(0, 2), HSV=(1, 0), DIV=(1, 1), CURL=(1, 2), FRONT=(1, 2))
        self.ax = {n_: self.fig.add_subplot(gs[slots[n_]]) for n_ in self.panels}
        self.ax_sig = self.fig.add_subplot(gs[2, :])
        self.ax_vel = self.fig.add_subplot(gs[3, :], sharex=self.ax_sig)
        self.ax_spd = self.fig.add_subplot(gs[4, :], sharex=self.ax_sig)
        self.ax_coh = self.fig.add_subplot(gs[5, :], sharex=self.ax_sig)
        for a in list(self.ax.values()) + [self.ax_sig, self.ax_vel, self.ax_spd, self.ax_coh]:
            a.set_facecolor(BG)
            a.tick_params(colors=FG, labelsize=8)
            for s in a.spines.values():
                s.set_color(FG)
        for a in self.ax.values():
            a.set_xticks([])
            a.set_yticks([])
        lm = self.lim
        what = 'per-pair' if instant else f'{self.window_s:.0f}-s mean'
        self.im = {}
        self.im['S'] = self.ax['S'].imshow(np.zeros((H, W)), cmap=ff.CM['signal'], vmin=lm['s_lo'], vmax=lm['s_hi'], extent=self.ext)
        self.ax['S'].set_title(f'{fl.SIGNAL_LABELS[F["signal"]]} + {what} flow (k = {k}, {k * F["dt"]:.1f} s)' +
                               ('' if instant else f'\narrows where C ≥ {fl.COH_MIN:g}'), color=FG, fontsize=9, loc='left')
        if self.Lr is not None:
            self.im['R'] = self.ax['R'].imshow(np.zeros((H, W)), cmap='gray', vmin=lm['r_lo'], vmax=lm['r_hi'], extent=self.ext)
            self.ax['R'].set_title('RFP (registration null) + its flow', color=FG, fontsize=9, loc='left')
        else:
            self.im['R'] = self.ax['R'].imshow(np.zeros((H, W)), cmap=ff.CM['speed'], vmin=0, vmax=lm['vmax'], extent=self.ext)
            self.ax['R'].set_title('speed (µm/s)', color=FG, fontsize=9, loc='left')
        self.im['ST'] = self.ax['ST'].imshow(np.zeros((H, W)), cmap=ff.CM['signal'], vmin=lm['s_lo'], vmax=lm['s_hi'], extent=self.ext)
        self.ax['ST'].set_title(f'streamlines of the {self.window_s:.0f}-s mean flow (coherent pixels)', color=FG, fontsize=9, loc='left')
        self.im['HSV'] = self.ax['HSV'].imshow(np.zeros((H, W, 3)), extent=self.ext)
        self.ax['HSV'].set_title(f'direction (hue) × speed (brightness), {what}', color=FG, fontsize=9, loc='left')
        self.im['DIV'] = self.ax['DIV'].imshow(np.zeros((H, W)), cmap=ff.CM['div'], vmin=-lm['div'], vmax=lm['div'], extent=self.ext)
        self.ax['DIV'].set_title(f'divergence, {self.window_s:.0f}-s mean (red = expansion)', color=FG, fontsize=9, loc='left')
        if 'CURL' in self.ax:
            self.im['CURL'] = self.ax['CURL'].imshow(np.zeros((H, W)), cmap=ff.CM['curl'], vmin=-lm['curl'], vmax=lm['curl'], extent=self.ext)
            self.ax['CURL'].set_title('curl', color=FG, fontsize=9, loc='left')
        if 'FRONT' in self.ax:
            self.im['FRONT'] = self.ax['FRONT'].imshow(np.zeros((H, W)), cmap=ff.CM['signal'], vmin=lm['f_lo'], vmax=lm['f_hi'], extent=self.ext)
            self.ax['FRONT'].set_title(f'raw ΔR/R₀ + front velocity ({self.window_s:.0f}-s mean): how the contours move', color=FG, fontsize=9, loc='left')
        wheel = self.fig.add_axes([0.058, 0.545, 0.065, 0.1], projection='polar')
        ff.draw_wheel(wheel, lm['vmax'], bg='black')
        wheel.set_facecolor(BG)
        wheel.tick_params(colors=FG)
        wheel.title.set_color(FG)
        for key in ('DIV', 'CURL'):
            if key in self.im:
                c = self.fig.colorbar(self.im[key], ax=self.ax[key], fraction=0.02, pad=0.01)
                c.ax.tick_params(colors=FG, labelsize=7)
                c.set_label('1/s', color=FG, fontsize=7)
                c.outline.set_visible(False)
        self.q = {}
        self.stream = None
        self.txt = self.fig.text(0.5, 0.975, '', color=FG, fontsize=11, ha='center', va='center', fontweight='bold')
        self._draw_traces()
        self.fig.suptitle(f'{F["name"]} ({ff.GLAB[F["group"]]})', color=FG, fontsize=9, x=0.04, ha='left')
        ff.arrow_legend(self.ax['S'], lm['vmax'], 9 / max(lm['vmax'], 1e-6))
        if 'FRONT' in self.ax:
            ff.arrow_legend(self.ax['FRONT'], lm['fmax'], 9 / max(lm['fmax'], 1e-6), color=ff.ARROW_FRONT)

    def _draw_traces(self):
        F, E, L, t = self.F, self.E, self.L, self.t
        k = self.k
        a = self.ax_sig
        g = F['lags'][f'k{k}']['series']['S']
        a.plot(t, g, c=SIG_COLOR, lw=1.0)
        a.set_ylabel('global\nsignal', color=FG, fontsize=8)
        a.tick_params(labelbottom=False)
        if E is not None:
            mk = {'encounter': ('w', '|'), 'rise': ('#7fdc8f', '^'), 'fall': ('#c79be0', 'v'), 'reverse_on': (fl.STATE_COLORS[-1], 'o')}
            y = np.nanmax(g) if np.isfinite(g).any() else 1
            for kd, (col, m) in mk.items():
                ons = E['events'].get(kd, np.array([], int))
                if ons.size:
                    a.plot(t[ons], np.full(ons.size, y), m, color=col, ms=5, label=fl.EVENT_LABELS[kd], clip_on=False)
            a.legend(loc='upper right', ncol=4, fontsize=7, frameon=False, labelcolor=FG)
        b = self.ax_vel
        D = F['D']
        s = D['state'].to_numpy(float)
        for sv, col in fl.STATE_COLORS.items():
            if sv != 0:
                b.fill_between(t, 0, 1, where=(s == sv), transform=b.get_xaxis_transform(), color=col, alpha=0.3, lw=0, step='mid')
        b.plot(t, D['vel_lp'], c=VEL_COLOR, lw=1.0)
        b.axhline(0, c=FG, lw=0.4)
        b.set_ylabel('velocity\n(mm/s)', color=FG, fontsize=8)
        b.tick_params(labelbottom=False)
        c = self.ax_spd
        sp = F['lags'][f'k{k}']['series']['speed']
        c.plot(t, sp, c=SIG_COLOR, lw=0.8, alpha=0.6, label='sensor, per pair')
        wm = F['lags'][f'k{k}'].get('wm')
        if wm is not None:
            c.plot(t, wm['series']['speed'], c=SIG_COLOR, lw=1.4, label=f'sensor, {self.window_s:.0f}-s mean')
        if self.Lr is not None:
            c.plot(t, self.F_rfp_series('speed'), c=RFP_COLOR, lw=0.8, alpha=0.6, label='RFP, per pair')
            if 'wm' in self.Frfp_lag():
                c.plot(t, self.Frfp_lag()['wm']['series']['speed'], c=RFP_COLOR, lw=1.4, label=f'RFP, {self.window_s:.0f}-s mean')
        N = F['noise'][f'k{k}']
        c.axhline(N['q50'], c=NOISE_COLOR, lw=0.8, ls='--', label='noise control (upper)')
        if 'seq' in N and np.isfinite(N['seq'].get('wm_q50', np.nan)):
            c.axhline(N['seq']['wm_q50'], c=NOISE_COLOR, lw=0.8, ls=':', label='noise sequence, window mean')
        c.set_ylabel('median\nspeed (µm/s)', color=FG, fontsize=8)
        c.tick_params(labelbottom=False)
        c.legend(loc='upper right', ncol=6, fontsize=6.5, frameon=False, labelcolor=FG)
        d = self.ax_coh
        if wm is not None:
            d.plot(t, wm['series']['coh_frac'], c=SIG_COLOR, lw=1.2, label='sensor')
            if self.Lr is not None and 'wm' in self.Frfp_lag():
                d.plot(t, self.Frfp_lag()['wm']['series']['coh_frac'], c=RFP_COLOR, lw=1.2, label='RFP')
            if 'seq' in N and np.isfinite(N['seq'].get('coh_frac', np.nan)):
                d.axhline(N['seq']['coh_frac'], c=NOISE_COLOR, lw=0.8, ls=':', label='noise sequence')
            d.set_ylim(0, 1)
            d.legend(loc='upper right', ncol=3, fontsize=6.5, frameon=False, labelcolor=FG)
        d.set_ylabel(f'coherent\nfraction', color=FG, fontsize=8)
        d.set_xlabel('t (s from encounter)' if F['enc'] is not None else 't (s)', color=FG, fontsize=8)
        self.cur = [ax.axvline(t[0], c='w', lw=1.0) for ax in (a, b, c, d)]
        a.set_xlim(t[0], t[-1])

    def Frfp_lag(self):
        return self._Frfp['lags'][f'k{self.k}'] if getattr(self, '_Frfp', None) is not None else {}

    def F_rfp_series(self, key):
        return self.Frfp_lag()['series'][key]

    def _quiver(self, key, ax, ux, uy, color, mask, coh=None, vmax=None):
        if key in self.q:
            self.q[key].remove()
        v = self.lim['vmax'] if vmax is None else vmax
        self.q[key] = ff.quiver_sub(ax, ux, uy, mask, step=4, scale=9 / max(v, 1e-6), color=color, width=0.005, coh=coh)

    def _field(self, L, i):
        if self.instant:
            return L['u_x'][i], L['u_y'][i], None
        return L['u_x_w'][i], L['u_y_w'][i], L['coh'][i]

    def update(self, i: int):
        F, L, lm = self.F, self.L, self.lim
        self.im['S'].set_data(F['Ss'][i])
        ux, uy, coh = self._field(L, i)
        self._quiver('S', self.ax['S'], ux, uy, ff.ARROW, L['mask'], coh)
        if self.Lr is not None:
            self.im['R'].set_data(self.Lr['S'][i])
            rx, ry, rc = self._field(self.Lr, i)
            self._quiver('R', self.ax['R'], rx, ry, ff.ARROW_RFP, self.Lr['mask'], rc)
        else:
            self.im['R'].set_data(L['speed'][i])
        self.im['ST'].set_data(self.S_rm[i])
        ax = self.ax['ST']
        if self.stream is not None:                 # streamplot adds a LineCollection and arrow patches: drop them
            n_c, n_p = self.stream
            for c in list(ax.collections[n_c:]):
                c.remove()
            for p in list(ax.patches[n_p:]):
                p.remove()
            self.stream = None
        keep = np.isfinite(L['coh'][i]) & (L['coh'][i] >= fl.COH_MIN)
        sx, sy = np.where(keep, np.nan_to_num(L['u_x_w'][i]), 0.0), np.where(keep, np.nan_to_num(L['u_y_w'][i]), 0.0)
        if np.abs(sx).max() > 0 or np.abs(sy).max() > 0:
            n_c, n_p = len(ax.collections), len(ax.patches)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ax.streamplot(self.X, self.Y, sx, sy, color='w', density=1.1, linewidth=0.7, arrowsize=0.7)
            self.stream = (n_c, n_p)
        hx, hy = (L['u_x_all'][i], L['u_y_all'][i]) if self.instant else (L['u_x_w'][i], L['u_y_w'][i])
        self.im['HSV'].set_data(ff.flow_rgb(hx, hy, lm['vmax'], bg='black'))
        self.im['DIV'].set_data(self.div_rm[i])
        if 'CURL' in self.im:
            self.im['CURL'].set_data(L['curl'][i])
        if 'FRONT' in self.im:
            self.im['FRONT'].set_data(self.Lf['S'][i])
            self._quiver('FRONT', self.ax['FRONT'], self.Lf['fx_w'][i], self.Lf['fy_w'][i], ff.ARROW_FRONT, self.Lf['mask'], vmax=lm['fmax'])
        tc = self.t[i]
        st_ = F['D']['state'].iat[i]
        lab = {1: 'forward', 0: 'pause', -1: 'reverse'}.get(st_ if np.isfinite(st_) else None, '')
        wm = F['lags'][f'k{self.k}'].get('wm')
        sp = wm['series']['speed'][i] if wm is not None else F['lags'][f'k{self.k}']['series']['speed'][i]
        cf = wm['series']['coh_frac'][i] if wm is not None else np.nan
        self.txt.set_text(f't = {tc:7.1f} s    vol {i}    {lab:8s}    median flow speed {sp:.2f} µm/s    coherent {cf:.0%}' if np.isfinite(sp)
                          else f't = {tc:7.1f} s    vol {i}    {lab}')
        for c in self.cur:
            c.set_xdata([tc, tc])
        if self.trace_span_s is not None:
            h = self.trace_span_s / 2
            self.ax_sig.set_xlim(tc - h, tc + h)

    def to_array(self) -> np.ndarray:
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def render(mf: FlowMovie, frames, out_path: str, fps: float = 10.0, quality: int = 8) -> str:
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with imageio.get_writer(out_path, fps=fps, codec='libx264', quality=quality, pixelformat='yuv420p', macro_block_size=2) as w:
        for i in frames:
            mf.update(int(i))
            w.append_data(mf.to_array())
    return out_path


def clip_windows(F: dict, E: dict | None, max_per_kind: int = 5) -> list:
    """(label, t0, t1) volume windows for the event clips: encounter ±30 s; rises, falls, reverse onsets −10…+30 s."""
    dt, T = F['dt'], F['T']
    out = []
    if E is None:
        return out
    ev = E['events']
    spans = {'encounter': (-30, 30), 'rise': (-10, 30), 'fall': (-10, 30), 'reverse_on': (-10, 30)}
    for kd, (a, b) in spans.items():
        for j, i in enumerate(ev.get(kd, np.array([], int))[:max_per_kind]):
            t0, t1 = max(0, int(i + a / dt)), min(T - 1, int(i + b / dt))
            if t1 - t0 > 5:
                out.append((f'{kd}_{j}', t0, t1))
    return out


def _movie(F, E, Fr, Fraw, k, panels, instant, **kw):
    return FlowMovie(F, E, Fr, k, Fraw=Fraw, panels=panels, instant=instant, **kw)


def render_worm(name: str, cache_dir: str = fl.CACHE_DIR, out_dir: str = fl.MOVIE_DIR, k: int = fl.LAG_PRIMARY,
                fps: float = 10.0, t0=None, t1=None, clips: bool = True, quality: int = 8, log=print,
                panels=DEFAULT_PANELS, instant: bool = False) -> list:
    """Full movie (all ok frames, or [t0, t1]) and the event clips of one worm from its caches."""
    import time
    F = fl.load_flow(name, 'dRR0', cache_dir, lags=(k,))
    Fr = fl.load_flow(name, 'rfp', cache_dir, lags=(k,)) if os.path.exists(fl.flow_path(name, 'rfp', cache_dir)) else None
    Fraw = fl.load_flow(name, 'dRR0_raw', cache_dir, lags=()) if os.path.exists(fl.flow_path(name, 'dRR0_raw', cache_dir)) else None
    E = fl.load_events(name, cache_dir)
    mf = _movie(F, E, Fr, Fraw, k, panels, instant)
    ok = np.flatnonzero(F['prep']['ok_frame'])
    a = int(ok[0] if t0 is None else t0)
    b = int(ok[-1] if t1 is None else t1)
    paths = []
    tt = time.time()
    tag = f'k{k}' + ('_instant' if instant else '')
    p = os.path.join(out_dir, f'flow_{name}_{tag}.mp4')
    render(mf, range(a, b + 1), p, fps, quality)
    log(f'  [{name}] full movie {b - a + 1} frames in {time.time() - tt:.0f}s -> {p}')
    paths.append(p)
    if clips:
        for lab, c0, c1 in clip_windows(F, E):
            tt = time.time()
            mc = _movie(F, E, Fr, Fraw, k, panels, instant, lim=mf.lim, trace_span_s=80.0)
            p = os.path.join(out_dir, 'clips', f'clip_{name}_{lab}_{tag}.mp4')
            render(mc, range(c0, c1 + 1), p, fps / 2, quality)
            log(f'  [{name}] clip {lab}: {c1 - c0 + 1} frames in {time.time() - tt:.0f}s -> {p}')
            paths.append(p)
    return paths


# ============================================================================= flow-method bench movie
BENCH_ORDER = ff.BENCH_ORDER


class BenchMovie:
    """2 × 2 panels, one estimator each (notebooks/flow_methods.py caches): the raw ΔR/R₀ frame with the method's
    past-only (causal) field where it reports a vector — the arrows lag the change by ≈ 2–3 s and never precede it —
    one arrow scale for all methods (reference arrow in each panel), thin arrows; strips: global signal with event
    markers and the per-frame median speed of every method."""

    def __init__(self, B: dict, P: dict, E: dict | None = None, keys=None, figsize=(14, 9.6), dpi: int = 100,
                 trace_span_s: float | None = None, lim: dict | None = None, causal: bool = True):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.B, self.P, self.E, self.causal = B, P, E, causal
        self.keys = [k for k in (keys or BENCH_ORDER) if k in B][:4]
        d0 = B[self.keys[0]]
        self.X, self.mask, self.ok = d0['X'], d0['mask'], d0['ok']
        self.F = {k: ff.bench_field(B[k], causal) for k in self.keys}
        self.t = np.asarray(P['t'])
        self.trace_span_s = trace_span_s
        T, H, W = self.X.shape
        self.ext = ff.extent_um(H, W)
        self.lim = lim or self.auto_limits()
        self.fig = Figure(figsize=figsize, dpi=dpi, facecolor=BG)
        FigureCanvasAgg(self.fig)
        n_c = 2
        n_r = int(np.ceil(len(self.keys) / n_c))
        gs = self.fig.add_gridspec(n_r + 2, n_c, height_ratios=[1.0] * n_r + [0.42, 0.5], left=0.045, right=0.985, top=0.9, bottom=0.06,
                                   hspace=0.3, wspace=0.05)
        self.ax, self.im, self.q = {}, {}, {}
        tab = P['scoreboard'].set_index('key')
        lag = P.get('lag_s', {})
        for j, k in enumerate(self.keys):
            ax = self.fig.add_subplot(gs[j // n_c, j % n_c])
            d = B[k]
            ax.set_facecolor(BG)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(FG)
            self.im[k] = ax.imshow(np.zeros((H, W)), cmap=ff.CM['signal'], vmin=self.lim['s_lo'], vmax=self.lim['s_hi'], extent=self.ext)
            r2 = tab.loc[k, 'r2fit_u_k8'] if k in tab.index else np.nan
            lg = f", lags ≈ {lag.get(k, np.nan):.1f} s" if causal and np.isfinite(lag.get(k, np.nan)) else ''
            ax.set_title(f"{k}: {ff._short(d['label'], 70)}\nfit R² {r2:+.3f}   {'past-only field' if causal else 'centred field'}{lg}",
                         color=FG, fontsize=8.5, loc='left')
            ff.arrow_legend(ax, self.lim['vmax'], ff.ARROW_UM_PER_VMAX / self.lim['vmax'], color=ff.ARROW)
            self.ax[k] = ax
        self.ax_sig = self.fig.add_subplot(gs[n_r, :])
        self.ax_spd = self.fig.add_subplot(gs[n_r + 1, :], sharex=self.ax_sig)
        for a in (self.ax_sig, self.ax_spd):
            a.set_facecolor(BG)
            a.tick_params(colors=FG, labelsize=8)
            for s in a.spines.values():
                s.set_color(FG)
        self.txt = self.fig.text(0.5, 0.985, '', color=FG, fontsize=11, ha='center', va='center', fontweight='bold')
        self.fig.suptitle(f"{P['name']}: flow-method bench (gated to the signal range)", color=FG, fontsize=9, x=0.04, y=0.985, ha='left')
        self._draw_traces()

    def auto_limits(self) -> dict:
        ok = self.ok
        return dict(s_lo=float(np.nanpercentile(self.X[ok][:, self.mask], 1)), s_hi=float(np.nanpercentile(self.X[ok][:, self.mask], 99.7)),
                    vmax=ff.bench_scale(self.B, self.keys, causal=self.causal))

    def _draw_traces(self):
        t = self.t
        a = self.ax_sig
        g = np.nanmean(self.X[:, self.mask], 1)
        a.plot(t, g, c=SIG_COLOR, lw=1.0)
        a.set_ylabel('global\nsignal', color=FG, fontsize=8)
        a.tick_params(labelbottom=False)
        if self.E is not None:
            mk = {'encounter': ('w', '|'), 'rise': ('#7fdc8f', '^'), 'fall': ('#c79be0', 'v'), 'reverse_on': (fl.STATE_COLORS[-1], 'o')}
            y = np.nanmax(g) if np.isfinite(g).any() else 1
            for kd, (col, m) in mk.items():
                ons = self.E['events'].get(kd, np.array([], int))
                if ons.size:
                    a.plot(t[ons], np.full(ons.size, y), m, color=col, ms=5, label=fl.EVENT_LABELS[kd], clip_on=False)
            a.legend(loc='upper right', ncol=4, fontsize=7, frameon=False, labelcolor=FG)
        b = self.ax_spd
        for k in self.keys:
            F = self.F[k]
            sp = np.hypot(F['u_x'], F['u_y'])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                med = np.nanmedian(np.where(self.mask[None] & (F['cls'] > 0), sp, np.nan).reshape(sp.shape[0], -1), 1)
            b.plot(t, med, c=ff.METHOD_COLORS.get(k, FG), lw=0.9, label=k)
        allv = np.concatenate([l.get_ydata()[np.isfinite(l.get_ydata())] for l in b.get_lines()]) if b.get_lines() else np.array([1.0])
        b.set_ylim(0, float(np.percentile(allv, 99)) * 1.1 if allv.size else 1.0)
        b.set_ylabel('median speed\n(µm/s)', color=FG, fontsize=8)
        b.set_xlabel('t (s from encounter)', color=FG, fontsize=8)
        b.legend(loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=7, frameon=False, labelcolor=FG, borderaxespad=0.1)
        self.cur = [ax.axvline(t[0], c='w', lw=1.0) for ax in (a, b)]
        a.set_xlim(t[0], t[-1])

    def update(self, i: int):
        vmax = self.lim['vmax']
        for k in self.keys:
            F = self.F[k]
            ax = self.ax[k]
            self.im[k].set_data(self.X[i])
            if k in self.q:
                self.q[k].remove()
            self.q[k] = ff.quiver_sub(ax, F['u_x'][i], F['u_y'][i], F['cls'][i] > 0, step=4, scale=ff.ARROW_UM_PER_VMAX / max(vmax, 1e-6),
                                      color=ff.ARROW, max_speed=ff.ARROW_CLIP * vmax)
        tc = self.t[i]
        D = self.B[self.keys[0]].get('D')
        lab = ''
        if D is not None and 'state' in D:
            st_ = D['state'].iat[i]
            lab = {1: 'forward', 0: 'pause', -1: 'reverse'}.get(st_ if np.isfinite(st_) else None, '')
        self.txt.set_text(f't = {tc:7.1f} s    vol {i}    {lab}')
        for c in self.cur:
            c.set_xdata([tc, tc])
        if self.trace_span_s is not None:
            h = self.trace_span_s / 2
            self.ax_sig.set_xlim(tc - h, tc + h)

    def to_array(self) -> np.ndarray:
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def render_bench(name: str = 'worm001', cache_dir: str = fl.CACHE_DIR, out_dir: str = fl.MOVIE_DIR, fps: float = 10.0, t0=None, t1=None,
                 clips: bool = True, quality: int = 8, log=print, keys=None, n_clips: int = 3, causal: bool = True) -> list:
    """Full bench movie of one worm and clips around the first ``n_clips`` rises, from the bench caches."""
    import time
    from . import methods as fm
    P = fm.load_bench_pool(name, cache_dir)
    if P is None:
        raise FileNotFoundError('run the bench-pool stage first')
    keys = [k for k in (keys or BENCH_ORDER) if k in P['keys']]
    B = {k: fm.load_bench(name, k, cache_dir) for k in keys}
    E = fl.load_events(name, cache_dir)
    mv = BenchMovie(B, P, E, keys, causal=causal)
    ok = np.flatnonzero(mv.ok)
    a = int(ok[0] if t0 is None else t0)
    b = int(ok[-1] if t1 is None else t1)
    paths = []
    tt = time.time()
    p = os.path.join(out_dir, f'bench_{name}.mp4')
    render(mv, range(a, b + 1), p, fps, quality)
    log(f'  [{name}] bench movie {b - a + 1} frames in {time.time() - tt:.0f}s -> {p}')
    paths.append(p)
    if clips and E is not None:
        for lab, c0, c1 in [w for w in clip_windows(dict(dt=P['dt'], T=mv.X.shape[0]), E) if w[0].startswith('rise')][:n_clips]:
            tt = time.time()
            mc = BenchMovie(B, P, E, keys, lim=mv.lim, trace_span_s=80.0, causal=causal)
            p = os.path.join(out_dir, 'clips', f'bench_{name}_{lab}.mp4')
            render(mc, range(c0, c1 + 1), p, fps / 2, quality)
            log(f'  [{name}] bench clip {lab}: {c1 - c0 + 1} frames in {time.time() - tt:.0f}s -> {p}')
            paths.append(p)
    return paths


# ============================================================================= data | data + field, one estimator
class SideBySideMovie:
    """Two panels on one colour scale: left = the preprocessed frame alone (the bench input X: raw z-max ΔR/R₀,
    NaN-aware smoothed, support only), right = the same frame with one estimator's field (default the past-only
    ``stlk_bc`` field) where the method reports a vector (class > 0). Arrows: one reference speed for the whole movie
    (``style['speed_pct']`` percentile of the defined speeds), length clipped at ``arrow_clip`` × it; plain pastel-green
    arrows, or coloured by speed with ``speed_colors=True``. Strips: global signal (event markers if ``E`` is given)
    and the per-frame median speed of the field, with a cursor. ``d`` = ``methods.load_bench(worm, method)``."""

    def __init__(self, d: dict, E: dict | None = None, causal: bool = True, speed_colors: bool = False, style: dict | None = None,
                 lim: dict | None = None, trace_span_s: float | None = None, figsize=(14, 5.4), dpi: int = 100, traces: bool = True):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.d, self.E, self.causal, self.speed_colors = d, E, causal, speed_colors
        self.st = ff._st(style)
        self.key = str(d['key'])
        self.X, self.ok = d['X'], d['ok']
        self.Fd = ff.bench_field(d, causal)
        self.vec = self.Fd['cls'] > 0
        self.t = np.asarray(d['t'], float)
        self.trace_span_s = trace_span_s
        T, H, W = self.X.shape
        self.ext = ff.extent_um(H, W)
        self.lim = lim or dict(s_lo=float(d['s_lo']), s_hi=float(d['s_hi']),
                               vmax=ff.bench_scale({self.key: d}, [self.key], pct=self.st['speed_pct'], causal=causal))
        self.fig = Figure(figsize=figsize, dpi=dpi, facecolor=BG)
        FigureCanvasAgg(self.fig)
        hr = [1.0, 0.3, 0.3] if traces else [1.0]
        gs = self.fig.add_gridspec(len(hr), 2, height_ratios=hr, left=0.05, right=0.9 if speed_colors else 0.935, top=0.9,
                                   bottom=0.09 if traces else 0.03, hspace=0.3, wspace=0.03)
        self.ax_d, self.ax_f = self.fig.add_subplot(gs[0, 0]), self.fig.add_subplot(gs[0, 1])
        cmap = self.st['signal_cmap']
        for ax in (self.ax_d, self.ax_f):
            ax.set_facecolor(BG)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(FG)
        self.im_d = self.ax_d.imshow(np.zeros((H, W)), cmap=cmap, vmin=self.lim['s_lo'], vmax=self.lim['s_hi'], extent=self.ext)
        self.im_f = self.ax_f.imshow(np.zeros((H, W)), cmap=cmap, vmin=self.lim['s_lo'], vmax=self.lim['s_hi'], extent=self.ext)
        lag = float(d['causal'].get('lag_s', np.nan)) if causal and 'causal' in d else np.nan
        self.ax_d.set_title('preprocessed ΔR/R₀ (z-max, smoothed)', color=FG, fontsize=9.5, loc='left')
        self.ax_f.set_title(f"+ {self.key} field ({'past-only' if causal else 'centred'}"
                            + (f', lags ≈ {lag:.1f} s' if np.isfinite(lag) else '') + ')', color=FG, fontsize=9.5, loc='left')
        self.ax_f.apply_aspect()
        pos = self.ax_f.get_position()                      # colour bars hug the image (its height after the aspect fix)
        cax = self.fig.add_axes([pos.x1 + 0.008, pos.y0, 0.009, pos.height])
        cb = self.fig.colorbar(self.im_d, cax=cax)
        cb.ax.tick_params(colors=FG, labelsize=7)
        cb.set_label('ΔR/R₀', color=FG, fontsize=8)
        cb.outline.set_visible(False)
        vmax = self.lim['vmax']
        self.scale = self.st['arrow_um'] / max(vmax, 1e-6)
        if speed_colors:
            from matplotlib.cm import ScalarMappable
            sm = ScalarMappable(cmap=self.st['speed_cmap'])
            sm.set_clim(0, vmax)
            cax2 = self.fig.add_axes([pos.x1 + 0.052, pos.y0, 0.009, pos.height])
            cb2 = self.fig.colorbar(sm, cax=cax2)
            cb2.ax.tick_params(colors=FG, labelsize=7)
            cb2.set_label('arrow speed (µm/s)', color=FG, fontsize=8)
            cb2.outline.set_visible(False)
        else:
            ff.arrow_legend(self.ax_f, vmax, self.scale, color=self.st['arrow_color'])
        self.q = None
        self.txt = self.fig.text(0.5, 0.965, '', color=FG, fontsize=11, ha='center', va='center', fontweight='bold')
        self.fig.suptitle(f"{d['name']}", color=FG, fontsize=9, x=0.04, y=0.965, ha='left')
        self.cur = []
        if traces:
            self._draw_traces(gs)

    def _draw_traces(self, gs):
        t, X = self.t, self.X
        a = self.fig.add_subplot(gs[1, :])
        b = self.fig.add_subplot(gs[2, :], sharex=a)
        for ax in (a, b):
            ax.set_facecolor(BG)
            ax.tick_params(colors=FG, labelsize=8)
            for s in ax.spines.values():
                s.set_color(FG)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            g = np.nanmean(X[:, self.d['mask']], 1)
            sp = np.hypot(self.Fd['u_x'], self.Fd['u_y'])
            med = np.nanmedian(np.where(self.vec, sp, np.nan).reshape(sp.shape[0], -1), 1)
        a.plot(t, g, c=SIG_COLOR, lw=1.0)
        a.set_ylabel('global\nΔR/R₀', color=FG, fontsize=8)
        a.tick_params(labelbottom=False)
        if self.E is not None:
            mk = {'encounter': ('w', '|'), 'rise': ('#7fdc8f', '^'), 'fall': ('#c79be0', 'v'), 'reverse_on': (fl.STATE_COLORS[-1], 'o')}
            y = np.nanmax(g) if np.isfinite(g).any() else 1
            for kd, (col, m) in mk.items():
                ons = self.E['events'].get(kd, np.array([], int))
                if ons.size:
                    a.plot(t[ons], np.full(ons.size, y), m, color=col, ms=5, label=fl.EVENT_LABELS[kd], clip_on=False)
            a.legend(loc='upper right', ncol=4, fontsize=7, frameon=False, labelcolor=FG)
        b.plot(t, med, c=ff.ARROW, lw=0.9)
        fin = med[np.isfinite(med)]
        b.set_ylim(0, float(np.percentile(fin, 99)) * 1.1 if fin.size else 1.0)
        b.set_ylabel('median\nspeed (µm/s)', color=FG, fontsize=8)
        b.set_xlabel('t (s from encounter)' if self.d.get('enc') is not None else 't (s)', color=FG, fontsize=8)
        self.cur = [ax.axvline(t[0], c='w', lw=1.0) for ax in (a, b)]
        a.set_xlim(t[0], t[-1])
        self.ax_sig = a

    def update(self, i: int):
        st, vmax = self.st, self.lim['vmax']
        self.im_d.set_data(self.X[i])
        self.im_f.set_data(self.X[i])
        if self.q is not None:
            self.q.remove()
        ux, uy, m = self.Fd['u_x'][i], self.Fd['u_y'][i], self.vec[i]
        if self.speed_colors:
            self.q = ff.quiver_speed(self.ax_f, ux, uy, m, vmax, step=st['arrow_step'], scale=self.scale, cmap=st['speed_cmap'],
                                     max_speed=st['arrow_clip'] * vmax, width=st['arrow_width'])
        else:
            self.q = ff.quiver_sub(self.ax_f, ux, uy, m, step=st['arrow_step'], scale=self.scale, color=st['arrow_color'],
                                   width=st['arrow_width'], max_speed=st['arrow_clip'] * vmax)
        tc = self.t[i]
        D = self.d.get('D')
        lab = ''
        if D is not None and 'state' in D:
            s_ = D['state'].iat[i]
            lab = {1: 'forward', 0: 'pause', -1: 'reverse'}.get(s_ if np.isfinite(s_) else None, '')
        self.txt.set_text(f't = {tc:7.1f} s    vol {i}    {lab}')
        for c in self.cur:
            c.set_xdata([tc, tc])
        if self.trace_span_s is not None and self.cur:
            h = self.trace_span_s / 2
            self.ax_sig.set_xlim(tc - h, tc + h)

    def to_array(self) -> np.ndarray:
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def render_side_by_side(name: str = 'worm001', method: str = 'stlk_bc', cache_dir: str = fl.CACHE_DIR, out_dir: str = fl.MOVIE_DIR,
                        fps: float = 10.0, t0=None, t1=None, clips: bool = False, n_clips: int = 3, quality: int = 8, log=print,
                        causal: bool = True, speed_colors: bool = False, style: dict | None = None, E='auto', d: dict | None = None,
                        out_path: str | None = None, **kw) -> list:
    """Movie of the preprocessed data next to the data + ``method``'s field (bench cache ``bench_<name>_<method>.npz``;
    no bench-pool needed). Full recording (all ok frames) or volumes [t0, t1]; ``clips`` adds −10…+30 s windows around
    the first ``n_clips`` rises (needs the events cache). ``E='auto'`` loads the events cache if it exists (≈ 0.5–1 GB;
    pass ``E=None`` to skip, or an already loaded dict); ``d`` = an already loaded ``fm.load_bench`` dict.
    -> ``movies/flow/side_<name>_<method>[_t0-t1].mp4`` (or ``out_path``), clips in ``movies/flow/clips/``."""
    import time
    from . import methods as fm
    if d is None:
        p_ = fm.bench_path(name, method, cache_dir)
        if not os.path.exists(p_):
            raise FileNotFoundError(f'{p_}: run g5ht-analysis flow --stage bench --worm {name} --bench-method {method}')
        d = fm.load_bench(name, method, cache_dir)
    if isinstance(E, str) and E == 'auto':
        E = fl.load_events(name, cache_dir)
    mv = SideBySideMovie(d, E, causal=causal, speed_colors=speed_colors, style=style, **kw)
    ok = np.flatnonzero(mv.ok)
    a = int(ok[0] if t0 is None else t0)
    b = int(ok[-1] if t1 is None else t1)
    tag = f'{method}' + ('' if causal else '_centred') + ('_speed' if speed_colors else '')
    rng = '' if (t0 is None and t1 is None) else f'_{a}-{b}'
    p = out_path or os.path.join(out_dir, f'side_{name}_{tag}{rng}.mp4')
    tt = time.time()
    render(mv, range(a, b + 1), p, fps, quality)
    log(f'  [{name}] side-by-side {method} movie {b - a + 1} frames in {time.time() - tt:.0f}s -> {p}')
    paths = [p]
    if clips and E is not None:
        for lab, c0, c1 in [w for w in clip_windows(dict(dt=float(d['dt']), T=mv.X.shape[0]), E) if w[0].startswith('rise')][:n_clips]:
            tt = time.time()
            mc = SideBySideMovie(d, E, causal=causal, speed_colors=speed_colors, style=style, lim=mv.lim, trace_span_s=80.0, **kw)
            pc = os.path.join(out_dir, 'clips', f'side_{name}_{tag}_{lab}.mp4')
            render(mc, range(c0, c1 + 1), pc, fps / 2, quality)
            log(f'  [{name}] side-by-side clip {lab}: {c1 - c0 + 1} frames in {time.time() - tt:.0f}s -> {pc}')
            paths.append(pc)
    return paths
