"""Synced NIR + confocal z-MIP + global-signal movies for one g5HT recording.

Timebase is the NIR camera (20 Hz): each movie frame is one NIR frame, the confocal panel holds the z-MIP of
the volume that NIR frame belongs to (``sync_results.h5`` ``nir_to_confocal``), and a cursor sweeps the
signal / velocity traces. Confocal data is the raw registered zarr (``<out_dir>/<reg_type>.zarr``,
T C Z H W, C = gfp, rfp), z-maxed one volume at a time.
"""
from __future__ import annotations

import os
import sys

import h5py
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), 'g5ht-analysis')
for p in (ANALYSIS, os.path.join(ANALYSIS, 'notebooks')):
    if p not in sys.path:
        sys.path.insert(0, p)

from g5ht_preproc import io  # noqa: E402
import signal_behavior as sb  # noqa: E402
from validation_utils import Session  # noqa: E402

BG = 'black'
FG = '#dddddd'
SIG_COLOR = '#41AF5B'
REV_COLOR = '#d9534f'


# ----------------------------------------------------------------------------- loading
class Recording:
    """Everything one movie needs: per-volume traces, prepared signal table D, sync, lazy NIR / zarr handles."""

    def __init__(self, nd2: str, reg_type: str = 'registered_finetuned', signal: str = 'global_zmip', **prep_kw):
        self.nd2 = nd2
        self.name = os.path.basename(nd2).replace('.nd2', '')
        self.out_dir = io.out_dir_from(nd2)
        S = Session(nd2, raw=False)
        self.tr = S.traces()
        self.t_s = np.asarray(S.t_s, float)
        self.enc = S.enc
        self.t_enc = float(self.t_s[S.enc]) if S.enc is not None else None
        self.signal = signal
        # window='all' keeps one row per volume, so D's index is the volume index
        self.D = sb.prepare(self.tr, t_enc=self.t_enc, signal=signal, window='all', **prep_kw)
        self.t0 = self.t_enc if self.t_enc is not None else 0.0
        self.reg, self.reg_attrs = io.open_source(self.out_dir, reg_type)
        self.reg_type = reg_type
        self.T = min(self.reg.shape[0], len(self.D))
        self.nir_path = nd2.replace('.nd2', '.h5')
        with h5py.File(os.path.join(self.out_dir, 'nir', 'sync_results.h5'), 'r') as f:
            self.confocal_to_nir = [np.asarray(x, int) for x in f['confocal_to_nir'][:]]
            self.nir_time = f['nir_time_sec'][:]
        with h5py.File(self.nir_path, 'r') as f:
            self.n_nir = f['img_nir'].shape[0]
        self.nir_to_confocal = np.full(self.n_nir, -1, int)
        for v, ix in enumerate(self.confocal_to_nir[:self.T]):
            ix = ix[(ix >= 0) & (ix < self.n_nir)]
            self.nir_to_confocal[ix] = v
        # t_s drifts against the NIR camera clock (~1%), so put NIR frames on the t_s axis through each volume's
        # mean NIR time; the trace cursor then lines up with the volume shown
        m = np.array([self.nir_time[ix].mean() if len(ix) else np.nan for ix in self.confocal_to_nir[:self.T]])
        ok = np.isfinite(m) & np.isfinite(self.t_s[:self.T])
        self.nir_t = np.interp(self.nir_time, m[ok], self.t_s[:self.T][ok])
        self._mip_cache = {}

    @property
    def rev(self) -> np.ndarray:
        return self.tr['reversal'].to_numpy(float)[:self.T] if 'reversal' in self.tr else np.full(self.T, np.nan)

    def zmip(self, v: int) -> np.ndarray:
        """(2, H, W) z-max of registered volume v (gfp, rfp); last few volumes are cached."""
        if v not in self._mip_cache:
            if len(self._mip_cache) > 4:
                self._mip_cache.pop(next(iter(self._mip_cache)))
            self._mip_cache[v] = np.asarray(self.reg[v]).max(axis=1)
        return self._mip_cache[v]

    def nir_frames(self, v0: int, v1: int, step: int = 1) -> np.ndarray:
        """NIR frame indices covering volumes [v0, v1), decimated by ``step``."""
        ix = np.concatenate([self.confocal_to_nir[v] for v in range(v0, v1)])
        ix = np.unique(ix[(ix >= 0) & (ix < self.n_nir)])
        return ix[::step]


# ----------------------------------------------------------------------------- oscillations
def find_rises(D: pd.DataFrame, how: str = 'trough', prominence_sd: float = 0.5, min_sep_s: float = 10.0) -> np.ndarray:
    """Volume indices of signal rises.

    'trough' (default): steepest point of the smoothed signal (max dS) between each trough and the next peak
    (``find_events``).
    'phase': upward crossings of the band-passed Hilbert phase through −π/2 (0 = peak, ±π = trough);
    coarser, since the 40-250 s band is broad."""
    if how == 'phase':
        ph = D.phase.to_numpy(float)
        with np.errstate(invalid='ignore'):
            up = (ph[:-1] < -np.pi / 2) & (ph[1:] >= -np.pi / 2) & (ph[1:] - ph[:-1] < np.pi)
        return np.flatnonzero(up) + 1
    if how == 'trough':
        pk, trg = sb.find_events(D, prominence_sd=prominence_sd, min_sep_s=min_sep_s)
        dS = D.dS.to_numpy(float)
        rises = []
        for a in trg:
            nxt = pk[pk > a]
            if nxt.size and np.isfinite(dS[a:nxt[0] + 1]).any():
                rises.append(a + int(np.nanargmax(dS[a:nxt[0] + 1])))
        return np.asarray(rises, int)
    raise ValueError(f"how must be 'phase' or 'trough', got {how!r}")


def cycle_table(D: pd.DataFrame, rises: np.ndarray) -> pd.DataFrame:
    """One row per rise-to-rise cycle: volumes, times (D.t, s from encounter), peak and peak-to-trough size."""
    t = D.t.to_numpy(float)
    y = D.S_s.to_numpy(float)
    rows = []
    for a, b in zip(rises[:-1], rises[1:]):
        seg = y[a:b + 1]
        if not np.isfinite(seg).any():
            continue
        pk = a + int(np.nanargmax(seg))
        rows.append(dict(rise0=int(a), rise1=int(b), peak=pk, t_rise0=t[a], t_rise1=t[b], t_peak=t[pk],
                         period_s=t[b] - t[a], size=np.nanmax(seg) - np.nanmin(seg)))
    C = pd.DataFrame(rows)
    C.index.name = 'osc'
    return C


def plot_cycles(rec: Recording, C: pd.DataFrame, figsize=(15, 3.5)):
    """Whole-recording signal with every rise-to-rise cycle shaded and numbered (to choose OSC_INDEX)."""
    import matplotlib.pyplot as plt
    D = rec.D
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(D.t, D.S, c=SIG_COLOR, lw=0.6, alpha=0.4)
    ax.plot(D.t, D.S_s, c=SIG_COLOR, lw=1.2)
    hi = np.nanpercentile(D.S, 99)
    for i, r in C.iterrows():
        ax.axvspan(r.t_rise0, r.t_rise1, color='C0' if i % 2 else 'C1', alpha=0.15, lw=0)
        ax.text((r.t_rise0 + r.t_rise1) / 2, hi, str(i), ha='center', va='bottom', fontsize=7)
    ax.plot(C.t_rise0, D.S_s.to_numpy()[C.rise0], '^', c='k', ms=4, label='rise')
    if rec.t_enc is not None:
        ax.axvline(0, c='k', ls='--', lw=0.8, label='encounter')
    ax.set_xlabel('time from enc (sec)' if rec.t_enc is not None else 't (s)')
    ax.set_ylabel("signal")
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    ax.set_xlim(D.t.min(), D.t.max())
    fig.tight_layout()
    return fig


def window_volumes(mode: str, rec: Recording, C: pd.DataFrame | None = None, osc_index: int = 0,
                   frame_range=None, range_units: str = 'volume', pad_s: float = 5.0):
    """-> (v0, v1, highlight) with volumes [v0, v1) to render and the (rise0, rise1) volume pair to highlight
    (None when no single oscillation is the subject).

    'oscillation': cycle ``osc_index`` of ``C`` padded by ``pad_s`` each side. 'range': ``frame_range`` =
    (start, stop) in volumes or NIR frames (``range_units``). 'all': the whole recording."""
    T = rec.T
    if mode == 'oscillation':
        r = C.loc[osc_index]
        pad = int(round(pad_s / rec.D.attrs['dt']))
        return max(0, int(r.rise0) - pad), min(T, int(r.rise1) + pad + 1), (int(r.rise0), int(r.rise1))
    if mode == 'range':
        a, b = frame_range
        if range_units == 'nir':
            v = rec.nir_to_confocal[a:b]
            v = v[v >= 0]
            if not v.size:
                raise ValueError(f'NIR frames {a}:{b} fall outside confocal imaging')
            a, b = int(v.min()), int(v.max()) + 1
        elif range_units != 'volume':
            raise ValueError(f"range_units must be 'volume' or 'nir', got {range_units!r}")
        return max(0, int(a)), min(T, int(b)), None
    if mode == 'all':
        return 0, T, None
    raise ValueError(f"mode must be 'oscillation', 'range' or 'all', got {mode!r}")


# ----------------------------------------------------------------------------- rendering
def make_rgb(gfp, rfp, rmax, gmax, rmin=0.0, gmin=0.0) -> np.ndarray:
    """uint8 RGB from gfp / rfp MIPs: RFP -> red, GFP -> green (as g5ht-pipeline nir_video.make_rgb)."""
    rgb = np.zeros(gfp.shape + (3,), np.uint8)
    adjust = lambda f, lo, hi: np.clip((f.astype(np.float32) - lo) / (hi - lo), 0, 1)  # noqa: E731
    rgb[..., 0] = adjust(rfp, rmin, rmax) * 255
    rgb[..., 1] = adjust(gfp, gmin, gmax) * 255
    return rgb


def auto_limits(rec: Recording, v0: int, v1: int, pct=(1.0, 99.7), n: int = 5) -> dict:
    """Contrast limits from the nonzero pixels of ``n`` z-MIPs spread over [v0, v1)."""
    mips = np.stack([rec.zmip(int(v)) for v in np.linspace(v0, v1 - 1, n).round()])
    lim = {}
    for c, k in enumerate(('g', 'r')):
        x = mips[:, c].astype(np.float32)
        x = x[x > 0]
        lim[f'{k}min'], lim[f'{k}max'] = np.percentile(x, pct) if x.size else (0.0, 1.0)
    with h5py.File(rec.nir_path, 'r') as f:
        nir = f['img_nir'][rec.confocal_to_nir[(v0 + v1) // 2][0]]
    lim['nir_vmin'], lim['nir_vmax'] = np.percentile(nir, (0.5, 99.8))
    return lim


class MovieFigure:
    """Off-screen figure: NIR | confocal z-MIP on top, signal and velocity strips below with a shared cursor.

    ``trace_span_s``: None shows the whole [v0, v1) window on the traces; a number makes them scroll with
    the cursor (useful for mode='all')."""

    def __init__(self, rec: Recording, v0: int, v1: int, highlight=None, lim: dict | None = None,
                 trace_span_s: float | None = None, figsize=(14, 6.8), dpi: int = 100, rotate_confocal: bool = False):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.rec, self.v0, self.v1 = rec, v0, v1
        self.lim = lim if lim is not None else auto_limits(rec, v0, v1)
        self.trace_span_s = trace_span_s
        self.rotate = rotate_confocal
        self.fig = Figure(figsize=figsize, dpi=dpi, facecolor=BG)
        FigureCanvasAgg(self.fig)
        nir_hw = (732, 968)
        H, W = rec.reg.shape[-2:]
        conf_aspect = H / W if rotate_confocal else W / H
        gs = self.fig.add_gridspec(3, 2, height_ratios=[3.2, 1.3, 0.9], width_ratios=[nir_hw[1] / nir_hw[0], conf_aspect],
                                   left=0.06, right=0.98, top=0.93, bottom=0.08, hspace=0.22, wspace=0.04)
        self.ax_nir = self.fig.add_subplot(gs[0, 0])
        self.ax_conf = self.fig.add_subplot(gs[0, 1])
        self.ax_sig = self.fig.add_subplot(gs[1, :])
        self.ax_vel = self.fig.add_subplot(gs[2, :], sharex=self.ax_sig)
        for ax in (self.ax_nir, self.ax_conf, self.ax_sig, self.ax_vel):
            ax.set_facecolor(BG)
            ax.tick_params(colors=FG, labelsize=8)
            for s in ax.spines.values():
                s.set_color(FG)
        for ax in (self.ax_nir, self.ax_conf):
            ax.set_xticks([])
            ax.set_yticks([])
        self.im_nir = self.ax_nir.imshow(np.zeros(nir_hw, np.uint8), cmap='gray',
                                         vmin=self.lim['nir_vmin'], vmax=self.lim['nir_vmax'])
        self.im_conf = self.ax_conf.imshow(np.zeros((W, H, 3) if rotate_confocal else (H, W, 3), np.uint8))
        self.txt_nir = self.ax_nir.set_title('', color=FG, fontsize=10, loc='left')
        self.txt_conf = self.ax_conf.set_title('', color=FG, fontsize=10, loc='left')
        self.txt_state = self.ax_nir.text(0.02, 0.97, '', transform=self.ax_nir.transAxes, va='top', fontsize=11,
                                          fontweight='bold')
        self._draw_traces(highlight)
        self.fig.suptitle(rec.name, color=FG, fontsize=9, x=0.06, ha='left')

    def _draw_traces(self, highlight):
        rec, D = self.rec, self.rec.D
        sl = slice(self.v0, self.v1) if self.trace_span_s is None else slice(0, rec.T)
        t = D.t.to_numpy(float)[sl]
        a, b = self.ax_sig, self.ax_vel
        a.plot(t, D.S.to_numpy()[sl], c=SIG_COLOR, lw=0.8, alpha=0.5)
        a.plot(t, D.S_s.to_numpy()[sl], c=SIG_COLOR, lw=1.6)
        if highlight is not None:
            r0, r1 = highlight
            a.axvspan(D.t[r0], D.t[r1], color='white', alpha=0.12, lw=0)
            for r in highlight:
                a.axvline(D.t[r], c='white', lw=0.8, ls=':')
            a.plot([D.t[r0], D.t[r1]], [D.S_s[r0], D.S_s[r1]], '^', c='white', ms=6)
        a.set_ylabel(rec.signal, color=FG, fontsize=9)
        a.tick_params(labelbottom=False)
        b.axhline(0, c=FG, lw=0.5, alpha=0.5)
        b.plot(t, D.velocity.to_numpy()[sl], c='#6fa8dc', lw=0.6, alpha=0.4)
        b.plot(t, D.vel_s.to_numpy()[sl], c='#6fa8dc', lw=1.4)
        rev = rec.rev[sl] > 0.5
        # if rev.any():
        #     b.fill_between(t, 0, 1, where=rev, transform=b.get_xaxis_transform(), color=REV_COLOR, alpha=0.35,
        #                    lw=0, step='mid', label='reversal')
        #     b.legend(loc='upper right', fontsize=7, frameon=False, labelcolor=FG)
        b.set_ylabel('velocity\n(mm/s)', color=FG, fontsize=9)
        b.set_xlabel('t (s from encounter)' if rec.t_enc is not None else 't (s)', color=FG, fontsize=9)
        if self.trace_span_s is None:
            a.set_xlim(t[0], t[-1])
        self.cur_sig = a.axvline(t[0], c='white', lw=1.2)
        self.cur_vel = b.axvline(t[0], c='white', lw=1.2)

    def update(self, i: int, nir_frame: np.ndarray):
        """Show NIR frame ``i`` (its pixels are passed in) and the volume it belongs to."""
        rec = self.rec
        v = int(rec.nir_to_confocal[i])
        tc = rec.nir_t[i] - rec.t0
        self.im_nir.set_data(nir_frame)
        self.txt_nir.set_text(f'NIR {i}   t = {tc:7.2f} s')
        if v >= 0:
            gfp, rfp = rec.zmip(v)
            rgb = make_rgb(gfp, rfp, self.lim['rmax'], self.lim['gmax'], self.lim['rmin'], self.lim['gmin'])
            self.im_conf.set_data(np.rot90(rgb) if self.rotate else rgb)
            self.txt_conf.set_text(f'z-MIP {rec.reg_type}   vol {v}')
            rv = rec.rev[v]
            vel = rec.D.vel_s.iat[v]
            if np.isfinite(rv) and rv > 0.5:
                self.txt_state.set_text('reversal')
                self.txt_state.set_color(REV_COLOR)
            else:
                self.txt_state.set_text('' if not np.isfinite(vel) else f'v = {vel * 1000:+.0f} µm/s')
                self.txt_state.set_color(FG)
        for c in (self.cur_sig, self.cur_vel):
            c.set_xdata([tc, tc])
        if self.trace_span_s is not None:
            h = self.trace_span_s / 2
            self.ax_sig.set_xlim(tc - h, tc + h)
            m = np.abs(rec.D.t.to_numpy() - tc) < h
            for ax, col in ((self.ax_sig, 'S'), (self.ax_vel, 'velocity')):
                y = rec.D[col].to_numpy()[m]
                if np.isfinite(y).any():
                    lo, hi = np.nanmin(y), np.nanmax(y)
                    pad = 0.08 * (hi - lo + 1e-9)
                    ax.set_ylim(min(lo - pad, -pad) if col == 'velocity' else lo - pad, hi + pad)

    def to_array(self) -> np.ndarray:
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def render_movie(rec: Recording, v0: int, v1: int, nir_idx: np.ndarray, out_path: str, fps: float = 20.0,
                 quality: int = 8, **fig_kw) -> str:
    """Write an H.264 mp4 with one frame per NIR index in ``nir_idx``. ``fig_kw`` go to ``MovieFigure``."""
    import imageio.v2 as imageio
    from tqdm.auto import tqdm
    mf = MovieFigure(rec, v0, v1, **fig_kw)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with h5py.File(rec.nir_path, 'r') as f, \
            imageio.get_writer(out_path, fps=fps, codec='libx264', quality=quality, pixelformat='yuv420p',
                               macro_block_size=2) as w:
        nir = f['img_nir']
        for i in tqdm(nir_idx, desc='frames'):
            mf.update(int(i), nir[int(i)])
            w.append_data(mf.to_array())
    return out_path


def preview(rec: Recording, v0: int, v1: int, i: int, **fig_kw) -> np.ndarray:
    """One rendered frame (RGB array) for NIR index ``i`` with the traces spanning volumes [v0, v1)."""
    mf = MovieFigure(rec, v0, v1, **fig_kw)
    with h5py.File(rec.nir_path, 'r') as f:
        mf.update(int(i), f['img_nir'][int(i)])
    return mf.to_array()
