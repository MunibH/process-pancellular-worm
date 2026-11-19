"""A movie of the snr map over time (notebook 14, §10).

``snr_map`` is a whole-recording number per voxel, a ratio of two variances. It has no value at a single time point.
The time-resolved version uses the same ratio over a SLIDING WINDOW centred on each frame:

    snr_w(t) = var_{|s - t| <= win/2}( df ) / var_{|s - t| <= win/2}( d - df )      (good frames only)

with d = ``dRR0`` and df = ``dRR0_filtered``, as in preprocess. Each window has its own mean removed, so a steady
level (e.g. the plateau after the encounter) does not count; only slow FLUCTUATIONS inside the window do. A step
counts while the window straddles it. White noise still gives ≈ 0.45-0.5. With a 60 s window the numerator has
about 2 × 0.3 Hz × 60 s ≈ 36 degrees of freedom, so single-voxel values are noisy (± ~25 %); the z-projection
averages that down.

    from g5ht_analysis.artifacts import snr_movie as SM
    M = SM.windowed('worm001', win_s=60, stride=3)   # cached: cache/snr/movie_worm001_w60_s3.npz
    path = SM.render(M)                              # movies/snr/worm001_snr_w60.mp4
    SM.show(path)                                    # embedded player in a notebook

Building reads ``dRR0`` and ``dRR0_filtered`` once (≈ 4 GB, ~1 min on a compute node); prebuild with
``g5ht-analysis slurm snr --stage movie --worms worm001 ...``.
"""
from __future__ import annotations

import os
import time

import numpy as np

from ..common.paths import cache_dir, movie_dir
from ..common.registry import ALL

STUDY = 'snr'
VLIM = (0.3, 10.0)            # fixed snr colour range (log scale) shared by every worm: movies are comparable
CHUNK = 4096                  # voxels per running-sum block (bounds memory: ~6 float64 arrays of T x CHUNK)


def cache_path(name: str, win_s: float, stride: int) -> str:
    return os.path.join(cache_dir(STUDY), f'movie_{name}_w{win_s:g}_s{stride}.npz')


def _window_var(x: np.ndarray, m: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """Variance of each column of x over rows [lo, hi) for every window, ignoring rows where m is False.
    Returns (var (n_win, N), count (n_win, N))."""
    x0 = np.where(m, x, 0.0).astype(np.float64)
    z = np.zeros((1, x.shape[1]))
    c1 = np.concatenate([z, np.cumsum(x0, 0)])
    c2 = np.concatenate([z, np.cumsum(x0 * x0, 0)])
    cn = np.concatenate([z, np.cumsum(m, 0, dtype=np.float64)])
    n = cn[hi] - cn[lo]
    with np.errstate(all='ignore'):
        mu = (c1[hi] - c1[lo]) / n
        var = (c2[hi] - c2[lo]) / n - mu * mu
    return np.maximum(var, 0), n


def windowed(name: str, win_s: float = 60.0, stride: int = 3, min_frac: float = 0.6, force: bool = False,
             verbose: bool = True) -> dict:
    """Sliding-window snr of every valid voxel, kept as two z-projections per window centre:
    ``zmean`` = mean over z of log10 snr_w (the QC report's projection, geometric mean) and ``zmax`` = max over z,
    both (n_frames, H, W). Plus per-frame summaries over all valid voxels (median, 90th percentile) and the
    behaviour / global traces for the movie's lower panels. Cached per (worm, window, stride)."""
    p = cache_path(name, win_s, stride)
    if os.path.exists(p) and not force:
        return _load(p)
    from g5ht_processing.preproc import io

    t0 = time.time()
    pp = io.load_preprocessed(io.out_dir_from(ALL[name].nd2))
    T, Z, H, Wd = pp.shape
    fps = float(pp.fps)
    t_s = np.asarray(pp.t_s, float)[:T]
    ok = np.asarray(pp.frame_ok, bool)[:T]
    valid = np.asarray(pp.valid_mask, bool)
    half = int(round(win_s * fps / 2))
    centres = np.arange(0, T, stride)
    lo, hi = np.clip(centres - half, 0, T), np.clip(centres + half + 1, 0, T)
    need = min_frac * (hi - lo)[:, None]
    nW = centres.size
    sum_log = np.zeros((nW, H, Wd)); n_log = np.zeros((nW, H, Wd))
    zmax = np.full((nW, H, Wd), -np.inf, np.float32)
    # per-frame distribution over all valid voxels: histogram of log10 snr_w (exact enough for median / p90)
    edges = np.linspace(-1.5, 2.5, 401)
    hist = np.zeros((nW, edges.size - 1), np.int64)
    A_d, A_f = pp.array('dRR0'), pp.array('dRR0_filtered')
    for z in range(Z):
        v = np.flatnonzero(valid[z].reshape(-1))
        if not v.size:
            continue
        d_all = np.asarray(A_d[:T, z], np.float32).reshape(T, -1)
        f_all = np.asarray(A_f[:T, z], np.float32).reshape(T, -1)
        for k in range(0, v.size, CHUNK):
            idx = v[k:k + CHUNK]
            d, df = d_all[:, idx], f_all[:, idx]
            m = ok[:, None] & np.isfinite(d) & np.isfinite(df)
            vs, n = _window_var(df, m, lo, hi)
            vr, _ = _window_var(d - df, m, lo, hi)
            with np.errstate(all='ignore'):
                ls = np.log10(vs / vr)
            ls[(n < need) | ~np.isfinite(ls)] = np.nan
            yy, xx = np.unravel_index(idx, (H, Wd))
            fin = np.isfinite(ls)
            sum_log[:, yy, xx] += np.where(fin, ls, 0)          # (y, x) unique within one plane's chunk
            n_log[:, yy, xx] += fin
            zmax[:, yy, xx] = np.fmax(zmax[:, yy, xx], np.where(fin, ls, -np.inf))
            b = np.clip(np.searchsorted(edges, ls, side='right') - 1, 0, edges.size - 2)
            nb = edges.size - 1
            flat = (b + np.arange(nW)[:, None] * nb)[fin]
            hist += np.bincount(flat, minlength=nW * nb).reshape(nW, nb)
        if verbose and z % 10 == 0:
            print(f'  [{name}] z={z}/{Z}  {time.time() - t0:.0f}s', flush=True)
    with np.errstate(all='ignore'):
        zmean = (sum_log / n_log).astype(np.float32)
    zmax[~np.isfinite(zmax)] = np.nan
    cdf = np.cumsum(hist, 1) / np.maximum(hist.sum(1, keepdims=True), 1)
    centers_e = 0.5 * (edges[1:] + edges[:-1])
    q = lambda p_: np.array([centers_e[np.searchsorted(c, p_)] if c[-1] > 0 else np.nan for c in cdf])  # noqa: E731
    gs = np.asarray(pp.global_signal, np.float32)[:T]
    spd = np.asarray(pp.beh_speed, np.float32)[:T] if pp.has('beh_speed') else np.full(T, np.nan, np.float32)
    out = dict(name=name, group=ALL[name].group, win_s=win_s, stride=stride, fps=fps, t_s=t_s, frame_ok=ok,
               enc=-1 if pp.encounter_frame is None else int(pp.encounter_frame), centres=centres,
               zmean=zmean, zmax=zmax, med_log=q(0.5).astype(np.float32), p90_log=q(0.9).astype(np.float32),
               global_signal=gs, speed=spd, rfp_ref_z=np.nanmax(np.asarray(pp.rfp_ref, np.float32), 0))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p, **out)
    if verbose:
        print(f'[snr movie] {name}: {nW} windows of {win_s:g} s -> {p}  {time.time() - t0:.0f}s')
    return _load(p)


def _load(p: str) -> dict:
    z = np.load(p, allow_pickle=False)
    M = {k: z[k] for k in z.files}
    for k in ('name', 'group'):
        M[k] = str(M[k])
    for k in ('win_s', 'fps'):
        M[k] = float(M[k])
    M['stride'] = int(M['stride'])
    M['enc'] = None if int(M['enc']) < 0 else int(M['enc'])
    return M


def _ffmpeg_ready() -> bool:
    import matplotlib as mpl
    from matplotlib.animation import FFMpegWriter
    if FFMpegWriter.isAvailable():
        return True
    try:
        import imageio_ffmpeg
        mpl.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
        return FFMpegWriter.isAvailable()
    except Exception:  # noqa: BLE001
        return False


def render(M: dict, proj: str = 'zmean', fps: float = 15.0, vlim=VLIM, out: str = None, dpi: int = 90,
           frames=None) -> str:
    """Write the movie: snr_w map (log colour scale ``vlim``, fixed across worms) above three traces with a moving
    cursor and the current window shaded: median / 90th percentile snr_w over valid voxels, the global dR/R0 and
    speed. MP4 (ffmpeg, from imageio-ffmpeg if not on PATH), GIF fallback. Returns the path."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.colors import LogNorm

    from ..common.style import GROUP_COLORS, SPEED_COLOR

    name, cen = M['name'], M['centres']
    t0 = M['t_s'][M['enc']] if M['enc'] is not None else 0.0
    t = M['t_s'] - t0
    tc = t[cen]
    img = 10.0 ** M[proj]                                    # log10 -> snr (geometric mean over z for 'zmean')
    frames = np.arange(cen.size) if frames is None else np.asarray(frames, int)
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad('black')

    fig = plt.figure(figsize=(9, 7.6), layout='constrained')
    gs = fig.add_gridspec(4, 1, height_ratios=[2.4, 1, 1, 1])
    a_im = fig.add_subplot(gs[0])
    a_im.set_facecolor('black'); a_im.set_xticks([]); a_im.set_yticks([])
    im = a_im.imshow(img[frames[0]], cmap=cmap, norm=LogNorm(*vlim), interpolation='nearest', aspect='equal')
    cb = fig.colorbar(im, ax=a_im, fraction=0.025, pad=0.01)
    ticks = [t_ for t_ in (0.3, 0.47, 1, 2, 5, 10) if vlim[0] <= t_ <= vlim[1]]
    cb.set_ticks(ticks, labels=[('0.47\nnoise' if t_ == 0.47 else f'{t_:g}') for t_ in ticks])
    cb.ax.tick_params(labelsize=7)
    cb.set_label(f'windowed snr ({"z-mean of log" if proj == "zmean" else "z-max"})', fontsize=8)
    title = a_im.set_title('', fontsize=10, color=GROUP_COLORS[M['group']])

    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in (1, 2, 3))
    a1.plot(tc, 10 ** M['med_log'], color='k', lw=1.2, label='median over valid voxels')
    a1.plot(tc, 10 ** M['p90_log'], color='0.55', lw=1.0, label='90th percentile')
    a1.axhline(0.47, color='0.6', lw=0.7, ls=':')
    a1.set_yscale('log'); a1.set_ylabel('snr_w', fontsize=8); a1.legend(fontsize=7, frameon=False, loc='upper left')
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:g}'))
    a1.yaxis.set_minor_formatter(plt.NullFormatter())
    a2.plot(t, M['global_signal'], color=GROUP_COLORS[M['group']], lw=0.9)
    a2.set_ylabel('global dR/R0', fontsize=8)
    a3.plot(t, M['speed'], color=SPEED_COLOR, lw=0.7)
    a3.set_ylabel('speed', fontsize=8)
    a3.set_xlabel('time from encounter (s)' if M['enc'] is not None else 'time (s)')
    cursors, spans = [], []
    half = M['win_s'] / 2
    for a in (a1, a2, a3):
        a.set_xlim(t[0], t[-1]); a.tick_params(labelsize=7)
        if M['enc'] is not None:
            a.axvline(0, color='0.3', lw=0.6, ls='--')
        spans.append(a.axvspan(tc[frames[0]] - half, tc[frames[0]] + half, color='0.85', zorder=0))
        cursors.append(a.axvline(tc[frames[0]], color='crimson', lw=1))
    for a in (a1, a2):
        a.set_xticklabels([])

    def animate(i):
        k = int(frames[i])
        im.set_data(img[k])
        c = tc[k]
        for cu, sp in zip(cursors, spans):
            cu.set_xdata([c, c])
            if hasattr(sp, 'set_x'):                         # Rectangle (matplotlib >= 3.9)
                sp.set_x(c - half)
            else:                                            # Polygon (older)
                sp.set_xy([[c - half, 0], [c - half, 1], [c + half, 1], [c + half, 0], [c - half, 0]])
        title.set_text(f'{name} ({M["group"]}): snr over a {M["win_s"]:g} s window centred at t = {c:+.0f} s')
        return [im, title, *cursors, *spans]

    anim = FuncAnimation(fig, animate, frames=len(frames), interval=1000 / fps, blit=False)
    if out is None:
        ext = 'mp4' if _ffmpeg_ready() else 'gif'
        out = os.path.join(movie_dir(STUDY), f'{name}_snr_w{M["win_s"]:g}_{proj}.{ext}')
    elif out.endswith('.mp4'):
        _ffmpeg_ready()
    writer = FFMpegWriter(fps=fps, bitrate=2400) if out.endswith('.mp4') else PillowWriter(fps=fps)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)
    print(f'saved {out}')
    return out


def show(path: str, width: int = 820):
    """Embed the movie in the notebook (base64, so it survives without the file)."""
    from IPython.display import Image, Video
    if path.endswith('.gif'):
        return Image(filename=path, width=width)
    return Video(path, embed=True, width=width, html_attributes='controls loop')
