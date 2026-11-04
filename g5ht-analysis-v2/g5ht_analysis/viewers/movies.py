"""Volume visualisations of one recording (ported from the pre-preprocessed.zarr notebooks mip_viz, data_viewer
and preprocess_data; all now read ``Recording`` / preprocessed.zarr).

    side_view_movie(R)            z-MIP and w-MIP (side view) of dRR0_filtered next to the RFP reference, NaN black
    three_axis_mip_gif(R)         synchronised z / h / w max projections (baseline-normalised ratio), one GIF
    wall_mip_animation(R)         3-D orthographic view: voxels above a threshold + MIPs on the three walls
    zslice_gif(volume)            cycle through the z planes of one (Z, H, W) map

Outputs go to ``movies/viewers/`` (``common.paths.movie_dir('viewers')``).
"""
from __future__ import annotations

import io as _io
import os

import numpy as np

from ..common.paths import movie_dir
from ..common.recording import Recording
from ..common.style import custom_cmap


def _out(name: str) -> str:
    return os.path.join(movie_dir('viewers'), name)


def _mips(R: Recording, kind: str, masked: bool = True):
    """(zmip (T,H,W), wmip (T,Z,H)) of a signal via Recording.projections (max over z / over x)."""
    P = R.projections(kind)
    return P[('max', masked, 'z')], P[('max', masked, 'w')]


def side_view_movie(R: Recording, kind: str = 'dRR0_filtered', frames=None, fps: float = 10.0, pct=(1, 99.8),
                    black: bool = True, out: str = None, figsize=(10, 8)):
    """Four panels: signal z-MIP (top left) and w-MIP side view (bottom left) next to the RFP reference MIPs, one
    colour scale over all frames, NaN (outside the worm) black; the title gives frame and time. GIF via Pillow
    (``out`` ending in .mp4 uses ffmpeg). Returns the output path."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    zmip, wmip = _mips(R, kind)
    frames = np.arange(R.T) if frames is None else np.asarray(frames, int)
    lim_z = tuple(np.nanpercentile(zmip, pct))
    lim_w = tuple(np.nanpercentile(wmip, pct))
    ref = np.asarray(R.pp.rfp_ref, float)
    ref_z, ref_w = np.nanmax(ref, 0), np.nanmax(ref, 2)
    sig_cmap = custom_cmap().copy()
    ref_cmap = plt.get_cmap('gray').copy()
    bg = 'black' if black else 'white'
    sig_cmap.set_bad(color=bg)
    ref_cmap.set_bad(color=bg)
    fig = plt.figure(figsize=figsize, facecolor=bg)
    gs = fig.add_gridspec(2, 2, hspace=0.05, wspace=0.02)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for ax in axes:
        ax.set_facecolor(bg)
        ax.axis('off')
    a_sz, a_rz, a_sw, a_rw = axes
    a_rz.imshow(ref_z, cmap=ref_cmap, vmin=np.nanpercentile(ref_z, 1), vmax=np.nanpercentile(ref_z, 99))
    a_rw.imshow(ref_w, cmap=ref_cmap, vmin=np.nanpercentile(ref_w, 1), vmax=np.nanpercentile(ref_w, 99))
    im_z = a_sz.imshow(zmip[frames[0]], cmap=sig_cmap, vmin=lim_z[0], vmax=lim_z[1])
    im_w = a_sw.imshow(wmip[frames[0]], cmap=sig_cmap, vmin=lim_w[0], vmax=lim_w[1])
    title = fig.suptitle('', color='white' if black else 'black', fontsize=14, y=0.98)

    def animate(i):
        f = int(frames[i])
        im_z.set_data(zmip[f])
        im_w.set_data(wmip[f])
        title.set_text(f'frame {f} | t = {R.t_s[f]:.1f} s' + (f' | {R.t_s[f] - R.t_s[R.enc]:+.0f} s from encounter' if R.enc is not None else ''))
        return [im_z, im_w, title]

    anim = FuncAnimation(fig, animate, frames=len(frames), interval=1000 / fps, blit=True)
    out = out or _out(f'{R.name}_{kind}_sideview.gif')
    writer = FFMpegWriter(fps=fps) if out.endswith('.mp4') else PillowWriter(fps=fps)
    anim.save(out, writer=writer, savefig_kwargs={'facecolor': bg})
    plt.close(fig)
    print(f'saved {out}')
    return out


def three_axis_mip_gif(R: Recording, kind: str = 'ratio', frames=None, baseline=None, sigma_t: float = 1.0,
                       sigma_s: float = 2.0, clim=(0.5, 6.0), cmap: str = 'hot', fps: float = 10.0, dpi: int = 100,
                       out: str = None):
    """Synchronised z-, h- and w-projections of the signal, each pixel divided by its mean over the ``baseline``
    frames (default: the stored baseline window) and smoothed with a NaN-aware Gaussian (sigma_t frames,
    sigma_s pixels). The old notebook took the ratio MIP of the registered TIFFs; here the projections come from
    ``Recording.projections(kind)`` ('ratio' = Q/R0 - 1 -> +1 is taken so the baseline ratio is 1)."""
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt
    from g5ht_processing.preproc.spatial import nan_gaussian
    P = R.projections(kind)
    frames = np.arange(R.T) if frames is None else np.asarray(frames, int)
    if baseline is None:
        w = (R.meta.get('baseline') or {}).get('window')
        baseline = np.arange(int(w[0]), int(w[1]) + 1) if w else np.arange(min(50, R.T))
    panels = []
    for axis, title in (('z', 'z-proj (H x W)'), ('h', 'h-proj (Z x W)'), ('w', 'w-proj (Z x H)')):
        A = P[('max', True, axis)].astype(np.float32)
        if kind == 'ratio':
            A = A + 1.0
        with np.errstate(all='ignore'):
            norm = A[frames] / (np.nanmean(A[baseline], 0)[None] + 1e-6)
        sm = nan_gaussian(norm, (sigma_t, sigma_s, sigma_s)) if (sigma_t or sigma_s) else norm
        panels.append((sm, title))
    gif = []
    for i, f in enumerate(frames):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for ax, (data, title) in zip(axes, panels):
            im = ax.pcolormesh(data[i], vmin=clim[0], vmax=clim[1], cmap=cmap)
            ax.set_aspect('equal')
            ax.set_title(title)
            plt.colorbar(im, ax=ax, shrink=0.7)
        fig.suptitle(f'frame {f}  (t = {R.t_s[f]:.1f} s)', fontsize=14)
        plt.tight_layout()
        buf = _io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi)
        buf.seek(0)
        gif.append(imageio.imread(buf))
        plt.close(fig)
    out = out or _out(f'{R.name}_{kind}_mip3axis.gif')
    imageio.mimsave(out, gif, duration=1.0 / fps)
    print(f'saved {out} ({len(gif)} frames)')
    return out


def wall_mip_animation(R: Recording, kind: str = 'ratio', frames=None, stride: int = 4, baseline=None,
                       voxel_thresh: float = 0.05, clim=(0.5, 6.0), cmap: str = 'hot', n_levels: int = 15,
                       fps: float = 5.0, out: str = None, figsize=(10, 8)):
    """3-D orthographic animation: voxels of the baseline-normalised signal above ``voxel_thresh`` drawn in the box,
    with its max projections on the floor and two walls. ``stride`` subsamples every axis (rendering voxels is
    slow). Returns the output path (GIF) or, with ``out=None`` and an interactive backend, the animation."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import Normalize
    frames = np.arange(0, R.T, 2) if frames is None else np.asarray(frames, int)
    if baseline is None:
        w = (R.meta.get('baseline') or {}).get('window')
        baseline = np.arange(int(w[0]), int(w[1]) + 1) if w else np.arange(min(50, R.T))
    vol_t = []
    for f in list(baseline[::5]) + list(frames):
        v = np.stack([R.rel_plane(kind, z)[f] for z in range(R.Z)])    # (Z, H, W)
        if kind == 'ratio':
            v = v + 1.0
        vol_t.append(np.nan_to_num(v[::stride, ::stride, ::stride], nan=0.0))
    nb = len(baseline[::5])
    base = np.mean(vol_t[:nb], 0) + 1e-6
    vols = [v / base for v in vol_t[nb:]]
    Zb, Hb, Wb = vols[0].shape
    cmap_obj = plt.get_cmap(cmap)
    norm = Normalize(*clim)
    levels = np.linspace(clim[0], clim[1], n_levels)
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    pad = max(Zb, Hb, Wb) * 0.4

    def update(i):
        ax.clear()
        vol = vols[i]
        filled = vol > voxel_thresh
        if filled.any():
            colors = cmap_obj(norm(vol))
            colors[..., 3] = np.where(filled, 0.5, 0.0)
            ax.voxels(filled, facecolors=colors, edgecolor='none')
        Xf, Yf = np.meshgrid(np.arange(Wb), np.arange(Hb))
        ax.contourf(Xf, Yf, vol.max(0), zdir='z', offset=-pad, cmap=cmap, alpha=0.8, levels=levels)
        Yl, Zl = np.meshgrid(np.arange(Hb), np.arange(Zb))
        ax.contourf(vol.max(2), Yl, Zl, zdir='x', offset=-pad, cmap=cmap, alpha=0.8, levels=levels)
        Xb, Zb2 = np.meshgrid(np.arange(Wb), np.arange(Zb))
        ax.contourf(Xb, vol.max(1), Zb2, zdir='y', offset=Hb + pad, cmap=cmap, alpha=0.8, levels=levels)
        ax.set_xlim(-pad, Wb + pad)
        ax.set_ylim(-pad, Hb + pad)
        ax.set_zlim(-pad, Zb + pad)
        ax.set_xlabel('x (A-P)')
        ax.set_ylabel('y (D-V)')
        ax.set_zlabel('z')
        f = int(frames[i])
        ax.set_title(f'frame {f}  (t = {R.t_s[f]:.1f} s)')

    ani = FuncAnimation(fig, update, frames=len(vols), interval=1000 / fps)
    if out is None and plt.get_backend().lower().find('agg') < 0:
        return ani
    out = out or _out(f'{R.name}_{kind}_wallmip.gif')
    ani.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f'saved {out}')
    return out


def zslice_gif(volume: np.ndarray, title: str = '', out: str = None, fps: float = 3.0, cmap=None, percentile: float = 99,
               zero_threshold: float = 1e-6, label: str = 'dR/R0'):
    """Animated GIF cycling through the z planes of one (Z, H, W) map (e.g. a pre-vs-post difference volume);
    |values| <= ``zero_threshold`` are shown black, colour limits symmetric at the given percentile."""
    import copy

    import matplotlib.pyplot as plt
    from PIL import Image
    cmap = copy.copy(plt.cm.coolwarm) if cmap is None else cmap
    cmap.set_bad(color='black')
    d = np.asarray(volume, float).copy()
    d[np.abs(d) <= zero_threshold] = np.nan
    vmax = np.nanpercentile(np.abs(d), percentile)
    imgs = []
    for z in range(d.shape[0]):
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(d[z], cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set_title(f'{title} - z = {z:02d} / {d.shape[0] - 1:02d}', fontsize=12, fontweight='bold')
        ax.axis('off')
        fig.colorbar(im, ax=ax, label=label, shrink=0.8)
        buf = _io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        imgs.append(Image.open(buf).convert('RGB'))
        plt.close(fig)
    out = out or _out(f'{title or "volume"}_zslices.gif')
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 // fps), loop=0)
    print(f'saved {out}')
    return out
