"""Review movies of one recording: confocal projections along z, y and x, stamped with time and volume.

    <ds>/review/mip_z.mp4              looking down the z axis (the usual x-y view)
    <ds>/review/mip_y.mp4              looking down the y axis (x-z side view)
    <ds>/review/mip_x.mp4              looking down the x axis (y-z end view)
    <ds>/review/mip_all.mp4            the three views together
    <ds>/review/mip_x_nerve_ring.mp4   x view of the voxels inside the hand-drawn nerve-ring ROI only
                                       (written when <ds>/roi.tif has a ``nerve_ring`` label)

Panels:

* **RFP + GFP**: one two-channel image, red = registered RFP, green = registered GFP (maximum
  projection of each channel; yellow = both). These are the volumes preprocessing consumes, so
  the panel shows registration quality: the RFP must stay still.
* **dR/R0**: the preprocessed signal ``dRR0_filtered``, MEAN over valid voxels along the projected
  axis. Sequential colour scale from 0 (black) to the display maximum (bright); the signal is 0 at
  baseline and positive above it, so small negative values (noise around the baseline) are clipped
  to 0 for display. Excluded voxels are grey.
* ``mip_z`` adds the photon-pooled dR/R0 (``pooled_dRR0_filtered``) as a third row.

z is stretched to the x-y pixel size, so side views have true proportions.

Every frame carries ``t = 123.4 s | vol 0231`` (time from the NIR-synced volume clock ``t_s``; vol =
acquisition volume number), ``BAD: <reasons>`` when preprocessing dropped the frame, the time since
the encounter once it has happened, and a progress bar with a tick at the encounter.

CLI: ``g5ht review-movies`` (Slurm: ``g5ht slurm review-movies``).
"""
from __future__ import annotations

import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2
import numpy as np

from ..common.datasets import Dataset
from ..common.images import rgb_from_channels
from ..common.movie import MovieWriter
from ..preproc import io
from ..preproc.params import FRAME_BAD

GREY = 70                                   # excluded voxel / no data (0 = black is a real "baseline" value)
MOVIES = ('mip_z', 'mip_y', 'mip_x', 'mip_all')
LAYOUT = 2                                  # bump when the panels change: older movies are then rewritten
MIN_WIDTH = 380                             # narrower frames are padded so the stamp is readable
CHAN, SIG, POOLED = 'RFP (red) + GFP (green)', 'dR/R0', 'pooled dR/R0'


def review_dir(ds) -> str:
    d = os.path.join(io.out_dir_from(ds), 'review')
    os.makedirs(d, exist_ok=True)
    return d


def _sequential_lut() -> np.ndarray:
    """256 x 3 uint8 sequential map: 0 = black, larger = brighter (matplotlib 'magma')."""
    from matplotlib import colormaps
    return (colormaps['magma'](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def _signal_rgb(img, vmax, lut) -> np.ndarray:
    """2-D dR/R0 (NaN = excluded) -> RGB on a linear scale [0, vmax]; negatives are clipped to 0."""
    idx = (np.clip(np.nan_to_num(img) / vmax, 0, 1) * 255).astype(np.uint8)
    rgb = lut[idx]
    rgb[~np.isfinite(img)] = GREY
    return rgb


def _resize(rgb, hw) -> np.ndarray:
    return cv2.resize(rgb, (int(hw[1]), int(hw[0])), interpolation=cv2.INTER_NEAREST)


def _tag(img, text):
    """Panel name, bottom-left."""
    cv2.putText(img, text, (6, img.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _stamp(frame, text, bad, sub, frac, enc_frac):
    """Header strip (time / volume / bad reason) above the frame and a progress bar below it."""
    if frame.shape[1] < MIN_WIDTH:
        frame = np.pad(frame, ((0, 0), (0, MIN_WIDTH - frame.shape[1]), (0, 0)))
    h, w = frame.shape[:2]
    head = np.zeros((24, w, 3), np.uint8)
    cv2.putText(head, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    x = 6 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 12
    if bad:
        cv2.putText(head, bad, (x, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 90, 90), 1, cv2.LINE_AA)
        x += cv2.getTextSize(bad, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 12
    if sub and x + 150 < w:
        cv2.putText(head, sub, (x, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 120), 1, cv2.LINE_AA)
    bar = np.full((6, w, 3), 30, np.uint8)
    bar[:, :max(1, int(round(frac * w)))] = (200, 200, 200)
    if enc_frac is not None:
        xe = min(w - 2, int(round(enc_frac * w)))
        bar[:, xe:xe + 2] = (255, 190, 60)
    return np.vstack([head, frame, bar])


def _ranges(arr, mask2d, n=24):
    """Fixed display range per channel from ~n sampled volumes: {channel: (lo, hi)} of the z-projections."""
    idx = np.unique(np.linspace(0, arr.shape[0] - 1, min(n, arr.shape[0])).astype(int))
    lo, hi = {0: [], 1: []}, {0: [], 1: []}
    sel = mask2d if mask2d is not None and mask2d.any() else np.ones(arr.shape[-2:], bool)
    for i in idx:
        v = np.asarray(arr[int(i)])
        for c in (0, 1):
            m = v[c].max(0)
            lo[c].append(np.percentile(m[~sel], 50) if (~sel).any() else m.min())
            hi[c].append(np.percentile(m[sel], 99.7))
    return {c: (float(np.median(lo[c])), float(max(np.median(hi[c]), np.median(lo[c]) + 1))) for c in (0, 1)}


def _context(out_dir, verbose=True) -> SimpleNamespace:
    """Everything the movie makers share: arrays, the row <-> volume map, display ranges."""
    import zarr
    pp = io.load_preprocessed(out_dir)
    reg_type = pp.meta['params'].get('reg_type', 'registered_finetuned')
    arr = zarr.open_array(os.path.join(out_dir, f'{reg_type}.zarr'), mode='r')
    fi = list(arr.attrs.get('frame_indices') or range(arr.shape[0]))      # acquisition volume of each zarr row
    t_s = np.asarray(pp.t_s, float)
    T = len(t_s)
    if pp.meta.get('schema_minor', 0) < 2 and len(fi) == T and fi != list(range(T)):
        raise SystemExit(f'[review-movies] {out_dir}: preprocessed output predates the acquisition-volume grid; '
                         're-run `g5ht preprocess` first')
    b = int(pp.meta['params']['bin_hw'])
    vox = pp.meta['voxel_size_um_zyx']
    Zn, H, W = arr.shape[2], arr.shape[3], arr.shape[4]
    if verbose:
        print(f'[review-movies] loading dRR0_filtered {pp.shape} ...', flush=True)
    D = np.asarray(pp.dRR0_filtered)                                     # (T, Z, Hb, Wb), NaN = excluded
    P = np.asarray(pp.pooled_dRR0_filtered) if pp.has('pooled_dRR0_filtered') else None
    ok = np.asarray(pp.frame_ok, bool)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = P[ok] if P is not None else np.nanmean(D[ok][::max(1, int(ok.sum()) // 100)], axis=1)
        vmax = float(max(0.2, np.nanpercentile(np.clip(ref, 0, None), 99)))
    from tifffile import imread
    try:
        mask2d = imread(io.resolve_mask_path(out_dir, dict(arr.attrs))).astype(bool)
    except Exception:  # noqa: BLE001
        mask2d = None
    rng = _ranges(arr, mask2d)
    if verbose:
        print(f'[review-movies] display: GFP {rng[0][0]:.0f}-{rng[0][1]:.0f}, RFP {rng[1][0]:.0f}-{rng[1][1]:.0f} counts, '
              f'dR/R0 0 to {vmax:.2f}', flush=True)
    return SimpleNamespace(
        out_dir=out_dir, pp=pp, arr=arr, reg_type=reg_type, row_of={int(v): i for i, v in enumerate(fi)}, t_s=t_s, T=T,
        reason_t=np.asarray(pp.bad_reason_t), enc=pp.encounter_frame, b=b, Zn=Zn, H=H, W=W,
        z_index=list(pp.meta.get('z_index') or range(Zn)), zs=int(round(vox[0] / (vox[1] / b))),
        D=D, P=P, vmax=vmax, rng=rng, lut=_sequential_lut())


def _full_z(c, a, axis):
    """Put the preprocessed z-planes back at their acquisition z positions (NaN elsewhere)."""
    if len(c.z_index) == c.Zn:
        return a
    shp = list(a.shape)
    shp[axis] = c.Zn
    out = np.full(shp, np.nan, np.float32)
    sl = [slice(None)] * a.ndim
    sl[axis] = c.z_index
    out[tuple(sl)] = a
    return out


def _composite(c, gfp, rfp):
    """Two-channel RGB: red = RFP, green = GFP, each on its fixed display range."""
    return rgb_from_channels(gfp, rfp, c.rng[0][1], c.rng[1][1], gmin=c.rng[0][0], rmin=c.rng[1][0])


def _mean(a, axis):
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis)


def _write(c, writers, frames_of, v0, v1, n_jobs):
    """Stamp and write every volume v0..v1; ``frames_of(v)`` -> {movie name: RGB frame}."""
    bad_names = list(FRAME_BAD)
    enc, t_s = c.enc, c.t_s
    enc_frac = None if enc is None or not (v0 <= enc < v1) else (enc - v0) / max(v1 - v0 - 1, 1)
    try:
        with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as ex:
            for c0 in range(v0, v1, 4 * n_jobs):
                vols = list(range(c0, min(v1, c0 + 4 * n_jobs)))
                for v, frames in zip(vols, ex.map(frames_of, vols)):
                    text = f't = {t_s[v]:6.1f} s | vol {v:04d}'
                    bad = ''
                    if v not in c.row_of:
                        bad = 'BAD: volume dropped'
                    elif c.reason_t[v]:
                        bad = 'BAD: ' + ','.join(n for n in bad_names if c.reason_t[v] & FRAME_BAD[n])
                    sub = '' if enc is None else (f'encounter {t_s[v] - t_s[enc]:+.1f} s' if v >= enc else 'pre-encounter')
                    frac = (v - v0 + 1) / max(v1 - v0, 1)
                    for k, fr in frames.items():
                        writers[k].write(_stamp(fr, text, bad, sub, frac, enc_frac))
    finally:
        for w in writers.values():
            w.close()


def _up_to_date(rdir, paths, key) -> bool:
    meta = io.read_json(os.path.join(rdir, 'movies.json'), {}) or {}
    return meta.get(key) == LAYOUT and all(os.path.exists(p) for p in paths.values())


def _record(rdir, **kw):
    path = os.path.join(rdir, 'movies.json')
    meta = io.read_json(path, {}) or {}
    meta.update(kw)
    io.write_json(path, meta)


def make_mip_movies(target, fps: int = 20, n_jobs: int = 8, force: bool = False, t_range=None, verbose: bool = True,
                    ctx=None) -> dict:
    """Write the four review movies of one dataset.

    Args:
        target: Dataset, nd2 path or dataset directory (needs ``g5ht preprocess`` outputs).
        fps: playback frames per second (20 = about 10x real time at 1.9 volumes/s).
        n_jobs: threads reading registered volumes.
        force: rewrite existing movies.
        t_range: optional (start, stop) acquisition volumes (quick test).
        ctx: shared context from ``_context`` (avoids loading the signal twice).

    Returns:
        {movie name: path}
    """
    out_dir = io.out_dir_from(target)
    rdir = review_dir(out_dir)
    paths = {k: os.path.join(rdir, f'{k}.mp4') for k in MOVIES}
    if not force and t_range is None and _up_to_date(rdir, paths, 'layout'):
        if verbose:
            print(f'[review-movies] up to date: {rdir}')
        return paths
    t0 = time.time()
    c = ctx or _context(out_dir, verbose)
    H, W, Zd = c.H, c.W, c.Zn * c.zs
    names = (CHAN, SIG)

    def frames_of(v):
        row = c.row_of.get(v)
        pn = {}
        if row is None:
            pn[CHAN, 'z'] = np.zeros((H, W, 3), np.uint8)
            pn[CHAN, 'y'] = np.zeros((Zd, W, 3), np.uint8)
            pn[CHAN, 'x'] = np.zeros((H, Zd, 3), np.uint8)
        else:
            vol = np.asarray(c.arr[row]).astype(np.float32)             # (C, Z, H, W)
            g, r = vol[0], vol[1]
            pn[CHAN, 'z'] = _composite(c, g.max(0), r.max(0))
            pn[CHAN, 'y'] = _resize(_composite(c, g.max(1), r.max(1)), (Zd, W))
            pn[CHAN, 'x'] = _resize(_composite(c, g.max(2).T, r.max(2).T), (H, Zd))
        d = c.D[v]
        pn[SIG, 'z'] = _resize(_signal_rgb(_mean(d, 0), c.vmax, c.lut), (H, W))
        pn[SIG, 'y'] = _resize(_signal_rgb(_full_z(c, _mean(d, 1), 0), c.vmax, c.lut), (Zd, W))
        pn[SIG, 'x'] = _resize(_signal_rgb(_full_z(c, _mean(d, 2), 0).T, c.vmax, c.lut), (H, Zd))
        if c.P is not None:
            pn[POOLED, 'z'] = _resize(_signal_rgb(c.P[v], c.vmax, c.lut), (H, W))
        for (name, ax), img in pn.items():
            _tag(img, f'{name}  (black 0 to bright {c.vmax:.1f})' if 'dR' in name and ax == 'z' else
                 ('RFP+GFP' if name == CHAN and ax == 'x' else name))
        blocks = []
        for n in names:                                                # [xy | yz] over [xz | blank]
            top = np.hstack([pn[n, 'z'], pn[n, 'x']])
            bot = np.hstack([pn[n, 'y'], np.zeros((Zd, Zd, 3), np.uint8)])
            blocks.append(np.vstack([top, bot]))
        return {'mip_z': np.vstack([pn[n, 'z'] for n in names] + ([pn[POOLED, 'z']] if c.P is not None else [])),
                'mip_y': np.vstack([pn[n, 'y'] for n in names]),
                'mip_x': np.hstack([pn[n, 'x'] for n in names]),
                'mip_all': np.vstack(blocks)}

    v0, v1 = (0, c.T) if t_range is None else (max(0, t_range[0]), min(c.T, t_range[1]))
    tmp = f'.{os.getpid()}.tmp.mp4'                       # unique per process: two jobs on one dataset cannot collide
    _write(c, {k: MovieWriter(p + tmp, fps) for k, p in paths.items()}, frames_of, v0, v1, n_jobs)
    for p in paths.values():
        os.replace(p + tmp, p)
    _record(rdir, layout=LAYOUT, fps=fps, n_volumes=v1 - v0, reg_type=c.reg_type, gfp_range=c.rng[0], rfp_range=c.rng[1],
            dRR0_range=[0.0, c.vmax], dRR0_colormap='magma, linear, negatives clipped to 0', z_stretch=c.zs,
            preprocessed_created_at=c.pp.meta.get('created_at'),
            rows={'mip_z': list(names) + ([POOLED] if c.P is not None else []), 'mip_y': list(names),
                  'mip_x': list(names), 'mip_all': list(names)})
    if verbose:
        print(f'[review-movies] wrote {len(paths)} movies to {rdir} in {time.time() - t0:.0f}s', flush=True)
    return paths


def roi_mask(out_dir, name: str = 'nerve_ring'):
    """Native (Z, H, W) bool mask of one hand-drawn ROI from ``<ds>/roi.tif``, or None (no file / no such label)."""
    if not os.path.exists(os.path.join(out_dir, 'roi.tif')):
        return None
    from ..preproc.access import canonical_roi_name, load_roi
    roi, names = load_roi(out_dir)
    want = canonical_roi_name(name)
    if want not in names:
        return None
    m = np.asarray(roi) == names.index(want) + 1
    return m if m.any() else None


def make_roi_movie(target, roi: str = 'nerve_ring', fps: int = 20, n_jobs: int = 8, force: bool = False, t_range=None,
                   verbose: bool = True, ctx=None, scale: int = 4, margin: int = 4):
    """x view (y-z plane) of the voxels inside one hand-drawn ROI only -> ``<ds>/review/mip_x_<roi>.mp4``.

    Left: RFP (red) + GFP (green), maximum along x over the ROI's voxels. Right: dR/R0, mean along x over the
    ROI's valid voxels (linear colour scale from 0 to the ROI's own 99.5th percentile; the tag shows the range).
    Everything outside the ROI is left out,
    the view is cropped to the ROI and enlarged ``scale`` times. Returns the path, or None when the recording
    has no ``roi.tif`` with that label.
    """
    out_dir = io.out_dir_from(target)
    m = roi_mask(out_dir, roi)
    if m is None:
        if verbose:
            print(f'[review-movies] no {roi} label in {out_dir}/roi.tif: ROI movie skipped '
                  '(label it: g5ht labels export --kind roi)')
        return None
    rdir = review_dir(out_dir)
    key = f'mip_x_{roi}'
    path = os.path.join(rdir, f'{key}.mp4')
    if not force and t_range is None and _up_to_date(rdir, {key: path}, f'layout_{key}'):
        if verbose:
            print(f'[review-movies] up to date: {path}')
        return path
    from ..preproc.access import downsample_roi
    t0 = time.time()
    c = ctx or _context(out_dir, verbose)
    m = m[:c.Zn, :c.H, :c.W]
    Zb, Hb, Wb = c.D.shape[1:]
    mz = m[c.z_index] if len(c.z_index) != c.Zn else m
    mb = downsample_roi(mz, c.b, (Zb, Hb, Wb), min_frac=0.25)            # ROI on the binned signal grid
    zz, yy = np.flatnonzero(m.any((1, 2))), np.flatnonzero(m.any((0, 2)))
    z0, z1 = max(0, zz[0] - 1), min(c.Zn, zz[-1] + 2)
    y0, y1 = max(0, yy[0] - margin), min(c.H, yy[-1] + 1 + margin)
    hw = ((y1 - y0) * scale, (z1 - z0) * c.zs * scale)                   # panel size: y down, z across
    n_native, n_binned = int(m.sum()), int(mb.sum())
    # the ROI's own display maximum: the nerve ring responds several times more than the whole-worm scale shows
    ok = np.flatnonzero(np.asarray(c.pp.frame_ok, bool))
    samp = ok[::max(1, len(ok) // 150)]
    proj = _mean(np.where(mb[None], c.D[samp], np.nan), 3)
    vmax = float(max(0.2, np.nanpercentile(np.clip(proj, 0, None), 99.5))) if np.isfinite(proj).any() else c.vmax

    def frames_of(v):
        row = c.row_of.get(v)
        if row is None:
            left = np.zeros(hw + (3,), np.uint8)
        else:
            vol = np.asarray(c.arr[row]).astype(np.float32)
            g = np.where(m, vol[0], 0).max(2)[z0:z1, y0:y1].T          # (y, z) max along x inside the ROI
            r = np.where(m, vol[1], 0).max(2)[z0:z1, y0:y1].T
            left = _resize(_composite(c, g, r), hw)
        d = _full_z(c, _mean(np.where(mb, c.D[v], np.nan), 2), 0)        # (Z, Hb) mean along x of valid ROI voxels
        y0b, y1b = y0 // c.b, -(-y1 // c.b)
        sig = _signal_rgb(d[z0:z1, y0b:y1b].T, vmax, c.lut)
        sig = _resize(sig, ((y1b - y0b) * c.b * scale, hw[1]))[(y0 - y0b * c.b) * scale:][:hw[0]]
        if sig.shape[0] < hw[0]:
            sig = np.pad(sig, ((0, hw[0] - sig.shape[0]), (0, 0), (0, 0)), constant_values=GREY)
        _tag(left, 'RFP+GFP')
        _tag(sig, f'dR/R0 0-{vmax:.1f}')
        return {key: np.hstack([left, np.zeros((hw[0], 6, 3), np.uint8), sig])}

    v0, v1 = (0, c.T) if t_range is None else (max(0, t_range[0]), min(c.T, t_range[1]))
    tmp = f'.{os.getpid()}.tmp.mp4'
    _write(c, {key: MovieWriter(path + tmp, fps)}, frames_of, v0, v1, n_jobs)
    os.replace(path + tmp, path)
    _record(rdir, **{f'layout_{key}': LAYOUT, key: {
        'roi': roi, 'dRR0_range': [0.0, vmax], 'n_native_voxels': n_native, 'n_binned_voxels': n_binned,
        'n_valid_binned_voxels': int((mb & np.asarray(c.pp.valid_mask)).sum()), 'crop_z': [int(z0), int(z1)],
        'crop_y_px': [int(y0), int(y1)], 'scale': scale, 'panels': ['RFP+GFP max along x', 'dR/R0 mean along x']}})
    if verbose:
        print(f'[review-movies] wrote {path} ({n_native} ROI voxels, {n_binned} on the signal grid) in {time.time() - t0:.0f}s',
              flush=True)
    return path


def make_synced_movie(target, force: bool = False, verbose: bool = True):
    """NIR behaviour camera next to the confocal MIP, synced -> ``<ds>/review/nir_confocal_synced.mp4``."""
    ds = target if isinstance(target, Dataset) else Dataset.from_path(io.out_dir_from(target))
    out = os.path.join(review_dir(ds.dir), 'nir_confocal_synced.mp4')
    if os.path.exists(out) and not force:
        return out
    need = [ds.nir_h5, ds.path('mip_bleach_corrected.tif'), ds.path('nir', 'sync_results.h5')]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        if verbose:
            print(f'[review-movies] synced NIR+confocal movie skipped, missing: {missing}')
        return None
    from ..nir.video import make_nir_confocal_video
    make_nir_confocal_video(ds.nir_h5, out_fn=out, out_dir=ds.dir, verbose=verbose)
    return out


def run(target, fps: int = 20, n_jobs: int | None = None, force: bool = False, synced: bool = True, t_range=None,
        roi: str | None = 'nerve_ring'):
    """``g5ht review-movies`` for one dataset: the four MIP movies, the ROI movie (if labelled), the synced NIR movie."""
    n_jobs = n_jobs or int(os.environ.get('SLURM_CPUS_PER_TASK', 0)) or min(8, os.cpu_count() or 1)
    out_dir = io.out_dir_from(target)
    rdir = review_dir(out_dir)
    main_paths = {k: os.path.join(rdir, f'{k}.mp4') for k in MOVIES}
    has_roi = bool(roi) and roi_mask(out_dir, roi) is not None
    need_main = force or t_range is not None or not _up_to_date(rdir, main_paths, 'layout')
    need_roi = has_roi and (force or t_range is not None
                            or not _up_to_date(rdir, {'r': os.path.join(rdir, f'mip_x_{roi}.mp4')}, f'layout_mip_x_{roi}'))
    ctx = _context(out_dir) if (need_main or need_roi) else None
    paths = make_mip_movies(target, fps=fps, n_jobs=n_jobs, force=force, t_range=t_range, ctx=ctx)
    if roi:
        paths[f'mip_x_{roi}'] = make_roi_movie(target, roi=roi, fps=fps, n_jobs=n_jobs, force=force, t_range=t_range, ctx=ctx)
    if synced:
        try:
            paths['nir_confocal_synced'] = make_synced_movie(target, force=force)
        except Exception as e:  # noqa: BLE001  (the confocal movies are the deliverable; report and go on)
            print(f'[review-movies] synced NIR+confocal movie failed: {type(e).__name__}: {e}')
    return paths
