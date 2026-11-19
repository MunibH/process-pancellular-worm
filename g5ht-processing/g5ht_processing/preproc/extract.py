"""Stage A (heavy, Slurm): registered uint16 movie -> binned, background-subtracted channel cache.

Steps per z-plane (parallel threads; the uint16 movie, ~19 GB, is the only full-size array held):
  A1  missing-pixel masking (exact zeros = out of FOV), background traces and subtraction,
      temporal-median RFP/GFP references, RFP ZNCC per frame, saturation counts.
  --  global generous tissue mask: anatomical mask & RFP reference above a low-probability GMM
      split (P(tissue) = tissue_prob_extract), so stage B can tighten it but never needs raw data.
  A2  NaN-aware 3x3 binning restricted to that tissue mask, per-frame tissue medians.

Writes ``<OUT_DIR>/preprocess/extract.zarr`` (see io.py).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import tifffile

from . import background as bgm
from . import context
from . import io
from .frames import patch_grid, zncc_patches, zncc_rows
from .params import EXTRACT_FIELDS, PreprocParams
from .voxels import gmm_threshold

from ..common.imaging import XY_PIXEL_UM, Z_STEP_UM  # noqa: E402  (path set by context)


def _log(msg):
    print(f'[extract {datetime.now():%H:%M:%S}] {msg}', flush=True)


def _channels(raw, z, p, bg_g=None, bg_r=None):
    """float32 (T,H,W) GFP/RFP for plane z with missing pixels NaN and background removed.

    ``bg_*`` is either (T,) (one value per frame) or (T, W) (per-frame x-profile, 'ap' mode)."""
    g = raw[:, p.gfp_chan, z].astype(np.float32)
    r = raw[:, p.rfp_chan, z].astype(np.float32)
    miss = r <= 0
    g[miss] = np.nan
    r[miss] = np.nan
    if bg_g is not None:
        if np.ndim(bg_g) == 2:
            g -= bg_g[:, None, :]
            r -= bg_r[:, None, :]
        else:
            g -= bg_g[:, None, None]
            r -= bg_r[:, None, None]
    return g, r


def _bg_pixels(bg, p, W):
    """Background array for _channels: (T, W) from (T, nX) columns in 'ap' mode, else (T,)."""
    if p.bg_mode == 'ap':
        return bgm.columns_to_pixels(bg, p.bg_column_px, W)
    return bg


def cache_is_current(out_dir: str, p: PreprocParams, attrs: dict) -> bool:
    e = io.load_extract(out_dir)
    if e is None:
        return False
    m = e.meta
    return (m.get('extract_hash') == p.extract_hash()
            and m.get('source_fingerprint') == io.json_safe(io.source_fingerprint(attrs))
            and not m.get('cropped', False)
            # caches written before the acquisition-volume grid: stale only if volumes were dropped
            and (e.has('volume_dropped') or not _has_gaps(attrs.get('frame_indices'))))


def _has_gaps(frame_indices) -> bool:
    if frame_indices is None or len(frame_indices) == 0:
        return False
    fi = np.asarray(frame_indices, int)
    return bool(fi[0] != 0 or np.any(np.diff(fi) != 1))


def volume_rows(frame_indices, T: int, t_range=None):
    """Where each source row goes on the acquisition-volume grid.

    The registered zarr holds only the volumes that survived the pipeline; ``frame_indices`` gives the
    acquisition volume number of each row. Everything indexed by volume elsewhere (NIR sync, behaviour,
    ``qc/encounter.json``, manual bad frames) uses acquisition numbers, so the cache is written on the
    full grid with NaN rows for dropped volumes: row index == acquisition volume.

    Returns:
        rows (T,) int positions on the grid, T_full (= last surviving volume + 1: a recording that was
        deliberately truncated stays truncated), first acquisition volume of the grid (0 unless cropped)
    """
    if frame_indices is None:
        return np.arange(T), T, 0
    t0 = 0 if t_range is None else max(0, int(t_range[0]))
    fi = np.asarray(list(frame_indices), int)[t0:t0 + T]
    if fi.size != T or np.any(np.diff(fi) <= 0):
        raise ValueError('frame_indices of the registered zarr do not match its rows (or are not increasing)')
    base = 0 if t_range is None else int(fi[0])          # a crop (preview/test) starts its own grid
    rows = fi - base
    return rows, int(rows[-1]) + 1, base


def run_extract(out_dir: str, p: PreprocParams, n_jobs: int = 8, t_range=None, z_list=None,
                raw=None, attrs=None, mask2d=None) -> str:
    """Run stage A and write the extract cache.

    Args:
        out_dir: dataset OUT_DIR.
        p: parameters (only EXTRACT_FIELDS + fps matter here).
        n_jobs: worker threads.
        t_range, z_list: optional crop (tests / quick previews); marks the cache as cropped.
        raw, attrs, mask2d: inject in-memory data (tests); otherwise read from disk.

    Returns:
        path of extract.zarr
    """
    t_start = time.time()
    if raw is None:
        arr, attrs = io.open_source(out_dir, p.reg_type)
        mask2d = tifffile.imread(io.resolve_mask_path(out_dir, attrs)).astype(bool)
        _log(f'loading {attrs["source_zarr"]} {tuple(arr.shape)} {arr.dtype} with {n_jobs} threads')
        raw = io.load_raw(arr, n_threads=n_jobs, t_range=t_range)
        _log(f'loaded in {time.time() - t_start:.0f}s ({raw.nbytes / 1e9:.1f} GB)')
    elif t_range is not None:
        raw = raw[t_range[0]:t_range[1]]
    T, C, Zall, H, W = raw.shape
    zs = list(range(Zall)) if z_list is None else [int(z) for z in z_list]
    Z = len(zs)
    fps = float(p.fps or attrs.get('volume_rate_hz') or 1 / 0.533)
    b = p.bin_hw
    Hb, Wb = H // b, W // b
    off2d = bgm.offworm_mask(mask2d, p.bg_dilate_px)
    ann2d = bgm.annulus_mask(mask2d, p.bg_inner_px, p.bg_outer_px)
    smooth = max(1, int(round(p.bg_smooth_s * fps)))
    ref_idx = np.unique(np.linspace(0, T - 1, min(T, p.ref_max_frames)).astype(int))
    bounds, centers = patch_grid(mask2d, p.patch_px, p.patch_step_px)
    rows, T_full, vol0 = volume_rows(attrs.get('frame_indices'), T, t_range)
    dropped = np.ones(T_full, bool)
    dropped[rows] = False
    if dropped.any():
        _log(f'{int(dropped.sum())} acquisition volumes are missing from the source: written as NaN rows '
             f'(grid of {T_full} volumes, {T} present)')

    def grid(a, fill=np.nan):
        """(T, ...) per-row array -> (T_full, ...) on the acquisition-volume grid."""
        a = np.asarray(a)
        if not dropped.any():
            return a
        out = np.full((T_full,) + a.shape[1:], fill, a.dtype)
        out[rows] = a
        return out
    _log(f'local registration QC: {len(bounds)} patches of {p.patch_px} px (step {p.patch_step_px}); '
         f'background mode {p.bg_mode} ({p.bg_stat})')

    def background(vol, z):
        if p.bg_mode == 'ap':
            return bgm.background_columns(vol, ann2d, p.bg_column_px, smooth, p.bg_stat, p.bg_percentile)
        return bgm.background_trace(vol, off2d, p.bg_percentile, smooth, stat=p.bg_stat)

    # ---------------------------------------------------------------- A1
    def a1(j):
        z = zs[j]
        bg_g = background(raw[:, p.gfp_chan, z], z)
        bg_r = background(raw[:, p.rfp_chan, z], z)
        sat = ((raw[:, p.gfp_chan, z] >= p.sat_value) | (raw[:, p.rfp_chan, z] >= p.sat_value)).sum(0)
        g, r = _channels(raw, z, p, _bg_pixels(bg_g, p, W), _bg_pixels(bg_r, p, W))
        with np.errstate(all='ignore'):
            rref = np.nanmedian(r[ref_idx], axis=0)
            gref = np.nanmedian(g[ref_idx], axis=0)
        zn = zncc_rows(r, rref, mask2d)
        zp = zncc_patches(r, rref, mask2d, bounds)
        miss = np.isnan(r[:, mask2d]).mean(1) if mask2d.any() else np.zeros(T)
        return dict(bg_g=bg_g, bg_r=bg_r, sat=sat.astype(np.int32), rref=rref.astype(np.float32),
                    gref=gref.astype(np.float32), zncc=zn, zncc_patch=zp, miss=miss.astype(np.float32))

    _log(f'A1: background / references / ZNCC on {Z} planes')
    with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as ex:
        A = list(ex.map(a1, range(Z)))
    rfp_ref = np.stack([a['rref'] for a in A])
    gfp_ref = np.stack([a['gref'] for a in A])

    # ---------------------------------------------------------------- tissue mask
    anat3 = np.broadcast_to(mask2d, rfp_ref.shape)
    thr, _ = gmm_threshold(rfp_ref[anat3], p.tissue_prob_extract)
    tissue = anat3 & (rfp_ref >= thr)
    _log(f'generous tissue mask: RFP >= {thr:.1f} (P={p.tissue_prob_extract}) -> '
         f'{100 * tissue.mean():.1f}% of voxels')

    out_path = io.extract_path(out_dir)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    grp = io.new_group(out_path)
    gfp_a = io.create(grp, 'gfp', (T_full, Z, Hb, Wb), 'float32', chunks=(T_full, 1, Hb, Wb), fill=np.nan)
    rfp_a = io.create(grp, 'rfp', (T_full, Z, Hb, Wb), 'float32', chunks=(T_full, 1, Hb, Wb), fill=np.nan)

    # ---------------------------------------------------------------- A2
    def a2(j):
        z = zs[j]
        g, r = _channels(raw, z, p, _bg_pixels(A[j]['bg_g'], p, W), _bg_pixels(A[j]['bg_r'], p, W))
        gb = bgm.bin_mean(g, tissue[j], b, p.min_pix_per_bin)
        rb = bgm.bin_mean(r, tissue[j], b, p.min_pix_per_bin)
        gfp_a[:, j] = grid(gb)
        rfp_a[:, j] = grid(rb)
        tf = bgm.bin_fraction(tissue[j], b)
        core = tf >= 0.5
        with np.errstate(all='ignore'):
            gmed = np.nanmedian(gb[:, core], axis=1) if core.any() else np.full(T, np.nan)
            rmed = np.nanmedian(rb[:, core], axis=1) if core.any() else np.full(T, np.nan)
            mfrac = np.isnan(rb[:, core]).mean(1) if core.any() else np.ones(T)
        sat_b = bgm.bin_image((A[j]['sat'] / T).astype(np.float32), b)
        return dict(tf=tf, gmed=gmed, rmed=rmed, mfrac=mfrac, sat=sat_b)

    _log('A2: binning + per-frame tissue medians')
    with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as ex:
        B = list(ex.map(a2, range(Z)))

    behavior = context.load_behavior_safe(out_dir, verbose=True)
    t_s = context.confocal_time(behavior, T_full, fps)

    io.put(grp, 'tissue_frac', np.stack([x['tf'] for x in B]))
    io.put(grp, 'anat_frac', bgm.bin_fraction(mask2d, b))
    io.put(grp, 'sat_frac', np.stack([x['sat'] for x in B]))
    io.put(grp, 'rfp_ref_native', rfp_ref, chunks=(1, H, W))
    io.put(grp, 'gfp_ref_native', gfp_ref, chunks=(1, H, W))
    io.put(grp, 'tissue_native', tissue, chunks=(1, H, W))
    io.put(grp, 'zncc_tz', grid(np.stack([a['zncc'] for a in A], 1)))
    io.put(grp, 'zncc_patch_tz', grid(np.stack([a['zncc_patch'] for a in A], 1).astype(np.float32)))   # (T, Z, nP)
    io.put(grp, 'patch_bounds', bounds.astype(np.int32))
    io.put(grp, 'patch_centers', centers.astype(np.float32))
    bgg = np.stack([a['bg_g'] for a in A], 1)
    bgr = np.stack([a['bg_r'] for a in A], 1)
    if p.bg_mode == 'ap':                                   # (T, Z, nX) profiles + their x-mean
        io.put(grp, 'bg_gfp_txw', grid(bgg.astype(np.float32)))
        io.put(grp, 'bg_rfp_txw', grid(bgr.astype(np.float32)))
        bgg, bgr = bgg.mean(2), bgr.mean(2)
    io.put(grp, 'bg_gfp_tz', grid(bgg.astype(np.float32)))
    io.put(grp, 'bg_rfp_tz', grid(bgr.astype(np.float32)))
    io.put(grp, 'missing_native_tz', grid(np.stack([a['miss'] for a in A], 1), fill=1.0))
    io.put(grp, 'gfp_med_tz', grid(np.stack([x['gmed'] for x in B], 1)))
    io.put(grp, 'rfp_med_tz', grid(np.stack([x['rmed'] for x in B], 1)))
    io.put(grp, 'missing_frac_tz', grid(np.stack([x['mfrac'] for x in B], 1), fill=1.0))
    io.put(grp, 'volume_dropped', dropped)
    io.put(grp, 't_s', t_s)
    io.put(grp, 'mask2d', mask2d)

    src = {k: v for k, v in attrs.items() if k not in ('frame_indices',)}
    io.set_attrs(grp, {
        **io.schema_attrs(), 'stage': 'extract', 'created_at': datetime.now().isoformat(timespec='seconds'),
        'git_rev': context.git_rev(), 'extract_hash': p.extract_hash(),
        'extract_params': {k: getattr(p, k) for k in EXTRACT_FIELDS},
        'source_fingerprint': io.source_fingerprint(attrs), 'source_attrs': src,
        # row i of every (T, ...) array is acquisition volume frame_indices[i]; dropped volumes are NaN rows
        'frame_indices': list(range(vol0, vol0 + T_full)), 'source_rows': [int(r) for r in rows],
        'n_volumes_dropped': int(dropped.sum()),
        'fps': fps, 'z_index': zs, 'cropped': bool(t_range is not None or z_list is not None),
        'voxel_size_um_zyx': [Z_STEP_UM, XY_PIXEL_UM * b, XY_PIXEL_UM * b],
        'tissue_threshold': thr, 'native_shape': [T_full, Zall, H, W],
        'runtime_s': round(time.time() - t_start, 1),
    })
    io.commit(out_path)
    _log(f'wrote {out_path} in {time.time() - t_start:.0f}s')
    return out_path
