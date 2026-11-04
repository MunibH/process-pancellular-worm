"""Background estimation/subtraction and NaN-aware in-plane binning (stage A).

Registered volumes are zero-padded where the warped frame does not cover the field of view, so
exact zeros are treated as *missing*, never as signal. Background (camera offset residual + medium
autofluorescence) is estimated per (frame, z, channel) from non-zero pixels well outside the worm.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .temporal import running_median


def offworm_mask(anat2d: np.ndarray, dilate_px: int) -> np.ndarray:
    """Pixels far enough from the anatomical mask to be pure background."""
    if dilate_px > 0:
        grown = ndimage.binary_dilation(anat2d, iterations=int(dilate_px))
    else:
        grown = anat2d
    return ~grown


def annulus_mask(anat2d: np.ndarray, inner_px: int, outer_px: int) -> np.ndarray:
    """Off-worm pixels between ``inner_px`` and ``outer_px`` from the anatomical mask."""
    return offworm_mask(anat2d, inner_px) & ~offworm_mask(anat2d, outer_px)


def _trimmed_mean_rows(vals: np.ndarray, lo_frac: float = 0.1, hi_frac: float = 0.9, min_n: int = 50) -> np.ndarray:
    """Per-row trimmed mean of a (T, n) array with NaN = missing; NaN where fewer than min_n."""
    T = vals.shape[0]
    out = np.full(T, np.nan, np.float32)
    n = np.isfinite(vals).sum(1)
    ok = n >= min_n
    if not ok.any():
        return out
    v = np.sort(vals[ok], axis=1)                         # NaN sorts last
    cs = np.nancumsum(v, axis=1)
    nn = n[ok]
    lo = np.floor(lo_frac * nn).astype(int)
    hi = np.ceil(hi_frac * nn).astype(int)
    rows = np.arange(v.shape[0])
    tot = cs[rows, hi - 1] - np.where(lo > 0, cs[rows, np.maximum(lo - 1, 0)], 0.0)
    out[ok] = (tot / np.maximum(hi - lo, 1)).astype(np.float32)
    return out


def background_columns(vol_thw: np.ndarray, ann2d: np.ndarray, column_px: int, smooth_frames: int,
                       stat: str = 'trimmed_mean', pct: float = 50.0, max_pix: int = 40000,
                       smooth_cols: float = 2.0) -> np.ndarray:
    """Per-frame background as a function of x (anterior-posterior) for one channel/z-plane.

    Off-worm pixels of the annulus are grouped into x-columns of ``column_px``; each column gives a
    trimmed mean (or percentile) per frame, columns with too few pixels are filled from their
    neighbours, then the profile is smoothed along x (Gaussian, ``smooth_cols`` columns) and in time
    (running median). Captures the haze gradient next to tissue and its change over time (e.g. when
    the pharynx brightens), which a single per-plane scalar cannot.

    Returns:
        (T, nX) float32 with nX = ceil(W / column_px); NaN-free.
    """
    from scipy import ndimage
    T, H, W = vol_thw.shape
    nX = int(np.ceil(W / column_px))
    idx = np.flatnonzero(ann2d.ravel())
    out = np.full((T, nX), np.nan, np.float32)
    if idx.size == 0:
        return np.zeros((T, nX), np.float32)
    if idx.size > max_pix:
        idx = idx[:: int(np.ceil(idx.size / max_pix))]
    col = np.minimum((idx % W) // column_px, nX - 1)
    vals = vol_thw.reshape(T, -1)[:, idx].astype(np.float32)
    vals[vals <= 0] = np.nan
    for c in range(nX):
        sel = np.flatnonzero(col == c)
        if sel.size == 0:
            continue
        v = vals[:, sel]
        if stat == 'trimmed_mean':
            out[:, c] = _trimmed_mean_rows(v)
        else:
            n = np.isfinite(v).sum(1)
            ok = n >= 50
            if ok.any():
                with np.errstate(all='ignore'):
                    out[ok, c] = np.nanpercentile(v[ok], pct, axis=1)
    # fill empty columns along x from the nearest finite column (per frame), then smooth
    fin = np.isfinite(out)
    if not fin.any():
        return np.zeros((T, nX), np.float32)
    for t in np.flatnonzero(~fin.all(1)):
        f = np.flatnonzero(fin[t])
        if f.size:
            out[t] = np.interp(np.arange(nX), f, out[t, f])
        else:
            out[t] = np.nan
    if smooth_cols > 0 and nX > 1:
        out = ndimage.gaussian_filter1d(np.nan_to_num(out), smooth_cols, axis=1, mode='nearest')
    if smooth_frames > 1:
        for c in range(nX):
            out[:, c] = running_median(out[:, c], smooth_frames)
    fill = np.nanmedian(out) if np.isfinite(out).any() else 0.0
    out[~np.isfinite(out)] = fill
    return out.astype(np.float32)


def columns_to_pixels(bg_txw: np.ndarray, column_px: int, W: int) -> np.ndarray:
    """(T, nX) column background -> (T, W) per-pixel-x background (linear between column centres)."""
    nX = bg_txw.shape[1]
    centres = np.minimum(np.arange(nX) * column_px + column_px / 2.0, W - 0.5)
    x = np.arange(W, dtype=float)
    j = np.clip(np.searchsorted(centres, x) - 1, 0, max(nX - 2, 0))
    if nX == 1:
        return np.repeat(bg_txw, W, axis=1).astype(np.float32)
    w = np.clip((x - centres[j]) / np.maximum(centres[j + 1] - centres[j], 1e-9), 0, 1)
    return (bg_txw[:, j] * (1 - w)[None] + bg_txw[:, j + 1] * w[None]).astype(np.float32)


def background_trace(vol_thw: np.ndarray, off2d: np.ndarray, pct: float, smooth_frames: int,
                     max_pix: int = 20000, stat: str = 'percentile') -> np.ndarray:
    """Per-frame background of one channel/z-plane.

    Args:
        vol_thw: (T, H, W) raw counts (any numeric dtype). Zeros = missing.
        off2d: (H, W) off-worm pixel mask.
        pct: percentile of the non-zero off-worm pixels.
        smooth_frames: running-median window (frames) applied to the trace.
        max_pix: subsample off-worm pixels to at most this many (speed).

    Returns:
        (T,) float32 background, NaN-free (falls back to 0 where nothing usable).
    """
    idx = np.flatnonzero(off2d.ravel())
    if idx.size == 0:
        return np.zeros(vol_thw.shape[0], np.float32)
    if idx.size > max_pix:
        idx = idx[:: int(np.ceil(idx.size / max_pix))]
    T = vol_thw.shape[0]
    vals = vol_thw.reshape(T, -1)[:, idx].astype(np.float32)
    vals[vals <= 0] = np.nan
    enough = np.isfinite(vals).sum(1) >= 50
    bg = np.full(T, np.nan, np.float32)
    if stat == 'trimmed_mean':
        bg = _trimmed_mean_rows(vals)
    elif enough.any():
        with np.errstate(all='ignore'):
            bg[enough] = np.nanpercentile(vals[enough], pct, axis=1)
    if smooth_frames > 1:
        bg = running_median(bg, smooth_frames).astype(np.float32)
    fill = np.nanmedian(bg) if np.isfinite(bg).any() else 0.0
    bg[~np.isfinite(bg)] = fill
    return bg


def bin_sum_count(x_thw: np.ndarray, keep2d: np.ndarray, b: int):
    """Block sums and valid-pixel counts over b x b blocks (edges cropped).

    Args:
        x_thw: (T, H, W) float32 with NaN = missing.
        keep2d: (H, W) bool, pixels allowed to contribute (tissue mask).
        b: block size.

    Returns:
        (sum (T, Hb, Wb) float32, count (T, Hb, Wb) int16)
    """
    T, H, W = x_thw.shape
    Hb, Wb = H // b, W // b
    x = x_thw[:, :Hb * b, :Wb * b]
    k = keep2d[:Hb * b, :Wb * b]
    ok = np.isfinite(x) & k[None]
    xs = np.where(ok, x, 0.0).reshape(T, Hb, b, Wb, b).sum(axis=(2, 4), dtype=np.float32)
    cnt = ok.reshape(T, Hb, b, Wb, b).sum(axis=(2, 4)).astype(np.int16)
    return xs, cnt


def bin_mean(x_thw: np.ndarray, keep2d: np.ndarray, b: int, min_pix: int) -> np.ndarray:
    """NaN-aware block mean restricted to ``keep2d``; NaN if fewer than ``min_pix`` pixels."""
    s, c = bin_sum_count(x_thw, keep2d, b)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = s / c
    out[c < min_pix] = np.nan
    return out.astype(np.float32)


def bin_fraction(mask2d: np.ndarray, b: int) -> np.ndarray:
    """Fraction of each b x b block covered by a (H, W) bool mask -> (Hb, Wb)."""
    H, W = mask2d.shape
    Hb, Wb = H // b, W // b
    m = mask2d[:Hb * b, :Wb * b].reshape(Hb, b, Wb, b)
    return m.mean(axis=(1, 3)).astype(np.float32)


def bin_image(img: np.ndarray, b: int) -> np.ndarray:
    """NaN-aware block mean of a single (H, W) image."""
    out = bin_mean(img[None].astype(np.float32), np.ones(img.shape, bool), b, 1)
    return out[0]
