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


def background_trace(vol_thw: np.ndarray, off2d: np.ndarray, pct: float, smooth_frames: int,
                     max_pix: int = 20000) -> np.ndarray:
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
    if enough.any():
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
