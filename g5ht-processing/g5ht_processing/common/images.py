"""RGB rendering of (GFP, RFP) projections — one copy of the former ``make_rgb`` variants."""
from __future__ import annotations

import numpy as np


def _scale(x, lo, hi):
    return np.clip((np.asarray(x, np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def rgb_from_channels(gfp, rfp, gmax, rmax, gmin=0.0, rmin=0.0):
    """uint8 RGB with RFP -> red and GFP -> green, scaled by the given display ranges."""
    rgb = np.zeros(np.shape(rfp) + (3,), np.uint8)
    rgb[..., 0] = _scale(rfp, rmin, rmax) * 255
    rgb[..., 1] = _scale(gfp, gmin, gmax) * 255
    return rgb


def mip_rgb(volume_zcyx, gmax=200, rmax=500):
    """Max-projection RGB of a (Z, C=2, Y, X) volume (channel 0 = GFP, 1 = RFP)."""
    gfp, rfp = np.max(volume_zcyx, axis=0)[:2]
    return rgb_from_channels(gfp, rfp, gmax, rmax)


def overlay_rgb(fixed, moving, vmax=None):
    """Magenta (fixed) / green (moving) overlay of two 2-D images: aligned structure looks white."""
    if vmax is None:
        vmax = max(np.percentile(fixed, 99.5), np.percentile(moving, 99.5), 1e-6)
    f, m = _scale(fixed, 0, vmax), _scale(moving, 0, vmax)
    rgb = np.zeros(f.shape + (3,), np.uint8)
    rgb[..., 0] = f * 255
    rgb[..., 2] = f * 255
    rgb[..., 1] = m * 255
    return rgb


def display_ranges(strain_or_name: str):
    """Default (rmax, gmax) display ranges by strain string (from the old stage 1 driver)."""
    s = strain_or_name.lower()
    if "isg5ht" in s:
        return 850, 150
    if "gfp" in s:
        return 1000, 400
    if "exg5ht" in s:
        return 500, 100
    return 850, 150
