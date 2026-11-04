# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/nir/qc/render.py
# Verbatim legacy code; reads processed stages .npz + nir h5 (Dash QC app). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""Fast numpy -> browser image pipeline for the QC app.

Everything the client sees is a JPEG data-URI dropped into a plotly `go.Image`
trace via a partial (Patch) update, so a frame change costs ~2-10 ms of server
time and a few tens of kB on the wire instead of a full figure re-serialisation.
"""
from __future__ import annotations

import base64
import io

import numpy as np

try:                              # ~3-5x faster than PIL, optional
    import simplejpeg
except Exception:                 # pragma: no cover
    simplejpeg = None
    from PIL import Image

_LUT_CACHE: dict[str, np.ndarray] = {}


def colormap_lut(name: str = "gray") -> np.ndarray:
    """256x3 uint8 lookup table for a matplotlib colormap (cached)."""
    if name not in _LUT_CACHE:
        import matplotlib
        cm = matplotlib.colormaps[name]
        _LUT_CACHE[name] = (np.asarray(cm(np.linspace(0, 1, 256)))[:, :3] * 255).astype(np.uint8)
    return _LUT_CACHE[name]


def normalize(img, vmin, vmax, nan_value: int = 0) -> np.ndarray:
    """Scale a float image to uint8 with explicit NaN handling."""
    img = np.asarray(img, dtype=np.float32)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmax = float(vmin) + 1e-9
    bad = ~np.isfinite(img)
    out = (img - vmin) * (255.0 / (vmax - vmin))
    np.clip(out, 0, 255, out=out)
    if bad.any():
        out[bad] = nan_value
    return out.astype(np.uint8)


def to_rgb(u8: np.ndarray, cmap: str = "gray") -> np.ndarray:
    if cmap in (None, "", "gray", "grey"):
        return np.repeat(u8[:, :, None], 3, axis=2)
    return colormap_lut(cmap)[u8]


def upsample(u8: np.ndarray, fy: int = 1, fx: int = 1) -> np.ndarray:
    """Nearest-neighbour upsample (used to give thin Z stacks real screen area)."""
    if fy > 1:
        u8 = np.repeat(u8, fy, axis=0)
    if fx > 1:
        u8 = np.repeat(u8, fx, axis=1)
    return u8


def encode_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    rgb = np.ascontiguousarray(rgb)
    if simplejpeg is not None:
        return simplejpeg.encode_jpeg(rgb, quality=int(quality), colorspace="RGB")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def data_uri(payload: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64," + base64.b64encode(payload).decode("ascii")


def boundary(mask: np.ndarray) -> np.ndarray:
    """1-px outline of a boolean mask (no scipy required)."""
    m = mask.astype(bool)
    e = m.copy()
    e[1:, :] &= m[:-1, :]; e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]; e[:, :-1] &= m[:, 1:]
    return m & ~e


def render(img, vmin, vmax, cmap="gray", quality=80, overlay=None,
           overlay_rgb=(0, 255, 0), fy=1, fx=1) -> str:
    """2-D array -> JPEG data-URI, with optional mask outline burned in."""
    u8 = normalize(img, vmin, vmax)
    if overlay is not None:
        ol = upsample(boundary(overlay).astype(np.uint8), fy, fx).astype(bool)
    else:
        ol = None
    rgb = to_rgb(upsample(u8, fy, fx), cmap)
    if ol is not None:
        rgb[ol] = np.asarray(overlay_rgb, dtype=np.uint8)
    return data_uri(encode_jpeg(rgb, quality))


def robust_clim(arr: np.ndarray, lo=2.0, hi=99.5, max_samples=2_000_000):
    """Percentile clim from a strided subsample (cheap on big 4-D stacks)."""
    a = np.asarray(arr)
    step = max(1, int(a.size // max_samples))
    flat = a.reshape(-1)[::step]
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return 0.0, 1.0
    v0, v1 = np.percentile(flat, [lo, hi])
    if v1 <= v0:
        v1 = v0 + 1e-6
    return float(v0), float(v1)