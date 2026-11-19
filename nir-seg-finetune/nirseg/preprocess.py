"""NIR frame normalization, shared by training, validation and (by contract) the pipeline.

g5ht-pipeline/nir/nir_segment.py::segment_frames z-scores each raw uint8 frame and feeds
the full 732x968 frame to the UNet (no padding). `zscore` here is that exact operation;
the other modes are kept for diagnostics (`nirseg diagnose`).
"""
import numpy as np

PREPROCESS_MODES = ("zscore", "unit", "minmax", "percentile", "flatfield", "clahe")
_EPS = 1e-8


def preprocess_nir(img, mode="zscore", percentiles=(1.0, 99.0), flat_sigma=101):
    """Normalize one single-channel frame given in raw camera scale (0..255)."""
    img = np.asarray(img, dtype=np.float32)
    if mode == "zscore":
        return (img - float(img.mean())) / max(float(img.std()), _EPS)
    if mode == "unit":
        return img / 255.0
    if mode == "minmax":
        lo, hi = float(img.min()), float(img.max())
        return (img - lo) / max(hi - lo, _EPS)
    if mode == "percentile":
        lo, hi = np.percentile(img, percentiles)
        return np.clip((img - lo) / max(float(hi - lo), _EPS), 0.0, 1.0)
    if mode == "flatfield":
        import cv2
        k = int(flat_sigma) | 1
        flat = img / np.maximum(cv2.GaussianBlur(img, (k, k), 0), _EPS)
        lo, hi = float(flat.min()), float(flat.max())
        return (flat - lo) / max(hi - lo, _EPS)
    if mode == "clahe":
        import cv2
        u8 = np.clip(img, 0, 255).astype(np.uint8)
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8).astype(np.float32) / 255.0
    raise ValueError(f"unknown preprocess mode {mode!r}; valid: {PREPROCESS_MODES}")


def pad_to_multiple(arr, multiple=16, mode="reflect"):
    """Pad H, W up to a multiple of `multiple`. Returns (padded, (top, bottom, left, right))."""
    h, w = arr.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph == 0 and pw == 0:
        return arr, (0, 0, 0, 0)
    t, l = ph // 2, pw // 2
    pads = (t, ph - t, l, pw - l)
    return np.pad(arr, ((pads[0], pads[1]), (pads[2], pads[3])), mode=mode), pads


def unpad(arr, pads):
    t, b, l, r = pads
    h, w = arr.shape[-2:]
    return arr[..., t:h - b, l:w - r]
