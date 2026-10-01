"""
Shared NIR preprocessing. MUST be used identically at train time and inference.
All functions take a float32 array in RAW camera scale (0..255 for 8-bit PNG).
"""
import numpy as np

PREPROCESS_MODES = ("unit", "minmax", "percentile", "zscore", "flatfield", "clahe") # zscore is the one that actually works for the pretrained weights
_EPS = 1e-8


def preprocess_nir(img, mode="minmax", percentiles=(1.0, 99.0), flat_sigma=101):
    """Normalize a single-channel NIR frame.

    unit       : img / 255                      (legacy; intensity-dependent - avoid)
    minmax     : per-frame min-max -> [0, 1]
    percentile : per-frame robust min-max with clipping -> [0, 1]
    zscore     : per-frame (x - mean) / std     (zero-mean input)
    flatfield  : divide out low-freq illumination, then min-max  (kills vignetting)
    clahe      : contrast-limited adaptive hist. equalization -> [0, 1]
    """
    img = np.asarray(img, dtype=np.float32)

    if mode == "unit":
        return img / 255.0

    if mode == "minmax":
        lo, hi = float(img.min()), float(img.max())
        return (img - lo) / max(hi - lo, _EPS)

    if mode == "percentile":
        lo, hi = np.percentile(img, percentiles)
        return np.clip((img - lo) / max(float(hi - lo), _EPS), 0.0, 1.0)

    if mode == "zscore":
        return (img - float(img.mean())) / max(float(img.std()), _EPS)

    if mode == "flatfield":
        import cv2
        k = int(flat_sigma) | 1  # force odd
        bg = cv2.GaussianBlur(img, (k, k), 0)
        flat = img / np.maximum(bg, _EPS)
        lo, hi = float(flat.min()), float(flat.max())
        return (flat - lo) / max(hi - lo, _EPS)

    if mode == "clahe":
        import cv2
        u8 = np.clip(img, 0, 255).astype(np.uint8)
        out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
        return out.astype(np.float32) / 255.0

    raise ValueError(f"unknown preprocess mode: {mode!r} (valid: {PREPROCESS_MODES})")


def pad_to_multiple(arr, multiple=16, mode="reflect"):
    """Reflect-pad H,W up to a multiple of `multiple` (UNet has 4 downsamples).
    Returns (padded, (top, bottom, left, right)) so you can crop predictions back.
    """
    h, w = arr.shape[-2:]
    ph = (-h) % multiple
    pw = (-w) % multiple
    t, b = ph // 2, ph - ph // 2
    l, r = pw // 2, pw - pw // 2
    if ph == 0 and pw == 0:
        return arr, (0, 0, 0, 0)
    return np.pad(arr, ((t, b), (l, r)), mode=mode), (t, b, l, r)


def unpad(arr, pads):
    t, b, l, r = pads
    h, w = arr.shape[-2:]
    return arr[..., t:h - b if b else h, l:w - r if r else w]