"""Pairwise plane-to-plane registration estimators.

Every estimator has the signature ``est(fixed, moving, center, **kw) -> (params, weight)`` where
``fixed``/``moving`` are preprocessed 2-D float32 images (possibly binned), ``center`` is the
rotation centre *in those image coordinates*, ``params = (theta, sy, sx)`` is the correction that
aligns ``moving`` onto ``fixed`` (see ``transforms`` for the convention), and ``weight`` in [0, 1]
is a confidence (normalised cross-correlation after alignment, inside the signal).

Adjacent planes are 1.08 um apart, so they never contain identical content -- estimators have to
be robust to genuine anatomical change between ``fixed`` and ``moving``.
"""
from __future__ import annotations

import cv2
import numpy as np

from .transforms import rot_yx, warp_rigid


# ---------------------------------------------------------------------------------------------
# preprocessing
# ---------------------------------------------------------------------------------------------
def prep(img, bin=2, sigma=1.0, compress="sqrt", bg_pct=50.0):
    """Registration image: bin, blur, subtract background, compress dynamic range."""
    a = np.asarray(img, np.float32)
    if bin > 1:
        h, w = a.shape
        a = cv2.resize(a, (w // bin, h // bin), interpolation=cv2.INTER_AREA)
    if sigma:
        a = cv2.GaussianBlur(a, (0, 0), sigma)
    a = np.maximum(a - np.percentile(a, bg_pct), 0)
    if compress == "sqrt":
        a = np.sqrt(a)
    elif compress == "log":
        a = np.log1p(a)
    return a.astype(np.float32)


def prep_stack(stack_2d, **kw):
    return np.stack([prep(p, **kw) for p in stack_2d])


def ncc(a, b, mask=None):
    """Normalised cross-correlation of two images (optionally inside ``mask``)."""
    if mask is not None:
        a, b = a[mask], b[mask]
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def signal_mask(img, frac=0.15):
    """Pixels above ``frac`` of the 99.5th percentile (the worm)."""
    hi = np.percentile(img, 99.5)
    return img > frac * hi if hi > 0 else np.ones(img.shape, bool)


def _weight(fixed, moving_aligned):
    m = signal_mask(fixed) | signal_mask(moving_aligned)
    if m.sum() < 50:
        return 0.0
    return float(np.clip(ncc(fixed, moving_aligned, m), 0, 1))


# ---------------------------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------------------------
_HANN = {}


def _hann(shape):
    if shape not in _HANN:
        _HANN[shape] = cv2.createHanningWindow(shape[::-1], cv2.CV_32F)
    return _HANN[shape]


def phase_corr(fixed, moving, max_shift=None, whiten=1.0, window=True):
    """Phase correlation: shift ``(sy, sx)`` with ``ndi.shift(moving, s) ~ fixed`` plus peak sharpness.

    ``whiten`` = 1 is classic phase correlation, 0 plain cross-correlation, in between partial
    whitening (more robust on low-texture planes). ``max_shift`` (px) restricts the peak search.
    """
    f, m = fixed, moving
    if window:
        win = _hann(f.shape)
        f, m = (f - f.mean()) * win, (m - m.mean()) * win
    R = np.fft.rfft2(f) * np.conj(np.fft.rfft2(m))
    if whiten:
        R = R / (np.abs(R) ** whiten + 1e-6 * np.abs(R).max())
    r = np.fft.fftshift(np.fft.irfft2(R, s=f.shape))
    h, w = r.shape
    cy, cx = h // 2, w // 2
    if max_shift is not None:
        ms = int(np.ceil(max_shift))
        sub = np.full_like(r, -np.inf)
        sub[max(cy - ms, 1):cy + ms + 1, max(cx - ms, 1):cx + ms + 1] = \
            r[max(cy - ms, 1):cy + ms + 1, max(cx - ms, 1):cx + ms + 1]
    else:
        sub = r.copy()
        sub[0, :] = sub[-1, :] = sub[:, 0] = sub[:, -1] = -np.inf
    py, px = np.unravel_index(np.argmax(sub), r.shape)
    py, px = int(np.clip(py, 1, h - 2)), int(np.clip(px, 1, w - 2))

    def _parab(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d == 0 else 0.5 * (a - c) / d

    dy = _parab(r[py - 1, px], r[py, px], r[py + 1, px])
    dx = _parab(r[py, px - 1], r[py, px], r[py, px + 1])
    sharp = float((r[py, px] - r.mean()) / (r.std() + 1e-12))
    return np.array([py - cy + dy, px - cx + dx]), sharp


def pc_pair(fixed, moving, center=None, max_shift=40, whiten=0.8):
    """Translation-only estimator (phase correlation)."""
    s, _ = phase_corr(fixed, moving, max_shift=max_shift, whiten=whiten)
    params = np.array([0.0, s[0], s[1]])
    aligned = warp_rigid(moving, params, center or (0, 0), order=1)
    return params, _weight(fixed, aligned)


def _params_from_affine_xy(A, b, center):
    """Convert ``src_xy = A p_xy + b`` (Euclidean) to ``(theta, sy, sx)`` about ``center`` (y, x)."""
    th_xy = np.arctan2(A[1, 0], A[0, 0])
    theta = -th_xy                                   # (x, y) rotation by a == (y, x) rotation by -a
    cy, cx = center
    cxy = np.array([cx, cy])
    s_xy = cxy - A @ cxy - b
    return np.array([theta, s_xy[1], s_xy[0]])


def invert_params(params):
    """Correction params of the inverse rigid transform (same centre)."""
    th, sy, sx = params
    s = -(rot_yx(th).T @ np.array([sy, sx]))
    return np.array([-th, s[0], s[1]])


def _ecc_once(fixed, moving, center, p0, iters, eps, gauss):
    from .transforms import _cv_matrix

    W = _cv_matrix(p0, center).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
    _, W = cv2.findTransformECC(fixed, moving, W, cv2.MOTION_EUCLIDEAN, crit, None, gauss)
    return _params_from_affine_xy(W[:, :2].astype(float), W[:, 2].astype(float), center)


def ecc_pair(fixed, moving, center, max_shift=40, iters=100, eps=1e-5, gauss=5, init=None, symmetric=False):
    """Euclidean (rotation + translation) ECC, initialised by phase correlation.

    Caveat (measured on synthetic blob volumes): when content changes between planes (nuclei
    entering/leaving focus) ECC reports a small *content-driven* shift (~0.04 px per pair) that
    phase correlation does not; it integrates along z into drift. It flips with the image, so it is
    a property of the anatomy, not of OpenCV -- the same ambiguity as a genuinely oblique structure
    looking like shear. ``symmetric`` averages forward and inverted backward estimates (removes
    order-dependent estimator bias only; 2x cost). Falls back to phase correlation if ECC fails.
    """
    p0, w0 = (np.asarray(init, float), None) if init is not None else pc_pair(fixed, moving, center,
                                                                              max_shift=max_shift)
    try:
        params = _ecc_once(fixed, moving, center, p0, iters, eps, gauss)
        if symmetric:
            back = _ecc_once(moving, fixed, center, invert_params(p0), iters, eps, gauss)
            params = 0.5 * (params + invert_params(back))
        if np.linalg.norm(params[1:] - p0[1:]) > max_shift or abs(params[0]) > np.radians(20):
            raise RuntimeError("ECC diverged")
        aligned = warp_rigid(moving, params, center, order=1)
        return params, _weight(fixed, aligned)
    except Exception:
        if w0 is None:
            w0 = _weight(fixed, warp_rigid(moving, p0, center, order=1))
        return np.asarray(p0, float), 0.5 * w0


def elastix_parameter_object(preset="pipeline", threads=None):
    """elastix rigid maps. ``pipeline`` = exactly what stage-1 shear correction uses.

    ``cog``: + centre-of-gravity initialisation and more samples (the pipeline's *fallback*).
    ``ncc``: AdvancedNormalizedCorrelation metric, full sampler at 3 resolutions.
    """
    import itk

    po = itk.ParameterObject.New()
    if preset == "pipeline":
        pm = po.GetDefaultParameterMap("rigid", 4)
    elif preset == "cog":
        pm = po.GetDefaultParameterMap("rigid", 2)
        pm["AutomaticTransformInitialization"] = ["true"]
        pm["AutomaticTransformInitializationMethod"] = ["CenterOfGravity"]
        pm["MaximumNumberOfIterations"] = ["512"]
        pm["NumberOfSpatialSamples"] = ["2048"]
    elif preset == "ncc":
        pm = po.GetDefaultParameterMap("rigid", 3)
        pm["Metric"] = ["AdvancedNormalizedCorrelation"]
        pm["ImageSampler"] = ["Full"]
        pm["MaximumNumberOfIterations"] = ["300"]
    else:
        raise ValueError(preset)
    pm["WriteResultImage"] = ["false"]
    if threads:
        pm["MaximumNumberOfThreads"] = [str(threads)]
    po.AddParameterMap(pm)
    return po


def elastix_params(transform_po, center):
    """``(theta, sy, sx)`` about ``center`` from an elastix 2-D EulerTransform result."""
    tp = transform_po.GetParameterMap(0)
    th, tx, ty = (float(v) for v in tp["TransformParameters"])
    ce = np.array([float(v) for v in tp["CenterOfRotationPoint"]])     # (x, y)
    # elastix: src_xy = R_xy(th) (p - ce) + ce + t  ->  affine A p + b
    A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    b = ce - A @ ce + np.array([tx, ty])
    return _params_from_affine_xy(A, b, center)


def elastix_pair(fixed, moving, center, preset="pipeline", threads=4):
    """Rigid elastix registration (``moving`` onto ``fixed``). Weight 0 if elastix raises."""
    import itk

    from .transforms import warp_rigid as _w

    try:
        _, tpo = itk.elastix_registration_method(
            itk.image_from_array(np.ascontiguousarray(fixed, np.float32)),
            itk.image_from_array(np.ascontiguousarray(moving, np.float32)),
            parameter_object=elastix_parameter_object(preset), number_of_threads=threads,
            log_to_console=False)
        params = elastix_params(tpo, center)
        return params, _weight(fixed, _w(moving, params, center, order=1))
    except Exception:
        return np.zeros(3), 0.0


ESTIMATORS = {"pc": pc_pair, "ecc": ecc_pair, "elastix": elastix_pair}


def scale_params(params, bin):
    """Params estimated on ``bin``-binned images -> full resolution (translations scale)."""
    p = np.array(params, float, copy=True)
    p[..., 1:] *= bin
    return p


__all__ = ["prep", "prep_stack", "ncc", "signal_mask", "phase_corr", "pc_pair", "ecc_pair", "elastix_pair",
           "elastix_parameter_object", "elastix_params", "ESTIMATORS", "scale_params", "rot_yx"]
