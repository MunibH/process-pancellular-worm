"""Per-plane correction transforms and the result container shared by every method.

Convention (used everywhere in this package)
-------------------------------------------
A correction maps each *output* pixel ``p = (y, x)`` of plane ``z`` to the *source* location in
the raw plane: ``corrected_z(p) = raw_z(src_z(p))``.

* Rigid: ``params[z] = (theta, sy, sx)`` with ``src = R(theta) (p - c) + c - s`` where ``R`` is
  the (y, x) rotation matrix ``[[cos, -sin], [sin, cos]]`` and ``c`` is ``ShearResult.center``.
  With ``theta = 0`` this is ``scipy.ndimage.shift(raw, s)``: ``s`` is the shift *applied* to
  the plane; the worm's own motion is ``-s``.
* Non-rigid: a total shift field ``u_z(p)`` (same sign convention), ``src = p - u_z(p)``,
  stored subsampled every ``field_stride`` pixels (sample ``k`` sits at pixel ``k * stride``).
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import cv2
import numpy as np
from scipy import ndimage as ndi


def rot_yx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def rigid_src(params, center, pts):
    """Source coords (N, 2) for output points ``pts`` (N, 2) (y, x) under rigid ``params``."""
    theta, sy, sx = params
    c = np.asarray(center, float)
    return (np.asarray(pts, float) - c) @ rot_yx(theta).T + c - np.array([sy, sx])


def _cv_matrix(params, center):
    """2x3 matrix in cv2's (x, y) order mapping output -> source (for WARP_INVERSE_MAP)."""
    theta, sy, sx = params
    cy, cx = center
    R = rot_yx(theta)                       # (y, x)
    Rxy = np.array([[R[1, 1], R[1, 0]], [R[0, 1], R[0, 0]]])
    cxy = np.array([cx, cy])
    t = cxy - Rxy @ cxy - np.array([sx, sy])
    return np.hstack([Rxy, t[:, None]]).astype(np.float64)


def warp_rigid(img, params, center, order=3):
    """Apply a rigid correction to a 2-D image (cubic by default, zero outside)."""
    if np.allclose(params, 0):
        return np.asarray(img, np.float32).copy()
    flags = (cv2.INTER_CUBIC if order == 3 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
    h, w = img.shape
    return cv2.warpAffine(np.asarray(img, np.float32), _cv_matrix(params, center), (w, h), flags=flags,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def upsample_field(field_s, stride, h, w):
    """(2, h_s, w_s) subsampled shift field -> (2, h, w) by linear interpolation."""
    if stride == 1 and field_s.shape[1:] == (h, w):
        return field_s
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / stride
    return np.stack([ndi.map_coordinates(f, [yy, xx], order=1, mode="nearest") for f in field_s])


def sample_field(field_s, stride, pts):
    """Shift field values (N, 2) at arbitrary points ``pts`` (N, 2) (y, x)."""
    q = np.asarray(pts, float).T / stride
    return np.stack([ndi.map_coordinates(f, q, order=1, mode="nearest") for f in field_s], axis=1)


def warp_field(img, field_full, order=3):
    """Apply a dense shift field (2, H, W): ``out(p) = img(p - u(p))``."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx = (xx - field_full[1]).astype(np.float32)
    my = (yy - field_full[0]).astype(np.float32)
    interp = cv2.INTER_CUBIC if order == 3 else cv2.INTER_LINEAR
    return cv2.remap(np.asarray(img, np.float32), mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def rigid_to_field(params, center, h, w, stride=4):
    """Subsampled shift field (2, h_s, w_s) equivalent to a rigid correction."""
    ys, xs = np.arange(0, h, stride), np.arange(0, w, stride)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    p = np.stack([yy.ravel(), xx.ravel()], 1).astype(float)
    u = p - rigid_src(params, center, p)
    return u.T.reshape(2, len(ys), len(xs)).astype(np.float32)


def apply_correction(stack, params=None, center=None, field=None, field_stride=1, order=3):
    """Warp every plane/channel of ``stack`` (Z, C, H, W) with rigid ``params`` or a shift ``field``."""
    z, c, h, w = stack.shape
    out = np.empty(stack.shape, np.float32)
    for i in range(z):
        if field is not None:
            f = upsample_field(field[i], field_stride, h, w)
            for ch in range(c):
                out[i, ch] = warp_field(stack[i, ch], f, order)
        else:
            for ch in range(c):
                out[i, ch] = warp_rigid(stack[i, ch], params[i], center, order)
    return out


@dataclass
class ShearResult:
    """Output of one shear-correction method on one volume.

    Attributes:
        method: registry name.
        corrected: (Z, C, H, W) float32 corrected volume.
        params: (Z, 3) rigid part ``(theta_rad, sy, sx)`` -- for non-rigid methods the mean
            (global) part, for display. ``None`` when unknown.
        center: (cy, cx) rotation centre of ``params``.
        field: optional (Z, 2, h_s, w_s) total shift field; when present it *is* the correction.
        field_stride: subsampling of ``field``.
        weights: optional (Z,) per-plane confidence (0..1) reported by the method.
        runtime_s: wall time of estimation + warping.
        info: free-form method diagnostics (failures, parameters used, ...).
    """

    method: str
    corrected: np.ndarray
    params: np.ndarray | None
    center: tuple[float, float]
    field: np.ndarray | None = None
    field_stride: int = 1
    weights: np.ndarray | None = None
    runtime_s: float = 0.0
    info: dict = dc_field(default_factory=dict)

    @property
    def nz(self):
        return self.corrected.shape[0] if self.corrected is not None else len(self.params)

    @property
    def shifts(self):
        """(Z, 2) applied (sy, sx) shift in px."""
        return None if self.params is None else self.params[:, 1:]

    @property
    def theta_deg(self):
        return None if self.params is None else np.degrees(self.params[:, 0])

    def src_coords(self, z, pts):
        """Source coords in the raw plane for output points ``pts`` (N, 2) (y, x)."""
        if self.field is not None:
            return np.asarray(pts, float) - sample_field(self.field[z], self.field_stride, pts)
        if self.params is None:
            raise ValueError(f"{self.method}: no transform stored")
        return rigid_src(self.params[z], self.center, pts)

    def __repr__(self):
        rng = ""
        if self.params is not None:
            d = np.ptp(self.params[:, 1:], axis=0)
            rng = f", shift range (y,x)=({d[0]:.1f},{d[1]:.1f}) px, rot range {np.ptp(self.theta_deg):.2f} deg"
        return f"ShearResult({self.method!r}{rng}, {self.runtime_s:.1f} s)"
