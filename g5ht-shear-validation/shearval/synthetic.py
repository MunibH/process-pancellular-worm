"""Synthetic shear with known ground truth.

Take a volume that is already well aligned ("clean"), and re-image it as if the worm moved during
the z-scan: plane ``z`` (acquired at ``t_z``) is resampled with a known warp ``G_z``,
``sheared_z(p) = clean_z(G_z(p))``. The motion model:

* global translation ``d(t)``: sum of random sinusoids (0.3-2 Hz, random phases),
* global rotation ``theta(t)`` about the worm centroid,
* head swing: an extra rotation ``phi(t)`` of the part of the worm beyond a pivot along the body
  axis, blended in with a smooth sigmoid -- a non-rigid deformation rigid methods cannot fully undo.

A method's correction ``F_z`` (``ShearResult.src_coords``) gives
``corrected_z(p) = clean_z(G_z(F_z(p)))``. Perfect correction means ``G_z(F_z(p)) - p`` is the
same for every plane (a common offset of the whole volume is harmless), so the error is that
composite displacement minus its mean over z, evaluated on worm pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .io import RFP, XY_PIXEL_UM
from .transforms import rot_yx


@dataclass
class ShearTruth:
    times: np.ndarray        # (Z,) s
    d: np.ndarray            # (Z, 2) global translation (y, x) px of the *worm*
    theta: np.ndarray        # (Z,) rad global rotation
    phi: np.ndarray          # (Z,) rad head-swing rotation
    center: np.ndarray       # (2,) rotation centre (y, x)
    pivot: np.ndarray        # (2,) head-swing pivot
    axis: np.ndarray         # (2,) unit vector pointing to the swinging end
    width: float             # sigmoid width (px)

    def G(self, z, pts):
        """Source coords in the clean plane for sheared-plane points ``pts`` (N, 2)."""
        p = np.asarray(pts, float)
        q = (p - self.center) @ rot_yx(self.theta[z]).T + self.center - self.d[z]
        if self.phi[z] != 0:
            s = (q - self.pivot) @ self.axis
            wgt = 1.0 / (1.0 + np.exp(-s / self.width))
            qr = (q - self.pivot) @ rot_yx(self.phi[z]).T + self.pivot
            q = q + wgt[:, None] * (qr - q)
        return q


def body_axis(mip, frac=0.2):
    """Centroid and principal axis (y, x) of the worm in a MIP."""
    m = mip > frac * np.percentile(mip, 99.5)
    yy, xx = np.nonzero(m)
    pts = np.column_stack([yy, xx]).astype(float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    half_len = np.percentile(np.abs((pts - c) @ vt[0]), 95)
    return c, vt[0], half_len


def random_truth(times, mip, amp_px=6.0, rot_deg=2.0, swing_deg=6.0, freq=(0.3, 2.0), n_modes=3,
                 head_sign=1, pivot_frac=0.2, seed=None) -> ShearTruth:
    """Draw a random smooth motion. Amplitudes are peak values over a ~0.5 s volume."""
    rng = np.random.default_rng(seed)
    t = np.asarray(times, float)

    def sines(amp, dims):
        out = np.zeros((len(t), dims))
        for _ in range(n_modes):
            f = rng.uniform(*freq)
            ph = rng.uniform(0, 2 * np.pi, dims)
            a = rng.normal(0, 1, dims)
            out += a * np.sin(2 * np.pi * f * t[:, None] + ph)
        out -= out.mean(0)
        pk = np.abs(out).max()
        return out * (amp / pk) if pk > 0 else out

    c, ax, half = body_axis(mip)
    axis = ax * head_sign
    return ShearTruth(times=t, d=sines(amp_px, 2), theta=np.radians(sines(rot_deg, 1)[:, 0]),
                      phi=np.radians(sines(swing_deg, 1)[:, 0]), center=c, pivot=c + pivot_frac * half * axis,
                      axis=axis, width=max(0.08 * half, 4.0))


def apply_truth(clean, truth: ShearTruth, noise=0.0, seed=None):
    """Sheared (Z, C, H, W) float32 volume; ``noise`` = Poisson-like noise scale (0 = none)."""
    z, c, h, w = clean.shape
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    out = np.empty_like(clean, dtype=np.float32)
    rng = np.random.default_rng(seed)
    for i in range(z):
        src = truth.G(i, pts)
        my = src[:, 0].reshape(h, w).astype(np.float32)
        mx = src[:, 1].reshape(h, w).astype(np.float32)
        for ch in range(c):
            out[i, ch] = cv2.remap(np.asarray(clean[i, ch], np.float32), mx, my, cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if noise > 0:
        out = out + noise * np.sqrt(np.maximum(out, 0)) * rng.standard_normal(out.shape).astype(np.float32)
    return np.clip(out, 0, 4095)


def eval_points(clean, channel=RFP, n=4000, frac=0.2, seed=0):
    """Random worm pixels (N, 2) from the clean MIP, where the error is measured."""
    mip = clean[:, channel].max(0)
    yy, xx = np.nonzero(mip > frac * np.percentile(mip, 99.5))
    rng = np.random.default_rng(seed)
    k = rng.choice(len(yy), size=min(n, len(yy)), replace=False)
    return np.column_stack([yy[k], xx[k]]).astype(float)


def correction_error(result, truth: ShearTruth, pts):
    """Per-plane RMS error (Z,) in px of a ``ShearResult`` against the truth."""
    e = np.stack([truth.G(z, result.src_coords(z, pts)) - pts for z in range(len(truth.times))])  # (Z, N, 2)
    e = e - e.mean(0, keepdims=True)
    return np.sqrt((e ** 2).sum(-1).mean(-1))


def truth_error_floor(truth: ShearTruth, pts):
    """Error of doing nothing (identity correction)."""
    e = np.stack([truth.G(z, pts) - pts for z in range(len(truth.times))])
    e = e - e.mean(0, keepdims=True)
    return np.sqrt((e ** 2).sum(-1).mean(-1))


def benchmark(clean, times, methods, n_trials=3, amps=(3.0, 8.0), rot_deg=2.0, swing_deg=6.0, noise=1.0,
              seed=0, method_kw=None, progress=True):
    """Run ``methods`` on ``n_trials`` random shears per amplitude.

    Returns a long DataFrame: amp_px, trial, method, err_px (RMS over planes), err_max_px, err_um,
    runtime_s; plus ``none`` as the uncorrected reference.
    """
    import pandas as pd

    from .methods import run_method

    method_kw = method_kw or {}
    pts = eval_points(clean)
    mip = clean[:, RFP].max(0)
    rows = []
    it = [(a, k) for a in amps for k in range(n_trials)]
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc="synthetic")
    for amp, k in it:
        tr = random_truth(times, mip, amp_px=amp, rot_deg=rot_deg, swing_deg=swing_deg, seed=seed + 1000 * k + int(amp * 10))
        sh = apply_truth(clean, tr, noise=noise, seed=seed + k)
        base = truth_error_floor(tr, pts)
        rows.append(dict(amp_px=amp, trial=k, method="none", err_px=np.sqrt((base ** 2).mean()),
                         err_max_px=base.max(), runtime_s=0.0))
        for m in methods:
            if m == "none":
                continue
            r = run_method(m, sh, warp=False, **method_kw.get(m, {}))
            if r.params is None and r.field is None:
                continue
            e = correction_error(r, tr, pts)
            rows.append(dict(amp_px=amp, trial=k, method=m, err_px=np.sqrt((e ** 2).mean()), err_max_px=e.max(),
                             runtime_s=r.runtime_s))
    df = pd.DataFrame(rows)
    df["err_um"] = df["err_px"] * XY_PIXEL_UM
    return df
