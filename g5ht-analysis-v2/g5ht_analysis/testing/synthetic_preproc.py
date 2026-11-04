"""Synthetic GFP/RFP recordings for the artifact tests. Copied from g5ht-processing/tests/synthetic.py
(not an installed package there); keep in sync when the preprocessing synthetic changes.

Synthetic g5ht-like recordings with known ground truth, for testing g5ht_preproc.

Model (per native voxel):
    RFP(t) = E * bleach_r(t) * motion(t) + bg_r          (static expression E)
    GFP(t) = k * E * (1 + s(t)) * bleach_g(t) * motion(t) + bg_g
with Poisson noise, where s(t) is the true dR/R0 (a step at the encounter in the "responsive"
half of the worm plus a few transients). Artifacts with known locations are injected.
"""
from __future__ import annotations

import numpy as np


def make_recording(T=300, Z=4, H=60, W=90, fps=2.0, encounter=100, seed=0, gain=1.0, anterior_jitter=False,
                   startup_flash=False, haze_gradient=0.0, posture_artifact=0.0, no_signal=False):
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fps
    yy, xx = np.mgrid[0:H, 0:W]
    worm2d = ((yy - H / 2) / (H * 0.3)) ** 2 + ((xx - W / 2) / (W * 0.42)) ** 2 <= 1.0
    mask2d = ((yy - H / 2) / (H * 0.36)) ** 2 + ((xx - W / 2) / (W * 0.46)) ** 2 <= 1.0  # anatomical, generous

    # smooth expression, 150-600 in the worm, plus a dim stripe (should be 'low_expression')
    E = np.zeros((Z, H, W))
    for z in range(Z):
        f = 375 + 225 * np.sin(xx / 9.0 + z) * np.cos(yy / 7.0)
        E[z] = np.where(worm2d, f, 0)
    dim = worm2d & (xx > W * 0.62) & (xx < W * 0.66)
    E[:, dim] = 6.0

    # ground-truth dR/R0: step at the encounter in the left half + transients everywhere
    s = np.zeros((T, Z, H, W), np.float32)
    left = (xx < W / 2)[None, None]
    step = (t >= encounter / fps).astype(np.float32)[:, None, None, None]
    s += 0.5 * step * left
    for c in (40, 160, 230):
        s += 0.3 * np.exp(-0.5 * ((t - c / fps) / 3.0) ** 2)[:, None, None, None] * (~left)
    if no_signal:
        s[:] = 0.0

    bleach_r = (0.7 * np.exp(-t / 200.0) + 0.3)
    bleach_g = (0.6 * np.exp(-t / 150.0) + 0.4)
    motion = np.ones(T)
    motion[rng.choice(np.arange(10, T - 10), 15, replace=False)] *= 0.75   # shared artifact frames
    k = 0.12
    truth = {'s': s, 'worm2d': worm2d, 'dim': dim, 'mask2d': mask2d, 'encounter': encounter,
             'motion_frames': np.flatnonzero(motion < 1)}
    lam_r = E[None] * (bleach_r * motion)[:, None, None, None] + 8.0
    lam_g = k * E[None] * (1 + s) * (bleach_g * motion)[:, None, None, None] + 3.0
    lam_r[:, :, ~worm2d] = 8.0
    lam_g[:, :, ~worm2d] = 3.0
    # posture-coupled deformation: a shear of BOTH channels proportional to a synthetic body-angle trace
    # (an RFP-visible artifact: the kind of thing regress_rfp_modes must learn from the RFP)
    if posture_artifact:
        theta = 0.6 * np.sin(2 * np.pi * t / 23.0) + 0.3 * np.sin(2 * np.pi * t / 7.0)
        shift = (posture_artifact * theta).round().astype(int)
        for i in range(T):
            if shift[i]:
                lam_r[i] = np.roll(lam_r[i], shift[i], axis=1)
                lam_g[i] = np.roll(lam_g[i], shift[i], axis=1)
        truth['posture_theta'] = theta
    R = rng.poisson(lam_r * gain).astype(np.float64) / gain
    G = rng.poisson(lam_g * gain).astype(np.float64) / gain


    # --- whole-frame misregistration (all planes shifted) ---------------------------------
    bad_frames = [150, 151]
    for f in bad_frames:
        R[f] = np.roll(R[f], 7, axis=-1)
        G[f] = np.roll(G[f], 7, axis=-1)
    truth['bad_frames'] = bad_frames
    # --- local jitter: a patch whose RFP collapses for a few frames -----------------------
    jt = slice(200, 206)
    jy, jx = slice(26, 32), slice(30, 39)
    R[jt, 2, jy, jx] *= 0.3
    G[jt, 2, jy, jx] *= 0.3
    truth['jitter'] = (jt, 2, jy, jx)
    # --- saturated patch -------------------------------------------------------------------
    sy, sx = slice(28, 31), slice(60, 63)
    R[:, 1, sy, sx] = 4095
    truth['saturated'] = (1, sy, sx)
    # --- anterior-only misregistration (both channels shifted) for 40 frames: a plane-level
    #     ZNCC passes, only a patch-level one sees it --------------------------------------------
    if anterior_jitter:
        jt2 = slice(60, 100)
        xa = slice(0, W // 5)                       # ~15% of the plane, like the nose in real data
        R[jt2, :, :, xa] = np.roll(R[jt2, :, :, xa], 3, axis=2)
        G[jt2, :, :, xa] = np.roll(G[jt2, :, :, xa], 3, axis=2)
        truth['anterior_jitter'] = (jt2, xa)
    # --- GFP-only flash in the first two frames (laser/shutter settling) ----------------------
    if startup_flash:
        G[0:2, :, worm2d] *= 2.0
        truth['startup_flash'] = [0, 1]
    # --- haze: GFP background rising linearly toward the left (anterior) edge ------------------
    if haze_gradient:
        haze = haze_gradient * (1 - xx / (W - 1))[None, None]
        G = G + haze
        truth['haze'] = haze
    # --- out-of-FOV zeros for a few frames on the left edge ---------------------------------
    R[50:61, :, :, :12] = 0
    G[50:61, :, :, :12] = 0

    raw = np.stack([G, R], axis=1)
    raw = np.clip(np.round(raw), 0, 65535).astype(np.uint16)
    attrs = {'volume_rate_hz': fps, 'n_frames': T, 'n_z': Z, 'height': H, 'width': W,
             'created_at': 'synthetic', 'source_zarr': 'synthetic', 'frame_indices': list(range(T))}
    return raw, attrs, mask2d, truth
