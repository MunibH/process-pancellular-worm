"""Synthetic g5ht-like recordings with known ground truth, for testing g5ht_preproc.

Model (per native voxel):
    RFP(t) = E * bleach_r(t) * motion(t) + bg_r          (static expression E)
    GFP(t) = k * E * (1 + s(t)) * bleach_g(t) * motion(t) + bg_g
with Poisson noise, where s(t) is the true dR/R0 (a step at the encounter in the "responsive"
half of the worm plus a few transients). Artifacts with known locations are injected.
"""
from __future__ import annotations

import numpy as np


def make_recording(T=300, Z=4, H=60, W=90, fps=2.0, encounter=100, seed=0, gain=1.0):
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

    bleach_r = (0.7 * np.exp(-t / 200.0) + 0.3)
    bleach_g = (0.6 * np.exp(-t / 150.0) + 0.4)
    motion = np.ones(T)
    motion[rng.choice(np.arange(10, T - 10), 15, replace=False)] *= 0.75   # shared artifact frames
    k = 0.12
    lam_r = E[None] * (bleach_r * motion)[:, None, None, None] + 8.0
    lam_g = k * E[None] * (1 + s) * (bleach_g * motion)[:, None, None, None] + 3.0
    lam_r[:, :, ~worm2d] = 8.0
    lam_g[:, :, ~worm2d] = 3.0
    R = rng.poisson(lam_r * gain).astype(np.float64) / gain
    G = rng.poisson(lam_g * gain).astype(np.float64) / gain

    truth = {'s': s, 'worm2d': worm2d, 'dim': dim, 'mask2d': mask2d, 'encounter': encounter,
             'motion_frames': np.flatnonzero(motion < 1)}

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
    # --- out-of-FOV zeros for a few frames on the left edge ---------------------------------
    R[50:61, :, :, :12] = 0
    G[50:61, :, :, :12] = 0

    raw = np.stack([G, R], axis=1)
    raw = np.clip(np.round(raw), 0, 65535).astype(np.uint16)
    attrs = {'volume_rate_hz': fps, 'n_frames': T, 'n_z': Z, 'height': H, 'width': W,
             'created_at': 'synthetic', 'source_zarr': 'synthetic', 'frame_indices': list(range(T))}
    return raw, attrs, mask2d, truth
