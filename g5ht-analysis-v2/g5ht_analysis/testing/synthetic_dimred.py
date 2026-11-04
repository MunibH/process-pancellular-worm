"""Synthetic volumetric dR/R0 with known spatiotemporal structure, for testing g5ht_analysis.dimred.

Components (on a Z x H x W grid, 1.08 um voxels, fps Hz):
    step     global, spatially smooth increase at the encounter (large)
    pre_osc  small localized 0.1 Hz oscillation present only BEFORE the encounter
    (pre_gain < 1 scales the wave/sources before the encounter -> post-dominant variance)
    wave     travelling wave along x (A-P) at `speed_um_s`, frequency `wave_hz`
    src1-3   localized Gaussian sources with independent slow random time courses
plus independent Gaussian noise (sigma = noise) on every voxel.
"""
from __future__ import annotations

import numpy as np


def _blob(shape, center, sigma):
    zz, yy, xx = np.indices(shape)
    cz, cy, cx = center
    sz, sy, sx = sigma
    return np.exp(-0.5 * (((zz - cz) / sz) ** 2 + ((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2))


def _slow(T, fps, rng, tau_s=8.0):
    x = np.zeros(T)
    a = np.exp(-1 / (tau_s * fps))
    e = rng.normal(0, 1, T)
    for t in range(1, T):
        x[t] = a * x[t - 1] + e[t]
    return (x - x.mean()) / x.std()


def make(T=600, fps=2.0, Z=4, H=16, W=60, encounter=150, noise=0.3, wave_hz=0.05, speed_um_s=3.0,
         pre_amp=0.25, pre_gain=1.0, seed=0):
    rng = np.random.default_rng(seed)
    shape = (Z, H, W)
    t = np.arange(T) / fps
    vox = 1.08
    valid = np.ones(shape, bool)
    valid[:, :2] = False                       # a little non-tissue border
    comps = {}
    # step
    step_map = 0.6 + 0.4 * _blob(shape, (Z / 2, H / 2, W * 0.6), (3, 8, 25))
    step_t = (np.arange(T) >= encounter).astype(float)
    step_t = np.convolve(step_t, np.ones(10) / 10, mode='same')
    step_t[-5:] = 1
    comps['step'] = (step_map, step_t)
    # small pre-encounter localized oscillation
    pre_map = _blob(shape, (1, H / 2, 8), (1, 2.5, 3))
    pre_t = pre_amp * np.sin(2 * np.pi * 0.1 * t) * (np.arange(T) < encounter)
    comps['pre_osc'] = (pre_map, pre_t)
    # travelling wave along x within x in [20, 56)
    xx = np.indices(shape)[2] * vox
    k = 2 * np.pi * wave_hz / speed_um_s
    env = ((np.indices(shape)[2] >= 20) & (np.indices(shape)[2] < 56)).astype(float)
    gain = np.where(np.arange(T) < encounter, pre_gain, 1.0)          # post-dominant dynamics if < 1
    wave = 0.5 * gain[:, None, None, None] * env[None] * np.cos(2 * np.pi * wave_hz * t[:, None, None, None] - k * xx[None])
    # localized sources
    srcs = [((0.5, 5, 30), (1, 2, 3)), ((2.5, 11, 42), (1, 2, 3)), ((3, 6, 52), (1, 2, 3))]
    for i, (c, sg) in enumerate(srcs):
        comps[f'src{i + 1}'] = (_blob(shape, c, sg), 0.6 * gain * _slow(T, fps, rng))
    Y = wave.copy()
    for m, tc in comps.values():
        Y += tc[:, None, None, None] * m[None]
    Y += rng.normal(0, noise, Y.shape)
    Y[:, ~valid] = np.nan
    truth = {'comps': comps, 'wave_hz': wave_hz, 'speed_um_s': speed_um_s, 'wave_env': env, 'valid': valid,
             'encounter': encounter, 'k_rad_um': k}
    noise_map = np.full(shape, noise, np.float32)
    weight = np.ones(shape, np.float32)
    return Y.astype(np.float32), valid, t, fps, noise_map, weight, truth


def build(cfg=None, **kw):
    """Synthetic DimRedData + truth."""
    from ..dimred.data import from_arrays
    Y, valid, t, fps, noise_map, weight, truth = make(**kw)
    T = Y.shape[0]
    anat = np.nanmean(np.abs(Y), 0)
    d = from_arrays(Y, valid, t, fps, np.ones(T, bool), truth['encounter'], noise_map, weight, cfg=cfg,
                    voxel_um=(1.08, 1.08, 1.08), lowpass_hz=None, anat=anat,
                    qc={'global_rfp': np.random.default_rng(1).normal(0, 1, T)}, name='synthetic')
    return d, truth


def make_source(T=600, fps=2.0, Z=3, H=12, W=80, x0=40, speed_um_s=4.0, f_hz=0.05, noise=0.3, seed=0):
    """A periodic pattern spreading outward from x0 in both directions (phase = -k |x - x0|)."""
    rng = np.random.default_rng(seed)
    shape = (Z, H, W)
    t = np.arange(T) / fps
    xx = np.indices(shape)[2] * 1.08
    k = 2 * np.pi * f_hz / speed_um_s
    Y = 0.6 * np.cos(2 * np.pi * f_hz * t[:, None, None, None] - k * np.abs(xx - x0 * 1.08)[None])
    Y = Y + rng.normal(0, noise, Y.shape)
    valid = np.ones(shape, bool)
    return Y.astype(np.float32), valid, t, fps, np.full(shape, noise, np.float32), np.ones(shape, np.float32)
