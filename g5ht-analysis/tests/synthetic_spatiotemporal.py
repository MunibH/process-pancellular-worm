"""Synthetic kymographs with known spatiotemporal structure for tests/test_spatiotemporal.py.

build(front=True, gated=True) returns a prepared-worm dict P (same keys as spatiotemporal.prepare produces for one
worm, coarse resolution only) and the truth:
  K_abs(x, t) = level(t) · φ(x) [separable mode] + front term + noise(x)
  front: a Gaussian bump of height ``front_amp`` centred on x_f(t), which travels at ``front_speed`` µm/s with
         random direction switches (aperiodic, so a circular-shift null is valid); position and speed are known
  behaviour: velocity switches between forward / pause / reverse; with ``gated`` the reversal probability is
         elevated only while x_f(t) > x_star, independently of the level (level and front are built independent)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'notebooks'))

import spatiotemporal as st  # noqa: E402


def build(T: int = 1400, B: int = 22, dt: float = 0.525, front: bool = True, gated: bool = True, noise: float = 0.15,
          front_amp: float = 3.0, front_width: float = 6.0, front_speed: float = 1.5, x_star: float = 95.0, p_rev_base: float = 0.01,
          p_rev_gate: float = 0.10, seed: int = 0, evoked: str = None, evoked_amp: float = 1.5) -> tuple:
    rng = np.random.default_rng(seed)
    x = np.arange(B) * COARSE_UM + 2.0
    t = np.arange(T) * dt
    # separable mode: smooth slow level (sum of sines) × a spatial profile peaking mid-head
    level = 1.0 + 0.3 * np.sin(2 * np.pi * t / 90.0) + 0.2 * np.sin(2 * np.pi * t / 37.0 + 1.0)
    phi = np.exp(-0.5 * ((x - 60.0) / 40.0) ** 2)
    K = level[:, None] * phi[None]
    xf = np.full(T, np.nan)
    if front:
        # aperiodic travelling bump: constant speed, direction switches at Poisson times, reflecting at the edges
        lo, hi = x[0] + 10.0, x[-1] - 10.0
        xf = np.empty(T)
        pos, d, k = 0.5 * (lo + hi), 1.0, 0
        while k < T:
            seg = int(rng.exponential(40.0 / dt)) + 1
            for i in range(k, min(T, k + seg)):
                pos += d * front_speed * dt
                if pos > hi or pos < lo:
                    d, pos = -d, np.clip(pos, lo, hi)
                xf[i] = pos
            d = rng.choice([-1.0, 1.0])
            k += seg
        K = K + front_amp * np.exp(-0.5 * ((x[None] - xf[:, None]) / front_width) ** 2)
    # behaviour: states with gated reversal probability
    state = np.zeros(T)
    s, k = 1.0, 0
    while k < T:
        above = front and gated and xf[k] > x_star
        p_rev = p_rev_gate if above else p_rev_base
        if rng.random() < p_rev:
            s, dur = -1.0, rng.integers(6, 15)
        elif rng.random() < 0.03:
            s, dur = (1.0 if s != 1.0 else 0.0), rng.integers(10, 40)
        else:
            dur = 1
        state[k:k + dur] = s
        k += dur
    if evoked:
        # a reversal-evoked response added to the kymograph: 'wave' = a bump that starts at 30 µm at the onset and
        # travels posterior at 4 µm/s for 25 s (timing differs along the axis: NOT separable); 'fixed' = a bump at
        # 80 µm with the same temporal envelope (separable: one time course × one shape)
        ons = np.flatnonzero(np.diff(np.r_[0, (state == -1).astype(int)]) == 1)
        rel = np.arange(0, int(round(25.0 / dt))) * dt
        env = np.exp(-rel / 12.0) * (1 - np.exp(-rel / 2.0))
        for o in ons:
            for i, (r_, e_) in enumerate(zip(rel, env)):
                if o + i >= T:
                    break
                centre = 30.0 + 4.0 * r_ if evoked == 'wave' else 80.0
                K[o + i] += evoked_amp * e_ * np.exp(-0.5 * ((x - centre) / 15.0) ** 2)
    nfloor = noise * (1 + 0.5 * np.exp(-x / 20.0))                       # anterior bins noisier
    K = K + rng.normal(size=K.shape) * nfloor[None]
    vel = np.where(state == 1, 0.08, np.where(state == -1, -0.06, 0.0)) + rng.normal(scale=0.01, size=T)
    vel = st.nd.lowpass(vel, dt, 0.2)
    T_tab = pd.DataFrame({'t': t, 'vel_lp': vel, 'speed_lp': np.abs(vel), 'vel_int': st.nd.leaky_integral(vel, dt, 30.0),
                          'state': state, 'is_forward': (state == 1).astype(float), 'is_pause': (state == 0).astype(float),
                          'is_reverse': (state == -1).astype(float), 'head_curv_lp': 0.0, 'head_move': 0.0})
    T_tab['vel_fut'] = st.future_mean(T_tab['vel_lp'].to_numpy(float), dt)
    T_tab.attrs['dt'] = dt
    mu = K.mean(0)
    Kf = K - mu
    P = dict(name='synthetic', group='g5ht', dt=dt, scale=1.0, x=x, starts=np.arange(B), K_abs=K, K_fluc=Kf,
             Ks_abs=st.smooth(K, dt), Ks_fluc=st.smooth(Kf, dt), noise=st.noise_floor(Kf), mu=mu,
             K_abs_native=K, K_fluc_native=Kf, x_native=x, support=np.ones(B, bool), angles=np.full((T, 100), np.nan),
             T=T_tab, common=np.ones(B, bool))
    truth = dict(level=level, phi=phi, xf=xf, front_speed=front_speed, x_star=x_star, state=state, noise=nfloor)
    return P, truth


COARSE_UM = st.COARSE * st.BIN_UM


# ----------------------------------------------------------------------------- toy kymographs for the cartoon figure
TOY_KINDS = ('level', 'extra_place', 'moving', 'two_places')


def toy(kind: str = 'moving', T: int = 1200, B: int = 22, dt: float = 0.525, noise: float = 0.1, lag_s: float = 8.0,
        seed: int = 0) -> tuple:
    """A prepared-worm dict P (keys as ``build``) plus the truth, for three cartoon cases. In all three the kymograph
    has a smooth level L(t) times a fixed shape φ(x) (peak 70 µm) and the behaviour depends, ``lag_s`` later, on one
    component:
      'level'        K = L·φ + noise;                        b = −L(t − lag)        (the mean sees everything)
      'extra_place'  K = L·φ + e(t)·ψ(x) (ψ at 120 µm);      b = −e(t − lag)        (a fixed extra place: a better
                                                                                     spatial weighting would do)
      'moving'       K = L·φ + bump at x_f(t) travelling;    b = (x_f(t − lag) − mean) / 40 µm   (the mean is blind;
                                                                                     a graded fixed weighting reads
                                                                                     the position, so do the modes)
      'two_places'   K = L·φ + e1·ψ1 (40 µm) + e2·ψ2 (120 µm);  b = −e1(t − lag/2) + e2(t − 2·lag)   (two places act
                                                                                     with different delays: no single
                                                                                     fixed weighting with one lag
                                                                                     kernel can do it; two modes can)
    b is in velocity-like units (mm/s scale 0.05) with observation noise."""
    rng = np.random.default_rng(seed)
    x = np.arange(B) * COARSE_UM + 2.0
    t = np.arange(T) * dt
    def smooth(n, tau_frames):
        z = rng.normal(size=n + 200)
        k = np.exp(-np.arange(0, 5 * tau_frames) / tau_frames); k /= k.sum()
        return np.convolve(z, k, 'same')[100:100 + n]
    L = 1.0 + 0.6 * smooth(T, 40) / (smooth(T, 40).std() + 1e-9) * 0.5
    phi = np.exp(-0.5 * ((x - 70.0) / 30.0) ** 2)
    K = L[:, None] * phi[None]
    lag = int(round(lag_s / dt))
    if kind == 'level':
        drive = -L
    elif kind == 'extra_place':
        e = smooth(T, 30); e = e / (e.std() + 1e-9) * 0.4
        K = K + e[:, None] * np.exp(-0.5 * ((x - 120.0) / 10.0) ** 2)[None]
        drive = -e
    elif kind == 'moving':
        xf = 70.0 + 40.0 * np.tanh(smooth(T, 60) / (smooth(T, 60).std() + 1e-9))
        K = K + 0.8 * np.exp(-0.5 * ((x[None] - xf[:, None]) / 8.0) ** 2)
        drive = (xf - xf.mean()) / 40.0
    elif kind == 'two_places':
        e1 = smooth(T, 30); e1 = e1 / (e1.std() + 1e-9) * 0.4
        e2 = smooth(T, 30); e2 = e2 / (e2.std() + 1e-9) * 0.4
        K = K + e1[:, None] * np.exp(-0.5 * ((x - 40.0) / 10.0) ** 2)[None] + e2[:, None] * np.exp(-0.5 * ((x - 120.0) / 10.0) ** 2)[None]
        l1, l2 = max(1, lag // 2), 2 * lag
        drive = -np.r_[np.full(l1, np.nan), e1[:T - l1]] + np.r_[np.full(l2, np.nan), e2[:T - l2]]
        lag = 0
    else:
        raise ValueError(kind)
    K = K + rng.normal(size=K.shape) * noise
    b = np.r_[np.full(lag, np.nan), drive[:T - lag]] if lag else drive.copy()
    b = (b - np.nanmean(b)) / (np.nanstd(b) + 1e-9) * 0.05 + rng.normal(scale=0.02, size=T)
    state = np.where(b > 0.01, 1.0, np.where(b < -0.01, -1.0, 0.0))
    T_tab = pd.DataFrame({'t': t, 'vel_lp': b, 'speed_lp': np.abs(b), 'vel_int': st.nd.leaky_integral(b, dt, 30.0),
                          'state': state, 'is_forward': (state == 1).astype(float), 'is_pause': (state == 0).astype(float),
                          'is_reverse': (state == -1).astype(float), 'head_curv_lp': 0.0, 'head_move': 0.0})
    T_tab['vel_fut'] = st.future_mean(b, dt)
    T_tab.attrs['dt'] = dt
    mu = K.mean(0)
    Kf = K - mu
    P = dict(name=f'toy_{kind}', group='g5ht', dt=dt, scale=1.0, x=x, starts=np.arange(B), K_abs=K, K_fluc=Kf,
             Ks_abs=st.smooth(K, dt), Ks_fluc=st.smooth(Kf, dt), noise=st.noise_floor(Kf), mu=mu,
             K_abs_native=K, K_fluc_native=Kf, x_native=x, support=np.ones(B, bool), angles=np.full((T, 100), np.nan),
             T=T_tab, common=np.ones(B, bool))
    truth = dict(kind=kind, level=L, phi=phi, drive=drive, lag_s=lag_s, b=b)
    return P, truth
