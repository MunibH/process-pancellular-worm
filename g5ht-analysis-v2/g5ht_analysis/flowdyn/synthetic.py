"""Ground-truth movies for the flow-dynamics analyses (tests and the notebook's validation section).

Every movie is (T, H, W) on the grid of the real projections (66 × 166 px, 1.08 µm, 0.533 s) with a body-shaped
support. ``build(kind)`` returns dict(S, dt, t, truth) that ``data.make_bundle`` accepts.

    translate         a bump moving along A-P at a known speed (units / sign check)
    stationary_bump   a bump that rises and decays in place: zero transport, yet apparent out-then-in flow
    baseline_shift    the same transient on a standing profile peaked elsewhere: source ≠ sink with zero transport
    hetero_decay      a transient whose decay rate varies along A-P: the peak drifts while it decays, zero transport
    true_contraction  material released then advected towards a sink (mass-conserving) while decaying uniformly
"""
from __future__ import annotations

import numpy as np

from .config import PX_UM

H, W, DT = 66, 166, 0.533
KINDS = ('translate', 'stationary_bump', 'baseline_shift', 'hetero_decay', 'true_contraction')


def body_mask(h: int = H, w: int = W) -> np.ndarray:
    y, x = np.mgrid[:h, :w]
    return ((y - h / 2) / (h * 0.36)) ** 2 + ((x - w / 2) / (w * 0.47)) ** 2 < 1


def pulses(T: int, dt: float = DT, period_s: float = 70.0, rise_s: float = 8.0, tau_s: float = 14.0, t0_s: float = 30.0) -> np.ndarray:
    """a(t) ≥ 0: periodic events, each a smooth rise over ``rise_s`` then an exponential decay with ``tau_s``."""
    t = np.arange(T) * dt
    ph = np.mod(t - t0_s, period_s)
    ph[t < t0_s] = period_s
    up = 0.5 * (1 - np.cos(np.pi * np.clip(ph / rise_s, 0, 1)))
    return np.where(ph <= rise_s, up, np.exp(-(ph - rise_s) / tau_s))


def _bump(x0: float, y0: float, sx: float, sy: float) -> np.ndarray:
    y, x = np.mgrid[:H, :W]
    return np.exp(-0.5 * (((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2)).astype(np.float32)


def build(kind: str = 'stationary_bump', T: int = 700, noise: float = 0.01, seed: int = 0, **kw) -> dict:
    rng = np.random.default_rng(seed)
    t = np.arange(T) * DT
    a = pulses(T, **{k: v for k, v in kw.items() if k in ('period_s', 'rise_s', 'tau_s', 't0_s')})
    x_src = kw.get('x_src', 70.0)
    truth = dict(kind=kind, x_src_px=x_src, a=a)
    floor = 0.15 * _bump(W / 2, H / 2, 60, 18)
    if kind == 'translate':
        v = kw.get('v_um_s', 1.0)                                  # µm/s, + = posterior
        x0 = 50 + v * t / PX_UM
        y, x = np.mgrid[:H, :W]
        S = np.exp(-0.5 * (((x[None] - x0[:, None, None]) / 12.0) ** 2 + ((y[None] - H / 2) / 10.0) ** 2)).astype(np.float32)
        S = S + floor
        truth.update(v_um_s=v)
    elif kind == 'stationary_bump':
        S = floor[None] + a[:, None, None] * _bump(x_src, H / 2, 14, 10)[None]
        truth.update(x_sink_px=x_src)
    elif kind == 'baseline_shift':
        x_b = kw.get('x_base', 95.0)
        S = floor[None] + 0.6 * _bump(x_b, H / 2, 22, 12)[None] + a[:, None, None] * _bump(x_src, H / 2, 14, 10)[None]
        truth.update(x_base_px=x_b)
    elif kind == 'hetero_decay':
        # decay rate rises linearly along A-P: anterior decays slowly, posterior fast; rise shared
        tau_s, rise_s, period, t0 = kw.get('tau_s', 14.0), kw.get('rise_s', 8.0), kw.get('period_s', 70.0), kw.get('t0_s', 30.0)
        lam = (1 / tau_s) * (0.5 + 1.5 * np.arange(W) / (W - 1))                 # 1/s per column
        ph = np.mod(t - t0, period)
        ph[t < t0] = period
        up = 0.5 * (1 - np.cos(np.pi * np.clip(ph / rise_s, 0, 1)))
        dec = np.exp(-np.clip(ph - rise_s, 0, None)[:, None] * lam[None])       # (T, W)
        A = np.where((ph <= rise_s)[:, None], up[:, None], dec)
        S = floor[None] + A[:, None, :] * _bump(x_src, H / 2, 20, 10)[None]
        truth.update(lam=lam)
    elif kind == 'true_contraction':
        # 1-D advection towards x_sink with uniform decay, solved along characteristics: dx/dt = −k (x − x_sink)
        x_s, k = kw.get('x_sink', 95.0), kw.get('k', 0.05)                       # 1/s
        tau_s, rise_s, period, t0 = kw.get('tau_s', 14.0), kw.get('rise_s', 8.0), kw.get('period_s', 70.0), kw.get('t0_s', 30.0)
        ph = np.mod(t - t0, period)
        ph[t < t0] = period
        up = 0.5 * (1 - np.cos(np.pi * np.clip(ph / rise_s, 0, 1)))
        tau_c = np.clip(ph - rise_s, 0, None)                                    # time since the peak
        x = np.arange(W, dtype=float)
        g0 = np.exp(-0.5 * ((x - x_src) / 14.0) ** 2)
        prof = np.empty((T, W), np.float32)
        for i in range(T):
            if ph[i] <= rise_s:
                prof[i] = up[i] * g0
            else:
                e = np.exp(k * tau_c[i])                                          # mass-conserving compression
                xo = x_s + (x - x_s) * e
                prof[i] = e * np.exp(-0.5 * ((xo - x_src) / 14.0) ** 2) * np.exp(-tau_c[i] / tau_s)
        yy = np.exp(-0.5 * ((np.arange(H) - H / 2) / 10.0) ** 2).astype(np.float32)
        S = floor[None] + prof[:, None, :] * yy[None, :, None]
        truth.update(x_sink_px=x_s, k=k)
    else:
        raise ValueError(f'kind {kind!r}: one of {KINDS}')
    S = (0.2 + S).astype(np.float32)
    if noise > 0:
        S = S + rng.normal(0, noise, S.shape).astype(np.float32)
    S[:, ~body_mask()] = np.nan
    return dict(name=f'synthetic_{kind}', group='synthetic', S=S, dt=DT, t=t, truth=truth)


def bundle(kind: str, cfg=None, **kw) -> dict:
    """A flow bundle of a synthetic movie (estimator run), with ``truth`` attached."""
    from . import data
    from .config import Config
    cfg = Config() if cfg is None else cfg
    f = build(kind, **kw)
    B = data.make_bundle(f, cfg, log=None)
    B['truth'] = f['truth']
    return B


# ----------------------------------------------------------------------------- one-dimensional scenario atlas (notebook 20 §9d)
SCENARIOS = {
    'uniform':        'decay only:\nsame rate everywhere',
    'fast_peak':      'decay only:\nfastest at the peak',
    'fast_flanks':    'decay only:\nfastest in the flanks',
    'gradient':       'decay only:\nfaster towards the tail',
    'transport':      'transport into 85 µm,\nno decay',
    'transport_decay': 'transport into 85 µm\n+ uniform decay',
    'transport_uptake': 'slow transport into 85 µm\n+ strong uptake there',
    'diffusion':      'spreading (diffusion)\n+ uniform decay',
}


def scenario_1d(kind: str, T_s: float = 40.0, dt: float = 0.525, x0: float = 75.0, sigma: float = 15.0, lam0: float = 0.04,
                x_sink: float = 85.0, v0: float = 0.6, D: float = 6.0) -> dict:
    """One decay phase along A-P, starting from a bump that is brightest at ``x0`` (µm from the nose):

        dS/dt = − d(u S)/dx − λ(x) S + D d²S/dx²

    with a different choice of the velocity u(x) (µm/s, + = to the tail), the loss rate λ(x) (1/s) and the diffusion
    D (µm²/s) per scenario (``SCENARIOS``). Mass-conserving upwind scheme. Returns dict(S (T, W), x (µm), t (s),
    u (W), lam (W), kind, label)."""
    x = (np.arange(166) - 33.3) * PX_UM
    dx = PX_UM
    S = np.exp(-0.5 * ((x - x0) / sigma) ** 2)
    u, lam, Dk = np.zeros(x.size), np.full(x.size, lam0), 0.0
    bump = lambda c, w: np.exp(-0.5 * ((x - c) / w) ** 2)          # noqa: E731
    if kind == 'uniform':
        pass
    elif kind == 'fast_peak':
        lam = lam0 * (0.6 + 0.9 * bump(x0, 16))
    elif kind == 'fast_flanks':
        lam = lam0 * (1.5 - 0.9 * bump(x0, 16))
    elif kind == 'gradient':
        lam = lam0 * (0.4 + 1.6 / (1 + np.exp(-(x - x0) / 12)))
    elif kind in ('transport', 'transport_decay', 'transport_uptake'):
        # with uptake at the sink the transport is slower and the uptake strong, so the two nearly cancel in the shape
        u = -(0.25 if kind == 'transport_uptake' else v0) * np.tanh((x - x_sink) / 20.0)
        lam = {'transport': np.zeros(x.size), 'transport_decay': lam,
               'transport_uptake': lam0 * (0.5 + 1.4 * bump(x_sink, 16))}[kind]
    elif kind == 'diffusion':
        Dk = D
    else:
        raise ValueError(f'kind {kind!r}: one of {list(SCENARIOS)}')
    h = min(0.2 * dx / max(np.abs(u).max(), 1e-9), 0.2 * dx * dx / max(Dk, 1e-9), 0.05)
    n_out = int(round(T_s / dt)) + 1
    out = np.empty((n_out, x.size))
    uf = 0.5 * (u[1:] + u[:-1])                                        # velocity on the faces
    t, k = 0.0, 0
    while k < n_out:
        if t >= k * dt - 1e-9:
            out[k] = S
            k += 1
        flux = np.where(uf > 0, uf * S[:-1], uf * S[1:]) - Dk * (S[1:] - S[:-1]) / dx
        dS = np.zeros(x.size)
        dS[:-1] -= flux / dx
        dS[1:] += flux / dx
        S = S + h * (dS - lam * S)
        t += h
    return dict(S=out, x=x, t=np.arange(n_out) * dt, u=u, lam=lam, kind=kind, label=SCENARIOS[kind], x0=x0, x_sink=x_sink)
