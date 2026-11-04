"""Synthetic 2-D fields with known motion for tests/test_flow.py and the method-validation section of the notebook.

``build(kind, ...)`` returns (S (T,H,W) float32 with NaN outside a worm-like support and in a few holes / bad frames,
truth dict). Kinds: translate (Gaussian blob at constant sub-pixel speed with Poisson direction switches),
separable_rise (c(t)·φ(x), no motion), widen (blob σ grows, centre fixed), translate_rise (translation × rising
amplitude), noise (support with iid noise), events (anterior-ward motion for 15 s after each synthetic onset, with
a behaviour table whose state is 'reverse' during the motion windows)."""
from __future__ import annotations

import numpy as np
import pandas as pd

H, W, DT, PX_UM = 66, 166, 0.533, 1.08
NOSE_X = 33


def support(h: int = H, w: int = W, seed: int = 0, holes: int = 6) -> np.ndarray:
    """Elliptical worm-like support (~45 % of pixels) with a few NaN holes."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2, (NOSE_X + w) / 2
    m = ((yy - cy) / (0.42 * h)) ** 2 + ((xx - cx) / ((w - NOSE_X) / 2 + 6)) ** 2 <= 1
    m &= xx >= NOSE_X
    for _ in range(holes):
        y0, x0 = rng.integers(10, h - 10), rng.integers(NOSE_X + 10, w - 10)
        m[y0 - 2:y0 + 3, x0 - 2:x0 + 3] = False
    return m


def blob(yc: float, xc: float, sy: float, sx: float, h: int = H, w: int = W) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return np.exp(-0.5 * (((yy - yc) / sy) ** 2 + ((xx - xc) / sx) ** 2)).astype(np.float32)


def build(kind: str = 'translate', T: int = 300, dt: float = DT, noise: float = 0.14, v_px: float = 0.5,
          direction: float | None = None, switch_rate_s: float = 60.0, amp: float = 3.0, sigma_yx=(6.0, 12.0),
          bad_frac: float = 0.05, seed: int = 0, h: int = H, w: int = W, rise_tau_s: float = 8.0) -> tuple:
    rng = np.random.default_rng(seed)
    m = support(h, w, seed)
    S = np.zeros((T, h, w), np.float32)
    t = np.arange(T) * dt
    truth = dict(kind=kind, dt=dt, support=m, v_px=v_px, noise=noise, T=T)
    y0, x0 = h / 2, (NOSE_X + w) / 2
    sy, sx = sigma_yx
    if kind in ('translate', 'translate_rise', 'events'):
        # direction per frame: fixed, or Poisson switches between the four cardinal + two diagonal headings
        if direction is not None:
            th = np.full(T, float(direction))
        else:
            th = np.zeros(T)
            cur = rng.uniform(0, 2 * np.pi)
            for i in range(T):
                if rng.random() < dt / switch_rate_s:
                    cur = rng.uniform(0, 2 * np.pi)
                th[i] = cur
        if kind == 'events':
            # motion only inside [on, on + 8 s): even events anterior (−x), odd events posterior (back to the centre);
            # still otherwise, so the blob oscillates around the centre
            period, dur = int(30 / dt), int(8 / dt)
            ons = np.arange(int(15 / dt), T - dur - 5, period)
            moving = np.zeros(T, bool)
            th = np.zeros(T)
            for j, o in enumerate(ons):
                moving[o:o + dur] = True
                th[o:o + dur] = np.pi if j % 2 == 0 else 0.0
            vel = np.where(moving, v_px, 0.0)
            truth['onsets'], truth['moving'] = ons, moving
            truth['onsets_ant'], truth['onsets_post'] = ons[::2], ons[1::2]
            state = np.where(moving, -1.0, 1.0)
            truth['D'] = pd.DataFrame({'t': t, 'state': state, 'vel_lp': np.where(moving, -0.05, 0.05)})
        else:
            vel = np.full(T, v_px)
        vx, vy = vel * np.cos(th), vel * np.sin(th)
        xs, ys = x0 + np.cumsum(np.r_[0, vx[:-1]]), y0 + np.cumsum(np.r_[0, vy[:-1]])
        # reflect inside the support box so the blob never leaves it
        lo_x, hi_x = NOSE_X + 25, w - 25
        lo_y, hi_y = 14, h - 14
        for i in range(1, T):
            if not (lo_x <= xs[i] <= hi_x):
                vx[i:] *= -1
                xs[i:] = xs[i - 1] + np.cumsum(vx[i - 1:T - 1])
            if not (lo_y <= ys[i] <= hi_y):
                vy[i:] *= -1
                ys[i:] = ys[i - 1] + np.cumsum(vy[i - 1:T - 1])
        c = amp * (1 + 0.8 * (t / t[-1])) if kind == 'translate_rise' else np.full(T, amp)
        for i in range(T):
            S[i] = c[i] * blob(ys[i], xs[i], sy, sx, h, w)
        truth.update(x=xs, y=ys, vx=vx, vy=vy, amp=c)
    elif kind == 'separable_rise':
        phi = blob(y0, x0 - 20, sy, sx, h, w) + 0.7 * blob(y0 + 8, x0 + 30, sy * 0.8, sx * 0.6, h, w)
        c = amp * (0.3 + 0.7 * (1 - np.exp(-t / rise_tau_s)))
        S[:] = c[:, None, None] * phi[None]
        truth.update(level=c, phi=phi)
    elif kind == 'widen':
        s = sx * (1 + 0.6 * t / t[-1])
        for i in range(T):
            S[i] = amp * blob(y0, x0, sy * s[i] / sx, s[i], h, w)
        truth.update(sigma_x=s)
    elif kind == 'noise':
        pass
    else:
        raise ValueError(kind)
    S += rng.normal(0, noise, S.shape).astype(np.float32)
    S[:, ~m] = np.nan
    bad = rng.random(T) < bad_frac
    bad[:5] = False
    S[bad] = np.nan
    truth['bad'] = bad
    truth['frame_ok'] = ~bad
    return S, truth
