"""Projections of the field: A-P × time kymographs, per-frame series, event-triggered averages, tracers.

All functions take the flow bundle ``B`` (``data``); ``which`` selects the centred ('u', default) or the past-only
('uc') field. Velocities are µm/s, positions µm (A-P from the nose, posterior positive), divergence 1/s.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import ndimage

from .config import PX_UM, Config


def _nanmean(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def ap_kymo(F: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(T, W): mean over the D-V axis inside ``mask``."""
    return _nanmean(np.where(mask[None], F, np.nan), 1)


def dv_kymo(F: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(T, H): mean over the A-P axis inside ``mask``."""
    return _nanmean(np.where(mask[None], F, np.nan), 2)


def strips(mask: np.ndarray, n: int = 3) -> list:
    """``n`` D-V bands of the mask (equal numbers of rows), top to bottom."""
    rows = np.flatnonzero(mask.any(1))
    out = []
    for r in np.array_split(rows, n):
        m = np.zeros_like(mask)
        m[r] = mask[r]
        out.append(m)
    return out


def divergence(u_x: np.ndarray, u_y: np.ndarray) -> np.ndarray:
    """∂u_x/∂x + ∂u_y/∂y (1/s) of a (T, H, W) field; NaN where a neighbour is missing."""
    return ((np.gradient(u_x, axis=2) + np.gradient(u_y, axis=1)) / PX_UM).astype(np.float32)


def kymos(B: dict, cfg: Config | None = None, which: str = 'u') -> dict:
    """A-P × time kymographs: S (signal), ux, uy, div, act (fraction of the D-V extent with an estimate), per-strip
    ux / S (n, T, W), and the D-V × time kymograph of u_y (uy_dv)."""
    cfg = Config() if cfg is None else cfg
    U, m = B[which], B['mask']
    ux, uy = U['u_x'], U['u_y']
    st = strips(m, cfg.eta.strips)
    with np.errstate(invalid='ignore'):
        act = np.where(m[None], np.isfinite(ux), False).sum(1) / np.maximum(m.sum(0), 1)[None]
    S = ap_kymo(B['X'], m)
    S[~B['ok']] = np.nan
    return dict(S=S, ux=ap_kymo(ux, m), uy=ap_kymo(uy, m), div=ap_kymo(divergence(ux, uy), m), act=act.astype(np.float32),
                ux_strip=np.stack([ap_kymo(ux, s) for s in st]), S_strip=np.stack([ap_kymo(B['X'], s) for s in st]),
                uy_dv=dv_kymo(uy, m), x=B['x_um'], y=B['y_um'], t=B['t'], which=which)


def series(B: dict, K: dict | None = None, which: str = 'u', active_speed: float = 0.15) -> pd.DataFrame:
    """Per-frame summaries: median / 90th-percentile speed, fraction of the mask moving faster than ``active_speed``,
    net u_x / u_y, the signal-weighted A-P centroid (µm), and ``out_ap`` = mean u_x · sign(x − centroid): > 0 when
    the field points away from the centroid along A-P (spreading), < 0 when it points into it (contracting)."""
    U, m = B[which], B['mask']
    ux, uy = U['u_x'][:, m], U['u_y'][:, m]
    sp = np.hypot(ux, uy)
    X = B['X'][:, m]
    xpix = np.broadcast_to(B['x_um'][None, :], m.shape)[m]
    w = np.clip(np.nan_to_num(X) - B['s_lo'], 0, None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        xc = (w * xpix[None]).sum(1) / np.maximum(w.sum(1), 1e-12)
        sgn = np.sign(xpix[None] - xc[:, None])
        out = pd.DataFrame({'t': B['t'], 'speed_q50': np.nanmedian(sp, 1), 'speed_q90': np.nanpercentile(sp, 90, axis=1),
                            'frac_active': (np.nan_to_num(sp) > active_speed).mean(1), 'net_ux': np.nanmean(ux, 1),
                            'net_uy': np.nanmean(uy, 1), 'out_ap': np.nanmean(ux * sgn, 1), 'xc_um': xc,
                            'signal': np.nanmean(X, 1)})
    out.loc[~B['ok'], out.columns.drop('t')] = np.nan
    return out


# ----------------------------------------------------------------------------- event-triggered averages
def lags(dt: float, win_s) -> np.ndarray:
    return np.arange(int(np.floor(win_s[0] / dt)), int(np.ceil(win_s[1] / dt)) + 1)


def gather(A: np.ndarray, ons, L: np.ndarray) -> np.ndarray:
    """(n_events, len(L), ...) of A (T, ...) around each onset; NaN beyond the ends."""
    A = np.asarray(A, float)
    idx = np.asarray(ons, int)[:, None] + L[None]
    bad = (idx < 0) | (idx >= A.shape[0])
    out = A[np.clip(idx, 0, A.shape[0] - 1)]
    out[bad] = np.nan
    return out


def eta(A: np.ndarray, ons, dt: float, win_s=(-15, 45), base_s=None, n_shift: int = 0, min_shift_s: float = 60.0,
        valid=None, seed: int = 0) -> dict:
    """Event-triggered mean of A (T,) or (T, W) with a circular-shift null.

    ``base_s``: per-event baseline (mean over that lag window) removed first. ``valid``: (T,) frames the shifted
    onsets may land on (e.g. the post-encounter window). Returns dict(t (s), mean, sem, n, ev (per event),
    null_lo, null_hi (2.5 / 97.5 % of the shifted means; None if n_shift = 0))."""
    L = lags(dt, win_s)
    ons = np.asarray(ons, int)

    def trig(o):
        g = gather(A, o, L)
        if base_s is not None:
            b = (L * dt >= base_s[0]) & (L * dt <= base_s[1])
            g = g - _nanmean(g[:, b], 1)[:, None]
        return g
    g = trig(ons)
    n = np.isfinite(g).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean, sem = np.nanmean(g, 0), np.nanstd(g, 0) / np.sqrt(np.maximum(n, 1))
    out = dict(t=L * dt, mean=mean, sem=sem, n=int(len(ons)), ev=g, null_lo=None, null_hi=None)
    if n_shift > 0 and len(ons):
        rng = np.random.default_rng(seed)
        T = A.shape[0]
        ok = np.flatnonzero(np.ones(T, bool) if valid is None else np.asarray(valid, bool))
        lo, span = ok[0], ok[-1] - ok[0] + 1
        mn = int(round(min_shift_s / dt))
        null = np.empty((n_shift,) + mean.shape, np.float32)
        for i in range(n_shift):
            s = rng.integers(mn, max(mn + 1, span - mn))
            null[i] = _nanmean(trig(lo + (ons - lo + s) % span), 0)
        out['null_lo'], out['null_hi'] = np.nanpercentile(null, 2.5, axis=0), np.nanpercentile(null, 97.5, axis=0)
    return out


def eta_norm(A: np.ndarray, f0, f1, n: int = 40) -> dict:
    """Time-normalised events: A (T,) or (T, W) between f0 and f1 of each event resampled to ``n`` samples of
    progress 0 → 1, so short and long events overlay. Returns dict(p, ev (E, n, ...), mean)."""
    A = np.asarray(A, float)
    p = np.linspace(0, 1, n)
    ev = []
    for a, b in zip(np.asarray(f0, int), np.asarray(f1, int)):
        if b - a < 2:
            continue
        seg = A[a:b + 1]
        q = p * (seg.shape[0] - 1)
        i = np.clip(np.floor(q).astype(int), 0, seg.shape[0] - 2)
        w = (q - i).reshape((-1,) + (1,) * (seg.ndim - 1))
        ev.append(seg[i] * (1 - w) + seg[i + 1] * w)
    ev = np.asarray(ev) if ev else np.empty((0, n) + A.shape[1:])
    return dict(p=p, ev=ev, mean=_nanmean(ev, 0) if len(ev) else np.full((n,) + A.shape[1:], np.nan))


def event_fields(B: dict, ons, lags_s, which: str = 'u', half_s: float = 1.5) -> dict:
    """Mean 2-D fields at each lag (± ``half_s``) after the onsets: dict(lags_s, S, u_x, u_y (n_lag, H, W), n)."""
    dt, T = B['dt'], B['T']
    h = max(0, int(round(half_s / dt)))
    U = B[which]
    out = dict(lags_s=np.asarray(lags_s, float), S=[], u_x=[], u_y=[], n=len(ons))
    for lg in lags_s:
        fr = np.concatenate([np.arange(o + int(round(lg / dt)) - h, o + int(round(lg / dt)) + h + 1) for o in ons]) if len(ons) else np.array([], int)
        fr = fr[(fr >= 0) & (fr < T)]
        fr = fr[B['ok'][fr]]
        for k, src in (('S', B['X']), ('u_x', U['u_x']), ('u_y', U['u_y'])):
            out[k].append(_nanmean(src[fr], 0) if fr.size else np.full(B['mask'].shape, np.nan))
    for k in ('S', 'u_x', 'u_y'):
        out[k] = np.asarray(out[k], np.float32)
    return out


# ----------------------------------------------------------------------------- behaviour / geometry summaries
def ap_thirds(mask: np.ndarray) -> dict:
    cols = np.flatnonzero(mask.any(0))
    out = {}
    for name, c in zip(('anterior', 'middle', 'posterior'), np.array_split(cols, 3)):
        m = np.zeros_like(mask)
        m[:, c] = mask[:, c]
        out[name] = m
    return out


def speed_by_state(B: dict, which: str = 'u') -> pd.DataFrame:
    """Median speed and active fraction per behaviour state (forward / pause / reverse) and A-P third."""
    D = B['D']
    if 'state' not in D:
        return pd.DataFrame()
    st = D['state'].to_numpy(float)
    sp = np.hypot(B[which]['u_x'], B[which]['u_y'])
    post = np.asarray(B['t']) >= 0 if B.get('enc') is not None else np.ones(B['T'], bool)
    rows = []
    for sname, sv in (('forward', 1), ('pause', 0), ('reverse', -1)):
        fr = np.flatnonzero((st == sv) & B['ok'] & post)
        for rname, m in {'all': B['mask'], **ap_thirds(B['mask'])}.items():
            v = sp[fr][:, m] if fr.size else np.array([np.nan])
            n = max(fr.size * int(m.sum()), 1)
            rows.append(dict(state=sname, region=rname, n_frames=fr.size, speed_q50=float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan,
                             frac_est=float(np.isfinite(v).sum() / n), net_ux=float(_nanmean(B[which]['u_x'][fr][:, m], None)) if fr.size else np.nan))
    return pd.DataFrame(rows)


def direction_hist(B: dict, frames=None, which: str = 'u', bins: int = 24, min_speed: float = 0.05) -> tuple:
    """Speed-weighted histogram of flow direction (0 = posterior, +90° = image-down). Returns (bin centres rad, density)."""
    ux, uy = B[which]['u_x'], B[which]['u_y']
    if frames is not None:
        ux, uy = ux[frames], uy[frames]
    m = np.isfinite(ux) & (np.hypot(ux, uy) > min_speed)
    th, w = np.arctan2(uy[m], ux[m]), np.hypot(ux[m], uy[m])
    h, e = np.histogram(th, bins=bins, range=(-np.pi, np.pi), weights=w)
    return 0.5 * (e[1:] + e[:-1]), h / max(h.sum(), 1e-12)


def extent(B: dict, ons, cfg: Config | None = None, which: str = 'u') -> dict:
    """A-P extent (µm) of the moving region against time from the onsets: number of columns whose D-V-median speed
    exceeds ``eta.active_speed``, × the pixel size; per event and mean."""
    cfg = Config() if cfg is None else cfg
    sp = np.hypot(B[which]['u_x'], B[which]['u_y'])
    col = _nanmean(np.where(B['mask'][None], sp, np.nan), 1)
    ext = (np.nan_to_num(col) > cfg.eta.active_speed).sum(1) * PX_UM
    ext = np.where(B['ok'], ext, np.nan)
    return eta(ext, ons, B['dt'], cfg.eta.win_s)


def tracers(B: dict, f0: int, n_frames: int, step_px: int = 6, which: str = 'u') -> np.ndarray:
    """Passive tracers seeded on a grid at frame f0 and advected through the field (midpoint rule; no estimate = no
    motion). Returns (n_frames + 1, n_tracers, 2) positions in px (x, y). They show where the *apparent* flow would
    carry material, not that material moved."""
    m = B['mask']
    ys, xs = np.mgrid[step_px // 2:m.shape[0]:step_px, step_px // 2:m.shape[1]:step_px]
    keep = m[ys, xs]
    p = np.stack([xs[keep], ys[keep]], 1).astype(float)
    f = B['dt'] / PX_UM
    U = B[which]

    def vel(i, q):
        i = int(np.clip(i, 0, B['T'] - 1))
        c = [q[:, 1], q[:, 0]]
        vx = ndimage.map_coordinates(np.nan_to_num(U['u_x'][i]), c, order=1, mode='nearest')
        vy = ndimage.map_coordinates(np.nan_to_num(U['u_y'][i]), c, order=1, mode='nearest')
        return np.stack([vx, vy], 1) * f
    out = [p.copy()]
    for k in range(n_frames):
        mid = p + 0.5 * vel(f0 + k, p)
        p = p + vel(f0 + k, mid)
        out.append(p.copy())
    return np.asarray(out)
