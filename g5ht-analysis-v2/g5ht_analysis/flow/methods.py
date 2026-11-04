"""Flow-method bench: four estimators of the apparent motion of the z-projected g5HT pattern, one interface, one
scoreboard (worm001).

What is estimated (user decisions, 2026-10-27): the motion of the *signal*, i.e. of the pixels in the red part of
the display colour scale. Every estimator is weighted by a soft, feathered **signal gate** (0 in the blue "no signal"
range, 1 in the red range, a smooth ramp between the GATE_FRAC fractions of the display range [1st, 99.7th
percentile]), so changes in the blue background never drive the flow while the red / blue boundary — where a release
spreads or decays — is estimated. Fields are stored in two forms: the *centred* window estimate (used for the fit
score) and the *causal* (past-only window) estimate, which is what the movies and figures draw so that the arrows
never move before the change they describe (they lag it by the mean lag of the past-only window, ≈ 2–3 s).

Estimators (``METHODS``): ``stlk_bc`` multi-frame Lucas–Kanade / spatiotemporal structure tensor (one least-squares
fit of I_t + u·∇I = 0 per voxel over a 6-frame × 5-px Gaussian window; full flow where both tensor eigenvalues exceed
the noise level, normal flow where only one does; no warping: displacements are sub-pixel per frame), ``tvl1_gated``
(the pipeline's TV-L1 on gated raw frames, k = 8 / W = 4, 10-s vector mean), ``farneback`` (polynomial expansion on
the same gated frames) and ``kymo1d`` (A-P velocity from the local orientation of the dorsal / mid / ventral A-P
kymographs). Dropped after the first bench (worm001, 2026-10-27): the brightness-change models (no transport beyond
in-place release / decay), Horn–Schunck (slow, no gain), ensemble PIV, the raw front velocity and the object tracker.

Scores: warp-fit R² (the centred field at the pair's midpoint warps S_t to S_{t+k}; judged against the same number
for a noise sequence and for the RFP channel), the causal forecast (persistence test), stability, coverage, speed.

Interface: ``estimate(key, inp, jobs, log) -> dict(u_x, u_y (T,H,W) µm/s volume-aligned, conf (T,H,W) in [0,1],
cls (T,H,W) int8 0 none / 1 normal / 2 full, causal {u_x, u_y, cls, horizon, lag_s}, kind, params, seconds, extra)``;
``inp`` from ``bench_input`` (prep_frames with normalise=False: ``X`` = σ_xy-smoothed physical frames, NaN outside the
support, plus the gate). Conventions as in flow.py: x = A-P (anterior left, u_x > 0 posterior-ward), y down the
image, 1.08 µm px, u in µm/s.
"""

from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage

from . import flow as fl

PX_UM = fl.PX_UM
BENCH_WORM = 'worm001'
SCORE_LAGS = (8, 16)                  # lags of the warp-prediction score (forecast k = 8 → 4.2 s ahead is primary)
BLOCK_S = 60.0                        # block length of the bootstrap CI
N_BOOT = 400
NULL_FRAMES, NULL_BASES = 160, 2      # noise-sequence null (as flow.noise_sequence)
GRAD_MULT = 2.0                       # structure-tensor eigenvalue threshold = (GRAD_MULT × noise gradient)²
GATE_FRAC = (0.35, 0.55)              # signal gate ramp, as fractions of the display range [p1, p99.7] (blue → red)
GATE_FEATHER_PX = 3.0                 # Gaussian feather of the gate (px): the gate edge must not be a sharp gradient
DISPLAY_PCT = (1.0, 99.7)             # display range percentiles (as flow_movies.auto_limits)
MIN_FRAC_W = 0.3                      # minimum weighted-window coverage for a moment to count

# --------------------------------------------------------------------------- method registry
# key -> dict(label, target, fn, params, rfp (run on the RFP channel too), null (run on the noise sequence))
METHODS: dict = {}


def _register(key, label, target, params=None, rfp=True, null=True, kind='full'):
    def deco(fn):
        METHODS[key] = dict(key=key, label=label, target=target, fn=fn, params=dict(params or {}), rfp=rfp, null=null,
                            kind=kind)
        return fn
    return deco


# --------------------------------------------------------------------------- input
def bench_input(fields: dict, signal: str = 'dRR0', sigma_xy: float = fl.SIGMA_XY) -> dict:
    """Physical (un-normalised) smoothed frames of one signal plus everything the estimators and scores need."""
    S = fields['S'][signal]
    support = fl.support_mask(S, fields['valid_n'])
    p = fl.prep_frames(S, support, fields['dt'], fields['frame_ok'], sigma_xy=sigma_xy, normalise=False)
    X = np.where(support[None] & np.isfinite(p['Ss']), p['Ss'], np.nan).astype(np.float32)
    inp = dict(name=fields['name'], signal=signal, X=X, Xs=p['Sp'], support=support, mask=fl.erode(support),
               ok=np.asarray(p['ok_frame'], bool), dt=float(fields['dt']), noise=float(p['noise']), T=X.shape[0],
               H=X.shape[1], W=X.shape[2], D=fields['D'], t=fields['t'], enc=fields['enc'], sigma_xy=float(sigma_xy),
               prep=dict(mu=p['mu'], sd=p['sd'], scale=p['scale'], floor=p['floor']))
    add_gate(inp)
    return inp


def display_range(X: np.ndarray, mask: np.ndarray, ok: np.ndarray, pct=DISPLAY_PCT) -> tuple:
    v = X[ok][:, mask]
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, pct[0])), float(np.percentile(v, pct[1]))) if v.size else (0.0, 1.0)


def signal_gate(X: np.ndarray, support: np.ndarray, lo: float, hi: float, frac=GATE_FRAC, feather_px: float = GATE_FEATHER_PX) -> np.ndarray:
    """(T,H,W) weights in [0, 1]: 0 at and below lo + frac[0]·(hi − lo) (the blue "no signal" range of the display
    colour scale), 1 at and above lo + frac[1]·(hi − lo) (red), a smooth ramp between, Gaussian-feathered over
    ``feather_px`` so the gate edge never acts as a gradient; 0 outside the support."""
    g0, g1 = lo + frac[0] * (hi - lo), lo + frac[1] * (hi - lo)
    z = np.clip((np.nan_to_num(X, nan=g0) - g0) / max(g1 - g0, 1e-9), 0, 1).astype(np.float32)
    z = z * z * (3 - 2 * z)                                            # smoothstep
    z[:, ~support] = 0
    if feather_px > 0:
        z = ndimage.gaussian_filter(z, (0, feather_px, feather_px))
        z[:, ~support] = 0
    return z.astype(np.float32)


def add_gate(inp: dict, frac=GATE_FRAC, feather_px: float = GATE_FEATHER_PX) -> dict:
    """Attach the display range and the signal gate to a bench input."""
    lo, hi = display_range(inp['X'], inp['mask'], inp['ok'])
    inp['s_lo'], inp['s_hi'] = lo, hi
    inp['gate_levels'] = (lo + frac[0] * (hi - lo), lo + frac[1] * (hi - lo))
    inp['gate'] = signal_gate(inp['X'], inp['support'], lo, hi, frac, feather_px)
    return inp

def noise_input(inp: dict, n_frames: int = NULL_FRAMES, n_base: int = NULL_BASES, seed: int = 0) -> dict:
    """The noise-sequence null as an input: ``n_base`` data frames each followed by ``n_frames`` of AR(1) noise with
    the data's spatial (σ_xy) and temporal correlation, concatenated. ρ = lag-1 autocorrelation of the high-passed
    residual (signal minus its 15-frame running mean; the lag-1 / lag-2 difference ratio used by flow.noise_sequence
    is inflated by real change and saturates at 0.95, which turns the null into a slowly deforming random pattern that
    every estimator "predicts"); per-frame SD σ from the lag-1 difference SD d₁ = σ √(2 (1 − ρ))."""
    X, support, ok = inp['X'], inp['support'], inp['ok']
    rng = np.random.default_rng(seed)
    d1 = fl.noise_floor(X, support, 1) * np.sqrt(2)           # SD of the lag-1 difference
    v = np.where(np.isfinite(X[:, support]), X[:, support], 0.0)[ok]
    res = v - ndimage.uniform_filter1d(v, 15, axis=0, mode='nearest')
    rho = float(np.clip(np.mean(res[1:] * res[:-1]) / max(np.mean(res * res), 1e-12), 0.0, 0.9))
    sigma = float(d1 / np.sqrt(2.0 * (1.0 - rho))) if np.isfinite(d1) else 0.0
    ts = np.flatnonzero(ok)
    bases = ts[np.linspace(0, ts.size - 1, n_base + 2)[1:-1].round().astype(int)]

    def draw():
        e = rng.normal(0, 1, X.shape[1:]).astype(np.float32)
        if inp['sigma_xy'] > 0:
            e = ndimage.gaussian_filter(e, inp['sigma_xy'])
        return e / max(float(e[support].std()), 1e-12)
    out = np.empty((n_frames * len(bases),) + X.shape[1:], np.float32)
    i = 0
    for b in bases:
        e = draw()
        for j in range(n_frames):
            if j:
                e = rho * e + np.sqrt(1 - rho ** 2) * draw()
            out[i] = X[b] + sigma * e
            i += 1
    out[:, ~support] = np.nan
    okn = np.ones(out.shape[0], bool)
    d = dict(inp)
    d.update(X=out, Xs=(out - np.nanmedian(out)) / max(float(np.nanstd(out)), 1e-6), ok=okn, T=out.shape[0],
             rho=rho, sigma=sigma, bases=bases, name=inp['name'] + '_noise', D=None)
    d['Xs'] = np.where(np.isfinite(d['Xs']), d['Xs'], 0.0).astype(np.float32)
    add_gate(d)
    return d


# --------------------------------------------------------------------------- shared numerics
def wsmooth(A: np.ndarray, w: np.ndarray, sigma, min_w: float = MIN_FRAC_W, fill=np.nan) -> np.ndarray:
    """Weight-normalised Gaussian smoothing: G(A·w) / G(w); ``fill`` where the smoothed weight is below ``min_w``
    (so the support edge is never a gradient and bad frames carry no information)."""
    num = ndimage.gaussian_filter(np.where(w > 0, A, 0).astype(np.float32) * w, sigma, mode='nearest', truncate=3.0)
    den = ndimage.gaussian_filter(w.astype(np.float32), sigma, mode='nearest', truncate=3.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.where(den >= min_w, num / np.maximum(den, 1e-12), fill)
    return out.astype(np.float32)


def derivatives(inp: dict, sigma_d: float = 1.5, causal: bool = False) -> dict:
    """Gaussian-smoothed stack (σ_d in frames and px, weight-normalised over support × ok frames) and its central
    derivatives: I, It (per frame), Iy, Ix (per px), the voxel weight w (support & ok frames) and the smoothed
    weight coverage. ``causal``: past-only temporal smoothing and a backward difference for It, so the derivatives
    at frame t use frames ≤ t only (look-ahead 0)."""
    X, support, ok = inp['X'], inp['support'], inp['ok']
    w = (support[None] & ok[:, None, None] & np.isfinite(X)).astype(np.float32)
    if causal:
        num = tfilter(ndimage.gaussian_filter(np.where(w > 0, X, 0).astype(np.float32) * w, (0, sigma_d, sigma_d), mode='nearest', truncate=3.0), sigma_d, True)
        den = tfilter(ndimage.gaussian_filter(w, (0, sigma_d, sigma_d), mode='nearest', truncate=3.0), sigma_d, True)
        with np.errstate(invalid='ignore', divide='ignore'):
            F = np.where(den >= 0.2, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)
        cov = den
        It = np.zeros_like(F)
        It[1:] = F[1:] - F[:-1]
    else:
        F = wsmooth(X, w, (sigma_d, sigma_d, sigma_d), min_w=0.2, fill=0.0)
        cov = ndimage.gaussian_filter(w, (sigma_d, sigma_d, sigma_d), mode='nearest', truncate=3.0)
        It = np.gradient(F, axis=0).astype(np.float32)
    Iy = np.gradient(F, axis=1).astype(np.float32)
    Ix = np.gradient(F, axis=2).astype(np.float32)
    return dict(I=F, It=It, Iy=Iy, Ix=Ix, w=w, cov=cov.astype(np.float32), sigma_d=float(sigma_d), causal=bool(causal))


def noise_derivative_rms(inp: dict, sigma_d: float = 1.5, n: int = 24, seed: int = 0) -> dict:
    """RMS of the spatial (per px) and temporal (per frame) derivatives that pure noise produces through the same
    smoothing: white noise → Gaussian σ_xy (as the data were smoothed) → scaled to the measured noise SD →
    derivative pipeline. Temporal correlation of the real noise is ignored (conservative for It)."""
    rng = np.random.default_rng(seed)
    H, W = inp['H'], inp['W']
    e = rng.normal(0, 1, (n, H, W)).astype(np.float32)
    if inp['sigma_xy'] > 0:
        e = ndimage.gaussian_filter(e, (0, inp['sigma_xy'], inp['sigma_xy']))
    e *= inp['noise'] / max(float(e.std()), 1e-12)
    F = ndimage.gaussian_filter(e, (sigma_d, sigma_d, sigma_d), mode='nearest', truncate=3.0)
    gx = np.gradient(F, axis=2)[4:-4]
    gt = np.gradient(F, axis=0)[4:-4]
    return dict(gx=float(np.sqrt(np.mean(gx ** 2))), gt=float(np.sqrt(np.mean(gt ** 2))))


def tfilter(A: np.ndarray, sigma_t: float, causal: bool = False) -> np.ndarray:
    """Gaussian smoothing along axis 0: centred, or *causal* (a half-Gaussian over the past: out[i] uses A[≤ i])."""
    if sigma_t <= 0:
        return np.asarray(A, np.float32)
    if not causal:
        return ndimage.gaussian_filter1d(A, sigma_t, axis=0, mode='nearest', truncate=3.0)
    L = int(3 * sigma_t) + 1
    w = np.exp(-0.5 * (np.arange(L) / sigma_t) ** 2).astype(np.float32)
    w /= w.sum()
    return ndimage.convolve1d(A, w, axis=0, mode='nearest', origin=-(L // 2))


def wfilter(A: np.ndarray, sigma_w, causal: bool = False) -> np.ndarray:
    """The (σ_t, σ_xy, σ_xy) moment window: spatial Gaussian then the centred or causal temporal Gaussian."""
    st_, sy, sx = sigma_w
    B = ndimage.gaussian_filter(np.asarray(A, np.float32), (0, sy, sx), mode='nearest', truncate=3.0)
    return tfilter(B, st_, causal).astype(np.float32)


def causal_mean(A: np.ndarray, n: int) -> np.ndarray:
    """Uniform mean over the past n samples along axis 0 (out[i] uses A[i − n + 1 … i])."""
    return ndimage.uniform_filter1d(np.asarray(A, np.float32), int(n), axis=0, mode='nearest', origin=(int(n) - 1) // 2)


def moments(der: dict, regs: list, sigma_w, causal: bool = False, gate=None) -> dict:
    """Window-weighted normal-equation moments of the regressors (lists of (T,H,W) arrays) against −It:
    M[i,j] = ⟨r_i r_j⟩, b[i] = −⟨r_i It⟩, Itt = ⟨It²⟩, plus the window coverage. ``causal``: the temporal window
    only looks back (for the forecast score and the displayed field). ``gate``: extra per-voxel weight (the signal
    gate), so the blue background contributes nothing to the fit."""
    w, It = der['w'], der['It']
    if gate is not None:
        w = (w * gate).astype(np.float32)
    n = len(regs)
    T, H, W = It.shape
    den = wfilter(w, sigma_w, causal)
    good = den >= MIN_FRAC_W
    inv = np.where(good, 1.0 / np.maximum(den, 1e-12), 0.0).astype(np.float32)

    def mom(A):
        return (wfilter((A * w).astype(np.float32), sigma_w, causal) * inv).astype(np.float32)
    M = np.zeros((T, H, W, n, n), np.float32)
    b = np.zeros((T, H, W, n), np.float32)
    for i in range(n):
        for j in range(i, n):
            M[..., i, j] = M[..., j, i] = mom(regs[i] * regs[j])
        b[..., i] = -mom(regs[i] * It)
    return dict(M=M, b=b, Itt=mom(It * It), good=good, cov=den.astype(np.float32))


def tensor_class(M: np.ndarray, tau: float) -> tuple:
    """Eigen-decomposition of the 2×2 spatial block of the moments: λ1 ≥ λ2, the dominant eigenvector e1 and the
    class 2 (full flow: λ2 > τ), 1 (normal flow only: λ1 > τ ≥ λ2), 0 (flat)."""
    a, bb, d = M[..., 0, 0], M[..., 0, 1], M[..., 1, 1]
    h = 0.5 * (a + d)
    r = np.sqrt(np.maximum(0.25 * (a - d) ** 2 + bb ** 2, 0))
    l1, l2 = h + r, np.maximum(h - r, 0)
    ex = np.where(np.abs(bb) > 1e-12, bb, np.where(a >= d, 1.0, 0.0))
    ey = np.where(np.abs(bb) > 1e-12, l1 - a, np.where(a >= d, 0.0, 1.0))
    nrm = np.maximum(np.hypot(ex, ey), 1e-12)
    ex, ey = (ex / nrm).astype(np.float32), (ey / nrm).astype(np.float32)
    cls = np.where(l2 > tau, 2, np.where(l1 > tau, 1, 0)).astype(np.int8)
    conf = (l2 / (l2 + tau)).astype(np.float32)
    return l1.astype(np.float32), l2.astype(np.float32), ex, ey, cls, conf


def _solve_local(mo: dict, cls: np.ndarray, ex: np.ndarray, ey: np.ndarray, n_extra: int, lam_rel: float = 1e-3) -> dict:
    """Per-voxel least squares. Class 2: the full n×n solve; class 1: the spatial part reduced to the dominant
    direction e1 (normal flow) with the extra regressors kept; class 0: NaN. Returns sol (…, n) in px/frame units for
    the spatial part and the local residual energy."""
    M, b, Itt = mo['M'], mo['b'], mo['Itt']
    n = 2 + n_extra
    tr = np.einsum('...ii->...', M)
    lam = lam_rel * float(np.nanmean(tr[mo['good']])) if mo['good'].any() else 1e-6
    Mr = M + lam * np.eye(n, dtype=np.float32)
    full = np.linalg.solve(Mr, b[..., None])[..., 0]
    # reduced system: s along e1 plus extras
    E = np.zeros(M.shape[:-2] + (n, n - 1), np.float32)
    E[..., 0, 0], E[..., 1, 0] = ex, ey
    for i in range(n_extra):
        E[..., 2 + i, 1 + i] = 1.0
    Mred = np.einsum('...ij,...jk->...ik', np.swapaxes(E, -1, -2), np.einsum('...ij,...jk->...ik', Mr, E))
    bred = np.einsum('...ji,...j->...i', E, b)
    red = np.linalg.solve(Mred, bred[..., None])[..., 0]
    red_full = np.einsum('...ij,...j->...i', E, red)
    sol = np.where((cls == 2)[..., None], full, np.where((cls == 1)[..., None], red_full, np.nan)).astype(np.float32)
    s0 = np.nan_to_num(sol)
    res = Itt - 2 * np.einsum('...i,...i->...', b, s0) + np.einsum('...i,...ij,...j->...', s0, M, s0)
    with np.errstate(invalid='ignore', divide='ignore'):
        r2 = np.where(Itt > 0, 1 - res / Itt, np.nan).astype(np.float32)
    r2[cls == 0] = np.nan
    return dict(sol=sol, res=res.astype(np.float32), r2=r2)


def _finish(inp, sol_x, sol_y, cls, conf, c=None, r2=None, kind='full', target='apparent', params=None, extra=None,
            t0=None, horizon=0):
    """Common output: px/frame → µm/s, masks to the eroded support, NaN outside."""
    f = PX_UM / inp['dt']
    m = inp['mask'][None] & inp['ok'][:, None, None]
    u_x = np.where(m & (cls > 0), sol_x * f, np.nan).astype(np.float32)
    u_y = np.where(m & (cls > 0), sol_y * f, np.nan).astype(np.float32)
    conf = np.where(m, conf, 0.0).astype(np.float32)
    cls = np.where(m, cls, 0).astype(np.int8)
    out = dict(u_x=u_x, u_y=u_y, conf=conf, cls=cls, c=None if c is None else np.where(m, c / inp['dt'], np.nan).astype(np.float32),
               r2=None if r2 is None else np.where(m, r2, np.nan).astype(np.float32), kind=kind, target=target,
               params=dict(params or {}), extra=dict(extra or {}), seconds=float(time.time() - t0) if t0 else np.nan,
               horizon=int(horizon))
    return out



def causal_horizon(p: dict) -> int:
    """Look-ahead of a fully causal estimate (past-only derivatives and window): 0."""
    return 0


def _stlk_causal(inp: dict, p: dict, tau: float) -> dict:
    """The same local fit with causal derivatives (past-only smoothing, backward difference) and a causal temporal
    window: the field at frame t uses frames ≤ t only (look-ahead 0). This is the displayed field and the one the
    forecast score uses; it lags the change by the mean lag of the half-Gaussian window, σ_t √(2/π) ≈ 0.8 σ_t."""
    der = derivatives(inp, p['sigma_d'], causal=True)
    mo = moments(der, [der['Ix'], der['Iy']], (p['sigma_w_t'], p['sigma_w_xy'], p['sigma_w_xy']), causal=True, gate=inp['gate'])
    l1, l2, ex, ey, cls, conf = tensor_class(mo['M'], tau)
    cls[~mo['good']] = 0
    s_ = _solve_local(mo, cls, ex, ey, 0)
    f = PX_UM / inp['dt']
    m = inp['mask'][None] & inp['ok'][:, None, None]
    return dict(u_x=np.where(m & (cls > 0), s_['sol'][..., 0] * f, np.nan).astype(np.float32),
                u_y=np.where(m & (cls > 0), s_['sol'][..., 1] * f, np.nan).astype(np.float32),
                cls=np.where(m, cls, 0).astype(np.int8), conf=np.where(m, conf, 0).astype(np.float32), horizon=causal_horizon(p),
                lag_s=float(p['sigma_w_t'] * np.sqrt(2 / np.pi) * inp['dt']))

def window_horizon(p: dict) -> int:
    """Frames of look-ahead a window estimate at index i uses: 3 σ of the moment window plus 3 σ of the derivative
    smoothing (gaussian_filter truncates at 3 σ)."""
    return int(np.ceil(3.0 * (p['sigma_w_t'] + p['sigma_d'])))


def causal_mean_flow(ux: np.ndarray, uy: np.ndarray, dt: float, window_s: float, mask: np.ndarray, k: int, w: int) -> dict:
    """Vector mean over the past window_s of pair fields re-indexed to the pair's *last* frame (NaN = missing): the
    causal counterpart of flow.window_mean_flow with look-ahead 0."""
    n = max(3, int(round(window_s / dt)))
    h = int(k - k // 2 + (w - 1) // 2)              # frames the aligned pair field reaches beyond its index
    ux = np.concatenate([np.full((h,) + ux.shape[1:], np.nan, np.float32), ux[:ux.shape[0] - h]]) if h else ux
    uy = np.concatenate([np.full((h,) + uy.shape[1:], np.nan, np.float32), uy[:uy.shape[0] - h]]) if h else uy
    fin = np.isfinite(ux) & np.isfinite(uy) & mask[None]
    den = causal_mean(fin.astype(np.float32), n)
    with np.errstate(invalid='ignore', divide='ignore'):
        cx = causal_mean(np.where(fin, ux, 0), n) / den
        cy = causal_mean(np.where(fin, uy, 0), n) / den
    bad = ~(den >= MIN_FRAC_W)
    cx[bad] = np.nan
    cy[bad] = np.nan
    cls = np.where(np.isfinite(cx) & mask[None], 2, 0).astype(np.int8)
    return dict(u_x=cx.astype(np.float32), u_y=cy.astype(np.float32), cls=cls, horizon=0)


def pair_horizon(k: int, w: int, window_s: float, dt: float) -> int:
    """Look-ahead of a window-mean pair field at index i: the pair (j, j + k) of w-frame means is attributed to j + k//2
    and reaches frame j + k + (w − 1)//2; the centred window mean adds n_w // 2 pairs."""
    n_w = max(3, int(round(window_s / dt)))
    return int(k - k // 2 + (w - 1) // 2 + n_w // 2)


# --------------------------------------------------------------------------- estimators
@_register('stlk_bc', 'multi-frame LK (6-frame × 5-px window, gated)', 'apparent',
           params=dict(sigma_d=1.5, sigma_w_t=6.0, sigma_w_xy=5.0, grad_mult=GRAD_MULT))
def stlk_bc(inp: dict, jobs: int = 1, log=print, **p) -> dict:
    """Spatiotemporal structure tensor / multi-frame Lucas–Kanade: one least-squares fit of I_t + u·∇I = 0 per voxel
    over a Gaussian window (σ_t frames × σ_xy px). Full flow where both tensor eigenvalues exceed the noise level,
    normal flow along the gradient where only one does. No warping: the displacements are sub-pixel per frame, so
    the linearisation is exact."""
    t0 = time.time()
    der = derivatives(inp, p['sigma_d'])
    nz = noise_derivative_rms(inp, p['sigma_d'])
    mo = moments(der, [der['Ix'], der['Iy']], (p['sigma_w_t'], p['sigma_w_xy'], p['sigma_w_xy']), gate=inp['gate'])
    tau = (p['grad_mult'] * nz['gx']) ** 2
    l1, l2, ex, ey, cls, conf = tensor_class(mo['M'], tau)
    cls[~mo['good']] = 0
    s_ = _solve_local(mo, cls, ex, ey, 0)
    out = _finish(inp, s_['sol'][..., 0], s_['sol'][..., 1], cls, conf, r2=s_['r2'], params=p, t0=t0, horizon=window_horizon(p),
                  extra=dict(tau=tau, noise_gx=nz['gx'], noise_gt=nz['gt'], l1_q50=float(np.nanmedian(l1[mo['good']])),
                             l2_q50=float(np.nanmedian(l2[mo['good']]))))
    out['causal'] = _stlk_causal(inp, p, tau)
    return out


def _pair_method(inp: dict, method: str, p: dict, log, jobs: int, t0: float, target='apparent') -> dict:
    """A pair solver (TV-L1 / Farnebäck) on the gated, affine-scaled raw frames (the gate fades the blue background
    to the frame's low level so there is nothing to track there), W-frame integration, forward–backward reliability,
    centred 10-s vector mean (fit field) and the past-only mean indexed by the pair's last frame (causal / displayed
    field); confidence = directional coherence; class 2 where the mean is defined and the gate is open."""
    k, w = int(p['k']), int(p['w'])
    gate = inp['gate']
    base = float(np.nanpercentile(inp['Xs'][inp['ok']][:, inp['mask']], 5))
    frames = (base + (inp['Xs'] - base) * gate).astype(np.float32)
    f = fl.flow_stack(frames, inp['ok'], k, method, None if method == 'tvl1' else {}, jobs=jobs, backward=True, w=w)
    ux, uy = fl.to_um_s(f['d'], k, inp['dt'])
    rel = fl.reliable(f['fb_err'], f['d'])
    ux, uy = fl.align(np.where(rel, ux, np.nan), k), fl.align(np.where(rel, uy, np.nan), k)
    open_ = gate >= 0.5
    ux, uy = np.where(open_, ux, np.nan), np.where(open_, uy, np.nan)
    wm = fl.window_mean_flow(ux, uy, inp['dt'], p['window_s'], inp['mask'])
    conf = np.nan_to_num(wm['coh'])
    cls = np.where(np.isfinite(wm['u_x']), 2, 0).astype(np.int8)
    causal = causal_mean_flow(ux, uy, inp['dt'], p['window_s'], inp['mask'], k, w)
    causal['lag_s'] = float(0.5 * p['window_s'] + 0.5 * k * inp['dt'])
    extra = dict(k=k, w=w, rel_frac=float(np.nanmean(rel[f['ok']][:, inp['mask']])), pair_q50=float(np.nanmedian(np.hypot(ux, uy)[:, inp['mask']])))
    return dict(u_x=np.where(cls > 0, wm['u_x'], np.nan).astype(np.float32), u_y=np.where(cls > 0, wm['u_y'], np.nan).astype(np.float32),
                conf=np.where(inp['mask'][None], conf, 0).astype(np.float32), cls=np.where(inp['mask'][None], cls, 0).astype(np.int8),
                c=None, r2=None, kind='full', target=target, params=dict(p), extra=extra, seconds=float(time.time() - t0),
                u_x_pair=ux.astype(np.float32), u_y_pair=uy.astype(np.float32), horizon=pair_horizon(k, w, p['window_s'], inp['dt']),
                causal=causal)


@_register('tvl1_gated', 'TV-L1 on gated raw frames (k = 8, W = 4, 10-s mean)', 'apparent',
           params=dict(k=8, w=4, window_s=10.0), null=True)
def tvl1_gated(inp: dict, jobs: int = 1, log=print, **p) -> dict:
    """The pipeline's pair solver (TV-L1) on the gated raw frames with the usual integration (W),
    forward-backward reliability and 10-s vector mean; confidence = directional coherence."""
    return _pair_method(inp, 'tvl1', p, log, jobs, time.time())


@_register('farneback', 'Farnebäck polynomial expansion on gated frames (k = 8, W = 4, 10-s mean)', 'apparent',
           params=dict(k=8, w=4, window_s=10.0), null=True)
def farneback(inp: dict, jobs: int = 1, log=print, **p) -> dict:
    """cv2 Farnebäck on the gated raw (affine-scaled) frames: quadratic polynomial expansion per neighbourhood
    suits smooth blobs; same integration, reliability and window mean as tvl1_gated."""
    return _pair_method(inp, 'farneback', p, log, jobs, time.time())


def strip_kymos(X: np.ndarray, support: np.ndarray, n_strips: int = 3) -> tuple:
    """(n_strips, T, W) NaN-mean kymographs over the dorsal … ventral thirds of each column's support extent, and
    the (n_strips, H, W) strip masks."""
    H, W = support.shape
    masks = np.zeros((n_strips, H, W), bool)
    for x in range(W):
        rows = np.flatnonzero(support[:, x])
        if rows.size == 0:
            continue
        edges = np.linspace(rows[0], rows[-1] + 1, n_strips + 1).round().astype(int)
        for s in range(n_strips):
            masks[s, edges[s]:edges[s + 1], x] = support[edges[s]:edges[s + 1], x]
    K = np.stack([fl.ap_kymo(X, masks[s]) for s in range(n_strips)])
    return K, masks


@_register('kymo1d', 'A-P kymograph orientation (dorsal / mid / ventral strips, gated)', 'apparent',
           params=dict(n_strips=3, sigma_d=1.5, sigma_w_t=6.0, sigma_w_x=5.0, grad_mult=GRAD_MULT), rfp=True, kind='ap')
def kymo1d(inp: dict, jobs: int = 1, log=print, **p) -> dict:
    """The most robust A-P speed: the local orientation of the A-P kymograph K(t, x) (NaN-mean over the strip) via
    its 2-D structure tensor — u_x = −⟨K_x K_t⟩ / ⟨K_x²⟩ in a Gaussian (σ_t × σ_x) window, coherence
    (λ1 − λ2)/(λ1 + λ2) as confidence, texture-gated. Broadcast back to the strip's pixels (u_y = 0)."""
    t0 = time.time()
    X, support, ok, dt = inp['X'], inp['support'], inp['ok'], inp['dt']
    T, H, W = X.shape
    K, masks = strip_kymos(X, support, int(p['n_strips']))
    u_x = np.full((T, H, W), np.nan, np.float32)
    conf = np.zeros((T, H, W), np.float32)
    cls = np.zeros((T, H, W), np.int8)
    u_xc = np.full((T, H, W), np.nan, np.float32)
    clsc = np.zeros((T, H, W), np.int8)
    kym = dict(K=K, u=[], coh=[], cls=[])
    # noise gradient of the kymograph: per-column mean over ~n rows reduces the noise by √n
    for s in range(K.shape[0]):
        Ks = K[s]
        n_rows = np.maximum(masks[s].sum(0), 1)
        g_s = fl.ap_kymo(inp['gate'], masks[s])                       # strip-mean gate: weight of each (t, x) sample
        w = ((np.isfinite(Ks) & ok[:, None]).astype(np.float32) * np.nan_to_num(g_s)).astype(np.float32)
        F = wsmooth(Ks, w, (p['sigma_d'], p['sigma_d']), min_w=0.2, fill=0.0)
        Kt, Kx = np.gradient(F, axis=0), np.gradient(F, axis=1)
        numc = tfilter(ndimage.gaussian_filter1d(np.where(w > 0, Ks, 0).astype(np.float32) * w, p['sigma_d'], axis=1, mode='nearest', truncate=3.0), p['sigma_d'], True)
        dc = tfilter(ndimage.gaussian_filter1d(w, p['sigma_d'], axis=1, mode='nearest', truncate=3.0), p['sigma_d'], True)
        with np.errstate(invalid='ignore', divide='ignore'):
            Fc = np.where(dc >= 0.2, numc / np.maximum(dc, 1e-12), 0.0).astype(np.float32)
        Ktc = np.zeros_like(Fc)
        Ktc[1:] = Fc[1:] - Fc[:-1]
        Kxc = np.gradient(Fc, axis=1)
        def wf(A, causal=False):
            B = ndimage.gaussian_filter1d(np.asarray(A, np.float32), p['sigma_w_x'], axis=1, mode='nearest', truncate=3.0)
            return tfilter(B, p['sigma_w_t'], causal)
        den = wf(w)
        inv = np.where(den >= MIN_FRAC_W, 1.0 / np.maximum(den, 1e-12), 0.0)
        mom = lambda A: wf((A * w).astype(np.float32)) * inv  # noqa: E731
        Jxx, Jxt, Jtt = mom(Kx * Kx), mom(Kx * Kt), mom(Kt * Kt)
        denc = wf(w, True)
        invc = np.where(denc >= MIN_FRAC_W, 1.0 / np.maximum(denc, 1e-12), 0.0)
        Jxx_c, Jxt_c = wf((Kxc * Kxc * w).astype(np.float32), True) * invc, wf((Kxc * Ktc * w).astype(np.float32), True) * invc
        # noise reference: per-column noise SD / sqrt(n_rows) through the same smoothing
        noise_k = inp['noise'] / np.sqrt(np.median(n_rows[support.any(0)]))
        rng = np.random.default_rng(0)
        e = rng.normal(0, noise_k, (64, W)).astype(np.float32)
        e = ndimage.gaussian_filter(e, (p['sigma_d'], p['sigma_d']), mode='nearest', truncate=3.0)
        gxn = float(np.sqrt(np.mean(np.gradient(e, axis=1)[8:-8] ** 2)))
        tau = (p['grad_mult'] * gxn) ** 2
        with np.errstate(invalid='ignore', divide='ignore'):
            u = np.where(Jxx > tau, -Jxt / Jxx, np.nan)
            uc = np.where((Jxx_c > tau) & (denc >= MIN_FRAC_W), -Jxt_c / Jxx_c, np.nan) * PX_UM / dt
        h = 0.5 * (Jxx + Jtt)
        r = np.sqrt(np.maximum(0.25 * (Jxx - Jtt) ** 2 + Jxt ** 2, 0))
        with np.errstate(invalid='ignore', divide='ignore'):
            coh = np.where(h > 0, r / h, 0.0)
        c_s = np.where(den >= MIN_FRAC_W, (Jxx > tau).astype(np.int8), 0)
        u = (u * PX_UM / dt).astype(np.float32)
        kym['u'].append(u)
        kym['coh'].append(coh.astype(np.float32))
        kym['cls'].append(c_s)
        ms = masks[s]
        u_x = np.where(ms[None], u[:, None, :], u_x)
        conf = np.where(ms[None], (coh * (c_s > 0))[:, None, :].astype(np.float32), conf)
        cls = np.where(ms[None], c_s[:, None, :], cls)
        u_xc = np.where(ms[None], uc.astype(np.float32)[:, None, :], u_xc)
        clsc = np.where(ms[None], np.isfinite(uc).astype(np.int8)[:, None, :], clsc)
    mm = inp['mask'][None] & inp['ok'][:, None, None]
    causal = dict(u_x=np.where(mm & (clsc > 0), u_xc, np.nan).astype(np.float32), u_y=np.where(mm & (clsc > 0), 0.0, np.nan).astype(np.float32),
                  cls=np.where(mm, clsc, 0).astype(np.int8), horizon=causal_horizon(p), lag_s=float(p['sigma_w_t'] * np.sqrt(2 / np.pi) * dt))
    out = dict(u_x=np.where(mm & (cls > 0), u_x, np.nan).astype(np.float32), u_y=np.where(mm & (cls > 0), 0.0, np.nan).astype(np.float32),
               conf=np.where(mm, conf, 0).astype(np.float32), cls=np.where(mm, cls, 0).astype(np.int8), c=None, r2=None,
               kind='ap', target='apparent', params=dict(p), seconds=float(time.time() - t0), extra=dict(n_strips=K.shape[0]),
               horizon=window_horizon(p), causal=causal)
    out['kymo'] = dict(K=K.astype(np.float32), u=np.stack(kym['u']), coh=np.stack(kym['coh']), cls=np.stack(kym['cls']), masks=masks)
    return out


def estimate(key: str, inp: dict, jobs: int = 1, log=print, **overrides) -> dict:
    m = METHODS[key]
    p = dict(m['params'], **overrides)
    out = m['fn'](inp, jobs=jobs, log=log, **p)
    out['key'], out['label'] = key, m['label']
    return out


# --------------------------------------------------------------------------- scores
def warp_r2(inp: dict, u_x: np.ndarray, u_y: np.ndarray, k: int, c: np.ndarray | None = None, use_u: bool = True,
            sel: np.ndarray | None = None, offset: int | None = None) -> dict:
    """How much better than "nothing moves" does the field predict frame t + k from frame t? pred(x) = S_t(x − d(x))
    (· exp(c k dt) when c is given), d = u(i) · k dt / PX_UM; R² = 1 − Σ(S_{t+k} − pred)² / Σ(S_{t+k} − S_t)² over
    ``sel`` (default: eroded support ∧ field defined) and all usable pairs. The field index is i = t + offset:
    offset None → k//2, the pair's midpoint (an in-sample *fit*: the multi-frame windows have seen frame t + k);
    offset = −h with a *causal* field whose look-ahead is h → a *forecast* from frames ≤ t (the honest test). Returns
    the pooled R² and the per-pair numerator / denominator (for block bootstraps)."""
    X, support, ok, dt = inp['X'], inp['support'], inp['ok'], inp['dt']
    T, H, W = X.shape
    Z = np.where(support[None] & np.isfinite(X), X, 0.0).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    f = k * dt / PX_UM
    num = np.full(T, np.nan, np.float32)
    den = np.full(T, np.nan, np.float32)
    cnt = np.zeros(T, np.int32)
    pok = fl.pair_ok(ok, k)
    for t in np.flatnonzero(pok):
        i = t + (k // 2 if offset is None else int(offset))
        if i >= T or i < 0:
            continue
        m = inp['mask'] & np.isfinite(X[t]) & np.isfinite(X[t + k])
        if sel is not None:
            m &= sel[i]
        if use_u:
            dx, dy = u_x[i], u_y[i]
            fin = np.isfinite(dx) & np.isfinite(dy)
            m &= fin
            pred = ndimage.map_coordinates(Z[t], [yy - np.nan_to_num(dy) * f, xx - np.nan_to_num(dx) * f], order=1, mode='nearest')
        else:
            pred = Z[t].copy()
        if c is not None:
            cc = c[i]
            m &= np.isfinite(cc)
            pred = pred * np.exp(np.clip(np.nan_to_num(cc) * k * dt, -3, 3))
        if m.sum() < 50:
            continue
        num[t] = np.sum((Z[t + k] - pred)[m] ** 2)
        den[t] = np.sum((Z[t + k] - Z[t])[m] ** 2)
        cnt[t] = int(m.sum())
    good = np.isfinite(num) & np.isfinite(den) & (den > 0)
    r2 = float(1 - num[good].sum() / den[good].sum()) if good.any() else np.nan
    return dict(r2=r2, num=num, den=den, n=cnt, k=int(k))


def block_bootstrap(num: np.ndarray, den: np.ndarray, dt: float, block_s: float = BLOCK_S, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """CI and SD of 1 − Σnum/Σden under a moving-block bootstrap of the pair series."""
    good = np.isfinite(num) & np.isfinite(den) & (den > 0)
    idx = np.flatnonzero(good)
    if idx.size < 10:
        return dict(lo=np.nan, hi=np.nan, sd=np.nan)
    nb = max(2, min(int(round(block_s / dt)), idx.size // 2))     # shorter blocks when few pairs are scored (e.g. a mostly closed gate)
    starts = np.arange(0, idx.size - nb + 1)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(idx.size / nb))
    vals = []
    for _ in range(n_boot):
        s = rng.choice(starts, n_blocks)
        pick = np.concatenate([idx[a:a + nb] for a in s])
        vals.append(1 - num[pick].sum() / den[pick].sum())
    vals = np.array(vals)
    return dict(lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)), sd=float(vals.std()))


def stability(u_x: np.ndarray, u_y: np.ndarray, mask: np.ndarray, dt: float, max_lag_s: float = 30.0) -> dict:
    """Median angular change between consecutive volumes (deg, jointly defined pixels), the autocorrelation of u_x
    vs lag (frames → s), and the spatial roughness ⟨|∇u|⟩ / ⟨|u|⟩ (per px)."""
    ang = np.arctan2(u_y, u_x)
    d = np.angle(np.exp(1j * (ang[1:] - ang[:-1])))
    both = np.isfinite(u_x[1:]) & np.isfinite(u_x[:-1]) & mask[None]
    dang = np.degrees(np.abs(d[both])) if both.any() else np.array([np.nan])
    per_frame = np.full(u_x.shape[0], np.nan, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        per_frame[1:] = np.nanmedian(np.where(both, np.degrees(np.abs(d)), np.nan).reshape(d.shape[0], -1), 1)
    lags = np.unique(np.round(np.geomspace(1, max(2, max_lag_s / dt), 12)).astype(int))
    ac = []
    v = np.where(mask[None], u_x, np.nan) - np.nanmean(np.where(mask[None], u_x, np.nan))
    for L in lags:
        a, b = v[L:], v[:-L]
        g = np.isfinite(a) & np.isfinite(b)
        ac.append(float(np.sum(a[g] * b[g]) / np.sqrt(np.sum(a[g] ** 2) * np.sum(b[g] ** 2))) if g.sum() > 100 else np.nan)
    gx, gy = np.gradient(np.nan_to_num(u_x), axis=2), np.gradient(np.nan_to_num(u_x), axis=1)
    hx, hy = np.gradient(np.nan_to_num(u_y), axis=2), np.gradient(np.nan_to_num(u_y), axis=1)
    fin = np.isfinite(u_x) & mask[None]
    rough = float(np.mean(np.sqrt(gx ** 2 + gy ** 2 + hx ** 2 + hy ** 2)[fin]) / max(np.mean(np.hypot(u_x, u_y)[fin]), 1e-9)) if fin.any() else np.nan
    return dict(ang_q50=float(np.nanmedian(dang)), ang_series=per_frame, ac_lags_s=(lags * dt).astype(np.float32),
                ac=np.array(ac, np.float32), roughness=rough)


def cosine_pooled(ax, ay, bx, by, mask: np.ndarray) -> tuple:
    """Pooled cosine similarity Σ a·b / √(Σ|a|²Σ|b|²) over jointly defined samples on ``mask`` and the count."""
    g = np.isfinite(ax) & np.isfinite(ay) & np.isfinite(bx) & np.isfinite(by) & mask[None]
    if g.sum() < 100:
        return np.nan, int(g.sum())
    num = np.sum(ax[g] * bx[g] + ay[g] * by[g])
    den = np.sqrt(np.sum(ax[g] ** 2 + ay[g] ** 2) * np.sum(bx[g] ** 2 + by[g] ** 2))
    return float(num / max(den, 1e-12)), int(g.sum())


def speed_stats(out: dict, inp: dict) -> dict:
    """Median / 90th-percentile speed on confident pixels overall and by locomotor state; coverage fractions."""
    sp = np.hypot(out['u_x'], out['u_y'])
    m = inp['mask'][None] & inp['ok'][:, None, None]
    fin = np.isfinite(sp) & m
    res = dict(q50=float(np.nanmedian(sp[fin])) if fin.any() else np.nan, q90=float(np.nanpercentile(sp[fin], 90)) if fin.any() else np.nan,
               cov_full=float(np.mean((out['cls'] == 2)[m])), cov_normal=float(np.mean((out['cls'] == 1)[m])),
               cov_none=float(np.mean((out['cls'] == 0)[m])))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        res['series_q50'] = np.nanmedian(np.where(fin, sp, np.nan).reshape(sp.shape[0], -1), 1).astype(np.float32)
        res['series_cov'] = (out['cls'] > 0)[:, inp['mask']].mean(1).astype(np.float32)
        res['series_ux'] = np.nanmean(np.where(fin, out['u_x'], np.nan).reshape(sp.shape[0], -1), 1).astype(np.float32)
    if inp.get('D') is not None and 'state' in inp['D']:
        s = inp['D']['state'].to_numpy(float)
        for sv, nm in fl.STATES.items():
            sel = fin & (s == sv)[:, None, None]
            res[f'q50_{nm}'] = float(np.nanmedian(sp[sel])) if sel.any() else np.nan
    return res


def score_block(inp: dict, out: dict, k: int, forecast: bool, block_s: float = BLOCK_S) -> dict:
    """Warp R² (u only; and c-only / u + c with the gain for methods with c) of one estimate at one lag, with the
    block-bootstrap CI / SD. ``forecast``: use the estimate's causal fields (``out['causal']``, frames ≤ t only) at
    offset −h; without causal fields, the centred field at offset k − horizon − 1 (the latest that cannot have seen
    the target). Otherwise the in-sample fit at the pair's midpoint."""
    if forecast and 'causal' in out:
        F = out['causal']
        offset = -int(F['horizon'])
        c = F.get('c') if out.get('c') is not None else None
    elif forecast:
        F, offset, c = out, int(k - out.get('horizon', 0) - 1), out.get('c')
    else:
        F, offset, c = out, None, out.get('c')
    sel = F['cls'] > 0
    r = warp_r2(inp, F['u_x'], F['u_y'], k, None, True, sel, offset)
    bs = block_bootstrap(r['num'], r['den'], inp['dt'], block_s=block_s)
    d = dict(r2=r['r2'], lo=bs['lo'], hi=bs['hi'], sd=bs['sd'], n=int(np.sum(r['n'] > 0)), offset=int(k // 2 if offset is None else offset),
             series=np.where(r['den'] > 0, 1 - r['num'] / r['den'], np.nan).astype(np.float32))
    if c is not None:
        rc = warp_r2(inp, F['u_x'], F['u_y'], k, c, False, sel, offset)
        ruc = warp_r2(inp, F['u_x'], F['u_y'], k, c, True, sel, offset)
        g = np.isfinite(ruc['num']) & np.isfinite(rc['num']) & (ruc['den'] > 0)
        # gain = Σ(num_c − num_uc) / Σden; block_bootstrap returns 1 − Σ(num_uc − num_c)/Σden = 1 + gain
        bsg = block_bootstrap(np.where(g, ruc['num'] - rc['num'], np.nan), np.where(g, ruc['den'], np.nan), inp['dt'], block_s=block_s)
        d.update(r2_c=rc['r2'], r2_uc=ruc['r2'], gain=ruc['r2'] - rc['r2'], gain_sd=bsg['sd'], gain_lo=bsg['lo'] - 1, gain_hi=bsg['hi'] - 1)
    return d


def _flatten_scores(sc: dict, k: int, d: dict, prefix: str):
    """Write a score_block result into the flat score dict: ``{prefix}_u_k{k}`` (+ _lo/_hi/_sd/_series) and, with c,
    ``{prefix}_c_k{k}``, ``{prefix}_uc_k{k}``, ``gain…``."""
    sc[f'{prefix}_u_k{k}'] = d['r2']
    sc[f'{prefix}_u_k{k}_lo'], sc[f'{prefix}_u_k{k}_hi'], sc[f'{prefix}_u_k{k}_sd'] = d['lo'], d['hi'], d['sd']
    sc[f'{prefix}_u_k{k}_series'], sc[f'n_{prefix}_k{k}'] = d['series'], d['n']
    if 'gain' in d:
        g = 'gain' if prefix == 'r2' else 'gainfit'
        sc[f'{prefix}_c_k{k}'], sc[f'{prefix}_uc_k{k}'] = d['r2_c'], d['r2_uc']
        sc[f'{g}_k{k}'], sc[f'{g}_k{k}_sd'], sc[f'{g}_k{k}_lo'], sc[f'{g}_k{k}_hi'] = d['gain'], d['gain_sd'], d['gain_lo'], d['gain_hi']


def score(out: dict, inp: dict, lags=SCORE_LAGS, log=print, block_s: float = BLOCK_S) -> dict:
    """All scores of one estimate on its input, per lag: the forecast warp R² (``r2_u_k{k}``, primary: the latest
    field that cannot have seen the target frame, horizon = the estimator's look-ahead) and the in-sample fit
    (``r2fit_u_k{k}``), each with the block-bootstrap CI; for methods with c the c-only / u + c variants and the gain;
    stability; speed / coverage."""
    sc = dict(lags=list(lags), horizon=int(out['causal']['horizon']) if 'causal' in out else int(out.get('horizon', 0)),
              causal=bool('causal' in out))
    for k in lags:
        _flatten_scores(sc, k, score_block(inp, out, k, True, block_s), 'r2')
        _flatten_scores(sc, k, score_block(inp, out, k, False, block_s), 'r2fit')
    sc['stab'] = stability(out['u_x'], out['u_y'], inp['mask'], inp['dt'])
    sc['speed'] = speed_stats(out, inp)
    return sc


# --------------------------------------------------------------------------- stage
def bench_path(name: str, key: str | None = None, cache_dir: str = fl.CACHE_DIR) -> str:
    return os.path.join(cache_dir, f'bench_{name}.npz' if key is None else f'bench_{name}_{key}.npz')


def _pack(out: dict) -> dict:
    """Cache form: float16 fields, int8 class, packed masks; keep the big extras that figures need."""
    d = dict(key=out['key'], label=out['label'], kind=out['kind'], target=out['target'], params=out['params'], seconds=out['seconds'],
             extra=out['extra'], u_x=out['u_x'].astype(np.float16), u_y=out['u_y'].astype(np.float16), conf=out['conf'].astype(np.float16),
             cls=out['cls'].astype(np.int8))
    if out.get('r2') is not None:
        d['r2'] = np.asarray(out['r2']).astype(np.float16)
    if 'causal' in out:
        c = out['causal']
        d['causal'] = dict(u_x=c['u_x'].astype(np.float16), u_y=c['u_y'].astype(np.float16), cls=c['cls'].astype(np.int8),
                           horizon=int(c['horizon']), lag_s=float(c.get('lag_s', np.nan)))
    if 'kymo' in out:
        d['kymo'] = out['kymo']
    return d


def run_bench_method(fields: dict, key: str, jobs: int = 1, log=print, cache_dir: str = fl.CACHE_DIR, lags=SCORE_LAGS,
                     with_rfp: bool = True, with_null: bool = True) -> dict:
    """One configuration on one worm: estimate on the sensor (raw z-max), score it, run the same estimator on the
    RFP channel (specificity) and on the noise sequence (null), and return the cacheable dict."""
    m = METHODS[key]
    t0 = time.time()
    inp = bench_input(fields, 'dRR0')
    log(f'  [{fields["name"]}/{key}] {m["label"]}: input {inp["T"]} frames, noise {inp["noise"]:.3f}, ok {inp["ok"].mean():.2f}')
    out = estimate(key, inp, jobs=jobs, log=log)
    log(f'  [{fields["name"]}/{key}] estimate {out["seconds"]:.0f}s; coverage full {np.mean(out["cls"][:, inp["mask"]] == 2):.2f}')
    sc = score(out, inp, lags, log)
    log(f'  [{fields["name"]}/{key}] scores (forecast, {"causal field" if sc["causal"] else "centred field"}, horizon {sc["horizon"]} frames): '
        + ', '.join(f'R²_u(k={k}) {sc[f"r2_u_k{k}"]:.4f} [{sc[f"r2_u_k{k}_lo"]:.4f}, {sc[f"r2_u_k{k}_hi"]:.4f}]' for k in lags)
        + (', ' + ', '.join(f'gain(k={k}) {sc[f"gain_k{k}"]:.4f}' for k in lags) if out.get('c') is not None else '')
        + '; fit: ' + ', '.join(f'R²_u(k={k}) {sc[f"r2fit_u_k{k}"]:.4f}' for k in lags)
        + (', ' + ', '.join(f'gain(k={k}) {sc[f"gainfit_k{k}"]:.4f}' for k in lags) if out.get('c') is not None else '')
        + f'; speed q50 {sc["speed"]["q50"]:.3f} µm/s; angular change {sc["stab"]["ang_q50"]:.0f}°')
    res = _pack(out)
    res.update(name=fields['name'], signal='dRR0', dt=inp['dt'], t=inp['t'], enc=inp['enc'], support=inp['support'], mask=inp['mask'],
               ok=inp['ok'], noise=inp['noise'], scores=sc, git=fl.git_hash(), X=inp['X'].astype(np.float16), D=inp['D'],
               s_lo=inp['s_lo'], s_hi=inp['s_hi'], gate_levels=np.array(inp['gate_levels'], np.float32), gate_frac=np.array(GATE_FRAC, np.float32),
               gate_mean=np.nanmean(inp['gate'], 0).astype(np.float16), gate_open=(inp['gate'][:, inp['mask']] >= 0.5).mean(1).astype(np.float32))
    if with_rfp and m['rfp'] and 'rfp' in fields['S']:
        ir = bench_input(fields, 'rfp')
        orf = estimate(key, ir, jobs=jobs, log=log)
        scr = dict(speed=speed_stats(orf, ir), horizon=int(orf['causal']['horizon']) if 'causal' in orf else int(orf.get('horizon', 0)))
        for k in lags:
            _flatten_scores(scr, k, score_block(ir, orf, k, True), 'r2')
            _flatten_scores(scr, k, score_block(ir, orf, k, False), 'r2fit')
        cos, n = cosine_pooled(out['u_x'], out['u_y'], orf['u_x'], orf['u_y'], inp['mask'] & ir['mask'])
        scr['cos_sensor'], scr['n_cos'] = cos, n
        scr['ratio_q50'] = sc['speed']['q50'] / scr['speed']['q50'] if scr['speed']['q50'] > 0 else np.nan
        res['rfp'] = dict(scores=scr, u_x=orf['u_x'].astype(np.float16), u_y=orf['u_y'].astype(np.float16), conf=np.asarray(orf['conf']).astype(np.float16),
                          X=ir['X'].astype(np.float16), mask=ir['mask'])
        log(f'  [{fields["name"]}/{key}] RFP: speed q50 {scr["speed"]["q50"]:.3f} (ratio {scr["ratio_q50"]:.2f}), cosine {cos:.3f}, '
            + 'forecast ' + ', '.join(f'R²_u(k={k}) {scr[f"r2_u_k{k}"]:.4f}' for k in lags) + '; fit ' + ', '.join(f'{scr[f"r2fit_u_k{k}"]:.4f}' for k in lags))
    if with_null and m['null']:
        inn = noise_input(inp)
        onn = estimate(key, inn, jobs=jobs, log=log)
        scn = dict(speed=speed_stats(onn, inn), rho=inn['rho'], sigma=inn['sigma'], horizon=int(onn['causal']['horizon']) if 'causal' in onn else int(onn.get('horizon', 0)))
        for k in lags:
            _flatten_scores(scn, k, score_block(inn, onn, k, True, block_s=10.0), 'r2')
            _flatten_scores(scn, k, score_block(inn, onn, k, False, block_s=10.0), 'r2fit')
        res['null'] = dict(scores=scn)
        log(f'  [{fields["name"]}/{key}] noise null (ρ {inn["rho"]:.2f}, σ {inn["sigma"]:.3f}): speed q50 {scn["speed"]["q50"]:.3f}, forecast '
            + ', '.join(f'R²_u(k={k}) {scn[f"r2_u_k{k}"]:.4f} ± {scn[f"r2_u_k{k}_sd"]:.4f}' for k in lags)
            + '; fit ' + ', '.join(f'{scn[f"r2fit_u_k{k}"]:.4f}' for k in lags))
    res['seconds_total'] = float(time.time() - t0)
    return res


def load_bench(name: str, key: str, cache_dir: str = fl.CACHE_DIR, fields: bool = True) -> dict:
    """One bench cache with the float32 fields restored (``fields=False``: scores and small items only)."""
    d = fl.load_npz(bench_path(name, key, cache_dir))
    if not fields:
        for k in ('u_x', 'u_y', 'conf', 'cls', 'r2', 'X', 'causal', 'kymo'):
            d.pop(k, None)
        return d
    for k in ('u_x', 'u_y', 'conf', 'r2', 'X', 'gate_mean'):
        if k in d:
            d[k] = np.asarray(d[k], np.float32)
    d['cls'] = np.asarray(d['cls'], np.int8)
    for k in ('support', 'mask', 'ok'):
        d[k] = np.asarray(d[k], bool)
    if 'causal' in d:
        c = d['causal']
        for k in ('u_x', 'u_y'):
            c[k] = np.asarray(c[k], np.float32)
        c['cls'] = np.asarray(c['cls'], np.int8)
    if 'rfp' in d:
        for k in ('u_x', 'u_y', 'conf', 'X'):
            d['rfp'][k] = np.asarray(d['rfp'][k], np.float32)
    return d


def cached_methods(name: str = BENCH_WORM, cache_dir: str = fl.CACHE_DIR) -> list:
    return [k for k in METHODS if os.path.exists(bench_path(name, k, cache_dir))]


def scoreboard(B: dict, lags=SCORE_LAGS) -> pd.DataFrame:
    """One row per cached method: the primary score = the in-sample warp R² (r2fit_u_k*: how well the field explains
    the change it describes, judged against the same number for the noise sequence ± 3 SD and for the RFP channel),
    its CI, the causal forecast (r2_u_k*: does the field at t predict the next k frames — a persistence test that
    the apparent motion of a release is not expected to pass), stability, coverage and speed; ``qualifies`` = fit
    R²_u at the first lag exceeds the null's fit by 3 null-SDs."""
    rows = []
    for key, d in B.items():
        sc = d['scores']
        k0 = lags[0]
        row = dict(key=key, label=d['label'], target=d['target'], kind=d['kind'], seconds=d['seconds'], horizon=sc.get('horizon', np.nan),
                   causal=bool(sc.get('causal', False)))
        for k in lags:
            row[f'r2_u_k{k}'] = sc[f'r2_u_k{k}']
            row[f'r2_u_k{k}_lo'], row[f'r2_u_k{k}_hi'] = sc[f'r2_u_k{k}_lo'], sc[f'r2_u_k{k}_hi']
            row[f'r2fit_u_k{k}'] = sc.get(f'r2fit_u_k{k}', np.nan)
            row[f'r2fit_u_k{k}_lo'], row[f'r2fit_u_k{k}_hi'] = sc.get(f'r2fit_u_k{k}_lo', np.nan), sc.get(f'r2fit_u_k{k}_hi', np.nan)
        nl = d.get('null', {}).get('scores', {})
        row['null_r2'] = nl.get(f'r2_u_k{k0}', np.nan)
        row['null_sd'] = nl.get(f'r2_u_k{k0}_sd', np.nan)
        row['null_r2fit'] = nl.get(f'r2fit_u_k{k0}', np.nan)
        row['null_r2fit_sd'] = nl.get(f'r2fit_u_k{k0}_sd', np.nan)
        rf = d.get('rfp', {}).get('scores', {})
        row['rfp_r2'] = rf.get(f'r2_u_k{k0}', np.nan)
        row['rfp_r2fit'] = rf.get(f'r2fit_u_k{k0}', np.nan)
        row['rfp_speed'] = rf.get('speed', {}).get('q50', np.nan)
        row['ratio_rfp'] = rf.get('ratio_q50', np.nan)
        row['cos_rfp'] = rf.get('cos_sensor', np.nan)
        row['ang_change'] = sc['stab']['ang_q50']
        row['ac_10s'] = float(np.interp(10.0, sc['stab']['ac_lags_s'], sc['stab']['ac'])) if np.isfinite(sc['stab']['ac']).any() else np.nan
        row['roughness'] = sc['stab']['roughness']
        row['speed_q50'], row['speed_q90'] = sc['speed']['q50'], sc['speed']['q90']
        row['cov_full'], row['cov_normal'] = sc['speed']['cov_full'], sc['speed']['cov_normal']
        thr = (row['null_r2fit'] if np.isfinite(row['null_r2fit']) else 0.0) + 3 * (row['null_r2fit_sd'] if np.isfinite(row['null_r2fit_sd']) else 0.0)
        row['qualifies'] = bool(sc[f'r2fit_u_k{k0}'] > thr)
        row['primary'] = sc[f'r2fit_u_k{k0}']
        row['beats_rfp'] = bool(sc[f'r2fit_u_k{k0}'] > row['rfp_r2fit']) if np.isfinite(row['rfp_r2fit']) else None
        row['persists'] = bool(sc[f'r2_u_k{k0}'] > max(0.0, (row['null_r2'] if np.isfinite(row['null_r2']) else 0.0) + 3 * (row['null_sd'] if np.isfinite(row['null_sd']) else 0.0)))
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df['rank'] = df.groupby('target')['primary'].rank(ascending=False, method='min')
        df = df.sort_values(['target', 'rank']).reset_index(drop=True)
    return df


def agreement(B: dict, mask: np.ndarray) -> pd.DataFrame:
    """Pooled cosine similarity between every pair of methods on jointly confident samples."""
    keys = list(B)
    M = pd.DataFrame(np.nan, index=keys, columns=keys)
    for i, a in enumerate(keys):
        for b in keys[i:]:
            c, n = cosine_pooled(B[a]['u_x'], B[a]['u_y'], B[b]['u_x'], B[b]['u_y'], mask)
            M.loc[a, b] = M.loc[b, a] = c
    return M


def data_facts(inp: dict) -> dict:
    """Section-0 numbers: noise, signal levels, change vs lag, gradient coverage, SVD spectrum of (T × px)."""
    X, support, ok = inp['X'], inp['support'], inp['ok']
    v = X[:, support]
    noise = inp['noise']
    out = dict(noise=noise, median=float(np.nanmedian(v)), frame_sd_q50=float(np.nanmedian(np.nanstd(v, 1))),
               px_sd_q50=float(np.nanmedian(np.nanstd(v, 0))), frac_px_sd_gt3=float(np.nanmean(np.nanstd(v, 0) > 3 * noise)),
               n_support=int(support.sum()), T=int(X.shape[0]), dt=inp['dt'])
    out['lags'] = np.array([1, 2, 4, 8, 16, 32])
    out['change_sd'] = np.array([float(np.nanstd((X[k:] - X[:-k])[:, support])) for k in out['lags']], np.float32)
    nz = noise_derivative_rms(inp, 1.5)
    der = derivatives(inp, 1.5)
    gm = np.hypot(der['Ix'], der['Iy'])[:, inp['mask']][ok]
    out['frac_grad_gt2'] = float(np.mean(gm > 2 * nz['gx']))
    out['frac_grad_gt4'] = float(np.mean(gm > 4 * nz['gx']))
    out['noise_gx'], out['noise_gt'] = nz['gx'], nz['gt']
    M = np.where(np.isfinite(v), v, 0.0)[ok]
    s = np.linalg.svd(M - M.mean(0), compute_uv=False)
    out['sv'] = s[:200].astype(np.float32)
    out['sv_edge'] = float(noise * (np.sqrt(M.shape[0]) + np.sqrt(M.shape[1])))
    out['energy_cum'] = (np.cumsum(s ** 2) / np.sum(s ** 2))[:200].astype(np.float32)
    return out


def run_bench_pool(name: str = BENCH_WORM, cache_dir: str = fl.CACHE_DIR, log=print, keys=None) -> dict:
    """Scoreboard, agreement matrix, data facts and the montage moments from the per-method caches."""
    keys = keys or cached_methods(name, cache_dir)
    B = {k: load_bench(name, k, cache_dir) for k in keys}
    if not B:
        raise FileNotFoundError(f'no bench caches for {name} in {cache_dir}')
    first = next(iter(B.values()))
    mask = first['mask']
    tab = scoreboard(B)
    agr = agreement(B, mask)
    # A-P kymographs of u_x per method (centred and causal fields), per dorsal / mid / ventral strip, plus the signal
    K, strips = strip_kymos(first['X'], first['support'])
    kym = dict(K=K.astype(np.float32), strips=strips)
    for k, d in B.items():
        kym[k] = dict(u=np.stack([fl.ap_kymo(d['u_x'], strips[s_]) for s_ in range(strips.shape[0])]),
                      u_c=np.stack([fl.ap_kymo(d['causal']['u_x'], strips[s_]) for s_ in range(strips.shape[0])]) if 'causal' in d else None)
    inp = dict(X=first['X'], support=first['support'], mask=mask, ok=first['ok'], dt=first['dt'], noise=first['noise'],
               H=mask.shape[0], W=mask.shape[1], T=first['X'].shape[0], sigma_xy=fl.SIGMA_XY)
    facts = data_facts(inp)
    E = fl.load_events(name, cache_dir)
    moments_ = []
    if E is not None:
        ev = E['events']
        for kd, n in (('rise', 3), ('fall', 1), ('reverse_on', 1)):
            for i in ev.get(kd, np.array([], int))[:n]:
                moments_.append((kd, int(i)))
    # a quiet moment: the frame of the lowest 60-s running SD of the global signal
    g = np.nanmean(first['X'][:, mask], 1)
    rs = pd.Series(g).rolling(int(60 / first['dt']), center=True).std().to_numpy(copy=True)
    rs[~first['ok']] = np.nan
    if np.isfinite(rs).any():
        moments_.append(('quiet', int(np.nanargmin(rs))))
    log(tab.round(4).to_string(index=False))
    mom = pd.DataFrame(moments_, columns=['kind', 'frame'])
    return dict(name=name, keys=list(B), scoreboard=tab, agreement=agr, facts=facts, moments=mom, dt=first['dt'], t=first['t'],
                git=fl.git_hash(), seconds={k: B[k]['seconds'] for k in B}, kymos=kym,
                gate=dict(s_lo=first['s_lo'], s_hi=first['s_hi'], levels=first['gate_levels'], frac=first['gate_frac'],
                          gate_open=first['gate_open'], gate_mean=first['gate_mean']),
                lag_s={k: float(B[k]['causal'].get('lag_s', np.nan)) for k in B if 'causal' in B[k]})


def load_bench_pool(name: str = BENCH_WORM, cache_dir: str = fl.CACHE_DIR) -> dict | None:
    p = bench_path(name, None, cache_dir)
    return fl.load_npz(p) if os.path.exists(p) else None


# ----------------------------------------------------------------------------- scoreboard formatting (was notebook 10, cells 13 / 36)
SCOREBOARD_COLS = ('rank', 'key', 'r2fit_u_k8', 'r2fit_u_k8_lo', 'r2fit_u_k8_hi', 'r2fit_u_k16', 'r2_u_k8', 'r2_u_k16', 'null_r2fit',
                   'null_r2fit_sd', 'null_r2', 'rfp_r2fit', 'ratio_rfp', 'cos_rfp', 'ang_change', 'ac_10s', 'roughness', 'speed_q50',
                   'speed_q90', 'cov_full', 'cov_normal', 'qualifies', 'persists', 'seconds')


def scoreboard_table(P: dict, cols=SCOREBOARD_COLS, digits: int = 4) -> pd.DataFrame:
    """The bench-pool scoreboard restricted to the columns the notebook displays (missing columns skipped)."""
    tab = P['scoreboard']
    return tab[[c for c in cols if c in tab]].round(digits)


def scoreboard_summary(P: dict) -> str:
    """One line per method (best first): fit R² at k = 8 with its CI, the noise null ± SD, the RFP channel, the causal
    forecast, the median speed and whether the method qualifies."""
    g = P['scoreboard'].sort_values('rank')
    lines = []
    for _, best in g.iterrows():
        lines.append(f"{best['key']:12s} fit R² {best['r2fit_u_k8']:+.4f} [{best['r2fit_u_k8_lo']:+.4f}, {best['r2fit_u_k8_hi']:+.4f}]  "
                     f"null {best['null_r2fit']:+.4f} ± {best['null_r2fit_sd']:.4f}  RFP {best['rfp_r2fit']:+.4f}  "
                     f"forecast {best['r2_u_k8']:+.4f}  speed q50 {best['speed_q50']:.3f} µm/s  qualifies {best['qualifies']}")
    return '\n'.join(lines)
