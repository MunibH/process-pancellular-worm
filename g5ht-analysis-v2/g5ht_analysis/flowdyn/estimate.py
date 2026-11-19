"""The flow estimator ("stlk_bc"): multi-frame Lucas–Kanade / spatiotemporal structure tensor on the raw z-max ΔR/R₀.

One least-squares fit of the brightness-constancy equation  I_t + u·∇I = 0  per voxel over a Gaussian window
(σ_t frames × σ_xy px), weighted by a signal gate so the dark background contributes nothing. Where both eigenvalues
of the 2×2 gradient tensor exceed the noise level the fit gives the full velocity (class 2); where only one does it
gives the component along the gradient (class 1, normal flow); elsewhere nothing (class 0).

There is NO brightness-change term: every local change of the signal, including a rise or decay in place, is
reported as motion along the local gradient. In one dimension the fit reduces to u = −⟨I_x I_t⟩ / ⟨I_x²⟩, so
sign(u) = −sign(∂S/∂t) · sign(∂S/∂x): a bump that only grows appears to spread out of its peak, one that only
shrinks appears to contract into it. ``kinetics`` tests how much of the measured field that explains.

Two fields are returned: ``centred`` (symmetric temporal filters: no lag, used for every analysis) and ``causal``
(past-only filters: look-ahead 0, lags by ≈ 0.8 σ_t frames, used for movies).

Conventions: x = A-P (image columns, u_x > 0 = towards the tail), y = image rows (u_y > 0 = down); µm/s.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .config import PX_UM, FlowCfg


# ----------------------------------------------------------------------------- input
def nan_smooth(X: np.ndarray, sigma, min_weight: float = 0.3) -> np.ndarray:
    """NaN-aware Gaussian: G(X·m) / G(m) with m the finite mask; NaN where the weight is below ``min_weight``."""
    m = np.isfinite(X)
    num = ndimage.gaussian_filter(np.where(m, X, 0).astype(np.float32), sigma, mode='nearest', truncate=3.0)
    den = ndimage.gaussian_filter(m.astype(np.float32), sigma, mode='nearest', truncate=3.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den >= min_weight, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)


def lowpass_time(X: np.ndarray, dt: float, cutoff_hz: float, order: int = 4, pixels: np.ndarray | None = None) -> np.ndarray:
    """Zero-phase Butterworth low-pass along time (axis 0) of frames X (T, H, W), per pixel.

    Missing samples are bridged by linear interpolation in time for the filter and are NaN again in the output; a
    pixel with fewer than 2 finite samples is left as it is. ``pixels`` (H, W) restricts the work to a mask.
    Zero-phase means forward-backward filtering: no lag, but every output frame depends on later frames too."""
    from scipy.signal import butter, sosfiltfilt
    nyq = 0.5 / dt
    if not 0 < cutoff_hz < nyq:
        raise ValueError(f'lowpass_hz = {cutoff_hz} must lie between 0 and the Nyquist frequency {nyq:.3g} Hz')
    X = np.asarray(X, np.float32)
    T = X.shape[0]
    sel = np.ones(X.shape[1:], bool) if pixels is None else np.asarray(pixels, bool)
    Y = X[:, sel].astype(np.float64)                       # (T, n)
    fin = np.isfinite(Y)
    use = fin.sum(0) >= 2
    idx = np.arange(T)
    for j in np.flatnonzero(use & ~fin.all(0)):
        f = fin[:, j]
        Y[:, j] = np.interp(idx, idx[f], Y[f, j])
    out = X.copy()
    if use.any():
        sos = butter(int(order), cutoff_hz / nyq, btype='low', output='sos')
        Z = Y.copy()
        Z[:, use] = sosfiltfilt(sos, Y[:, use], axis=0, padlen=min(3 * (2 * len(sos) + 1), T - 1))
        Z[~fin] = np.nan
        out[:, sel] = Z.astype(np.float32)
    return out


def static_pattern(X: np.ndarray, support: np.ndarray, ok: np.ndarray, floor_pct: float = 2.0) -> tuple:
    """(b, P): per-pixel floor b (``floor_pct`` percentile over the usable frames) and static pattern P = time-mean
    of X − b (≥ 0; 0 outside the support). P is the part of the image that does not change: where the sensor is."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        b = np.nanpercentile(X[np.asarray(ok, bool)], floor_pct, axis=0)
        P = np.nanmean(X[np.asarray(ok, bool)] - b[None], axis=0)
    b = np.where(np.isfinite(b) & support, b, 0.0).astype(np.float32)
    P = np.where(np.isfinite(P) & support, np.maximum(P, 0.0), 0.0).astype(np.float32)
    return b, P


def _gain_smooth(A: np.ndarray, P: np.ndarray, w: np.ndarray, sigma) -> tuple:
    """P · G(w·A·P) / G(w·P²): the frames A rebuilt as the static pattern P times a gain that is the local
    (Gaussian ``sigma`` = (frames, px, px)) least-squares fit of A to P."""
    num = ndimage.gaussian_filter((np.where(w > 0, A, 0) * P[None]).astype(np.float32), sigma, mode='nearest', truncate=3.0)
    den = ndimage.gaussian_filter((w * (P * P)[None]).astype(np.float32), sigma, mode='nearest', truncate=3.0)
    floor = 1e-6 * float(den.max()) if den.size and den.max() > 0 else 1.0
    return (P[None] * num / np.maximum(den, floor)).astype(np.float32), den > floor


def rate_denoise(X: np.ndarray, support: np.ndarray, ok: np.ndarray, dt: float, sigma_px: float = 3.0, sigma_s: float = 3.0,
                 floor_pct: float = 2.0, pattern: tuple | None = None) -> tuple:
    """Denoise frames X (T, H, W) by smoothing how fast the signal CHANGES, not the signal.

    Model: X = b + P · a, with b a per-pixel floor, P the static pattern of the image (time-mean of X − b: where the
    sensor is) and a(x, y, t) a gain. P is kept as it is; a is fitted to each frame by local least squares over a
    Gaussian neighbourhood (``sigma_px`` px, ``sigma_s`` seconds). Since P does not depend on time, the fractional
    rate of change (∂X/∂t) / (X − b) = ∂ log a / ∂t is then smooth over that neighbourhood, while the fine spatial
    structure of the image is untouched (a Gaussian blur of X itself would remove it).

    What it assumes: fine structure is fixed in place and only its brightness changes. Fine structure that really
    moves (finer than ``sigma_px``) is removed; a brightness change that spreads or moves over distances larger than
    ``sigma_px`` is kept. ``sigma_s`` also blurs fast onsets.

    Excluded frames (``ok`` False) carry no weight and are bridged. NaN stays NaN. Returns (X_denoised, (b, P))"""
    X = np.asarray(X, np.float32)
    b, P = static_pattern(X, support, ok, floor_pct) if pattern is None else pattern
    w = (np.isfinite(X) & support[None] & np.asarray(ok, bool)[:, None, None]).astype(np.float32)
    Ad, good = _gain_smooth(np.nan_to_num(X - b[None]), P, w, (sigma_s / dt, sigma_px, sigma_px))
    out = np.where(np.isfinite(X) & good, b[None] + Ad, X).astype(np.float32)
    return out, (b, P)


def support_mask(S: np.ndarray, valid_n=None, frac: float = 0.8, min_z: int = 5) -> np.ndarray:
    """(H, W) pixels finite in ≥ ``frac`` of the non-empty frames (and with ≥ ``min_z`` valid planes if given)."""
    fin = np.isfinite(S)
    good = fin.reshape(S.shape[0], -1).any(1)
    m = fin[good].mean(0) >= frac if good.any() else np.zeros(S.shape[1:], bool)
    if valid_n is not None:
        m = m & (np.asarray(valid_n) >= min_z)
    return m


def noise_sd(X: np.ndarray, support: np.ndarray) -> float:
    """Noise SD of one frame from the first difference: MAD(X[t+1] − X[t]) / 0.6745 / √2 over the support."""
    d = (X[1:] - X[:-1])[:, support]
    d = d[np.isfinite(d)]
    return float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2)) if d.size else np.nan


def signal_gate(X, support, lo, hi, frac=(0.35, 0.55), feather_px: float = 3.0) -> np.ndarray:
    """(T, H, W) weights in [0, 1]: 0 below lo + frac[0]·(hi − lo), 1 above lo + frac[1]·(hi − lo), smoothstep
    between, feathered over ``feather_px`` so the gate edge is not a gradient; 0 outside the support."""
    g0, g1 = lo + frac[0] * (hi - lo), lo + frac[1] * (hi - lo)
    z = np.clip((np.nan_to_num(X, nan=g0) - g0) / max(g1 - g0, 1e-9), 0, 1).astype(np.float32)
    z = z * z * (3 - 2 * z)
    z[:, ~support] = 0
    if feather_px > 0:
        z = ndimage.gaussian_filter(z, (0, feather_px, feather_px))
        z[:, ~support] = 0
    return z.astype(np.float32)


def prepare(S: np.ndarray, dt: float, fc: FlowCfg | None = None, valid_n=None, frame_ok=None, support=None,
            levels=None) -> dict:
    """Estimator input from raw frames S (T, H, W; NaN = missing).

    X = frames smoothed over σ_xy inside the support (NaN outside) and, if ``fc.lowpass_hz`` > 0, low-passed along
    time below that frequency (zero-phase); ``mask`` = eroded support, ``ok`` = usable frames, the display range
    (s_lo, s_hi) and the signal gate. ``fc.denoise`` = 'rate' then applies ``rate_denoise``. ``noise`` is the noise SD of one frame BEFORE the temporal low-pass (the
    first-difference estimate assumes noise that is white in time); ``noise_gradient_rms`` passes simulated noise
    through the same low-pass and denoiser, so the threshold τ follows them. ``levels`` = (s_lo, s_hi) reuses a display range
    (so a model movie is gated exactly like the data it imitates)."""
    fc = FlowCfg() if fc is None else fc
    S = np.asarray(S, np.float32)
    if support is None:
        support = support_mask(S, valid_n, fc.support_frac, fc.min_z)
    Xr = np.where(support[None], S, np.nan)
    fin = np.isfinite(Xr[:, support]).mean(1) if support.any() else np.zeros(S.shape[0])
    X = nan_smooth(Xr, (0, fc.sigma_xy, fc.sigma_xy)) if fc.sigma_xy > 0 else Xr.copy()
    X[:, ~support] = np.nan
    noise = noise_sd(X, support)
    lp = float(fc.lowpass_hz or 0.0)
    if lp > 0:
        X = lowpass_time(X, dt, lp, fc.lowpass_order, pixels=support)
    ok = np.ones(S.shape[0], bool) if frame_ok is None else np.asarray(frame_ok, bool).copy()
    ok &= fin >= fc.min_finite
    mask = ndimage.binary_erosion(support, iterations=int(fc.erode_px)) if fc.erode_px > 0 else support.copy()
    if not mask.any():
        mask = support.copy()
    den = None
    if fc.denoise == 'rate':
        X, pat = rate_denoise(X, support, ok, dt, fc.denoise_px, fc.denoise_s, fc.denoise_floor_pct)
        den = dict(pattern=pat[1], px=float(fc.denoise_px), s=float(fc.denoise_s))
    elif fc.denoise not in ('none', None, ''):
        raise ValueError(f"flow.denoise = {fc.denoise!r}: 'none' or 'rate'")
    if levels is None:
        v = X[ok][:, mask]
        v = v[np.isfinite(v)]
        levels = (float(np.percentile(v, fc.display_pct[0])), float(np.percentile(v, fc.display_pct[1]))) if v.size else (0.0, 1.0)
    lo, hi = levels
    return dict(X=X, support=support, mask=mask, ok=ok, dt=float(dt), noise=noise, s_lo=lo, s_hi=hi,
                gate=signal_gate(X, support, lo, hi, fc.gate_frac, fc.gate_feather_px), sigma_xy=float(fc.sigma_xy),
                lowpass_hz=lp, lowpass_order=int(fc.lowpass_order), denoise=den)


# ----------------------------------------------------------------------------- numerics
def _tfilter(A: np.ndarray, sigma_t: float, causal: bool) -> np.ndarray:
    """Gaussian along axis 0: centred, or a half-Gaussian over the past (out[i] uses A[≤ i])."""
    if sigma_t <= 0:
        return np.asarray(A, np.float32)
    if not causal:
        return ndimage.gaussian_filter1d(A, sigma_t, axis=0, mode='nearest', truncate=3.0)
    L = int(3 * sigma_t) + 1
    w = np.exp(-0.5 * (np.arange(L) / sigma_t) ** 2).astype(np.float32)
    w /= w.sum()
    return ndimage.convolve1d(A, w, axis=0, mode='nearest', origin=-(L // 2))


def _window(A: np.ndarray, st: float, sxy: float, causal: bool) -> np.ndarray:
    B = ndimage.gaussian_filter(np.asarray(A, np.float32), (0, sxy, sxy), mode='nearest', truncate=3.0)
    return _tfilter(B, st, causal).astype(np.float32)


def derivatives(inp: dict, sigma_d: float, causal: bool = False) -> dict:
    """Weight-normalised Gaussian smoothing (σ_d in t, y, x) and the derivatives I_t (per frame), I_y, I_x (per px).
    ``causal``: past-only temporal smoothing and a backward difference."""
    X, support, ok = inp['X'], inp['support'], inp['ok']
    w = (support[None] & ok[:, None, None] & np.isfinite(X)).astype(np.float32)
    num = ndimage.gaussian_filter(np.where(w > 0, X, 0).astype(np.float32), (0, sigma_d, sigma_d), mode='nearest', truncate=3.0)
    den = ndimage.gaussian_filter(w, (0, sigma_d, sigma_d), mode='nearest', truncate=3.0)
    num, den = _tfilter(num, sigma_d, causal), _tfilter(den, sigma_d, causal)
    with np.errstate(invalid='ignore', divide='ignore'):
        F = np.where(den >= 0.2, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)
    if causal:
        It = np.zeros_like(F)
        It[1:] = F[1:] - F[:-1]
    else:
        It = np.gradient(F, axis=0).astype(np.float32)
    return dict(I=F, It=It, Iy=np.gradient(F, axis=1).astype(np.float32), Ix=np.gradient(F, axis=2).astype(np.float32), w=w)


def noise_gradient_rms(inp: dict, sigma_d: float, n: int = 24, seed: int = 0) -> float:
    """RMS spatial derivative that pure noise at the measured level produces through the same smoothing (spatial
    σ_xy, the temporal low-pass if one was applied, then the derivative filters)."""
    rng = np.random.default_rng(seed)
    H, W = inp['X'].shape[1:]
    lp = float(inp.get('lowpass_hz', 0.0) or 0.0)
    if lp > 0:
        n = max(n, int(np.ceil(8.0 / (lp * inp['dt']))))    # ≥ 8 periods of the cut-off, so the filter settles
    dn = inp.get('denoise')
    if dn:
        n = max(n, int(np.ceil(10.0 * dn['s'] / inp['dt'])) + 24)
    e = rng.normal(0, 1, (n, H, W)).astype(np.float32)
    if inp.get('sigma_xy', 0) > 0:
        e = ndimage.gaussian_filter(e, (0, inp['sigma_xy'], inp['sigma_xy']))
    noise = inp['noise'] if np.isfinite(inp['noise']) else 0.0
    e *= noise / max(float(e.std()), 1e-12)
    if lp > 0:
        e = lowpass_time(e, inp['dt'], lp, inp.get('lowpass_order', 4))
    if dn:                                                  # noise through the denoiser, with the real pattern
        sup = inp['support']
        e, _ = _gain_smooth(e, dn['pattern'], np.broadcast_to(sup.astype(np.float32), e.shape), (dn['s'] / inp['dt'], dn['px'], dn['px']))
    F = ndimage.gaussian_filter(e, (sigma_d, sigma_d, sigma_d), mode='nearest', truncate=3.0)
    gx = np.gradient(F, axis=2)[max(4, n // 6):-max(4, n // 6)]
    if dn:                                                  # the denoised noise only exists inside the support
        gx = gx[:, inp['mask']]
    return float(np.sqrt(np.mean(gx ** 2)))


def solve(inp: dict, fc: FlowCfg, causal: bool = False, tau: float | None = None) -> dict:
    """The local fit. Returns u_x, u_y (µm/s, NaN where no estimate), cls (0 / 1 / 2), conf = λ2 / (λ2 + τ), r2
    (fraction of the windowed I_t² the fit explains) and tau."""
    der = derivatives(inp, fc.sigma_d, causal)
    if tau is None:
        tau = (fc.grad_mult * noise_gradient_rms(inp, fc.sigma_d)) ** 2
    w = der['w'] * inp['gate']
    den = _window(w, fc.sigma_w_t, fc.sigma_w_xy, causal)
    good = den >= fc.min_cov
    inv = np.where(good, 1.0 / np.maximum(den, 1e-12), 0.0).astype(np.float32)

    def mom(A):
        return _window(A * w, fc.sigma_w_t, fc.sigma_w_xy, causal) * inv

    Ix, Iy, It = der['Ix'], der['Iy'], der['It']
    a, b, d = mom(Ix * Ix), mom(Ix * Iy), mom(Iy * Iy)
    bx, by, tt = -mom(Ix * It), -mom(Iy * It), mom(It * It)
    del der
    h = 0.5 * (a + d)
    r = np.sqrt(np.maximum(0.25 * (a - d) ** 2 + b ** 2, 0))
    l1, l2 = h + r, np.maximum(h - r, 0)
    ex = np.where(np.abs(b) > 1e-12, b, np.where(a >= d, 1.0, 0.0))
    ey = np.where(np.abs(b) > 1e-12, l1 - a, np.where(a >= d, 0.0, 1.0))
    nrm = np.maximum(np.hypot(ex, ey), 1e-12)
    ex, ey = ex / nrm, ey / nrm
    cls = np.where(l2 > tau, 2, np.where(l1 > tau, 1, 0)).astype(np.int8)
    cls[~good] = 0
    lam = fc.ridge * float(np.mean((a + d)[good])) if good.any() else 1e-6
    ar, dr = a + lam, d + lam
    det = np.maximum(ar * dr - b * b, 1e-20)
    fx, fy = (dr * bx - b * by) / det, (ar * by - b * bx) / det           # full solve
    s = (ex * bx + ey * by) / np.maximum(ex * ex * ar + 2 * ex * ey * b + ey * ey * dr, 1e-20)   # along e1
    sx = np.where(cls == 2, fx, np.where(cls == 1, s * ex, np.nan))
    sy = np.where(cls == 2, fy, np.where(cls == 1, s * ey, np.nan))
    x0, y0 = np.nan_to_num(sx), np.nan_to_num(sy)
    res = tt - 2 * (bx * x0 + by * y0) + a * x0 * x0 + 2 * b * x0 * y0 + d * y0 * y0
    with np.errstate(invalid='ignore', divide='ignore'):
        r2 = np.where(tt > 0, 1 - res / tt, np.nan)
    f = PX_UM / inp['dt']
    m = inp['mask'][None] & inp['ok'][:, None, None] & (cls > 0)
    return dict(u_x=np.where(m, sx * f, np.nan).astype(np.float32), u_y=np.where(m, sy * f, np.nan).astype(np.float32),
                cls=np.where(m, cls, 0).astype(np.int8), conf=np.where(m, l2 / (l2 + tau), 0).astype(np.float32),
                r2=np.where(m, r2, np.nan).astype(np.float32), tau=float(tau))


def lag_s(fc: FlowCfg, dt: float) -> float:
    """Mean lag of the past-only field: that of the half-Gaussian window, σ_t √(2/π) frames."""
    return float(fc.sigma_w_t * np.sqrt(2 / np.pi) * dt)


def estimate(inp: dict, fc: FlowCfg | None = None, causal: bool = True, log=None) -> dict:
    """Centred field (+ the past-only one if ``causal``) of a prepared input: dict(centred, causal, tau, lag_s)."""
    fc = FlowCfg() if fc is None else fc
    c = solve(inp, fc, causal=False)
    if log:
        log(f"[flowdyn] centred field: {np.isfinite(c['u_x']).mean():.2%} of voxels, τ = {c['tau']:.3g}")
    out = dict(centred=c, tau=c['tau'], lag_s=lag_s(fc, inp['dt']))
    if causal:
        out['causal'] = solve(inp, fc, causal=True, tau=c['tau'])
    return out


def flow_of_movie(S: np.ndarray, like: dict, fc: FlowCfg | None = None, smoothed: bool = True) -> dict:
    """Centred field of a movie S (T, H, W) run through exactly the pipeline of ``like`` (a prepared input or a flow
    bundle): same support, usable frames, display range (hence gate thresholds), noise level and τ. Used for the
    model movies of ``kinetics``, so a model is judged through the same lens as the data. ``smoothed``: S is already
    spatially smoothed, low-passed and denoised (built from the bundle's X), so none of these is applied again."""
    from dataclasses import replace
    fc = FlowCfg() if fc is None else fc
    inp = prepare(S, like['dt'], replace(fc, sigma_xy=0.0, lowpass_hz=0.0, denoise='none') if smoothed else fc, frame_ok=like['ok'],
                  support=like['support'], levels=(like['s_lo'], like['s_hi']))
    inp['mask'] = like['mask']
    inp['noise'] = like['noise']
    return solve(inp, fc, causal=False, tau=like.get('tau'))


def flow_1d(S: np.ndarray, dt: float, fc: FlowCfg | None = None, gate_frac: float = 0.15) -> np.ndarray:
    """The plain estimator along one axis, for kymographs S (T, W) of noise-free scenarios: u_x = −⟨S_x S_t⟩ / ⟨S_x²⟩
    with the same derivative and window widths as the 2-D fit (µm/s). Blank where the signal is below ``gate_frac``
    of the maximum (as the signal gate does) or where there is no gradient in the window."""
    fc = FlowCfg() if fc is None else fc
    F = ndimage.gaussian_filter(np.asarray(S, float), (fc.sigma_d, fc.sigma_d), mode='nearest')
    St, Sx = np.gradient(F, axis=0), np.gradient(F, axis=1)
    w = (F >= gate_frac * F.max()).astype(float)
    win = lambda A: ndimage.gaussian_filter(A, (fc.sigma_w_t, fc.sigma_w_xy), mode='nearest')      # noqa: E731
    num, den, cov = win(Sx * St * w), win(Sx * Sx * w), win(w)
    with np.errstate(invalid='ignore', divide='ignore'):
        u = -num / den * PX_UM / dt
    u[(cov < 0.5) | (den < 1e-12 * np.nanmax(den))] = np.nan
    return u
