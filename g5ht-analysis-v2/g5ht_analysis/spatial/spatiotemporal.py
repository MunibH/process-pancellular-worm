"""2-D (time × anterior-posterior) coupling of the g5HT kymograph to locomotion
(notebook ``notebooks/04_spatiotemporal_coupling.ipynb``; heavy stages run in ``g5ht-analysis spatiotemporal`` under Slurm).

Question: the 1-D analysis relates one global trace S(t) to locomotion. The kymograph K(x, t) adds the A-P axis
(straightened-body bins, 1.08 µm, nose at bin 33.3, head only: ≈ −36 … +143 µm). Which features of the
spatiotemporal pattern — the overall level, its rate of change, the A-P gradient, how far posterior the signal
extends, where its front sits, how fast the pattern reshapes — relate to locomotion, and does any of them carry
information beyond the mean level?

Normalisation (z_pooled, as in norm_decode): one scale for every worm, the RMS over all 14 worms of the per-worm SD
of the kymograph's A-P mean (``nd.worm_stats(worms, 'K')``). Two centrings with distinct roles:

    K_abs  = kymo / scale                      baseline-relative level (0 = pre-encounter baseline): used only
                                               where the hypothesis is about absolute level (extent E_θ, front x_f,
                                               decay length λ, "reaches location x*" gating)
    K_fluc = (kymo − column time-mean) / scale fluctuations: every covariance, gain, encoding and decoding analysis
    K_abs  = μ(x) + K_fluc                     μ(x) is descriptive only (column geometry, bleaching and the
                                               arbitrary GFP baseline window confound it)

Spatial resolution: pooled analyses use the common support (bins finite in ≥ 80 % of non-empty frames in every
worm, ≈ −2 … +143 µm) coarsened to 6-bin (6.5 µm) steps, B ≈ 22. Per-worm figures show each worm's own support.
Smoothed versions ``Ks_*`` are low-passed at 0.2 Hz per column (the behaviour low-pass) and Gaussian-smoothed by one
coarse bin along x. Behaviour: ``vel_lp``, ``speed_lp``, ``vel_int`` and the forward/pause/reverse states.

Lag convention in the maps: L > 0 means the behaviour precedes the signal by L s (the signal lags behaviour).

Scale-sensitive readouts (pooled-SD units; they shrink with the signal): m0, dm0/dt, grad, E_θ, gain maps G, per-bin
encoding gain(x) and sd_beh(x), triggered amplitudes A(x), sd_space (decoding). Scale-free (reported alongside):
r, R², AUC, rank-1 share, x_cm, width, λ, x_f, τ(x), lag(x), ρ.

    worms = nd.load_all(); preps = prepare(worms)                       # ~seconds
    F = spatial_features(preps['worm001'])                              # per-worm feature table
    G = gain_map(preps['worm001'], 'vel_lp')                            # A-P × lag gain map with FWER null
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from ..behavior import normalization as nd
from ..behavior import scale_metrics as sm
from ..common import stats as _stats
from ..common.io import load_npz, save_npz  # noqa: F401  (re-exported: st.save_npz / st.load_npz)
from ..common.paths import cache_dir as _cache_dir
from ..common.registry import ALL as _REGISTRY, EXCLUDE_FIT
from ..common.signals import fill_gaps_cols as _fill_gaps_cols_common, fill_short_gaps as _fill_short_gaps, runs as _runs, savgol as _savgol  # noqa: F401
from ..common.stats import auc_rank as _auc_rank, shift_idx as _shift_idx  # noqa: F401
from ..common.style import GROUP_COLORS, GROUPS, STATE_COLORS  # noqa: F401

CACHE_DIR = _cache_dir('spatiotemporal')   # cache/spatiotemporal (ST_CACHE_DIR overrides)
METHOD = 'z_pooled'

BIN_UM = 1.08                   # µm per native kymograph bin (bin_hw 3 × 0.36 µm)
NOSE_BIN = 33.3                 # straightening grid: nose_len 100 px / bin_hw 3
COARSE = 6                      # native bins per coarse bin (6.5 µm)
SUPPORT_FRAC = 0.8              # a bin is in a worm's support when finite in ≥ this fraction of non-empty frames
MIN_NATIVE = 3                  # finite native bins needed for a coarse value
LP_HZ = 0.2                     # temporal low-pass of Ks (same as velocity)
MAX_GAP_S = 5.0
THETAS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)   # thresholds on K_abs (pooled-SD units); THETA_TEST is the pre-declared one
THETA_TEST = 1.0
THETA0 = 0.5                    # weight threshold for the centre of mass / width
DEFINED_MULT = 2.0              # shape features need max_x Ks_abs > DEFINED_MULT · max_x noise(x)
DERIV_WIN_S = 5.0               # Savitzky-Golay window of the time derivatives
DELTA_S = 5.0                   # pattern-decorrelation lag
LAGS_S = np.arange(-30.0, 60.1, 1.0)
XCORR_MAX_S = 10.0              # lag(x) search range against m0
HP_S = 60.0                     # high-pass period for the autocorrelation time scale
MIN_SHIFT_S = 60.0
N_STRATA = 10                   # m0 strata of the stratified gating null
MIN_COND_FRAC = 0.15            # both gating conditions need ≥ this fraction of the samples
MIN_STRATUM_N = 10              # and ≥ this many frames per condition inside an m0 stratum
HAZARD_S = 10.0                 # reversal-onset hazard horizon
CROSS_HOLD_S = 5.0              # a crossing needs ≥ this long below before and above after
# EXCLUDE_FIT comes from the registry (worms.csv in_fits = 0): ctrl001, 72 s, too short for blocks, 60 s shifts and lags
BEH_VARS = ('vel_lp', 'speed_lp')
BEH_LABELS = {'vel_lp': 'velocity', 'speed_lp': 'speed', 'vel_int': 'velocity (30 s integral)',
              'is_reverse': 'P(reverse)', 'is_forward': 'P(forward)', 'is_pause': 'P(pause)'}
EVENTS = {'reverse': -1, 'forward': 1, 'pause': 0}
GATE_VARS = ('is_reverse', 'vel_lp', 'speed_lp')
DEC_TARGETS = ('vel_lp', 'vel_int', 'speed_lp', 'is_reverse')
DEC_LAGS_S = nd.DEC_LAGS_S
N_BANDS = 3                     # A-P bands (anterior / middle / posterior) of the residual used in the nested decoders
ENC_MODELS = ('leaky', 'split')
T_COLS = ('t', 'vel_lp', 'speed_lp', 'vel_int', 'state', 'is_forward', 'is_pause', 'is_reverse', 'head_curv_lp', 'head_move')

SCALE_SENSITIVE = {'m0': True, 'dm0': True, 'grad': True, 'E': True, 'G': True, 'gain': True, 'sd_beh': True,
                   'A': True, 'sd_space': True, 'gate': True, 'sd_artifact': True,
                   'r': False, 'r2': False, 'auc': False, 'share1': False, 'x_cm': False, 'width': False,
                   'lam': False, 'xf': False, 'tau': False, 'lag': False, 'rho': False, 'latency': False}


# ----------------------------------------------------------------------------- A. preparation
def ap_um(bins) -> np.ndarray:
    """A-P position (µm from the nose, posterior positive) of native bin indices."""
    return (np.asarray(bins, float) - NOSE_BIN) * BIN_UM


def worm_support(kymo: np.ndarray, frac: float = SUPPORT_FRAC) -> np.ndarray:
    """(W,) bins finite in ≥ ``frac`` of the frames that are not entirely empty."""
    good = ~np.isnan(kymo).all(1)
    return np.isfinite(kymo[good]).mean(0) >= frac if good.any() else np.zeros(kymo.shape[1], bool)


def common_support(worms: dict, frac: float = SUPPORT_FRAC) -> np.ndarray:
    """(W,) bins in every worm's support."""
    m = None
    for W in worms.values():
        s = worm_support(W['kymo'], frac)
        m = s if m is None else (m & s)
    return m


def coarse_edges(support: np.ndarray, n: int = COARSE) -> np.ndarray:
    """Start indices of the coarse bins covering the support from its anterior edge (a short last bin is dropped)."""
    ix = np.flatnonzero(support)
    starts = np.arange(ix[0], ix[-1] + 1, n)
    return starts[starts + MIN_NATIVE - 1 <= ix[-1]]


def coarsen(K: np.ndarray, starts: np.ndarray, n: int = COARSE) -> tuple:
    """(T, B) nan-mean of ``n`` native bins per coarse bin (≥ MIN_NATIVE finite), and the bin centres in µm."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        cols, x = [], []
        for s in starts:
            blk = K[:, s:s + n]
            v = np.nanmean(blk, 1)
            v[np.isfinite(blk).sum(1) < MIN_NATIVE] = np.nan
            cols.append(v)
            x.append(ap_um(np.arange(s, min(s + n, K.shape[1]))).mean())
    return np.column_stack(cols), np.array(x)


def noise_floor(K: np.ndarray) -> np.ndarray:
    """(B,) frame-to-frame noise per bin: MAD of the first difference / √2 (pooled-SD units when K is normalised)."""
    d = np.diff(K, axis=0)
    out = np.full(K.shape[1], np.nan)
    for b in range(K.shape[1]):
        v = d[:, b][np.isfinite(d[:, b])]
        if v.size > 10:
            out[b] = 1.4826 * np.median(np.abs(v - np.median(v))) / np.sqrt(2)
    return out


def _gauss_x(K: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """NaN-aware Gaussian smoothing along the bin axis (normalised convolution)."""
    from scipy.ndimage import gaussian_filter1d
    v = np.where(np.isfinite(K), K, 0.0)
    w = np.isfinite(K).astype(float)
    num = gaussian_filter1d(v, sigma, axis=1, mode='nearest')
    den = gaussian_filter1d(w, sigma, axis=1, mode='nearest')
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / den
    out[den < 0.3] = np.nan
    return out


def smooth(K: np.ndarray, dt: float, lp_hz: float = LP_HZ, sigma_x: float = 1.0) -> np.ndarray:
    """Per-column zero-phase low-pass (gaps ≤ MAX_GAP_S filled) then a one-bin Gaussian along x."""
    Kt = np.column_stack([nd.lowpass(K[:, b], dt, lp_hz, max_gap_s=MAX_GAP_S) for b in range(K.shape[1])])
    return _gauss_x(Kt, sigma_x) if sigma_x > 0 else Kt


def kymo_scale(worms: dict, method: str = METHOD) -> float:
    """The one pooled scale of the kymograph (RMS over worms of the SD of the A-P mean trace)."""
    return float(nd.norm_table(nd.worm_stats(worms, 'K'), method)['scale'].iloc[0])


FUT_S = (2.0, 17.0)             # vel_fut: mean velocity over t + 2 ... t + 17 s (the 'upcoming behaviour' target)


def future_mean(v: np.ndarray, dt: float, window_s=FUT_S) -> np.ndarray:
    """Mean of ``v`` over the future window (t + a, t + b]; NaN when fewer than 70 % of the window is inside the
    recording and finite."""
    a, b = int(round(window_s[0] / dt)), int(round(window_s[1] / dt))
    out = np.full(v.size, np.nan)
    for t in range(v.size):
        seg = v[t + a:t + b + 1]
        if seg.size >= 0.7 * (b - a + 1) and np.isfinite(seg).mean() >= 0.7:
            out[t] = np.nanmean(seg)
    return out


def behaviour_table(W: dict) -> pd.DataFrame:
    D = W['D']
    T = pd.DataFrame({c: D[c].to_numpy(float) for c in T_COLS})
    T['velocity'] = D['velocity'].to_numpy(float)
    T['vel_fut'] = future_mean(T['vel_lp'].to_numpy(float), W['dt'])
    from ..reversals.states import add_state_columns          # persistent forward / pause / reverse labels
    add_state_columns(T, T['velocity'].to_numpy(float), W['dt'])
    T.attrs['dt'] = W['dt']
    return T


def prepare(worms: dict, method: str = METHOD, frac: float = SUPPORT_FRAC) -> dict:
    """{name: P}. P holds the coarse kymographs on the common support (``K_abs``, ``K_fluc``, smoothed ``Ks_abs``,
    ``Ks_fluc``; (T, B)), their bin centres ``x`` (µm from nose), the noise floor, the static profile ``mu``, the
    native-resolution kymographs on the worm's own support for display (``K_abs_native``, ``K_fluc_native``,
    ``x_native``, ``support``), the behaviour table ``T``, ``dt`` and ``group``."""
    scale = kymo_scale(worms, method)
    common = common_support(worms, frac)
    starts = coarse_edges(common)
    out = {}
    for n, W in worms.items():
        k = np.asarray(W['kymo'], float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mu_native = np.nanmean(k, 0, keepdims=True)
        own = worm_support(k, frac)
        Kabs_n = np.where(own[None], k / scale, np.nan)
        Kfl_n = np.where(own[None], (k - mu_native) / scale, np.nan)
        K_abs, x = coarsen(k / scale, starts)
        K_fluc, _ = coarsen((k - mu_native) / scale, starts)
        P = dict(name=n, group=W['group'], dt=W['dt'], scale=scale, x=x, starts=starts,
                 K_abs=K_abs, K_fluc=K_fluc, Ks_abs=smooth(K_abs, W['dt']), Ks_fluc=smooth(K_fluc, W['dt']),
                 noise=noise_floor(K_fluc), mu=np.nanmean(K_abs, 0),
                 K_abs_native=Kabs_n, K_fluc_native=Kfl_n, x_native=ap_um(np.arange(k.shape[1])), support=own,
                 angles=np.asarray(W['angles'], float), T=behaviour_table(W), common=common)
        out[n] = P
    return out


def by_group(preps: dict, group: str) -> list:
    return [n for n, P in preps.items() if P['group'] == group]


def fit_names(preps: dict) -> list:
    return [n for n in preps if n not in EXCLUDE_FIT]


# ----------------------------------------------------------------------------- B. structure
def separability(K: np.ndarray) -> dict:
    """SVD of the fluctuation kymograph (NaNs → 0 after centring) and the residual after regressing every bin on
    the A-P mean m0: K(x,t) = β(x)·m0(t) + R(x,t). Returns s, share (variance fraction per component), share1,
    temporal1 (T,), spatial1 (B,), m0, beta, R."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Kc = K - np.nanmean(K, 0, keepdims=True)
        Z = np.where(np.isfinite(Kc), Kc, 0.0)
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        share = s ** 2 / np.sum(s ** 2) if s.size else s
        m0 = np.nanmean(K, 1)
        m0[np.isfinite(K).mean(1) < 0.7] = np.nan
        mc = m0 - np.nanmean(m0)
        beta = np.full(K.shape[1], np.nan)
        R = np.full_like(K, np.nan)
        for b in range(K.shape[1]):
            ok = np.isfinite(Kc[:, b]) & np.isfinite(mc)
            if ok.sum() > 10 and np.var(mc[ok]) > 0:
                beta[b] = np.sum(Kc[ok, b] * mc[ok]) / np.sum(mc[ok] ** 2)
                R[ok, b] = Kc[ok, b] - beta[b] * mc[ok]
    u1 = U[:, 0] if s.size else np.full(K.shape[0], np.nan)
    v1 = Vt[0] if s.size else np.full(K.shape[1], np.nan)
    if s.size and np.nansum(v1) < 0:                       # sign: spatial mode positive on average
        u1, v1 = -u1, -v1
    return dict(s=s, share=share, share1=float(share[0]) if s.size else np.nan, temporal1=u1 * (s[0] if s.size else 1),
                spatial1=v1, m0=m0, beta=beta, R=R)


def _deriv(y: np.ndarray, dt: float, win_s: float = DERIV_WIN_S) -> np.ndarray:
    return _savgol(np.asarray(y, float), int(round(win_s / dt)), dt, deriv=1)


def spatial_features(P: dict, thetas=THETAS) -> pd.DataFrame:
    """Per-frame spatial features (see the module docstring for roles):
      m0, dm0        A-P mean of Ks_fluc and its time derivative (pooled SD, pooled SD/s)
      grad           OLS slope of Ks_fluc on x (pooled SD per 100 µm)
      defined        max_x Ks_abs > DEFINED_MULT · max_x noise: the shape features below are NaN otherwise
      x_cm, width    centre of mass and spread (µm) of W = max(Ks_abs − THETA0, 0)
      lam            decay length (µm) posterior of the peak: distance to the 1/e level between peak and the row floor
      E_<θ>          extent (µm) above θ;  xf_<θ> posterior edge (µm) of the largest suprathreshold run;
      cens_<θ>       that run reaches the posterior edge of the field (the front is beyond it; xf unreliable);  vf_<θ> front speed (µm/s, NaN when censored)
      rho            pattern decorrelation over DELTA_S: 1 − corr_x(P(·,t), P(·,t+Δ)), P = Ks_fluc − m0"""
    dt, x = P['dt'], P['x']
    Ks, Ka = P['Ks_fluc'], P['Ks_abs']
    T, B = Ks.shape
    dx = float(np.median(np.diff(x)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        fin = np.isfinite(Ks).mean(1)
        m0 = np.nanmean(Ks, 1)
        m0[fin < 0.7] = np.nan
        xc = x - x.mean()
        Kc = Ks - np.nanmean(Ks, 1, keepdims=True)
        wx = np.where(np.isfinite(Kc), xc[None], np.nan)
        grad = np.nansum(np.nan_to_num(Kc) * np.nan_to_num(wx), 1) / np.nansum(wx ** 2, 1) * 100.0
        grad[fin < 0.7] = np.nan
        noise_max = np.nanmax(P['noise'])
        peak = np.nanmax(Ka, 1)
        defined = np.isfinite(peak) & (peak > DEFINED_MULT * noise_max) & (fin >= 0.7)
        Wt = np.clip(Ka - THETA0, 0, None)
        Wt = np.where(np.isfinite(Wt), Wt, 0.0)
        sw = Wt.sum(1)
        x_cm = np.where(sw > 0, (Wt * x[None]).sum(1) / np.where(sw > 0, sw, 1), np.nan)
        width = np.sqrt(np.where(sw > 0, (Wt * (x[None] - x_cm[:, None]) ** 2).sum(1) / np.where(sw > 0, sw, 1), np.nan))
        lam = np.full(T, np.nan)
        for t in np.flatnonzero(defined):
            row = Ka[t]
            p = int(np.nanargmax(row))
            floor = np.nanpercentile(row, 5)
            level = floor + (row[p] - floor) / np.e
            below = np.flatnonzero(row[p + 1:] < level)
            if below.size:
                lam[t] = x[p + 1 + below[0]] - x[p]
        F = {'m0': m0, 'dm0': _deriv(m0, dt), 'grad': grad, 'defined': defined.astype(float),
             'x_cm': np.where(defined, x_cm, np.nan), 'width': np.where(defined, width, np.nan), 'lam': lam}
        for th in thetas:
            above = np.isfinite(Ka) & (Ka > th)
            E = above.sum(1) * dx
            E = np.where(fin >= 0.7, E, np.nan).astype(float)
            xf, cens = np.full(T, np.nan), np.zeros(T, bool)
            for t in np.flatnonzero(fin >= 0.7):
                runs = _runs(above[t])
                if not runs:
                    continue
                a, b = max(runs, key=lambda r: r[1] - r[0])
                xf[t] = x[b - 1]
                cens[t] = b == B                      # the run reaches the posterior edge: the front is beyond the field
            vf = _deriv(np.where(cens, np.nan, xf), dt)
            tag = _th(th)
            F[f'E_{tag}'], F[f'xf_{tag}'], F[f'cens_{tag}'], F[f'vf_{tag}'] = E, xf, cens.astype(float), vf
        Pt = Kc
        k = int(round(DELTA_S / dt))
        rho = np.full(T, np.nan)
        for t in range(T - k):
            a, b = Pt[t], Pt[t + k]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 0.7 * B and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
                rho[t] = 1 - np.corrcoef(a[ok], b[ok])[0, 1]
        F['rho'] = rho
        F['dm0_abs'] = np.abs(F['dm0'])
    F = pd.DataFrame(F)
    F.attrs.update(dt=dt, x=x, thetas=tuple(thetas))
    return F


def _th(th: float) -> str:
    return f'{th:g}'.replace('.', 'p')


def feat_label(col: str) -> str:
    base = {'m0': 'm0 (A-P mean, pooled SD)', 'dm0': 'dm0/dt (pooled SD/s)', 'dm0_abs': '|dm0/dt| (pooled SD/s)',
            'grad': 'A-P gradient (SD / 100 µm)', 'x_cm': 'centre of mass (µm)', 'width': 'width (µm)',
            'lam': 'decay length λ (µm)', 'rho': 'pattern decorrelation ρ (5 s)'}
    if col in base:
        return base[col]
    kind, tag = col.split('_', 1)
    th = tag.replace('p', '.')
    return {'E': f'extent above {th} (µm)', 'xf': f'front position, θ={th} (µm)', 'vf': f'front speed, θ={th} (µm/s)',
            'cens': f'front censored, θ={th}'}[kind]


def timescales(K: np.ndarray, dt: float, sep: dict = None) -> dict:
    """Per-bin time scale τ(x) (first lag where the autocorrelation of the 1/HP_S Hz-high-passed bin falls below 1/e),
    lag(x) of each bin against m0 (argmax of the cross-correlation within ±XCORR_MAX_S; > 0 = the bin lags m0)
    and the propagation speed 1/slope of lag(x) on x (µm/s), reported when |r| of that fit > 0.5."""
    T, B = K.shape
    sep = sep or separability(K)
    m0 = sep['m0']
    kmax = int(round(XCORR_MAX_S / dt))
    tau, lag = np.full(B, np.nan), np.full(B, np.nan)
    for b in range(B):
        y = _fill_short_gaps(K[:, b], int(round(MAX_GAP_S / dt)))
        ok = np.isfinite(y)
        if ok.sum() < 60:
            continue
        slow = nd.lowpass(y, dt, 1.0 / HP_S)
        h = np.where(ok & np.isfinite(slow), y - slow, np.nan)
        ac = _acf(h, int(round(120.0 / dt)))
        below = np.flatnonzero(ac < 1 / np.e)
        tau[b] = below[0] * dt if below.size else np.nan
        cc = np.array([_corr_lag(m0, K[:, b], L) for L in range(-kmax, kmax + 1)])
        if np.isfinite(cc).any():
            lag[b] = (np.nanargmax(cc) - kmax) * dt
    speed, rfit = np.nan, np.nan
    return dict(tau=tau, lag=lag, speed=speed, r_fit=rfit)


def propagation(lag: np.ndarray, x: np.ndarray) -> dict:
    ok = np.isfinite(lag) & np.isfinite(x)
    if ok.sum() < 5:
        return dict(speed=np.nan, r_fit=np.nan, slope=np.nan)
    slope, _ = np.polyfit(x[ok], lag[ok], 1)
    r = np.corrcoef(x[ok], lag[ok])[0, 1]
    return dict(slope=slope, r_fit=r, speed=1.0 / slope if abs(r) > 0.5 and slope != 0 else np.nan)


def _acf(h: np.ndarray, kmax: int) -> np.ndarray:
    h = h - np.nanmean(h)
    v = np.nanmean(h * h)
    out = np.full(kmax + 1, np.nan)
    for k in range(min(kmax, max(h.size - 21, 0)) + 1):          # short recordings: lags up to the length − 20
        a, b = h[:h.size - k], h[k:]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 20 and v > 0:
            out[k] = np.mean(a[ok] * b[ok]) / v
    return out


def _corr_lag(a: np.ndarray, b: np.ndarray, L: int) -> float:
    """corr(a(t), b(t + L)) over complete pairs (L > 0: b lags a)."""
    if L >= 0:
        aa, bb = a[:a.size - L] if L else a, b[L:]
    else:
        aa, bb = a[-L:], b[:b.size + L]
    ok = np.isfinite(aa) & np.isfinite(bb)
    if ok.sum() < 30 or np.std(aa[ok]) == 0 or np.std(bb[ok]) == 0:
        return np.nan
    return float(np.corrcoef(aa[ok], bb[ok])[0, 1])


# ----------------------------------------------------------------------------- C. coupling maps
def _lagged_stats(K: np.ndarray, v: np.ndarray, lags: np.ndarray) -> tuple:
    """G(x, L) = cov(K(x,t), v(t−L)) / SD(v) and r(x, L), over complete pairs (v standardised beforehand)."""
    T, B = K.shape
    G, r = np.full((B, lags.size), np.nan), np.full((B, lags.size), np.nan)
    for j, L in enumerate(lags):
        vs = np.roll(v, L)
        if L > 0:
            vs[:L] = np.nan
        elif L < 0:
            vs[L:] = np.nan
        ok = np.isfinite(K) & np.isfinite(vs)[:, None]
        n = ok.sum(0)
        if (n < 30).all():
            continue
        Kz = np.where(ok, K, 0.0)
        Vz = np.where(ok, vs[:, None], 0.0)
        km, vm = Kz.sum(0) / n, Vz.sum(0) / n
        Kd = np.where(ok, K - km, 0.0)
        Vd = np.where(ok, vs[:, None] - vm, 0.0)
        cov = (Kd * Vd).sum(0) / n
        sk, sv = np.sqrt((Kd ** 2).sum(0) / n), np.sqrt((Vd ** 2).sum(0) / n)
        with np.errstate(invalid='ignore', divide='ignore'):
            G[:, j] = np.where(n >= 30, cov / sv, np.nan)
            r[:, j] = np.where(n >= 30, cov / (sk * sv), np.nan)
    return G, r


def gain_map(P: dict, var: str = 'vel_lp', lags_s=LAGS_S, n_shift: int = 200, seed: int = 0, deriv: bool = False,
             K: np.ndarray = None) -> dict:
    """A-P × lag map of the gain G (pooled SD of K_fluc per SD of the behaviour; scale-sensitive) and r. Null: the
    kymograph circularly shifted in time (≥ MIN_SHIFT_S), the full map recomputed, and max |G| and max |r| over the
    map kept (family-wise thresholds ``fwer_G``, ``fwer_r``). Also the pre-declared scalars at the best lag:
    peak |G|, its A-P position, the A-P slope of G(x) and the anterior-minus-posterior difference, with nulls.
    ``deriv`` uses ∂Ks_fluc/∂t instead of K_fluc (temporal increase / decrease vs behaviour)."""
    dt, x = P['dt'], P['x']
    if K is None:
        K = np.column_stack([_deriv(P['Ks_fluc'][:, b], dt) for b in range(len(x))]) if deriv else P['K_fluc']
    v = P['T'][var].to_numpy(float)
    v = (v - np.nanmean(v)) / np.nanstd(v)
    lags = np.round(np.asarray(lags_s) / dt).astype(int)
    G, r = _lagged_stats(K, v, lags)
    rng = np.random.default_rng(seed)
    null = [_lagged_stats(np.roll(K, s, axis=0), v, lags) for s in _shift_idx(K.shape[0], dt, n_shift, rng)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        nG = np.array([np.nanmax(np.abs(g)) for g, _ in null])
        nr = np.array([np.nanmax(np.abs(c)) for _, c in null])
        sc = _map_scalars(G, x)
        null_sc = pd.DataFrame([_map_scalars(g, x) for g, _ in null])
    out = dict(var=var, deriv=deriv, lags_s=np.asarray(lags_s), x=x, G=G, r=r, null_max_G=nG, null_max_r=nr,
               fwer_G=np.nanpercentile(nG, 95), fwer_r=np.nanpercentile(nr, 95))
    for k, val in sc.items():
        out[k] = val
        nv = null_sc[k].to_numpy(float)
        nv = nv[np.isfinite(nv)]
        out[f'{k}_null95'] = np.percentile(np.abs(nv), 95) if nv.size else np.nan
        out[f'{k}_p'] = (1 + np.sum(np.abs(nv) >= abs(val))) / (1 + nv.size) if nv.size and np.isfinite(val) else np.nan
    return out


def _map_scalars(G: np.ndarray, x: np.ndarray) -> dict:
    """Peak |G| over the map, the A-P position and lag of the peak, and at that lag the A-P slope of G(x)
    (per 100 µm) and anterior-third minus posterior-third mean."""
    if not np.isfinite(G).any():
        return dict(peak_G=np.nan, peak_x=np.nan, peak_lag_idx=np.nan, slope_G=np.nan, ant_minus_post=np.nan)
    b, j = np.unravel_index(np.nanargmax(np.abs(G)), G.shape)
    g = G[:, j]
    ok = np.isfinite(g)
    slope = np.polyfit(x[ok], g[ok], 1)[0] * 100 if ok.sum() > 3 else np.nan
    third = max(1, len(x) // 3)
    return dict(peak_G=G[b, j], peak_x=x[b], peak_lag_idx=j, slope_G=slope,
                ant_minus_post=np.nanmean(g[:third]) - np.nanmean(g[-third:]))


def _eta_windows(K: np.ndarray, ons: np.ndarray, dt: float) -> tuple:
    """(n_ok, L, B) baseline-subtracted windows around onsets, and the relative-time axis."""
    lo, hi = int(round(sm.ETA_WIN_S[0] / dt)), int(round(sm.ETA_WIN_S[1] / dt))
    rel = np.arange(lo, hi + 1) * dt
    ix = np.asarray(ons, int)[:, None] + np.arange(lo, hi + 1)[None]
    ok = (ix >= 0).all(1) & (ix < K.shape[0]).all(1)
    if not ok.any():
        return np.empty((0, rel.size, K.shape[1])), rel
    w = K[ix[ok]]                                                     # (n, L, B)
    base = (rel >= sm.ETA_BASE_S[0]) & (rel <= sm.ETA_BASE_S[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        w = w - np.nanmean(w[:, base], 1, keepdims=True)
        good = np.mean(np.isfinite(w), (1, 2)) > 0.7
    return w[good], rel


def eta_kymo(P: dict, event: str = 'reverse', n_shift: int = 200, seed: int = 0, K: np.ndarray = None) -> dict:
    """Onset-triggered kymograph (B, L) of K_fluc for one behavioural state onset (``sm.onsets``: ≥ 1 s in the
    state, ≥ 10 s apart), per-bin amplitude A(x) = mean over sm.ETA_RESP_S (pooled SD), per-bin latency (s) to half
    of A(x), and the shift null of A(x) (onset train circularly shifted): per-bin 95 % band and the family-wise
    max |A| threshold."""
    dt, x = P['dt'], P['x']
    K = P['K_fluc'] if K is None else K
    st = P['T']['state'].to_numpy(float)
    ons = sm.onsets(st, EVENTS[event], dt)
    w, rel = _eta_windows(K, ons, dt)
    resp = (rel >= sm.ETA_RESP_S[0]) & (rel <= sm.ETA_RESP_S[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        M = np.nanmean(w, 0).T if len(w) else np.full((len(x), rel.size), np.nan)          # (B, L)
        A = np.nanmean(M[:, resp], 1)
        rng = np.random.default_rng(seed)
        n = K.shape[0]
        nullA = []
        for s in _shift_idx(n, dt, n_shift, rng):
            ws, _ = _eta_windows(K, (ons + s) % n, dt)
            nullA.append(np.nanmean(np.nanmean(ws, 0).T[:, resp], 1) if len(ws) else np.full(len(x), np.nan))
        nullA = np.array(nullA) if nullA else np.full((0, len(x)), np.nan)
        lat = np.full(len(x), np.nan)
        post = rel >= 0
        for b in range(len(x)):
            if np.isfinite(A[b]) and A[b] != 0:
                hit = np.flatnonzero(np.sign(A[b]) * M[b, post] >= 0.5 * abs(A[b]))
                lat[b] = rel[post][hit[0]] if hit.size else np.nan
        fw = np.nanmax(np.abs(nullA), 1) if len(nullA) else np.array([np.nan])
    return dict(event=event, n_events=int(len(w)), rel=rel, x=x, M=M, A=A, latency=lat,
                null_lo=np.nanpercentile(nullA, 2.5, 0) if len(nullA) else np.full(len(x), np.nan),
                null_hi=np.nanpercentile(nullA, 97.5, 0) if len(nullA) else np.full(len(x), np.nan),
                fwer_A=np.nanpercentile(fw, 95) if np.isfinite(fw).any() else np.nan,
                peak_A=A[np.nanargmax(np.abs(A))] if np.isfinite(A).any() else np.nan,
                latency_slope=propagation(lat, x)['slope'] if np.isfinite(lat).sum() > 4 else np.nan)


def onset_deltas(F: pd.DataFrame, T: pd.DataFrame, cols=('m0', 'E_1', 'xf_1', 'E_4', 'xf_4', 'x_cm', 'width'), events=EVENTS,
                 n_shift: int = 500, seed: int = 0) -> pd.DataFrame:
    """Change of each spatial feature at state onsets: mean (0, 20 s) − mean (−20, −5 s), with the shift null of the
    onset train (``sm._eta_amp``). Censored fronts are NaN beforehand."""
    dt = F.attrs['dt']
    st = T['state'].to_numpy(float)
    rel = np.arange(int(round(sm.ETA_WIN_S[0] / dt)), int(round(sm.ETA_WIN_S[1] / dt)) + 1) * dt
    rows = []
    rng = np.random.default_rng(seed)
    n = len(F)
    for ev, k in events.items():
        ons = sm.onsets(st, k, dt)
        for c in cols:
            y = F[c].to_numpy(float).copy()
            cens = f'cens_{c.split("_", 1)[1]}' if c.startswith('xf_') else None
            if cens and cens in F:
                y[F[cens].to_numpy(bool)] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                amp = np.nanmean(sm._eta_amp(y, ons, dt, rel)[1]) if ons.size else np.nan
                null = np.array([np.nanmean(sm._eta_amp(y, (ons + s) % n, dt, rel)[1]) if ons.size else np.nan
                                 for s in _shift_idx(n, dt, n_shift, rng)])
            nm, n95, p = sm._null_stats(np.abs(null - np.nanmean(null)), abs(amp - np.nanmean(null)))
            rows.append({'event': ev, 'feature': c, 'n_events': int(ons.size), 'delta': amp,
                         'null_mean': np.nanmean(null), 'null_lo': np.nanpercentile(null, 2.5),
                         'null_hi': np.nanpercentile(null, 97.5), 'p': p})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- D. per-bin encoding
class _blocks:
    """Temporarily set the number of CV blocks in scale_metrics (short recordings: ≥ 60 s per block)."""

    def __init__(self, n_blocks):
        self.n = n_blocks

    def __enter__(self):
        self.orig = sm._blocked_cv
        n = self.n
        sm._blocked_cv = lambda X, y, dt, alphas=sm.ENC_ALPHAS, n_blocks=n, gap_s=sm.GAP_S: \
            self.orig(X, y, dt, alphas=alphas, n_blocks=n_blocks, gap_s=gap_s)
        return self

    def __exit__(self, *a):
        sm._blocked_cv = self.orig


def n_blocks_for(T: int, dt: float) -> int:
    return _stats.n_blocks_for(T, dt, sm.N_BLOCKS, 60.0)


def encode_bin(P: dict, b: int, model: str = 'leaky', var: str = 'vel_lp', n_shift: int = 200, seed: int = 0) -> dict:
    """``sm.encode_worm`` on one coarse bin of K_fluc (gaps ≤ MAX_GAP_S filled): gain, τ, sd_beh (pooled SD) and nulls."""
    dt = P['dt']
    y = _fill_short_gaps(P['K_fluc'][:, b], int(round(MAX_GAP_S / dt)))
    T = P['T'].copy()
    T['y'] = y - np.nanmean(y)
    T.attrs['dt'] = dt
    with _blocks(n_blocks_for(len(T), dt)):
        row, _, _, kern = sm.encode_worm(T, model, n_shift=n_shift, seed=seed, var=var)
    row.update(worm=P['name'], group=P['group'], bin=b, x=P['x'][b])
    row['kernel'] = kern
    return row


def encode_bins(P: dict, models=ENC_MODELS, vars=BEH_VARS, n_shift: int = 200, seed: int = 0, jobs: int = 1,
                signal: str = 'kymo') -> tuple:
    """Every (bin, model, var) of one worm → (table, {model|var: (B, L) kernels}). ``signal`` = 'kymo' fits the
    bins of K_fluc, 'level' the bins of the level-only kymograph β(x)·m0(t) (``level_recon``): the comparison asks
    whether behaviour explains more of a bin than its share of the overall level accounts for."""
    from joblib import Parallel, delayed
    if signal == 'level':
        P = dict(P, K_fluc=level_recon(P, separability(P['K_fluc'])))
    jobs_list = [(b, m, v) for m in models for v in (vars if m == 'leaky' else ('vel_lp',)) for b in range(len(P['x']))]
    rows = Parallel(n_jobs=jobs)(delayed(encode_bin)(P, b, m, v, n_shift, seed + b) for b, m, v in jobs_list)
    kern = {}
    for r in rows:
        kern.setdefault(f"{r['model']}|{r['var']}", np.full((len(P['x']), sm.KERNEL_LAGS_S.size), np.nan))[r['bin']] = r.pop('kernel')
        r['signal'] = signal
    return pd.DataFrame(rows), kern


# ----------------------------------------------------------------------------- E. nested decoding
def _fill_gaps_cols(K: np.ndarray, dt: float, max_gap_s: float = MAX_GAP_S) -> np.ndarray:
    """(T, B) copy with gaps <= ``max_gap_s`` interpolated along time in every column."""
    return _fill_gaps_cols_common(K, dt, max_gap_s)


def bands(K: np.ndarray, n: int = N_BANDS) -> np.ndarray:
    """(T, n) nan-means of contiguous A-P bands (anterior → posterior)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.column_stack([np.nanmean(blk, 1) for blk in np.array_split(K, n, axis=1)])


def _lag(cols: dict, dt: float, lags_s=DEC_LAGS_S) -> np.ndarray:
    D = pd.DataFrame(cols)
    return nd.lag_design(D, dt, cols=list(D.columns), lags_s=lags_s)


def feature_sets(P: dict, F: pd.DataFrame, sep: dict, seed: int = 0, theta: float = THETA_TEST) -> dict:
    """Lagged decoding designs (positive lag = signal before behaviour, as in norm_decode), each centred per worm:
      mean            m0, dm0                                   the 1-D baseline
      mean_nl         + m0², 1[m0 > θ]                           nonlinear-mean control
      moments         m0 + x_cm, width, grad, E_θ, xf_θ, λ, ρ    shape features (undefined → worm median, + 'defined')
      mean+resid      m0 + N_BANDS A-P band means of the residual R after regressing every bin on m0
      mean+resid_null m0 + the same bands of a circularly shifted R   dimension-matched noise control
      bands           N_BANDS band means of K_fluc itself"""
    dt = P['dt']
    m0 = F['m0'].to_numpy(float)
    tag = _th(theta)
    R = sep['R']
    rng = np.random.default_rng(seed)
    s = int(_shift_idx(len(F), dt, 1, rng)[0])
    def filled(c):
        v = F[c].to_numpy(float).copy()
        if c.startswith('xf_'):
            v[F[f'cens_{tag}'].to_numpy(bool)] = np.nan
        med = np.nanmedian(v)
        return np.where(np.isfinite(v), v, med if np.isfinite(med) else 0.0)
    shape = {c: filled(c) for c in ('x_cm', 'width', 'grad', f'E_{tag}', f'xf_{tag}', 'lam', 'rho')}
    # m0 comes from the smoothed, gap-filled kymograph; the bands must get the same gap rule (<= MAX_GAP_S filled),
    # otherwise one missing frame removes a whole lag window of rows from the spatial sets only
    rb = bands(_fill_gaps_cols(R, dt))
    kb = bands(_fill_gaps_cols(P['K_fluc'], dt))
    sets = {'mean': {'m0': m0, 'dm0': F['dm0'].to_numpy(float)},
            'mean_nl': {'m0': m0, 'dm0': F['dm0'].to_numpy(float), 'm0_sq': m0 ** 2,
                        'above': (np.nanmean(P['Ks_abs'], 1) > theta).astype(float)},
            'moments': {'m0': m0, **shape, 'defined': F['defined'].to_numpy(float)},
            'mean+resid': {'m0': m0, **{f'band{i}': rb[:, i] for i in range(rb.shape[1])}},
            # the shifted copy is zero-filled where R has a long gap, so that rolling the gaps does not remove
            # rows from this set only (every set is then scored on the same frames in decode_inputs)
            'mean+resid_null': {'m0': m0, **{f'nband{i}': np.roll(np.where(np.isfinite(rb[:, i]), rb[:, i], 0.0), s)
                                             for i in range(rb.shape[1])}},
            'bands': {f'kband{i}': kb[:, i] for i in range(N_BANDS)}}
    out = {}
    for name, cols in sets.items():
        X = _lag(cols, dt)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            X = X - np.nanmean(X, 0, keepdims=True)
        out[name] = X
    return out


FEATURE_SETS = ('mean', 'mean_nl', 'moments', 'mean+resid', 'mean+resid_null', 'bands')
LEVEL_SETS = ('kymo', 'level')
DEC_LAGS_LEVEL_S = np.arange(-60.0, 30.1, 4.0)   # every bin × every lag: a 4 s lag grid keeps the designs at ~500 columns


def level_recon(P: dict, sep: dict) -> np.ndarray:
    """(T, B) the 'level' kymograph β(x)·m0(t): the rank-1 part of K_fluc that the A-P mean rebuilds
    (``separability``; m0 centred). K_fluc = level + R."""
    mc = sep['m0'] - np.nanmean(sep['m0'])
    return mc[:, None] * sep['beta'][None]


def feature_sets_level(P: dict, F: pd.DataFrame, sep: dict) -> dict:
    """Two lagged decoding designs of identical size (every coarse bin × every lag, centred per worm):
      kymo    the full fluctuation kymograph K_fluc(x, t)
      level   its level-only part β(x)·m0(t)
    The level set is rank-1 in space (every column a scaled copy of m0's lags); the kymo set adds the part of the
    pattern that moves independently of the level. Gaps <= MAX_GAP_S are filled in both; lags on DEC_LAGS_LEVEL_S."""
    dt = P['dt']
    K = _fill_gaps_cols(P['K_fluc'], dt)
    L = _fill_gaps_cols(level_recon(P, sep), dt)
    out = {}
    for name, M in (('kymo', K), ('level', L)):
        X = _lag({f'{name}{b}': M[:, b] for b in range(M.shape[1])}, dt, DEC_LAGS_LEVEL_S)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            out[name] = X - np.nanmean(X, 0, keepdims=True)
    return out


def _sd_explained(y, p) -> float:
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 20:
        return np.nan
    yc = y[ok] - y[ok].mean()
    sst, sse = np.sum(yc ** 2), np.sum((y[ok] - p[ok]) ** 2)
    return float(np.sqrt(max(sst - sse, 0.0) / ok.sum()))


def decode_set(XYall: dict, set_name: str, target: str, n_shift: int = 200, seed: int = 0) -> tuple:
    """Leave-one-worm-out decoding of ``target`` from one feature set for every scheme of ``nd.SCHEMES`` (reusing
    nd.choose_hp / _fit / _predict / _row). Rows gain ``sd_expl`` = sqrt(explained variance) in behaviour units."""
    rng = np.random.default_rng(seed)
    XY = {n: (d[set_name], d['y'], d['dt']) for n, d in XYall.items()}
    groups = {n: d['group'] for n, d in XYall.items()}
    rows, preds = [], {}
    def run(train, test, held, others):
        hp = nd.choose_hp(XY, others, target)
        m = nd._fit(XY, others, target, hp)
        p = nd._predict(m, target, XY[held][0]) if m is not None else np.full(len(XY[held][0]), np.nan)
        y = XY[held][1][target]
        row = nd._row(set_name, target, train, test, held, hp, y, p, XY[held][2], n_shift, rng)
        row['sd_expl'] = _sd_explained(y, p) if not nd._is_clf(target) else np.nan
        row['group'] = groups[held]
        rows.append(row)
        preds[f'{set_name}|{target}|{train}>{test}|{held}'] = p.astype(np.float32)
    for train, test in nd.SCHEMES:
        tr = list(XY) if train == 'all' else [n for n in XY if groups[n] == train]
        te = [n for n in XY if groups[n] == test]
        if not tr or not te:
            continue
        if train == test or train == 'all':
            for held in te:
                others = [n for n in tr if n != held]
                if others:
                    run(train, test, held, others)
        else:
            for held in te:
                run(train, test, held, tr)
    return rows, preds


def decode_inputs(preps: dict, feats: dict, seps: dict, targets=DEC_TARGETS, sets=None, builder=None) -> dict:
    """{worm: {'y': {target: array}, 'dt', 'group', <set>: X}} for the worms in ``fit_names``. ``builder``
    (default ``feature_sets``) makes the designs, ``sets`` names the ones that must share rows (default
    ``FEATURE_SETS``); ``feature_sets_level`` / ``LEVEL_SETS`` give the K_fluc-vs-level comparison."""
    builder = builder or feature_sets
    sets = sets or FEATURE_SETS
    out = {}
    for n in fit_names(preps):
        P = preps[n]
        d = builder(P, feats[n], seps[n])
        # paired rows: every set is fitted and scored on the frames where ALL sets are complete, so a difference
        # between sets is a difference of features, not of which frames were scored
        ok = np.ones(len(feats[n]), bool)
        for k in sets:
            ok &= np.isfinite(d[k]).all(1)
        for k in sets:
            d[k] = np.where(ok[:, None], d[k], np.nan)
        d['rows_ok'] = ok
        d['y'] = {t: P['T'][t].to_numpy(float) for t in targets}
        d['dt'], d['group'] = P['dt'], P['group']
        out[n] = d
    return out


def decode_summary(res: pd.DataFrame, base: str = 'mean') -> pd.DataFrame:
    """Per (target, scheme, set): mean score, mean null 95 %, number of worms above their null, and the amplitude
    readouts sd_expl and sd_space = sd_expl(set) − sd_expl(base) (behaviour units)."""
    rows = []
    for (t, sch), g in res.groupby(['target', 'scheme']):
        key = 'auc' if nd._is_clf(t) else 'r2'
        b = g[g.method == base].set_index('worm')
        for s, h in g.groupby('method'):
            h = h.set_index('worm')
            common = h.index.intersection(b.index)
            rows.append({'target': t, 'scheme': sch, 'set': s, 'n_worms': len(h), 'score': key,
                         'mean_score': h[key].mean(), 'null95': h[f'null_95_{key}'].mean(),
                         'n_sig': int((h[f'p_{key}'] < 0.05).sum()),
                         'delta_vs_base': (h.loc[common, key] - b.loc[common, key]).mean(),
                         'sd_expl': h['sd_expl'].mean(),
                         'sd_space': (h.loc[common, 'sd_expl'] - b.loc[common, 'sd_expl']).mean()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- F. location gating
def _strata(m0: np.ndarray, n: int = N_STRATA) -> np.ndarray:
    q = np.nanquantile(m0, np.linspace(0, 1, n + 1)[1:-1])
    s = np.searchsorted(q, m0).astype(float)
    s[~np.isfinite(m0)] = np.nan
    return s


def _gate_effect(b: np.ndarray, cond: np.ndarray, ok: np.ndarray, strata: np.ndarray = None) -> float:
    """mean(b | cond) − mean(b | ¬cond); stratified: weighted over strata (weights = harmonic mean of the counts)."""
    if strata is None:
        n1, n0 = (ok & cond).sum(), (ok & ~cond).sum()
        if min(n1, n0) < MIN_COND_FRAC * ok.sum() or ok.sum() == 0:
            return np.nan
        return b[ok & cond].mean() - b[ok & ~cond].mean()
    num = den = 0.0
    for s in np.unique(strata[np.isfinite(strata)]):
        m = ok & (strata == s)
        n1, n0 = (m & cond).sum(), (m & ~cond).sum()
        if n1 >= MIN_STRATUM_N and n0 >= MIN_STRATUM_N:
            w = 2 * n1 * n0 / (n1 + n0)
            num += w * (b[m & cond].mean() - b[m & ~cond].mean())
            den += w
    return num / den if den > 0 else np.nan


def gating_map(P: dict, F: pd.DataFrame, thetas=THETAS, vars=GATE_VARS, n_perm: int = 500, seed: int = 0) -> dict:
    """For every (x*, θ): time is split by Ks_abs(x*, t) > θ and the behaviour difference between the two
    conditions is computed, plain and stratified within N_STRATA quantiles of m0 (a difference that survives
    stratification means the location matters beyond the overall level). Null: the behaviour (and the strata it is
    scored against) circularly shifted against the kymograph, keeping the autocorrelation; per-cell p and the
    family-wise max over the (x*, θ) map. Returns effect[var] (n_theta, B), effect_strat[var], p, p_strat, fwer,
    fwer_strat, frac_above (n_theta, B)."""
    dt, x = P['dt'], P['x']
    Ka = P['Ks_abs']
    m0 = F['m0'].to_numpy(float)
    strata = _strata(m0)
    rng = np.random.default_rng(seed)
    shifts = _shift_idx(len(F), dt, n_perm, rng)
    out = dict(x=x, thetas=np.asarray(thetas), vars=vars, effect={}, effect_strat={}, p={}, p_strat={},
               fwer={}, fwer_strat={}, frac_above=np.full((len(thetas), len(x)), np.nan))
    conds = {}
    for i, th in enumerate(thetas):
        for b in range(len(x)):
            c = Ka[:, b] > th
            conds[i, b] = (c, np.isfinite(Ka[:, b]))
            out['frac_above'][i, b] = c[np.isfinite(Ka[:, b])].mean() if np.isfinite(Ka[:, b]).any() else np.nan
    for var in vars:
        beh = P['T'][var].to_numpy(float)
        E, Es = np.full((len(thetas), len(x)), np.nan), np.full((len(thetas), len(x)), np.nan)
        N, Ns = np.full((n_perm, len(thetas), len(x)), np.nan), np.full((n_perm, len(thetas), len(x)), np.nan)
        for (i, b), (c, fin) in conds.items():
            ok = fin & np.isfinite(beh)
            E[i, b] = _gate_effect(beh, c, ok)
            Es[i, b] = _gate_effect(beh, c, ok & np.isfinite(strata), strata)
            for k, s in enumerate(shifts):
                bs, ss = np.roll(beh, s), np.roll(strata, s)
                oks = fin & np.isfinite(bs)
                N[k, i, b] = _gate_effect(bs, c, oks)
                Ns[k, i, b] = _gate_effect(bs, c, oks & np.isfinite(ss), ss)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            out['effect'][var], out['effect_strat'][var] = E, Es
            out['p'][var] = (1 + np.sum(np.abs(N) >= np.abs(E)[None], 0)) / (1 + np.isfinite(N).sum(0))
            out['p_strat'][var] = (1 + np.sum(np.abs(Ns) >= np.abs(Es)[None], 0)) / (1 + np.isfinite(Ns).sum(0))
            out['fwer'][var] = np.nanpercentile(np.nanmax(np.abs(N), (1, 2)), 95)
            out['fwer_strat'][var] = np.nanpercentile(np.nanmax(np.abs(Ns), (1, 2)), 95)
            out[f'null_sd_{var}'] = np.nanstd(N, 0)
            out[f'null_sd_strat_{var}'] = np.nanstd(Ns, 0)
    return out


def crossings(k: np.ndarray, theta: float, dt: float, hold_s: float = CROSS_HOLD_S) -> np.ndarray:
    """Frames where ``k`` rises above θ after ≥ hold_s below and stays ≥ hold_s above."""
    h = int(round(hold_s / dt))
    above = np.isfinite(k) & (k > theta)
    below = np.isfinite(k) & (k <= theta)
    out = []
    for t in range(h, k.size - h):
        if above[t] and below[t - h:t].all() and above[t:t + h].all():
            out.append(t)
    return np.array(out, int)


def crossing_eta(P: dict, theta: float = THETA_TEST, vars=GATE_VARS, n_shift: int = 500, seed: int = 0) -> pd.DataFrame:
    """Behaviour change (mean 0…20 s − mean −20…−5 s) at upward crossings of Ks_abs(x*, ·) > θ, for every bin x*,
    with the crossing train's shift null. Rows: x, var, n_events, delta, null_lo, null_hi, p."""
    dt, x = P['dt'], P['x']
    rel = np.arange(int(round(sm.ETA_WIN_S[0] / dt)), int(round(sm.ETA_WIN_S[1] / dt)) + 1) * dt
    rng = np.random.default_rng(seed)
    n = P['Ks_abs'].shape[0]
    rows = []
    for b in range(len(x)):
        ons = crossings(P['Ks_abs'][:, b], theta, dt)
        for var in vars:
            y = P['T'][var].to_numpy(float)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                amp = np.nanmean(sm._eta_amp(y, ons, dt, rel)[1]) if ons.size >= 3 else np.nan
                null = np.array([np.nanmean(sm._eta_amp(y, (ons + s) % n, dt, rel)[1])
                                 for s in _shift_idx(n, dt, n_shift, rng)]) if ons.size >= 3 else np.array([np.nan])
                nm = np.nanmean(null)
                p = (1 + np.sum(np.abs(null - nm) >= abs(amp - nm))) / (1 + np.isfinite(null).sum()) if np.isfinite(amp) else np.nan
                rows.append({'worm': P['name'], 'group': P['group'], 'x': x[b], 'bin': b, 'var': var, 'theta': theta,
                             'n_events': int(ons.size), 'delta': amp, 'null_mean': nm,
                             'null_lo': np.nanpercentile(null, 2.5), 'null_hi': np.nanpercentile(null, 97.5), 'p': p})
    return pd.DataFrame(rows)


def choose_front_theta(feats: dict, preps: dict, group: str = 'g5ht', min_frac: float = 0.5, thetas=THETAS) -> float:
    """Smallest θ at which the front is observable (not censored, level defined) in ≥ ``min_frac`` of the group's
    frames; the largest θ otherwise. The bright sensor worms exceed low thresholds across the whole field."""
    names = [n for n in by_group(preps, group) if n in feats and n not in EXCLUDE_FIT]
    for th in thetas:
        tag = _th(th)
        obs = np.concatenate([(np.isfinite(feats[n][f'xf_{tag}']) & ~feats[n][f'cens_{tag}'].astype(bool)).to_numpy() for n in names])
        if obs.mean() >= min_frac:
            return float(th)
    return float(thetas[-1])


def hazard_by_front(preps: dict, feats: dict, theta: float = THETA_TEST, group: str = 'g5ht', n_boot: int = 200,
                    seed: int = 0) -> dict:
    """Logistic regression of a reversal onset within the next HAZARD_S s on the front position x_f (per 10 µm) and
    m0 (both centred per worm), pooled over the group's worms. Leave-one-worm-out AUC per worm and worm-bootstrap
    CIs of the coefficients; also the m0-only model for comparison."""
    from sklearn.linear_model import LogisticRegression
    tag = _th(theta)
    rows = {}
    for n in by_group(preps, group):
        if n in EXCLUDE_FIT:
            continue
        P, F = preps[n], feats[n]
        dt = P['dt']
        st = P['T']['state'].to_numpy(float)
        ons = sm.onsets(st, -1, dt)
        h = int(round(HAZARD_S / dt))
        y = np.zeros(len(F))
        for o in ons:
            y[max(0, o - h):o] = 1
        xf = F[f'xf_{tag}'].to_numpy(float).copy()
        xf[F[f'cens_{tag}'].to_numpy(bool)] = np.nan
        m0 = F['m0'].to_numpy(float)
        ok = np.isfinite(xf) & np.isfinite(m0) & (st != -1)              # not already reversing
        if ok.sum() < 50 or y[ok].sum() < 3:
            continue
        X = np.column_stack([(xf - np.nanmean(xf[ok])) / 10.0, m0 - np.nanmean(m0[ok])])[ok]
        rows[n] = (X, y[ok])
    names = list(rows)
    if len(names) < 2:
        return dict(coef=np.full(2, np.nan), names=names)
    def fit(ns, cols=(0, 1)):
        X = np.vstack([rows[n][0][:, cols] for n in ns])
        y = np.concatenate([rows[n][1] for n in ns])
        return LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    m = fit(names)
    rng = np.random.default_rng(seed)
    boot = np.array([fit(list(rng.choice(names, len(names)))).coef_[0] for _ in range(n_boot)])
    auc, auc_m0 = {}, {}
    for held in names:
        others = [n for n in names if n != held]
        mh = fit(others)
        auc[held] = _auc_rank(rows[held][1], mh.predict_proba(rows[held][0])[:, 1])
        mh0 = fit(others, cols=(1,))
        auc_m0[held] = _auc_rank(rows[held][1], mh0.predict_proba(rows[held][0][:, 1:2])[:, 1])
    return dict(names=names, coef=m.coef_[0], intercept=m.intercept_[0], coef_lo=np.percentile(boot, 2.5, 0),
                coef_hi=np.percentile(boot, 97.5, 0), boot=boot, auc=auc, auc_m0=auc_m0,
                n_pos=int(sum(r[1].sum() for r in rows.values())), n=int(sum(len(r[1]) for r in rows.values())),
                labels=('front x_f (per 10 µm)', 'm0 (pooled SD)'))


def tuning_2d(preps: dict, feats: dict, var: str = 'is_reverse', theta: float = THETA_TEST, group: str = 'g5ht',
              n_m0: int = 6, n_xf: int = 6, min_count: int = 20) -> dict:
    """Pooled binned mean of ``var`` over (m0, x_f) with counts; worms contribute their own frames."""
    tag = _th(theta)
    m0s, xfs, bs = [], [], []
    for n in by_group(preps, group):
        F, P = feats[n], preps[n]
        xf = F[f'xf_{tag}'].to_numpy(float).copy()
        xf[F[f'cens_{tag}'].to_numpy(bool)] = np.nan
        m0s.append(F['m0'].to_numpy(float))
        xfs.append(xf)
        bs.append(P['T'][var].to_numpy(float))
    m0, xf, b = map(np.concatenate, (m0s, xfs, bs))
    ok = np.isfinite(m0) & np.isfinite(xf) & np.isfinite(b)
    em = np.nanquantile(m0[ok], np.linspace(0, 1, n_m0 + 1))
    ex = np.nanquantile(xf[ok], np.linspace(0, 1, n_xf + 1))
    im = np.clip(np.searchsorted(em, m0[ok], side='right') - 1, 0, n_m0 - 1)
    ix = np.clip(np.searchsorted(ex, xf[ok], side='right') - 1, 0, n_xf - 1)
    M, C = np.full((n_m0, n_xf), np.nan), np.zeros((n_m0, n_xf), int)
    for i in range(n_m0):
        for j in range(n_xf):
            m = (im == i) & (ix == j)
            C[i, j] = m.sum()
            if m.sum() >= min_count:
                M[i, j] = b[ok][m].mean()
    marg_m0 = np.array([b[ok][im == i].mean() if (im == i).sum() >= min_count else np.nan for i in range(n_m0)])
    marg_xf = np.array([b[ok][ix == j].mean() if (ix == j).sum() >= min_count else np.nan for j in range(n_xf)])
    return dict(var=var, M=M, C=C, m0_edges=em, xf_edges=ex, marg_m0=marg_m0, marg_xf=marg_xf, group=group)


# ----------------------------------------------------------------------------- G. artifact control
def head_angles(P: dict, n_seg: int = 20) -> np.ndarray:
    """(T, n_seg) head tangent angles with the per-frame body mean removed (the segments overlapping the imaged head)."""
    A = P['angles']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return (A - np.nanmean(A, 1, keepdims=True))[:, :n_seg]


def artifact_kymo(P: dict, lags_s=(-2.0, 0.0, 2.0)) -> dict:
    """Held-out (blocked-CV) ridge of every K_fluc bin on the head angles at a few lags: sd_artifact(x) in pooled
    SD, the SD of each bin, and the fraction explained. The posture-driven part of the kymograph."""
    dt, x = P['dt'], P['x']
    H = head_angles(P)
    if not np.isfinite(H).any():
        return dict(x=x, sd_artifact=np.full(len(x), np.nan), sd_bin=np.full(len(x), np.nan), frac=np.full(len(x), np.nan))
    X = np.column_stack([pd.DataFrame(H).shift(int(round(L / dt))).to_numpy(float) for L in lags_s])
    sd_a, sd_b, frac = np.full(len(x), np.nan), np.full(len(x), np.nan), np.full(len(x), np.nan)
    with _blocks(n_blocks_for(len(H), dt)):
        for b in range(len(x)):
            y = _fill_short_gaps(P['K_fluc'][:, b], int(round(MAX_GAP_S / dt)))
            if np.isfinite(y).sum() < 60:
                continue
            cv = sm._blocked_cv(X, y, dt)
            r2, sd, _, _ = sm._score(cv, y)
            sd_a[b], frac[b] = sd, max(r2, 0) if np.isfinite(r2) else np.nan
            sd_b[b] = np.nanstd(y)
    return dict(x=x, sd_artifact=sd_a, sd_bin=sd_b, frac=frac)


# ----------------------------------------------------------------------------- H. pooled tables
def group_table(tab: pd.DataFrame, col: str, absolute: bool = False) -> dict:
    """``sm.group_compare`` of one per-worm column (tab needs 'group')."""
    f = (lambda v: v.abs()) if absolute else (lambda v: v)
    return sm.group_compare(f(tab.loc[tab.group == 'g5ht', col]), f(tab.loc[tab.group == 'gfp', col]))


def readout_table(per_worm: pd.DataFrame, readouts: dict) -> pd.DataFrame:
    """Rows = readouts {label: (column, absolute?, scale-sensitive?)} → group medians, means, gfp/g5ht ratio with CI, p."""
    rows = []
    for label, (col, absolute, sens) in readouts.items():
        if col not in per_worm:
            continue
        rows.append({'readout': label, 'scale_sensitive': sens, **group_table(per_worm, col, absolute)})
    return pd.DataFrame(rows).set_index('readout')


# ----------------------------------------------------------------------------- I. cache
def _p(name: str, stage: str, cache_dir: str = CACHE_DIR, ext: str = 'npz') -> str:
    return os.path.join(cache_dir, f'{stage}_{name}.{ext}')


def scale_note(P_or_scale) -> str:
    """'1 pooled SD = 0.21 dR/R0': the one sentence every pooled-SD axis should carry."""
    scale = P_or_scale['scale'] if isinstance(P_or_scale, dict) else float(P_or_scale)
    return f'1 pooled SD = {scale:.2f} ΔR/R0'


def load_rfp_zmip(name: str, cache_dir: str = CACHE_DIR) -> dict:
    """Static anatomy of one worm in the kymograph's frame: the z-max of the RFP reference volume (``rfp_ref``, the
    time-median RFP of the registered, straightened, 3x3-binned recording; (D-V, A-P) = (66, 166) bins of 1.08 µm),
    the number of valid voxels under every A-P column (a kymograph column exists where this is >= 5) and the A-P
    axis in µm from the nose. Cached in ``rfp_zmip_<name>.npz``; built once from the preprocessed zarr."""
    f = _p(name, 'rfp_zmip', cache_dir)
    if os.path.exists(f):
        z = np.load(f)
        return {k: z[k] for k in z.files}
    from g5ht_processing.preproc import io as pio
    pp = pio.load_preprocessed(pio.out_dir_from(_REGISTRY[name].nd2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        zmip = np.nanmax(np.asarray(pp.rfp_ref, float), 0)
    valid = np.asarray(pp.valid_mask, bool)
    out = dict(zmip=zmip.astype(np.float32), n_valid_col=valid.sum((0, 1)), n_valid_dv=valid.sum((0, 2)),
               x_native=ap_um(np.arange(zmip.shape[1])), dv_um=np.arange(zmip.shape[0]) * BIN_UM)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(f, **out)
    return out


def features_path(name, cache_dir=CACHE_DIR):
    return _p(name, 'features', cache_dir)


def load_features(names, cache_dir: str = CACHE_DIR) -> dict:
    """{name: dict(F (DataFrame), sep, ts, gain, eta, deltas, artifact, gate, cross, dt, x)} for the cached worms."""
    out = {}
    for n in names:
        f = features_path(n, cache_dir)
        if os.path.exists(f):
            d = load_npz(f)
            d['F'].attrs.update(dt=d['dt'], x=d['x'])
            out[n] = d
    return out


def load_encoding(names, cache_dir: str = CACHE_DIR, stage: str = 'encode') -> tuple:
    """(per-bin encoding table over worms, {worm: {model|var: (B, L) kernels}}); ``stage`` = 'encode' (K_fluc) or
    'encode_level' (the level-only kymograph)."""
    tabs, kern = [], {}
    for n in names:
        f = _p(n, stage, cache_dir, 'csv')
        if os.path.exists(f):
            tabs.append(pd.read_csv(f))
            z = np.load(_p(n, f'{stage}_kernels', cache_dir))
            kern[n] = {k: z[k] for k in z.files}
    return (pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame()), kern


def load_decode_level(cache_dir: str = CACHE_DIR) -> pd.DataFrame:
    """decode_level.csv (the kymo-vs-level decoders) or an empty frame before that stage ran."""
    f = os.path.join(cache_dir, 'decode_level.csv')
    return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()


def load_decode(cache_dir: str = CACHE_DIR) -> tuple:
    """(decode.csv rows, pooled dict with hazard / hazard_auc / tuning) or (empty, {}) before the decode stage ran."""
    f = os.path.join(cache_dir, 'decode.csv')
    res = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    g = os.path.join(cache_dir, 'pooled.npz')
    pooled = load_npz(g) if os.path.exists(g) else {}
    if pooled.get('hazard_auc') is not None and 'hazard' in pooled:
        pooled['hazard']['auc'] = pooled['hazard_auc']['auc'].to_dict()
        pooled['hazard']['auc_m0'] = pooled['hazard_auc']['auc_m0'].to_dict()
    return res, pooled


def per_worm_readouts(cached: dict, enc: pd.DataFrame = None, res: pd.DataFrame = None, theta: float = THETA_TEST) -> pd.DataFrame:
    """One row per worm with the scalar readouts that the group tables compare (pooled-SD units where amplitude)."""
    rows = []
    ti = None
    for n, d in cached.items():
        F = d['F']
        gates = d['gate']
        if ti is None:
            ti = int(np.argmin(np.abs(np.asarray(gates['thetas']) - theta)))
        xf = F[f'xf_{_th(theta)}'].to_numpy(float)
        xf = np.where(F[f'cens_{_th(theta)}'].to_numpy(bool), np.nan, xf)
        r = {'worm': n, 'group': d['group'], 'share1': d['sep']['share1'],
             'sd_m0': np.nanstd(F['m0']), 'sd_dm0': np.nanstd(F['dm0']), 'sd_grad': np.nanstd(F['grad']),
             f'sd_E_{_th(theta)}': np.nanstd(F[f'E_{_th(theta)}']), 'sd_xf': np.nanstd(xf), 'frac_defined': F['defined'].mean(),
             'median_rho': np.nanmedian(F['rho']), 'median_width': np.nanmedian(F['width']), 'median_lam': np.nanmedian(F['lam']),
             'peak_G_vel': abs(d['gain']['vel_lp']['peak_G']), 'peak_G_vel_null95': d['gain']['vel_lp']['peak_G_null95'],
             'peak_G_speed': abs(d['gain']['speed_lp']['peak_G']), 'peak_G_speed_null95': d['gain']['speed_lp']['peak_G_null95'],
             'peak_x_speed': d['gain']['speed_lp']['peak_x'], 'slope_G_speed': d['gain']['speed_lp']['slope_G'],
             'peak_A_reverse': abs(d['eta']['reverse']['peak_A']), 'fwer_A_reverse': d['eta']['reverse']['fwer_A'],
             'n_reverse': d['eta']['reverse']['n_events'], 'latency_slope_reverse': d['eta']['reverse']['latency_slope'],
             'prop_slope': d['ts']['propagation']['slope'], 'median_tau': np.nanmedian(d['ts']['tau']),
             'max_gate_rev': np.nanmax(np.abs(gates['effect']['is_reverse'][ti])),
             'max_gate_rev_strat': np.nanmax(np.abs(gates['effect_strat']['is_reverse'][ti])),
             'fwer_gate_rev_strat': gates['fwer_strat']['is_reverse'],
             'sd_artifact_max': np.nanmax(d['artifact']['sd_artifact'])}
        if enc is not None and len(enc):
            e = enc[(enc.worm == n) & (enc.model == 'leaky')]
            for v in BEH_VARS:
                ev = e[e['var'] == v]
                r[f'enc_sd_beh_{v}'] = ev['sd_beh'].max() if len(ev) else np.nan
                r[f'enc_sd_beh_{v}_null95'] = ev['sd_beh_null95'].mean() if len(ev) else np.nan
                r[f'enc_gain_{v}'] = ev['gain'].abs().max() if len(ev) else np.nan
        if res is not None and len(res):
            for t in ('speed_lp', 'vel_int'):
                h = res[(res.worm == n) & (res.target == t) & (res.scheme.isin(('g5ht>g5ht', 'gfp>gfp')))]
                if len(h):
                    hb = h.set_index('method')
                    r[f'sd_space_{t}'] = hb.loc['mean+resid', 'sd_expl'] - hb.loc['mean', 'sd_expl'] if 'mean+resid' in hb.index else np.nan
                    r[f'sd_space_null_{t}'] = hb.loc['mean+resid_null', 'sd_expl'] - hb.loc['mean', 'sd_expl'] if 'mean+resid_null' in hb.index else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


READOUTS = {                       # label: (column, absolute?, scale-sensitive?)
    'SD of m0 (A-P mean level)': ('sd_m0', False, True),
    'SD of dm0/dt': ('sd_dm0', False, True),
    'SD of A-P gradient': ('sd_grad', False, True),
    'SD of extent above θ': (f'sd_E_{_th(THETA_TEST)}', False, True),
    'peak |gain| map, velocity': ('peak_G_vel', False, True),
    'peak |gain| map, speed': ('peak_G_speed', False, True),
    'reversal-triggered peak |A(x)|': ('peak_A_reverse', False, True),
    'per-bin encoding max sd_beh (speed)': ('enc_sd_beh_speed_lp', False, True),
    'per-bin encoding max |gain| (speed)': ('enc_gain_speed_lp', False, True),
    'gating |Δ P(reverse)| at θ, level-matched': ('max_gate_rev_strat', False, True),
    'posture-explained SD (max over bins)': ('sd_artifact_max', False, True),
    'sd_space (speed decoding)': ('sd_space_speed_lp', False, True),
    'rank-1 share (scale-free)': ('share1', False, False),
    'median ρ (scale-free)': ('median_rho', False, False),
    'propagation slope (scale-free)': ('prop_slope', True, False),
}


# figures live in spatiotemporal_figures.py: ``from g5ht_analysis.spatial import spatiotemporal_figures as stf``


# ----------------------------------------------------------------------------- moved from the notebook
def check_same_frames(res: pd.DataFrame, scheme: str = 'g5ht>g5ht') -> dict:
    """Assert that every decoding set was scored on the same frames of each worm (``n`` identical across methods)
    and return {worm: n}. Was an inline assert of the 2-D coupling notebook (sections 5 / 5b)."""
    n_rows = res[res.scheme == scheme].pivot_table(index='worm', columns='method', values='n')
    assert (n_rows.nunique(axis=1) == 1).all(), 'sets scored on different frames'
    return n_rows.iloc[:, 0].to_dict()


def level_share_table(enc: pd.DataFrame, enc_level: pd.DataFrame, model: str = 'leaky') -> pd.DataFrame:
    """Share of the behaviour-explained kymograph variance (sum over bins of sd_beh²) that the level-only kymograph
    accounts for: per (var, group) the median over worms of kymo, level and level / kymo (section 5b)."""
    e, el = enc[enc.model == model], enc_level[enc_level.model == model]
    tot = (pd.concat([e.assign(signal='kymo'), el]).groupby(['var', 'group', 'signal', 'worm'])['sd_beh']
             .apply(lambda v: np.nansum(v ** 2)).unstack('signal'))
    tot['level_share'] = tot['level'] / tot['kymo']
    return tot.groupby(['var', 'group'])[['kymo', 'level', 'level_share']].median().round(3)
