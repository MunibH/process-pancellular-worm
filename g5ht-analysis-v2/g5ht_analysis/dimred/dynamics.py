"""Describing spatiotemporal 5-HT dynamics from the decompositions.

* :func:`propagation` complex-PCA phase gradients -> lag map (s), propagation speed and direction
  along A-P (circular-linear regression, spatial-block bootstrap CI).
* :func:`lag_distance` lagged cross-correlation between parcels vs their A-P separation, with a
  wave-like (lag ~ distance) vs diffusion-like (lag ~ distance^2) model comparison.
* :func:`onset_spread` encounter-aligned activation onset per parcel vs distance from the earliest
  parcel; for diffusion x^2 = 2 D t gives an apparent D.
* :func:`dmd_table` DMD modes as a tidy table (frequency, timescale, amplitude, bootstrap CIs).

Sign convention: a mode time course c(t) = |c| e^{i theta(t)} with theta increasing, and a voxel
with map phase phi_v peaks when theta + phi_v = 0, i.e. EARLIER for larger phi_v. The lag map is
lag_v = -(phi_v - phi_ref)/(2 pi f) seconds (positive = later than the reference).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .data import DimRedData
from .methods import Decomposition


# ======================================================================== complex PCA propagation
def circ_lin_slope(phase: np.ndarray, x: np.ndarray, w: Optional[np.ndarray] = None,
                   k_max: Optional[float] = None, n_grid: int = 401):
    """Circular-linear regression phase ~ k x + c (Kempter et al. 2012): k maximizing the mean
    resultant length of (phase - k x), by a coarse grid then a local refinement.
    Returns (k rad/unit, offset rad, R in [0, 1])."""
    w = np.ones_like(phase) if w is None else w
    w = w / w.sum()
    span = max(np.ptp(x), 1e-9)
    k_max = k_max or (4 * np.pi / span)               # at most 2 cycles across the extent
    z = w * np.exp(1j * phase)

    def R_of(ks):
        return np.abs(np.exp(-1j * np.outer(ks, x)) @ z)

    ks = np.linspace(-k_max, k_max, n_grid)
    R = R_of(ks)
    i = int(np.argmax(R))
    step = ks[1] - ks[0]
    fine = np.linspace(ks[i] - step, ks[i] + step, 101)
    Rf = R_of(fine)
    j = int(np.argmax(Rf))
    k = fine[j]
    c = np.angle(np.exp(-1j * k * x) @ z)
    return float(k), float(c), float(Rf[j])


def _fit_models(ph, x, w):
    """Linear wave (phase = c + k x) vs radial source (phase = c - k |x - x0|): returns both."""
    k, c, R = circ_lin_slope(ph, x, w)
    lin = {'model': 'linear', 'k': k, 'c': c, 'R': R, 'x0': None}
    best = {'model': 'source', 'k': np.nan, 'c': np.nan, 'R': -1.0, 'x0': None}
    lo, hi = np.percentile(x, [5, 95])
    for x0 in np.linspace(lo, hi, 41):
        kk, cc, RR = circ_lin_slope(ph, -np.abs(x - x0), w)
        if RR > best['R'] and kk > 0:                     # phase decreases away from the source
            best = {'model': 'source', 'k': kk, 'c': cc, 'R': RR, 'x0': float(x0)}
    return lin, best


def propagation(d: DimRedData, cpca: Decomposition, mode: int = 0, amp_quantile: float = 0.5,
                n_boot: int = 100, seed: int = 0, max_vox: int = 4000, min_gain: float = 0.05) -> dict:
    """Spatial phase structure of one complex-PCA mode along the A-P axis.

    Voxels above ``amp_quantile`` of the mode's amplitude in SNR units (so dim, noisy voxels do not
    dominate) are fitted, weighted by amplitude^2, with two circular models:
      * linear  phase = c + k x            (travelling wave; v = -2 pi f / k, >0 = posterior-going)
      * source  phase = c - k |x - x0|     (spread outward from x0 in both directions; v = 2 pi f / k)
    The source model is chosen if its resultant length R exceeds the linear one by ``min_gain``.
    ``standing_index`` = |<exp(2 i phase)>| is high when phases cluster at two antipodal values
    (anti-phase regions: a standing / see-saw pattern rather than propagation).
    CI from bootstrap over spatial blocks.
    """
    s_scaled = cpca.spatial_scaled[mode]
    a = np.abs(s_scaled)
    ph = np.angle(s_scaled)                          # phase is identical in scaled / dR/R0 units
    f = float(cpca.extras['freq_hz'][mode])
    used = a >= np.quantile(a, amp_quantile)
    x = d.ap_um
    w = a ** 2
    rng = np.random.default_rng(seed)
    fit_idx = np.flatnonzero(used)
    if fit_idx.size > max_vox:                       # amplitude-weighted subsample for speed
        fit_idx = rng.choice(fit_idx, max_vox, replace=False, p=w[fit_idx] / w[fit_idx].sum())
    lin, src = _fit_models(ph[fit_idx], x[fit_idx], w[fit_idx])
    chosen = src if src['R'] > lin['R'] + min_gain else lin
    if chosen['model'] == 'linear':
        speed = -2 * np.pi * f / chosen['k'] if abs(chosen['k']) > 1e-12 else np.inf
        pred = chosen['c'] + chosen['k'] * x
        direction = 'anterior->posterior' if speed > 0 else 'posterior->anterior'
    else:
        speed = 2 * np.pi * f / chosen['k'] if chosen['k'] > 1e-12 else np.inf
        pred = chosen['c'] - chosen['k'] * np.abs(x - chosen['x0'])
        direction = f"outward from A-P {chosen['x0']:+.0f} um"
    ref = chosen['c']
    lag = -np.angle(np.exp(1j * (ph - ref))) / (2 * np.pi * max(abs(f), 1e-9)) * np.sign(f or 1)
    standing = float(np.abs((w[used] * np.exp(2j * ph[used])).sum() / w[used].sum()))
    # spatial-block bootstrap of the chosen model's speed (blocks of the subsampled voxels)
    bz, by, bx = 2, 4, 8
    blk = (d.zyx[:, 0] // bz) * 10 ** 6 + (d.zyx[:, 1] // by) * 10 ** 3 + d.zyx[:, 2] // bx
    ub, inv = np.unique(blk[fit_idx], return_inverse=True)
    members = [fit_idx[inv == i] for i in range(len(ub))]
    speeds = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ub), len(ub))
        sel = np.concatenate([members[i] for i in pick])
        if chosen['model'] == 'linear':
            kb, _, _ = circ_lin_slope(ph[sel], x[sel], w[sel])
            if abs(kb) > 1e-12:
                speeds.append(-2 * np.pi * f / kb)
        else:
            kb, _, _ = circ_lin_slope(ph[sel], -np.abs(x[sel] - chosen['x0']), w[sel])
            if kb > 1e-12:
                speeds.append(2 * np.pi * f / kb)
    sp = np.asarray(speeds)
    ci = (np.percentile(sp, [2.5, 97.5]).tolist() if sp.size else [np.nan, np.nan])
    return {'mode': mode, 'model': chosen['model'], 'lag_s': lag.astype(np.float32), 'speed_um_s': float(speed),
            'ci95': ci, 'k_rad_um': chosen['k'], 'R': chosen['R'], 'R_linear': lin['R'], 'R_source': src['R'],
            'source_ap_um': chosen['x0'], 'standing_index': standing, 'freq_hz': f, 'used': used,
            'direction': direction, 'pred_phase': np.angle(np.exp(1j * pred)).astype(np.float32),
            'wavelength_um': float(2 * np.pi / abs(chosen['k'])) if abs(chosen['k']) > 1e-12 else np.inf}


# ======================================================================== parcel lag vs distance
def lag_distance(d: DimRedData, parcels: Decomposition, rows: Optional[np.ndarray] = None,
                 max_lag_s: float = 8.0, max_dist_um: float = 40.0, min_r: float = 0.3,
                 detrend_s: float = 60.0) -> dict:
    """Pairwise lag of the peak POSITIVE cross-correlation between nearby parcels vs A-P distance.

    Traces are high-passed (removing slow drift / the encounter step) so lags reflect dynamics,
    not baseline shifts. Lags of periodic signals are ambiguous beyond half a period, so only
    pairs closer than ``max_dist_um`` and lags within +/- ``max_lag_s`` are used, and only pairs
    with peak r >= ``min_r``. Fits lag = a*dist (wave) and lag = b*dist^2 (diffusion,
    t = x^2 / 2D) through the origin and compares R^2.
    """
    from g5ht_processing.preproc.temporal import highpass
    rows = d.fit_rows & (d.epoch == 1) if rows is None else rows
    X = parcels.extras['traces_dRR0'].astype(np.float64)
    X = highpass(np.where(rows[:, None], X, np.nan), d.fps, 1.0 / detrend_s)
    X = np.nan_to_num(X)
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
    n, K = X.shape
    L = int(round(max_lag_s * d.fps))
    F = np.fft.rfft(X, n=2 * n, axis=0)
    ap = parcels.extras['centroid_um'][:, 2]
    lags, dists, rs, pairs = [], [], [], []
    for i in range(K):
        cc = np.fft.irfft(F[:, [i]].conj() * F, axis=0) / n            # (2n, K): corr(x_i(t), x_j(t+lag))
        cc = np.concatenate([cc[-L:], cc[:L + 1]])                     # lags -L..L
        best = np.argmax(cc, 0)
        for j in range(i + 1, K):
            dist = ap[j] - ap[i]
            r = cc[best[j], j]
            if r < min_r or abs(dist) > max_dist_um or best[j] in (0, 2 * L):   # edge peaks are unresolved
                continue
            lag = (best[j] - L) / d.fps                               # >0: j lags i
            lags.append(lag if dist >= 0 else -lag)                   # oriented: >0 = posterior later
            dists.append(abs(dist))
            rs.append(r)
            pairs.append((i, j))
    lags, dists = np.asarray(lags), np.asarray(dists)
    out = {'lag_s': lags, 'dist_um': dists, 'r': np.asarray(rs), 'pairs': pairs}
    if len(lags) >= 5:
        a = (dists @ lags) / max(dists @ dists, 1e-12)
        b = ((dists ** 2) @ lags) / max((dists ** 2) @ (dists ** 2), 1e-12)
        ss = ((lags - lags.mean()) ** 2).sum() + 1e-12
        out.update(wave_slope_s_per_um=float(a), wave_speed_um_s=float(1 / a) if abs(a) > 1e-12 else np.inf,
                   wave_r2=float(1 - ((lags - a * dists) ** 2).sum() / ss),
                   diff_coef_s_per_um2=float(b), apparent_D_um2_s=float(1 / (2 * b)) if b > 1e-12 else np.inf,
                   diff_r2=float(1 - ((lags - b * dists ** 2) ** 2).sum() / ss))
    return out


# ======================================================================== encounter onset spread
def onset_spread(d: DimRedData, parcels: Decomposition, window_s=(-10.0, 90.0), smooth_s: float = 3.0,
                 min_rise: float = 0.05) -> pd.DataFrame | None:
    """Half-max onset time of each parcel's rise after the encounter, vs A-P distance from the
    earliest-rising parcel. Returns a DataFrame (parcel, onset_s, rise, ap_um, dist_um) or None."""
    if d.encounter_frame is None:
        return None
    t = d.t_s - d.t_s[d.encounter_frame]
    sel = (t >= window_s[0]) & (t <= window_s[1])
    X = parcels.extras['traces_dRR0'][sel].astype(float)
    tt = t[sel]
    from scipy.ndimage import uniform_filter1d
    w = max(1, int(round(smooth_s * d.fps)))
    Xs = uniform_filter1d(np.nan_to_num(X), w, axis=0)
    base = np.nanmedian(Xs[tt < 0], 0) if (tt < 0).any() else Xs[0]
    peak = np.nanmax(Xs[tt >= 0], 0)
    rise = peak - base
    rows = []
    for j in range(X.shape[1]):
        if rise[j] < min_rise:
            continue
        half = base[j] + rise[j] / 2
        post = np.flatnonzero((tt >= 0) & (Xs[:, j] >= half))
        if post.size:
            rows.append({'parcel': j, 'onset_s': float(tt[post[0]]), 'rise': float(rise[j]),
                         'ap_um': float(parcels.extras['centroid_um'][j, 2])})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    first = df.loc[df['onset_s'].idxmin()]
    df['dist_um'] = np.abs(df['ap_um'] - first['ap_um'])
    return df


def onset_fit(df: pd.DataFrame) -> dict:
    """Wave (onset ~ dist) vs diffusion (onset ~ dist^2) fits of :func:`onset_spread` output."""
    if df is None or len(df) < 5:
        return {}
    t = df['onset_s'].to_numpy() - df['onset_s'].min()
    x = df['dist_um'].to_numpy()
    ss = ((t - t.mean()) ** 2).sum() + 1e-12
    a = (x @ t) / max(x @ x, 1e-12)
    b = ((x ** 2) @ t) / max((x ** 2) @ (x ** 2), 1e-12)
    return {'wave_speed_um_s': float(1 / a) if a > 1e-12 else np.inf, 'wave_r2': float(1 - ((t - a * x) ** 2).sum() / ss),
            'apparent_D_um2_s': float(1 / (2 * b)) if b > 1e-12 else np.inf,
            'diff_r2': float(1 - ((t - b * x ** 2) ** 2).sum() / ss), 'n_parcels': int(len(df))}


# ======================================================================== DMD table
def dmd_table(dmd: Decomposition) -> pd.DataFrame:
    ex = dmd.extras
    df = pd.DataFrame({'mode': dmd.labels, 'freq_hz': ex['freq_hz'], 'period_s': np.where(ex['freq_hz'] > 1e-6,
                       1 / np.maximum(ex['freq_hz'], 1e-12), np.inf), 'tau_s': ex['tau_s'],
                       'amplitude': ex['amplitude'], '|lambda|': np.abs(ex['lam']),
                       've_solo': dmd.ve_solo})
    if 'boot_lam' in ex and ex['boot_lam'] is not None and np.size(ex['boot_lam']):
        bl = np.asarray(ex['boot_lam'])
        om = np.log(bl.astype(complex)) * 1.0
        fr = np.abs(om.imag) / (2 * np.pi)
        fps = float(ex.get('fps', 1.0))
        df['freq_ci_lo'] = np.nanpercentile(fr, 2.5, 0) * fps
        df['freq_ci_hi'] = np.nanpercentile(fr, 97.5, 0) * fps
        df['|lambda|_ci_lo'] = np.nanpercentile(np.abs(bl), 2.5, 0)
        df['|lambda|_ci_hi'] = np.nanpercentile(np.abs(bl), 97.5, 0)
    return df
