"""The signal along the head and behaviour, from the ground up (notebook 19 §12g).

Three questions, in order:
  1. How do the positions relate to each other? Most of K(x, t) is one common slow signal; what is left at each
     position, and is it shared with neighbours (domains) or not?
  2. How does each position behave on its own? Its gain on the common signal, its timing, its size, and how fast
     it can gain and lose signal (proxies for release and reuptake capacity).
  3. What part of each position's signal does behaviour account for, beyond the common signal, and with what
     timing? (ENCODING: behaviour history -> the signal at x, the physiological direction. Notebooks 05 / 06 asked
     the reverse, decoding, question.)

The model, in plain words
    K(x, t) = beta(x) * m(t) + R(x, t)
    m = the A-P mean (the common mode); beta(x) = each position's gain on it; R = what is left at each position
    (spatial.spatiotemporal.separability). Everything is per recording, so the same code runs on a GFP control:
    same optics, same motion, no serotonin. Every number here needs that reference next to it.

    explore     everything for one recording (A structure, B kinetics, C encoding); summary = one row of numbers
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.signals import fill_gaps_cols
from ..common.stats import ALPHAS, blocked_cv, block_centre, shift_idx, standardise
from ..spatial import spatiotemporal as st
from . import ap as AP

LAGS_S = tuple(range(-10, 45, 5))        # behaviour lags: + = the behaviour comes BEFORE the signal
M_LAGS_S = tuple(range(-20, 25, 5))      # common-mode lags (lets each position be early or late relative to m)
WIN_S = 5.0
N_SHIFT = 50
MIN_SHIFT_S = 60.0


# ----------------------------------------------------------------------------- helpers
def _lagged(v: np.ndarray, dt: float, lags_s, win_s: float) -> np.ndarray:
    """(T, n_lags): the mean of v over a win_s window centred lag s BEFORE each moment (lag < 0 = after)."""
    w = max(1, int(round(win_s / dt)))
    sm = pd.Series(v).rolling(w, center=True, min_periods=max(1, w // 2)).mean().to_numpy(float)
    out = np.full((len(v), len(lags_s)), np.nan)
    for j, L in enumerate(lags_s):
        k = int(round(L / dt))
        if k >= 0:
            out[k:, j] = sm[:len(v) - k]
        else:
            out[:k, j] = sm[-k:]
    return out


def _z(v):
    v = np.asarray(v, float)
    return (v - np.nanmean(v)) / (np.nanstd(v) or 1.0)


def _r2(pred: np.ndarray, Y: np.ndarray, bid: np.ndarray) -> np.ndarray:
    """Block-centred held-out R2 per output for every alpha: (n_alpha, n_out)."""
    yc = block_centre(Y, bid)
    out = []
    for p in pred:
        pc = block_centre(p, bid)
        ok = np.isfinite(pc) & np.isfinite(yc)
        with np.errstate(all='ignore'):
            sse = np.where(ok, (yc - pc) ** 2, 0).sum(0)
            sst = np.where(ok, yc ** 2, 0).sum(0)
            out.append(1 - sse / sst)
    return np.array(out)


def _cv_r2(X, Y, dt) -> np.ndarray:
    """Held-out R2 per output, the alpha chosen per output (the same rule for data and nulls)."""
    pred, bid = blocked_cv(X, Y, dt)
    return np.nanmax(_r2(pred, Y, bid), 0)


def _corr(A: np.ndarray) -> np.ndarray:
    return pd.DataFrame(A).corr(min_periods=30).to_numpy(float)


def _kernels(X, Y, alpha: float) -> np.ndarray:
    """Ridge coefficients (n_feat, n_out) on standardised features (K units per SD of the feature)."""
    ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
    A, _ = standardise(X[ok], X[ok][:1])
    Yc = Y[ok] - Y[ok].mean(0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt.T @ ((s / (s ** 2 + alpha))[:, None] * (U.T @ Yc))


def _domains(Cres: np.ndarray) -> np.ndarray:
    """Indices j such that a boundary lies between positions j and j + 1: local minima of the neighbour
    correlation of R that are below its median."""
    nc = np.array([Cres[j, j + 1] for j in range(len(Cres) - 1)])
    med = np.nanmedian(nc)
    b = [j for j in range(len(nc)) if np.isfinite(nc[j]) and nc[j] < med
         and (j == 0 or nc[j] <= nc[j - 1]) and (j == len(nc) - 1 or nc[j] <= nc[j + 1])]
    return np.array([j for j in b if 0 < j < len(nc) - 1], int)


# ----------------------------------------------------------------------------- the analysis
def explore(d, cols=('vel_um', 'motion'), lags_s=LAGS_S, m_lags_s=M_LAGS_S, win_s: float = WIN_S,
            n_shift: int = N_SHIFT, min_shift_s: float = MIN_SHIFT_S, seed: int = 0) -> dict:
    """Everything for one recording. Returns a dict with
    A  x, K, m, beta, R, C (positions x positions, of K), Cres (of R), dist (um), c_dist / cres_dist (mean
       correlation at each separation), share_R (variance share of each residual mode), modes (2, B) loadings of
       residual modes 1-2, share_common (B,) = R2 of K(x) on m, domains (boundary indices), lead_s, lock
    B  amp (B,) SD of K, rise / fall (B,) = 95th pct of dK/dt and |5th pct| / SD (1/s)
    C  r2_beh, r2_m, r2_both, unique (B,) held-out R2; unique_lo / unique_hi (B,) shift band, unique_fwer;
       kern / kern_R {col: (B, n_lags)} behaviour kernels for K and for R (K units per SD of the behaviour);
       lags_s; cols"""
    dt = d.dt
    ky = AP.kymograph(d)
    x = ky['x']
    K = fill_gaps_cols(ky['K'], dt, d.cfg.prep.max_gap_s)
    sep = st.separability(K)
    m, beta, R = sep['m0'], sep['beta'], sep['R']
    mc = m - np.nanmean(m)
    # A. structure between positions
    C, Cres = _corr(K), _corr(R)
    B = len(x)
    dx = float(np.median(np.diff(x)))
    c_dist = np.array([np.nanmean(np.diag(C, k)) for k in range(1, B)])
    cres_dist = np.array([np.nanmean(np.diag(Cres, k)) for k in range(1, B)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Rc = R - np.nanmean(R, 0)
        U, s, Vt = np.linalg.svd(np.where(np.isfinite(Rc), Rc, 0.0), full_matrices=False)
        share_common = np.array([1 - np.nanvar(R[:, b]) / np.nanvar(K[:, b]) for b in range(B)])
    share_R = s ** 2 / np.sum(s ** 2)
    sg = np.sign(Vt[:2][np.arange(2), np.abs(Vt[:2]).argmax(1)])
    modes = Vt[:2] * sg[:, None]
    scores = (U[:, :2] * s[:2] * sg).T                                # (2, T) time course of residual modes 1-2
    scores[:, ~np.isfinite(R).any(1)] = np.nan
    # a position that runs ahead of / behind the common mode leaves a residual ~ lead(x) * dm/dt: is residual mode 1
    # that timing pattern? r with dm/dt (and with m, for comparison)
    dm = AP._deriv(mc, dt, d.cfg.prep.smooth_s)
    r_mode_dm = np.array([pd.Series(sc).corr(pd.Series(dm)) for sc in scores])
    r_mode_m = np.array([pd.Series(sc).corr(pd.Series(mc)) for sc in scores])
    lp = AP.local_phase(d)
    # B. local kinetics
    dK = AP._deriv(K, dt, d.cfg.prep.smooth_s)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        amp = np.nanstd(K, 0)
        rise = np.nanpercentile(dK, 95, 0) / amp
        fall = -np.nanpercentile(dK, 5, 0) / amp
    # C. encoding
    beh = {c: _z(d.D[c].to_numpy(float)) for c in cols if c in d.D}
    cols = list(beh)
    Xm = _lagged(mc, dt, m_lags_s, win_s)

    def Xb_of(shift=0):
        return np.column_stack([_lagged(np.roll(beh[c], shift), dt, lags_s, win_s) for c in cols])

    Xb = Xb_of()
    r2_beh, r2_m = _cv_r2(Xb, K, dt), _cv_r2(Xm, K, dt)
    r2_both = _cv_r2(np.column_stack([Xm, Xb]), K, dt)
    unique = r2_both - r2_m
    rng = np.random.default_rng(seed)
    N = []
    for sh in shift_idx(len(K), dt, n_shift, rng, min_shift_s):
        N.append(_cv_r2(np.column_stack([Xm, Xb_of(sh)]), K, dt) - r2_m)
    N = np.array(N)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(N, 2.5, 0), np.nanpercentile(N, 97.5, 0)
        fwer = float(np.nanpercentile(np.nanmax(N, 1), 95))
    alpha = float(np.median(ALPHAS))
    nl = len(lags_s)
    kK = _kernels(Xb, K, alpha)
    kR = _kernels(Xb, R, alpha)
    kern = {c: kK[i * nl:(i + 1) * nl].T for i, c in enumerate(cols)}
    kern_R = {c: kR[i * nl:(i + 1) * nl].T for i, c in enumerate(cols)}
    return dict(name=d.name, x=x, t=d.t, dt=dt, K=K, m=m, beta=beta, R=R, C=C, Cres=Cres,
                dist=np.arange(1, B) * dx, scores=scores, dm=dm, r_mode_dm=r_mode_dm, r_mode_m=r_mode_m, c_dist=c_dist, cres_dist=cres_dist, share_R=share_R, modes=modes,
                share_common=share_common, domains=_domains(Cres), lead_s=lp['lead_s'], lock=lp['lock'],
                lock_null95=lp['lock_null95'], amp=amp, rise=rise, fall=fall,
                r2_beh=r2_beh, r2_m=r2_m, r2_both=r2_both, unique=unique, unique_lo=lo, unique_hi=hi,
                unique_fwer=fwer, unique_sig=unique > fwer, kern=kern, kern_R=kern_R, lags_s=np.asarray(lags_s, float),
                cols=cols, beh={c: d.D[c].to_numpy(float) for c in cols})


def summary(X: dict) -> dict:
    """One column of numbers per recording (see the notebook text for what each means)."""
    x, dm = X['x'], X['domains']
    edges = [round(float((x[j] + x[j + 1]) / 2)) for j in dm]
    out = {'common mode: median share of each position (all data, incl. slow drift)': np.nanmedian(X['share_common']),
           'residual mode 1 share of R': X['share_R'][0], 'residual mode 2 share of R': X['share_R'][1],
           'residual mode 1: |r| with dm/dt (timing) / with m': f"{abs(X['r_mode_dm'][0]):.2f} / {abs(X['r_mode_m'][0]):.2f}",
           'residual mode 2: |r| with dm/dt / with m': f"{abs(X['r_mode_dm'][1]):.2f} / {abs(X['r_mode_m'][1]):.2f}",
           'neighbour corr. of R (median)': np.nanmedian(np.diag(X['Cres'], 1)),
           'domain boundaries (um)': ', '.join(map(str, edges)) or 'none',
           'lead over S: range (s)': float(np.nanmax(X['lead_s']) - np.nanmin(X['lead_s'])),
           'rise / fall rate (median ratio)': np.nanmedian(X['rise'] / X['fall']),
           'R2 behaviour only (median over positions, held-out)': np.nanmedian(X['r2_beh']),
           'R2 common mode (median, held-out, block means removed)': np.nanmedian(X['r2_m']),
           'behaviour beyond common mode: max dR2': np.nanmax(X['unique']),
           'positions beyond chance (any position)': f"{int(X['unique_sig'].sum())}/{len(x)}"}
    for c in X['cols']:
        k = X['kern'][c]
        i = np.unravel_index(np.nanargmax(np.abs(k)), k.shape)
        out[f'{c}: strongest kernel lag (s) / position (um)'] = f'{X["lags_s"][i[1]]:+.0f} / {x[i[0]]:.0f}'
    return out
