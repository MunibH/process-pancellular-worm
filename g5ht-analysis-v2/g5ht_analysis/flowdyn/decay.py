"""Decays of the signal (notebook 20 §13): where and when they happen, how fast at each position, what the apparent
flow does during them, and why the flow cannot say whether a decay is loss in place (reuptake) or transport.

"Decay frames" are the frames inside the zigzag falls of the global signal (``decay.window``: the whole fall, or its
first ``release.sink_win_s``). Everything is computed from the flow bundle ``B`` and the analysis dict ``A`` of
``run_flowdyn.analyze``; nothing here runs the estimator on the recording.

Two readings of one decay
-------------------------
Write a = S − b for the signal above its floor. If signal is carried at a velocity u and removed at a rate k,

    ∂a/∂t + ∇·(u a) = − k a                (one equation; two unknown fields, u and k)

Any u can be paired with a k that satisfies it. The two extremes are

    in place     u = 0                      k = −(∂a/∂t) / a
    transport    u = the estimated flow     k = −(∂a/∂t + ∇·(u a)) / a  ≈  −∇·u

(the estimator makes ∂a/∂t + u·∇a ≈ 0, so what is left is the convergence of the flow). The two put the removal of
signal at different positions; over a region that the flow neither enters nor leaves they remove the same total.
The flow is only estimated where the signal is bright (the signal gate), so the transport reading exists only
there, and flow crossing the edge of that region changes its total. ``budget`` computes both loss fields,
``analyze`` their means over the decay frames (maps, A-P profiles with bootstrap intervals over falls).
``truth_scenarios`` applies the same two formulas to 1-D simulations with a known loss rate and velocity.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from . import estimate as E
from . import kinetics as KI
from . import release as RL
from .config import PX_UM, Config


def _nanmean(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _nanmedian(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


# ----------------------------------------------------------------------------- which frames are decays
def decay_frames(B: dict, A: dict, cfg: Config) -> dict:
    """The decay windows on the flow frames.

    Returns dict(falls (the sink table A['F'] with ``fe`` = last frame of the window), idx (T,) = row of ``falls``
    each frame belongs to (−1: not a decay, or an unusable frame), phase (T,) = progress 0 → 1 through the window
    (NaN outside), frames = indices of all decay frames)."""
    Fa = A['F'].reset_index(drop=True).copy()
    T = B['T']
    idx, phase = np.full(T, -1, int), np.full(T, np.nan)
    end = 'f1' if cfg.decay.window == 'fall' else 'fw'
    if cfg.decay.window not in ('fall', 'sink'):
        raise ValueError("decay.window is 'fall' or 'sink'")
    fe = []
    for k, e in enumerate(Fa.itertuples()):
        f0, f1 = int(e.f0), int(getattr(e, end))
        fe.append(f1)
        idx[f0:f1 + 1] = k
        phase[f0:f1 + 1] = np.linspace(0, 1, f1 - f0 + 1) if f1 > f0 else 0.0
    Fa['fe'] = np.asarray(fe, int)
    bad = ~np.asarray(B['ok'], bool)
    idx[bad], phase[bad] = -1, np.nan
    return dict(falls=Fa, idx=idx, phase=phase, frames=np.flatnonzero(idx >= 0))


# ----------------------------------------------------------------------------- 2-D fields
def smooth_movie(B: dict, sigma_s: float = 1.5, sigma_px: float = 1.5) -> np.ndarray:
    """The bundle's frames smoothed over ``sigma_s`` seconds and ``sigma_px`` pixels (Gaussian, NaN-aware; unusable
    frames carry no weight, so they are bridged). (T, H, W) float32, NaN outside the support. Same smoothing as
    ``movies.rate_of_change``."""
    X, sup = B['X'], B['support']
    w = (np.isfinite(X) & sup[None] & np.asarray(B['ok'], bool)[:, None, None]).astype(np.float32)
    sig = (sigma_s / B['dt'], sigma_px, sigma_px)
    num = ndimage.gaussian_filter(np.where(w > 0, X, 0).astype(np.float32), sig, mode='nearest', truncate=3.0)
    den = ndimage.gaussian_filter(w, sig, mode='nearest', truncate=3.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        F = np.where(den >= 0.3, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)
    F[:, ~sup] = np.nan
    return F


def budget(B: dict, F: np.ndarray, b: np.ndarray, which: str = 'u') -> dict:
    """Loss of signal at every pixel and frame under the two readings (module docstring), in signal units per second
    (> 0 = signal removed there, < 0 = signal added there).

    F (T, H, W) smoothed frames, b (H, W) floor. Returns dict of (T, H, W) float32:
        dS            ∂S/∂t
        amp           a = S − b
        loss_inplace  −∂a/∂t                              (u = 0)
        loss_transport −(∂a/∂t + u·∇a + a ∇·u)            (u = the estimated field ``which``; NaN where no estimate)
        resid         ∂a/∂t + u·∇a   what the brightness-constancy fit leaves unexplained
        conv          −a ∇·u         the part of loss_transport that comes from the convergence of the flow"""
    dt = B['dt']
    ux, uy = B[which]['u_x'], B[which]['u_y']
    dS = (np.gradient(F, axis=0) / dt).astype(np.float32)
    a = (F - b[None]).astype(np.float32)
    adv = (ux * np.gradient(a, axis=2) + uy * np.gradient(a, axis=1)) / PX_UM
    div = (np.gradient(ux, axis=2) + np.gradient(uy, axis=1)) / PX_UM
    resid = (dS + adv).astype(np.float32)
    conv = (-a * div).astype(np.float32)
    return dict(dS=dS, amp=a, loss_inplace=-dS, loss_transport=(conv - resid).astype(np.float32), resid=resid, conv=conv)


def _ratio(num, den, min_den):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > min_den, num / den, np.nan)


def _boot_ratio(num, den, n_boot, min_den, seed=0):
    """Pooled ratio Σ num / Σ den over falls (rows) with a 95 % bootstrap interval over falls: (value, lo, hi)."""
    n = num.shape[0]
    val = _ratio(num.sum(0), den.sum(0), min_den)
    if n < 3 or n_boot <= 0:
        return val, np.full(val.shape, np.nan), np.full(val.shape, np.nan)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, (n_boot, n))
    r = _ratio(num[i].sum(1), den[i].sum(1), min_den)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(r, 2.5, axis=0), np.nanpercentile(r, 97.5, axis=0)
    return val, np.where(np.isfinite(val), lo, np.nan), np.where(np.isfinite(val), hi, np.nan)


def _boot_share(num, ref, n_boot, seed=0):
    """Σ over falls of num (E, W), as a fraction of the total of ref (E, W) per µm of A-P, with a bootstrap interval
    over falls: (value, lo, hi). Σ value · PX_UM = total(num) / total(ref)."""
    n = num.shape[0]
    tot = ref.sum()
    val = num.sum(0) / tot / PX_UM if n and tot != 0 else np.full(num.shape[1:], np.nan)
    if n < 3 or n_boot <= 0:
        return val, np.full(val.shape, np.nan), np.full(val.shape, np.nan)
    i = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    with np.errstate(invalid='ignore', divide='ignore'):
        r = num[i].sum(1) / ref[i].sum((1, 2))[:, None] / PX_UM
    return val, np.nanpercentile(r, 2.5, axis=0), np.nanpercentile(r, 97.5, axis=0)


def boot_median(M: np.ndarray, n_boot: int = 1000, min_n: int = 2, seed: int = 0) -> tuple:
    """Median over falls (rows) of M (E, W) with a 95 % bootstrap interval over falls: (median, lo, hi). Positions
    with fewer than ``min_n`` values are NaN."""
    M = np.asarray(M, float)
    n = M.shape[0]
    keep = np.isfinite(M).sum(0) >= min_n
    med = np.where(keep, _nanmedian(M, 0), np.nan) if n else np.full(M.shape[1:], np.nan)
    if n < 3 or n_boot <= 0:
        return med, np.full(med.shape, np.nan), np.full(med.shape, np.nan)
    rng = np.random.default_rng(seed)
    r = _nanmedian(M[rng.integers(0, n, (n_boot, n))], 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(r, 2.5, axis=0), np.nanpercentile(r, 97.5, axis=0)
    return med, np.where(keep, lo, np.nan), np.where(keep, hi, np.nan)


def _sum(a, sel):
    return np.where(sel, a, 0.0).sum(0, dtype=np.float64)


# ----------------------------------------------------------------------------- per fall, along A-P
def local_peak_lag(St: np.ndarray, falls: pd.DataFrame, dt: float, amp: np.ndarray, win_s=(-10.0, 20.0), min_amp_frac: float = 0.2) -> np.ndarray:
    """(E, W) seconds: when each A-P position reaches its own maximum, relative to the peak of the global signal
    (the start of the fall). > 0: that position peaks (and starts to decay) later. NaN where the local amplitude is
    below ``min_amp_frac`` × the largest of that fall, or the maximum is at the edge of the search window."""
    T, W = St.shape
    out = np.full((len(falls), W), np.nan)
    for k, e in enumerate(falls.itertuples()):
        f0 = int(e.f0)
        w0, w1 = max(0, f0 + int(round(win_s[0] / dt))), min(T - 1, f0 + int(round(win_s[1] / dt)))
        seg = St[w0:w1 + 1]
        fin = np.isfinite(seg).all(0)
        if seg.shape[0] < 5 or not fin.any():
            continue
        i = np.argmax(np.where(fin[None], seg, -np.inf), 0)
        a = amp[k]
        good = fin & (i > 0) & (i < seg.shape[0] - 1) & np.isfinite(a) & (a >= min_amp_frac * np.nanmax(a))
        out[k] = np.where(good, (w0 + i - f0) * dt, np.nan)
    return out


# ----------------------------------------------------------------------------- everything
def analyze(B: dict, A: dict, cfg: Config, which: str = 'u') -> dict:
    """Everything §13 of the notebook plots. Returns a dict with

    falls, idx, phase, frames    the decay windows (``decay_frames``)
    x, t                         A-P positions (µm), time (s from the encounter)
    RK                           kinetics.rate_kymo of the signal kymograph: rate, dSdt, amp, floor
    St                           the kymograph smoothed as in RK (T, W)
    lam_xt                       decay rate −(dS/dt)/(S − b) (1/s) inside the decay windows where the signal is falling
    lost, lam, lam_trough, t_half, lag      per fall × A-P position (E, W): signal lost over the window, fitted decay
                                 rate with the percentile floor / with each fall's own trough as the floor,
                                 model-free half-time, local peak time relative to the global peak
    prof                         A-P profiles pooled over the decays, each (value, lo, hi) with a bootstrap interval
                                 over falls: lam, lam_trough, t_half, lag, lost, ux, k_inplace, k_inplace_all,
                                 k_transport, share_inplace_all, share_inplace, share_transport, amp
                                 (k_inplace / share_inplace: only the pixels and frames with a flow estimate, the
                                 ones the transport reading exists for; *_all: the whole head)
    ux_fall                      mean u_x of each fall (E, W); ux_models = the mean over all decay frames of the
                                 apparent flow of each no-transport model of A['KM']
    maps                         2-D means over the decay frames: S, dS, amp, ux, uy, est (fraction of frames with a
                                 flow estimate), div, k_inplace, k_inplace_all, k_transport, lam_fit (A['PR'])
    phases                       the same maps (S, dS, k_inplace_all, ux, uy, div) for each part of the decays (early … late)
    amp_rate                     decay rate against amplitude: coarse-bin pairs (x, amp, lam) and their rank correlation
    aligned                      the decays cut out around their peaks and stacked (``aligned``)
    rate_flow                    decay rate against flow speed and convergence (``rate_flow``)
    sink                         decay rate and other positions relative to the sink (``sink_relations``)
    numbers                      scalars used by ``summary``
    table                        one row per fall"""
    dc, kc = cfg.decay, cfg.kin
    K = A['K']
    x, t, dt = K['x'], np.asarray(B['t'], float), B['dt']
    W = x.size
    D = decay_frames(B, A, cfg)
    falls, idx, fr = D['falls'], D['idx'], D['frames']
    n = len(falls)
    D.update(x=x, t=t, which=which)

    # ---- the kymograph: rate of change and decay rate
    RK = A['RK'] if 'RK' in A else KI.rate_kymo(K['S'], dt, B['ok'], kc.floor_pct, cfg.release.smooth_um, cfg.flow.sigma_w_t, kc.min_amp_frac)
    St = RK['amp'] + RK['floor'][None]
    with np.errstate(invalid='ignore'):
        lam_xt = np.where((idx >= 0)[:, None] & (RK['dSdt'] < 0), -RK['rate'], np.nan)
    D.update(RK=RK, St=St, lam_xt=lam_xt)

    # ---- per fall × position
    win = falls.assign(f1=falls['fe'])
    FR = A['FR'] if cfg.decay.window == 'fall' and len(A['FR']['ids']) == n else KI.fall_rates(K['S'], win, dt, kc, B['ok'], cfg.release.smooth_um)
    FRt = KI.fall_rates(K['S'], win, dt, replace(kc, floor='trough'), B['ok'], cfg.release.smooth_um)
    Ss = RL.smooth_profile(K['S'], cfg.release.smooth_um)
    lost = np.stack([KI._level(Ss, int(e.f0), kc.pad_frames) - KI._level(Ss, int(e.fe), kc.pad_frames) for e in falls.itertuples()]) if n else np.empty((0, W))
    lag = local_peak_lag(St, falls, dt, FR['amp'], dc.lag_win_s, kc.min_amp_frac) if n else np.empty((0, W))
    ux_fall = np.stack([_nanmean(K['ux'][int(e.f0):int(e.fe) + 1], 0) for e in falls.itertuples()]) if n else np.empty((0, W))
    D.update(lost=lost, lam=FR['lam'], lam_trough=FRt['lam'], t_half=FR['t_half'], amp_ev=FR['amp'], lag=lag, ux_fall=ux_fall,
             lam_global=FR['lam_global'])

    # ---- the two readings: 2-D loss fields, summed per fall and A-P column
    F = smooth_movie(B, dc.rate_sigma_s, dc.rate_sigma_px)
    b2 = KI.floor_of(F, B['ok'], kc.floor_pct)
    G = budget(B, F, b2, which)
    m = B['mask']
    fin_all = m[None] & np.isfinite(G['dS']) & np.isfinite(G['amp'])
    fin_est = fin_all & np.isfinite(G['loss_transport'])
    H = m.shape[0]
    num_i, num_t, den, num_ia, den_a = (np.zeros((n, W)) for _ in range(5))
    sI, sT, sA, sIa, sAa, cnt, cnt_a = (np.zeros((H, W)) for _ in range(7))
    ss_res = ss_tot = 0.0
    for k, e in enumerate(falls.itertuples()):
        f = np.arange(int(e.f0), int(e.fe) + 1)
        f = f[idx[f] == k]
        if not f.size:
            continue
        ge, ga = fin_est[f], fin_all[f]
        pI, pT, pA = _sum(G['loss_inplace'][f], ge), _sum(G['loss_transport'][f], ge), _sum(G['amp'][f], ge)
        pIa, pAa = _sum(G['loss_inplace'][f], ga), _sum(G['amp'][f], ga)
        num_i[k], num_t[k], den[k], num_ia[k], den_a[k] = pI.sum(0), pT.sum(0), pA.sum(0), pIa.sum(0), pAa.sum(0)
        sI += pI; sT += pT; sA += pA; sIa += pIa; sAa += pAa; cnt += ge.sum(0); cnt_a += ga.sum(0)      # noqa: E702
        ss_res += float((np.where(ge, G['resid'][f], 0.0).astype(np.float64) ** 2).sum())
        ss_tot += float((np.where(ge, G['dS'][f], 0.0).astype(np.float64) ** 2).sum())
    rng_disp = float(B['s_hi'] - B['s_lo'])
    nfr = max(fr.size, 1)
    gate_a = (cnt_a >= dc.min_frames_frac * nfr) & (sAa / np.maximum(cnt_a, 1) >= dc.min_amp_frac * rng_disp)
    gate_e = (cnt >= dc.min_frames_frac * nfr) & (sA / np.maximum(cnt, 1) >= dc.min_amp_frac * rng_disp)
    with np.errstate(invalid='ignore', divide='ignore'):
        maps = dict(S=_nanmean(F[fr], 0) if fr.size else np.full((H, W), np.nan), dS=_nanmean(G['dS'][fr], 0) if fr.size else np.full((H, W), np.nan),
                    amp=np.where(cnt_a > 0, sAa / np.maximum(cnt_a, 1), np.nan),
                    k_inplace_all=np.where(gate_a, sIa / sAa, np.nan), k_inplace=np.where(gate_e, sI / sA, np.nan),
                    k_transport=np.where(gate_e, sT / sA, np.nan), est=np.where(m, cnt / nfr, np.nan), floor=b2)
    U = B[which]
    for kk, src in (('ux', U['u_x']), ('uy', U['u_y'])):
        v = _nanmean(src[fr], 0) if fr.size else np.full((H, W), np.nan)
        maps[kk] = np.where(np.isfinite(src[fr]).mean(0) >= dc.min_est_frac, v, np.nan) if fr.size else v
    DIV = ((np.gradient(U['u_x'], axis=2) + np.gradient(U['u_y'], axis=1)) / PX_UM).astype(np.float32)
    maps['div'] = np.where(np.isfinite(DIV[fr]).mean(0) >= dc.min_est_frac, _nanmean(DIV[fr], 0), np.nan) if fr.size else np.full((H, W), np.nan)
    PR = A.get('PR')
    if PR is not None and np.ndim(PR.get('lam_map', None)) == 2:
        maps['lam_fit'] = np.where(PR['n'] >= max(2, int(0.4 * PR['lam'].shape[0])), PR['lam_map'], np.nan)
    D['maps'] = maps

    # ---- early … late parts of the decays
    phases = []
    for j in range(dc.phases):
        lo, hi = j / dc.phases, (j + 1) / dc.phases
        fj = np.flatnonzero((idx >= 0) & (D['phase'] >= lo) & ((D['phase'] < hi) | ((j == dc.phases - 1) & (D['phase'] <= hi))))
        if not fj.size:
            continue
        ga = fin_all[fj]
        a_, l_ = _sum(G['amp'][fj], ga), _sum(G['loss_inplace'][fj], ga)
        c_ = ga.sum(0)
        g_ = (c_ >= dc.min_frames_frac * fj.size) & (a_ / np.maximum(c_, 1) >= dc.min_amp_frac * rng_disp)
        with np.errstate(invalid='ignore', divide='ignore'):
            p = dict(label=f'{lo:.0%}–{hi:.0%}\nof each decay', n=int(fj.size), S=_nanmean(F[fj], 0), dS=_nanmean(G['dS'][fj], 0),
                     k_inplace_all=np.where(g_, l_ / a_, np.nan))
        for kk, src in (('ux', U['u_x']), ('uy', U['u_y'])):
            p[kk] = np.where(np.isfinite(src[fj]).mean(0) >= dc.min_est_frac, _nanmean(src[fj], 0), np.nan)
        p['div'] = np.where(np.isfinite(DIV[fj]).mean(0) >= dc.min_est_frac, _nanmean(DIV[fj], 0), np.nan)
        phases.append(p)
    D['phases'] = phases

    # ---- A-P profiles pooled over decays, with intervals over falls
    nb = dc.n_boot
    min_den = dc.min_amp_frac * float(np.nanmax(den_a.sum(0))) if n and np.nanmax(den_a.sum(0)) > 0 else np.inf
    prof = dict(lam=boot_median(FR['lam'], nb), lam_trough=boot_median(FRt['lam'], nb), t_half=boot_median(FR['t_half'], nb),
                lag=boot_median(lag, nb), lost=boot_median(lost, nb, min_n=1), ux=boot_median(ux_fall, nb),
                k_inplace=_boot_ratio(num_i, den, nb, min_den), k_inplace_all=_boot_ratio(num_ia, den_a, nb, min_den),
                k_transport=_boot_ratio(num_t, den, nb, min_den))
    prof['share_inplace_all'] = _boot_share(num_ia, num_ia, nb)    # all three as a fraction of the loss of the whole head, per µm
    prof['share_inplace'] = _boot_share(num_i, num_ia, nb)
    prof['share_transport'] = _boot_share(num_t, num_ia, nb)
    with np.errstate(invalid='ignore', divide='ignore'):
        prof['amp'] = (np.where(den_a.sum(0) > 0, den_a.sum(0) / np.maximum(cnt_a.sum(0), 1), np.nan),) if n else (np.full(W, np.nan),)
    D['prof'] = prof
    D['ux_models'] = {name: _nanmean(Km['ux'][fr], 0) for name, Km in (A.get('KM') or {}).items()} if fr.size else {}
    D['ux_mean'] = _nanmean(K['ux'][fr], 0) if fr.size else np.full(W, np.nan)

    # ---- decay rate against amplitude (coarse bins)
    lam_c, xc = KI.coarsen(FR['lam'], x, kc.coarse)
    amp_c, _ = KI.coarsen(FR['amp'], x, kc.coarse)
    ok = np.isfinite(lam_c) & np.isfinite(amp_c)
    xx = np.broadcast_to(xc[None], lam_c.shape)
    ar = dict(x=xx[ok], amp=amp_c[ok], lam=lam_c[ok], r=np.nan, p=np.nan, r_profile=np.nan)
    if ok.sum() >= 8:
        ar['r'], ar['p'] = (float(v) for v in stats.spearmanr(amp_c[ok], lam_c[ok]))
        pa, pl = _nanmedian(amp_c, 0), _nanmedian(lam_c, 0)
        o2 = np.isfinite(pa) & np.isfinite(pl)
        if o2.sum() >= 5:
            ar['r_profile'] = float(stats.spearmanr(pa[o2], pl[o2])[0])
    D['amp_rate'] = ar
    half = n // 2
    D['halves'] = (boot_median(FR['lam'][:half], 0)[0], boot_median(FR['lam'][half:], 0)[0]) if n >= 4 else None

    # ---- scalars
    sp = np.hypot(U['u_x'], U['u_y'])[:, m]
    ev = A['EV']['used']
    rise_fr = np.concatenate([np.arange(int(e.f0), int(e.f1) + 1) for e in ev[ev.kind == 'rise'].itertuples()]) if (ev.kind == 'rise').any() else np.array([], int)
    other = np.setdiff1d(np.flatnonzero(B['ok']), np.r_[fr, rise_fr])
    post = (t >= 0) if B.get('enc') is not None else np.ones(B['T'], bool)
    bright = fin_all[fr] & (G['amp'][fr] >= dc.min_amp_frac * rng_disp) if fr.size else np.zeros((0, H, W), bool)
    dSf = G['dS'][fr] if fr.size else np.zeros((0, H, W), np.float32)
    gain, loss = float(np.where(bright & (dSf > 0), dSf, 0).sum(dtype=np.float64)), float(-np.where(bright & (dSf < 0), dSf, 0).sum(dtype=np.float64))
    D['numbers'] = dict(
        n_falls=n, decay_s=float(fr.size * dt), frac_time=float(fr.size / max(int((post & B['ok']).sum()), 1)),
        speed_decay=float(_nanmedian(sp[fr])) if fr.size else np.nan, speed_rise=float(_nanmedian(sp[rise_fr])) if rise_fr.size else np.nan,
        speed_other=float(_nanmedian(sp[other])) if other.size else np.nan,
        bc_r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        total_ratio=float(num_t.sum() / num_i.sum()) if n and num_i.sum() != 0 else np.nan,
        frac_loss_est=float(num_i.sum() / num_ia.sum()) if n and num_ia.sum() != 0 else np.nan,
        frac_est=float(fin_est[fr].sum() / max(int(fin_all[fr].sum()), 1)) if fr.size else np.nan,
        frac_px_gaining=float((bright & (dSf > 0)).sum() / max(int(bright.sum()), 1)) if fr.size else np.nan,
        gain_over_loss=gain / loss if loss > 0 else np.nan)
    D['table'] = fall_table(B, A, D, cfg)
    D['aligned'] = aligned(B, A, D, cfg)
    D['rate_flow'] = rate_flow(B, A, D, cfg, which)
    D['sink'] = sink_relations(B, A, D, cfg)
    return D


# ----------------------------------------------------------------------------- decays aligned to their peak
ALIGNED = ('S', 'frac', 'dSdt', 'rate', 'ux', 'div')
ALIGNED_LABELS = {'S': 'signal (ΔR/R₀)', 'frac': 'signal left (fraction of the peak)', 'dSdt': 'dS/dt (ΔR/R₀ per s)',
                  'rate': 'fractional rate (dS/dt)/(S − b) (1/s)', 'ux': 'u_x (µm/s)', 'div': 'divergence (1/s)'}


def _corr(a, b, min_n=30):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def aligned(B: dict, A: dict, D: dict, cfg: Config) -> dict:
    """Every decay's A-P kymographs cut out around its peak and stacked, so they can be compared and averaged.

    tau (n,) seconds from the peak (−decay.pre_s … +decay.post_s). ``stack[q]`` (E, n, W) for q in ALIGNED:
    S, frac (signal above the floor as a fraction of its value at the peak; positions with too little amplitude are
    NaN), dSdt, rate (the signed fractional rate), ux, div. Frames after a decay's own end (the trough) are NaN, so
    the next rise never enters the average; frames before the peak are kept.
    mean[q] (n, W): mean over decays where at least half of them (and two) contribute. n_ev (n,): decays contributing at each time.
    agree[q] (n, W): fraction of the contributing decays whose value has the sign of the mean (dSdt, rate, ux, div);
    for 'frac' the SD across decays. loo[q] (E,): correlation of each decay (tau ≥ 0) with the mean of the *other*
    decays, over the (time, position) points both have."""
    K, RK, falls, dt = A['K'], D['RK'], D['falls'], B['dt']
    pre, post = int(round(cfg.decay.pre_s / dt)), int(round(cfg.decay.post_s / dt))
    n, W, E_ = pre + post + 1, K['x'].size, len(falls)
    tau = (np.arange(n) - pre) * dt
    src = dict(S=K['S'], dSdt=RK['dSdt'], rate=RK['rate'], ux=K['ux'], div=K['div'], amp=RK['amp'])
    stack = {q: np.full((E_, n, W), np.nan, np.float32) for q in src}
    ok = np.asarray(B['ok'], bool)
    for k, e in enumerate(falls.itertuples()):
        f0, fe = int(e.f0), int(e.fe)
        a0, a1 = max(0, f0 - pre), min(B['T'] - 1, f0 + post, fe)
        if k > 0:                                                    # never reach back into the previous decay
            a0 = max(a0, int(falls['fe'].iloc[k - 1]) + 1)
        sl, dst = slice(a0, a1 + 1), slice(a0 - f0 + pre, a1 - f0 + pre + 1)
        for q, M in src.items():
            stack[q][k, dst] = np.where(ok[sl, None], M[sl], np.nan)
    a_pk = stack['amp'][:, pre:pre + 3].copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        a_pk = np.nanmean(a_pk, 1)                                   # (E, W) amplitude at the peak
        good = a_pk >= cfg.kin.min_amp_frac * np.nanmax(a_pk, 1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        stack['frac'] = np.where(good[:, None], stack['amp'] / a_pk[:, None], np.nan).astype(np.float32)
    del stack['amp']
    cnt = {q: np.isfinite(stack[q]).sum(0) for q in stack}
    need = max(2, int(np.ceil(E_ / 2)))                             # at least half of the decays (and two)
    mean = {q: np.where(cnt[q] >= need, _nanmean(stack[q], 0), np.nan) if E_ else np.full((n, W), np.nan) for q in stack}
    agree = {}
    for q in ('dSdt', 'rate', 'ux', 'div'):
        with np.errstate(invalid='ignore', divide='ignore'):
            same = (np.sign(stack[q]) == np.sign(mean[q])[None]) & np.isfinite(stack[q])
            agree[q] = np.where(cnt[q] >= need, same.sum(0) / np.maximum(cnt[q], 1), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        agree['frac'] = np.where(cnt['frac'] >= need, np.nanstd(stack['frac'], 0), np.nan) if E_ else np.full((n, W), np.nan)
    loo = {}
    for q in stack:
        r = np.full(E_, np.nan)
        if E_ >= 3:
            tot, c = np.nansum(stack[q], 0), cnt[q]
            for k in range(E_):
                fin = np.isfinite(stack[q][k])
                with np.errstate(invalid='ignore', divide='ignore'):
                    others = np.where(c - fin >= 1, (tot - np.where(fin, stack[q][k], 0)) / np.maximum(c - fin, 1), np.nan)
                r[k] = _corr(stack[q][k][pre:].ravel(), others[pre:].ravel())
        loo[q] = r
    n_ev = np.isfinite(stack['S']).any(2).sum(0) if E_ else np.zeros(n, int)
    return dict(tau=tau, stack=stack, mean=mean, agree=agree, loo=loo, n_ev=n_ev, pre=pre)


# ----------------------------------------------------------------------------- decay rate against the flow
def _spear(a, b, min_n=8):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return np.nan, np.nan, int(ok.sum())
    r, p = stats.spearmanr(a[ok], b[ok])
    return float(r), float(p), int(ok.sum())


def rate_flow(B: dict, A: dict, D: dict, cfg: Config, which: str = 'u') -> dict:
    """How the decay rate relates to the apparent flow, at three levels.

    bins     one point per decay × coarse A-P bin (kin.coarse native bins): x, lam (fitted rate), ux, speed (|u_x|),
             conv (convergence = −divergence, 1/s), each the mean over the frames of that decay; Spearman r, p, n of
             lam against speed and against conv.
    frames   one point per decay frame × coarse bin with a flow estimate: rate = −(dS/dt)/(S − b), conv, speed.
    decays   one row per decay: lam (rate of the A-P mean), speed (median flow speed over the head, µm/s), jump (the
             velocity step across the sink, µm/s), conv_sink (convergence within release.smooth_um of the sink).
    prof     A-P profiles over decays with bootstrap intervals: div, speed.
    If all of the loss were the convergence of a real flow, rate = conv (the identity line of the figures); loss in
    place puts the points above it. frames['models'][name]: the same points with the convergence of the apparent flow
    of each no-transport model (r = rate against it, r_meas = measured convergence against it)."""
    K, x, kc, rc, falls = A['K'], D['x'], cfg.kin, cfg.release, D['falls']
    n, W = len(falls), D['x'].size
    idx = D['idx']
    div_fall = np.stack([_nanmean(K['div'][idx == k], 0) if (idx == k).any() else np.full(W, np.nan) for k in range(n)]) if n else np.empty((0, W))
    spd_fall = np.stack([_nanmean(np.abs(K['ux'][idx == k]), 0) if (idx == k).any() else np.full(W, np.nan) for k in range(n)]) if n else np.empty((0, W))
    lam_c, xc = KI.coarsen(D['lam'], x, kc.coarse)
    ux_c, conv_c, spd_c = KI.coarsen(D['ux_fall'], x, kc.coarse)[0], -KI.coarsen(div_fall, x, kc.coarse)[0], KI.coarsen(spd_fall, x, kc.coarse)[0]
    xx = np.broadcast_to(xc[None], lam_c.shape)
    kk = np.broadcast_to(np.arange(n)[:, None], lam_c.shape)
    bins = dict(x=xx.ravel(), k=kk.ravel(), lam=lam_c.ravel(), ux=ux_c.ravel(), speed=spd_c.ravel(), conv=conv_c.ravel())
    bins['r_speed'], bins['r_conv'], bins['r_ux'] = _spear(bins['lam'], bins['speed']), _spear(bins['lam'], bins['conv']), _spear(bins['lam'], bins['ux'])
    fr = D['frames']
    if fr.size:
        rt = -KI.coarsen(D['RK']['rate'][fr], x, kc.coarse)[0]
        cv = -KI.coarsen(K['div'][fr], x, kc.coarse)[0]
        sp = np.abs(KI.coarsen(K['ux'][fr], x, kc.coarse)[0])
        ok = np.isfinite(rt) & np.isfinite(cv)
        frames = dict(rate=rt[ok], conv=cv[ok], speed=sp[ok], x=np.broadcast_to(xc[None], rt.shape)[ok])
    else:
        frames = dict(rate=np.array([]), conv=np.array([]), speed=np.array([]), x=np.array([]))
    frames['r_conv'], frames['r_speed'] = _spear(frames['rate'], frames['conv'], 30), _spear(frames['rate'], frames['speed'], 30)
    # the same relation in the no-transport models (every pixel only dims): measured rate against the model's convergence
    frames['models'] = {}
    for name, Km in (A.get('KM') or {}).items():
        if name.startswith('_') or not fr.size:
            continue
        cm = -KI.coarsen(Km['div'][fr], x, kc.coarse)[0]
        okm = np.isfinite(rt) & np.isfinite(cm)
        frames['models'][name] = dict(rate=rt[okm], conv=cm[okm], r=_spear(rt[okm], cm[okm], 30),
                                      r_meas=_spear(cv[np.isfinite(cv) & np.isfinite(cm)], cm[np.isfinite(cv) & np.isfinite(cm)], 30))
    frames['frac_above'] = float(np.mean(frames['rate'] > frames['conv'])) if frames['rate'].size else np.nan
    U, m = B[which], B['mask']
    rows = []
    for k, e in enumerate(falls.itertuples()):
        f = np.flatnonzero(idx == k)
        sp_k = float(_nanmedian(np.hypot(U['u_x'][f][:, m], U['u_y'][f][:, m]))) if f.size else np.nan
        cs = np.nan
        if np.isfinite(e.x_flow):
            near = np.abs(x - e.x_flow) <= rc.smooth_um
            fs = f[f <= int(e.fw)]
            cs = float(-_nanmean(K['div'][fs][:, near])) if fs.size else np.nan
        rows.append(dict(id=e.id, lam=D['lam_global'][k], speed=sp_k, jump=getattr(e, 'jump', np.nan), conv_sink=cs))
    dec = pd.DataFrame(rows, columns=['id', 'lam', 'speed', 'jump', 'conv_sink'])
    nb = cfg.decay.n_boot
    return dict(bins=bins, frames=frames, decays=dec, xc=xc, div_fall=div_fall,
                prof=dict(div=boot_median(div_fall, nb), speed=boot_median(spd_fall, nb)),
                r_dec={c: _spear(dec['lam'].to_numpy(float), dec[c].to_numpy(float), 4) for c in ('speed', 'jump', 'conv_sink')})


# ----------------------------------------------------------------------------- decay rate against the sink
def _shift(v, i0, half):
    """v (W,) re-indexed so that element ``half`` of the output is v[i0]."""
    out = np.full(2 * half + 1, np.nan)
    a, b = max(0, i0 - half), min(v.size, i0 + half + 1)
    out[a - i0 + half:b - i0 + half] = v[a:b]
    return out


SINK_PHASES = (0.0, 1 / 3, 2 / 3)                 # signal profiles around the sink: at the peak, 33 % and 67 % through the decay
SINK_PHASE_KEYS = ('S_peak', 'S_33', 'S_67')


def sink_relations(B: dict, A: dict, D: dict, cfg: Config, half_um: float = 70.0) -> dict:
    """The decay rate relative to the sink of the apparent flow.

    table    one row per decay: A-P position (µm) of the sink (x_sink), of the signal maximum at the peak, of the
             fastest fitted rate, of the largest loss, of the most convergent divergence (x_conv), and of the sink
             the same locator finds in the apparent flow of each no-transport model (x_sink_<model>; in those movies
             every pixel only dims in place, nothing moves); lam_sink / lam_far = fitted rate within
             release.smooth_um of the sink / median over the positions farther than 3 × that.
    d        distance from the sink (µm, + = posterior of it); prof[q] = (median, lo, hi) over decays and
             per[q] (E, n) for q in lam, lam_rel (rate / the decay's own median rate), lost_rel, amp_rel (÷ the
             decay's maximum), ux, div, and S_peak / S_33 / S_67 = the signal profile (ΔR/R₀, smoothed over
             release.smooth_um) at the peak and 33 % / 67 % of the way through the decay;
             S_*_rel = the same profile ÷ its own value at the sink (1 at distance 0).
    numbers  median absolute distances between the positions, and the median lam_sink / lam_far."""
    K, x, rc, falls, T = A['K'], D['x'], cfg.release, D['falls'], D['table']
    n = len(falls)
    px = float(abs(x[1] - x[0]))
    half = int(round(half_um / px))
    d = (np.arange(2 * half + 1) - half) * px
    RF = D['rate_flow']
    rc0 = replace(rc, n_boot=0)
    models = [k for k in (A.get('KM') or {}) if not k.startswith('_')]
    rows, per = [], {q: np.full((n, d.size), np.nan) for q in ('lam', 'lam_rel', 'lost_rel', 'amp_rel', 'ux', 'div') + SINK_PHASE_KEYS + tuple(f'{q_}_rel' for q_ in SINK_PHASE_KEYS)}
    Ss = RL.smooth_profile(K['S'], rc.smooth_um)
    for k, e in enumerate(falls.itertuples()):
        f0, fw = int(e.f0), int(e.fw)
        lam = D['lam'][k]
        r = dict(id=e.id, t0=e.t0, x_sink=e.x_flow, x_signal_max=T['x_signal_max'].iloc[k], x_rate_max=T['x_rate_max'].iloc[k],
                 x_loss_max=T['x_loss_max'].iloc[k], x_conv=RL.div_extremum(K['div'][f0:fw + 1], x, -1, rc), lam_sink=np.nan, lam_far=np.nan)
        for name in models:
            r[f'x_sink_{name}'] = RL.locate(A['KM'][name]['ux'][f0:fw + 1], x, -1, rc0, seed=k)['x']
        if np.isfinite(e.x_flow):
            i0 = int(np.argmin(np.abs(x - e.x_flow)))
            dist = np.abs(x - e.x_flow)
            r['lam_sink'], r['lam_far'] = float(_nanmedian(lam[dist <= rc.smooth_um])), float(_nanmedian(lam[dist > 3 * rc.smooth_um]))
            with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                per['lam'][k] = _shift(lam, i0, half)
                per['lam_rel'][k] = _shift(lam / np.nanmedian(lam), i0, half)
                per['lost_rel'][k] = _shift(D['lost'][k] / np.nanmax(D['lost'][k]), i0, half)
                per['amp_rel'][k] = _shift(D['amp_ev'][k] / np.nanmax(D['amp_ev'][k]), i0, half)
                per['ux'][k] = _shift(RL.smooth_profile(D['ux_fall'][k], rc.smooth_um) * np.where(np.isfinite(D['ux_fall'][k]), 1, np.nan), i0, half)
                per['div'][k] = _shift(RF['div_fall'][k], i0, half)
                for key, ph in zip(SINK_PHASE_KEYS, SINK_PHASES):
                    fp = f0 + int(round(ph * (int(e.fe) - f0)))
                    per[key][k] = _shift(KI._level(Ss, fp, cfg.kin.pad_frames), i0, half)
                    per[f'{key}_rel'][k] = per[key][k] / per[key][k][half]        # ÷ that profile's own value at the sink
        rows.append(r)
    cols = ['id', 't0', 'x_sink', 'x_signal_max', 'x_rate_max', 'x_loss_max', 'x_conv', 'lam_sink', 'lam_far'] + [f'x_sink_{m_}' for m_ in models]
    tab = pd.DataFrame(rows, columns=cols)
    nb = cfg.decay.n_boot
    num = {f'd_{c[2:]}': float(_nanmedian(np.abs(tab['x_sink'] - tab[c]))) if n else np.nan for c in cols if c.startswith('x_') and c != 'x_sink'}
    with np.errstate(invalid='ignore', divide='ignore'):
        num['lam_ratio'] = float(_nanmedian(tab['lam_sink'] / tab['lam_far'])) if n else np.nan
    num['sink_sd'] = float(np.nanstd(tab['x_sink'])) if n else np.nan
    num['rate_max_sd'] = float(np.nanstd(tab['x_rate_max'])) if n else np.nan
    return dict(table=tab, d=d, per=per, prof={q: boot_median(v, nb) for q, v in per.items()}, numbers=num, models=models)


def fall_table(B: dict, A: dict, D: dict, cfg: Config) -> pd.DataFrame:
    """One row per decay: when (t0, duration), how large (amp), where (A-P position of the largest loss of signal, of
    the fastest fractional decay, of the signal maximum, of the flow's sink) and how fast (rate of the A-P mean and
    its half-time, range of the rate along A-P)."""
    x = D['x']
    SG = A['SG'].set_index('id') if len(A.get('SG', [])) and 'id' in A['SG'] else None
    rows = []
    for k, e in enumerate(D['falls'].itertuples()):
        lam = RL.smooth_profile(D['lam'][k], cfg.release.smooth_um)
        lam = np.where(np.isfinite(D['lam'][k]), lam, np.nan)
        lg = D['lam_global'][k]
        r = dict(id=e.id, t0=e.t0, duration_s=e.duration_s, window_s=(int(e.fe) - int(e.f0)) * B['dt'], amp=e.amp,
                 x_loss_max=RL.peak_pos(RL.smooth_profile(D['lost'][k], cfg.release.smooth_um), x),
                 x_rate_max=RL.peak_pos(lam, x), x_signal_max=e.x_peak0, x_sink=e.x_flow,
                 rate_mean=lg, half_time_s=np.log(2) / lg if np.isfinite(lg) and lg > 0 else np.nan,
                 rate_p10=np.nanpercentile(lam, 10) if np.isfinite(lam).any() else np.nan,
                 rate_p90=np.nanpercentile(lam, 90) if np.isfinite(lam).any() else np.nan,
                 peak_lag_range_s=(np.nanpercentile(D['lag'][k], 90) - np.nanpercentile(D['lag'][k], 10)) if np.isfinite(D['lag'][k]).sum() > 5 else np.nan)
        if SG is not None and e.id in SG.index:
            r.update(frac_positions_gaining=SG.loc[e.id, 'frac_gain'], redistribution=SG.loc[e.id, 'index'])
        rows.append(r)
    return pd.DataFrame(rows)


def _where(prof, x, fn=np.nanargmax):
    v = prof[0]
    if not np.isfinite(v).any():
        return np.nan, np.nan
    i = int(fn(v))
    return float(x[i]), float(v[i])


def summary(B: dict, A: dict, D: dict) -> pd.DataFrame:
    """The numbers of the decay section, one per row, with how to read each."""
    N, x, P_ = D['numbers'], D['x'], D['prof']
    T = D['table']
    rows = []

    def add(q, v, note=''):
        rows.append({'quantity': q, 'value': v, 'how to read it': note})
    add('decays analysed', N['n_falls'], f"{N['decay_s']:.0f} s in total, {N['frac_time']:.0%} of the usable post-encounter time")
    if len(T):
        add('duration (s): median [range]', f"{T['duration_s'].median():.0f} [{T['duration_s'].min():.0f}, {T['duration_s'].max():.0f}]")
        add('half-time of the A-P mean (s): median [range]', f"{T['half_time_s'].median():.1f} [{T['half_time_s'].min():.1f}, {T['half_time_s'].max():.1f}]",
            'ln 2 / rate of the mean signal above its floor')
    xm, lm = _where(P_['lam'], x)
    xn, ln_ = _where(P_['lam'], x, np.nanargmin)
    if np.isfinite(lm):
        add('fastest decay: A-P position (µm), rate (1/s), half-time (s)', f'{xm:.0f}, {lm:.3f}, {np.log(2) / lm:.0f}' if lm > 0 else f'{xm:.0f}, {lm:.3f}, –',
            'maximum of the median fitted rate λ(x)')
        add('slowest decay: A-P position (µm), rate (1/s), half-time (s)', f'{xn:.0f}, {ln_:.3f}, {np.log(2) / ln_:.0f}' if ln_ > 0 else f'{xn:.0f}, {ln_:.3f}, –',
            'only positions with enough amplitude are fitted')
    het = A.get('het') or {}
    if het and np.isfinite(het.get('split_r', np.nan)):
        add('rate profile reproducible across decays: split-half r, p', f"{het['split_r']:.2f}, {het['p']:.3g}", 'r near 1 and small p: the same positions decay fast in every fall')
    ar = D['amp_rate']
    add('rate against amplitude: rank correlation (all bins; median profiles)', f"{ar['r']:.2f}; {ar['r_profile']:.2f}",
        'far from 0: the rate map resembles the brightness map, so a floor error or saturating kinetics could produce it')
    xl, _ = _where(P_['lost'], x)
    add('largest loss of signal: A-P position (µm)', f'{xl:.0f}' if np.isfinite(xl) else '–', 'in signal units; follows where the signal is brightest')
    if len(T):
        add('sink of the apparent flow: A-P position (µm), median [range]', f"{T['x_sink'].median():.0f} [{T['x_sink'].min():.0f}, {T['x_sink'].max():.0f}]",
            f"signal maximum at {T['x_signal_max'].median():.0f} µm")
    AL, RF, SK = D['aligned'], D['rate_flow'], D['sink']
    lo_ = {q: _nanmedian(AL['loo'][q]) for q in ('frac', 'dSdt', 'ux', 'div')}
    add('one decay against the average of the others: median r for signal left / dS/dt / u_x / divergence',
        f"{lo_['frac']:.2f} / {lo_['dSdt']:.2f} / {lo_['ux']:.2f} / {lo_['div']:.2f}", 'near 1: the decays look alike and the average represents them; near 0: it does not')
    rb, rf = RF['bins'], RF['frames']
    add('decay rate against flow speed |u_x|: rank r (p, n) over decay × A-P bins', f"{rb['r_speed'][0]:.2f} ({rb['r_speed'][1]:.2g}, {rb['r_speed'][2]})",
        '> 0: positions that decay faster have faster apparent flow')
    add('decay rate against convergence −∇·u: rank r (p, n) over decay × A-P bins', f"{rb['r_conv'][0]:.2f} ({rb['r_conv'][1]:.2g}, {rb['r_conv'][2]})",
        '> 0: positions that decay faster are the ones the flow converges on')
    add('instantaneous rate against convergence: rank r (n); share of points with rate > convergence', f"{rf['r_conv'][0]:.2f} ({rf['r_conv'][2]}); {rf['frac_above']:.0%}",
        'rate = convergence if the loss were all transport into a point; above = loss the flow does not account for')
    for m_, v in rf['models'].items():
        add(f'the same in the "{m_}" no-transport model: rate against its convergence, rank r; measured against model convergence, rank r',
            f"{v['r'][0]:.2f}; {v['r_meas'][0]:.2f}", 'as large as the measured r: the rate–convergence relation appears with nothing moving')
    rd = RF['r_dec']
    add('across decays, rate of the A-P mean against flow speed / velocity step at the sink: rank r', f"{rd['speed'][0]:.2f} / {rd['jump'][0]:.2f}", f"{N['n_falls']} decays: weak evidence either way")
    sn = SK['numbers']
    add('sink to fastest decay / signal maximum / largest loss: median distance (µm)', f"{sn.get('d_rate_max', np.nan):.0f} / {sn.get('d_signal_max', np.nan):.0f} / {sn.get('d_loss_max', np.nan):.0f}",
        'the sink sits on whichever of these is closest to 0')
    add('decay rate at the sink / away from it (median ratio)', f"{sn['lam_ratio']:.2f}", '≈ 1: the sink is not a place of faster decay')
    for m_ in SK['models']:
        add(f'measured sink to the sink of the "{m_}" no-transport model: median distance (µm)', f"{sn.get(f'd_sink_{m_}', np.nan):.0f}",
            'small: dimming in place alone puts a sink there, no transport or single uptake site needed')
    add('spread across decays (SD, µm): sink / position of the fastest decay', f"{sn['sink_sd']:.0f} / {sn['rate_max_sd']:.0f}")
    add('flow speed (µm/s, median): decays / rises / neither', f"{N['speed_decay']:.2f} / {N['speed_rise']:.2f} / {N['speed_other']:.2f}")
    add('flow is estimated on: share of head pixel-frames during decays; share of the signal lost', f"{N['frac_est']:.0%}; {N['frac_loss_est']:.0%}",
        'the estimator only reports where the signal is bright: everything about the flow refers to this part of the decays')
    add('share of ∂S/∂t there that the flow turns into motion (R² of u·∇S against −∂S/∂t)', f"{N['bc_r2']:.2f}",
        '1 = all of the change is written as motion; the rest is left over by the windowed fit')
    xt, kt = _where(P_['k_transport'], x)
    xi, ki = _where(P_['k_inplace'], x)
    add('uptake needed if the flow is real: A-P position (µm), rate (1/s)', f'{xt:.0f}, {kt:.3f}' if np.isfinite(kt) else '–', 'maximum of k_transport(x) = −(∂a/∂t + ∇·(u a)) / a')
    add('uptake needed if nothing moves: A-P position (µm), rate (1/s)', f'{xi:.0f}, {ki:.3f}' if np.isfinite(ki) else '–', 'maximum of k_inplace(x) = −(∂a/∂t) / a')
    add('total loss where the flow is estimated: transport reading / in-place reading', f"{N['total_ratio']:.2f}",
        '1 = same amount removed, at different places; > 1 = the flow also carries signal in from the dim surroundings, which must be removed too')
    add('bright pixels that gain signal during decays: fraction; gain / loss', f"{N['frac_px_gaining']:.2f}; {N['gain_over_loss']:.2f}",
        'the one observation loss in place cannot produce; near 0 = no direct evidence of transport')
    return pd.DataFrame(rows)


def export(B: dict, D: dict, out_dir: str | None = None) -> list:
    """Write ``<worm>_decays.csv`` (one row per decay) and ``<worm>_decay_profiles.csv`` (A-P profiles with intervals),
    ``<worm>_decay_sinks.csv`` (per decay: positions relative to the sink, flow speed)."""
    from ..common.paths import cache_dir
    out_dir = out_dir or cache_dir('flowdyn')
    p1 = os.path.join(out_dir, f"{B['name']}_decays.csv")
    D['table'].to_csv(p1, index=False)
    cols = {'x_um': D['x']}
    for k, v in D['prof'].items():
        cols[k] = v[0]
        if len(v) == 3:
            cols[f'{k}_lo'], cols[f'{k}_hi'] = v[1], v[2]
    p2 = os.path.join(out_dir, f"{B['name']}_decay_profiles.csv")
    pd.DataFrame(cols).to_csv(p2, index=False)
    p3 = os.path.join(out_dir, f"{B['name']}_decay_sinks.csv")
    D['sink']['table'].merge(D['rate_flow']['decays'], on='id', how='left').to_csv(p3, index=False)
    return [p1, p2, p3]


# ----------------------------------------------------------------------------- known truth
TRUTH_KINDS = ('uniform', 'gradient', 'transport_decay', 'transport_uptake')


def truth_scenarios(cfg: Config | None = None, kinds=TRUTH_KINDS, win_s: float = 20.0) -> list:
    """The two readings applied to 1-D simulations in which the loss rate λ(x) and the velocity u(x) are known
    (``synthetic.scenario_1d``). For each: x, the true lam and u, the estimated flow ``u_est`` (mean over the first
    ``win_s``), and the loss rate each reading infers, ``k_inplace`` and ``k_transport`` (1/s)."""
    from . import synthetic as SY
    cfg = Config() if cfg is None else cfg
    out = []
    for kind in kinds:
        sc = SY.scenario_1d(kind)
        S, x, dt = sc['S'], sc['x'], sc['t'][1] - sc['t'][0]
        nf = min(S.shape[0], int(round(win_s / dt)) + 1)
        u = E.flow_1d(S, dt, cfg.flow)
        St = np.gradient(S, axis=0) / dt
        flux = np.gradient(np.where(np.isfinite(u), u, np.nan) * S, axis=1) / PX_UM
        sl = slice(1, nf)
        ok = np.isfinite(flux[sl])
        den = np.where(ok, S[sl], 0).sum(0)
        gate = S[sl].mean(0) >= 0.15 * S[sl].mean(0).max()
        with np.errstate(invalid='ignore', divide='ignore'):
            kI = np.where(gate, -St[sl].sum(0) / S[sl].sum(0), np.nan)
            kT = np.where(gate & (ok.mean(0) > 0.5), -np.where(ok, St[sl] + flux[sl], 0).sum(0) / den, np.nan)
        out.append(dict(kind=kind, label=sc['label'], x=x, lam=sc['lam'], u=sc['u'], S=S[:nf], t=sc['t'][:nf], u_est=_nanmean(u[sl], 0),
                        k_inplace=kI, k_transport=kT, x_sink=sc['x_sink'], x0=sc['x0']))
    return out
