"""Per-position kinetics, and whether kinetics alone reproduce the apparent flow.

The estimator has no brightness-change term, so a signal that rises and decays in place is reported as flow. Whether
the measured "contraction" after each release needs transport is therefore asked in three ways:

1. Rates. For every fall and every A-P position (and pixel) the decay rate λ(x) of the signal above a floor b(x):
   ln(S − b) against time (``fall_rates``, ``pixel_rates``), plus the model-free half-time. ``heterogeneity`` tests
   whether λ varies along A-P more than chance and reproducibly across events.

2. No-transport models. Each fall of the real movie is replaced by a model in which every pixel only changes its
   own brightness, the model movie is run through the *same* estimator, and its apparent flow is compared with the
   measured one (``model_movies`` → ``model_flows`` → ``compare``):
       separable   S = b(p) + a(t) · A(p)          one shared time course (a rank-1 fall)
       uniform     S = b(p) + A(p) · e^{−λ̄ t}      one shared exponential
       local       S = b(p) + A(p) · e^{−λ(p) t}    each pixel its own rate, fitted on this fall
       local_cv    as local, λ(p) from the *other* falls (cross-validated)
   Rises are replaced by a separable ramp between the trough and peak frames in every model.
   A model that reproduces the measured u_x pattern and sink position shows that transport is not needed to explain
   it; it does not show transport is absent.

3. Signatures that local first-order loss cannot produce (``signatures``): signal *gained* anywhere during a fall
   (redistribution index, gain at the sink), and displacement of fine spatial structure towards the sink
   (``feature_shift``); plus the width-amplitude trajectory of the profile.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from . import estimate as E
from . import project as P
from . import release as R
from .config import PX_UM, Config, KinCfg

MODELS = ('separable', 'uniform', 'local', 'local_cv')


def _nanmean(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _nanmedian(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _level(S, f, pad):
    return _nanmean(S[max(0, f - pad):f + pad + 1], 0)


def floor_of(S: np.ndarray, ok: np.ndarray | None = None, pct: float = 2.0) -> np.ndarray:
    """Per-position floor b: the ``pct`` percentile over (usable) frames. S is (T, ...) → b (...)."""
    A = S if ok is None else S[np.asarray(ok, bool)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanpercentile(A, pct, axis=0)


# ----------------------------------------------------------------------------- rates
def log_slope(Y: np.ndarray, dt: float, A: np.ndarray | None = None, min_frac: float = 0.1, min_frames: int = 6,
              through_origin: bool = False) -> tuple:
    """Exponential rate of each column of Y (n, M) ≥ 0 (signal above its floor): the slope of ln Y against time over
    the samples with Y > ``min_frac`` × A (A = starting amplitude, default Y[0]). Returns (lam (1/s, > 0 = decay),
    r2, n_used). ``through_origin``: ln(Y / A) = −λ t, so the model starts exactly at A."""
    Y = np.asarray(Y, float)
    A = Y[0] if A is None else np.asarray(A, float)
    t = np.arange(Y.shape[0])[:, None] * dt
    with np.errstate(invalid='ignore', divide='ignore'):
        use = np.isfinite(Y) & (A[None] > 0) & (Y > min_frac * A[None])
        ly = np.where(use, np.log(np.where(use, Y, 1.0) / np.where(A > 0, A, 1.0)[None]), 0.0)
    n = use.sum(0)
    tt = np.where(use, t, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        if through_origin:
            slope = (tt * ly).sum(0) / (tt * tt).sum(0)
            pred = slope[None] * t
        else:
            tm, ym = tt.sum(0) / n, ly.sum(0) / n
            sxx = (np.where(use, t - tm[None], 0.0) ** 2).sum(0)
            slope = (np.where(use, (t - tm[None]) * (ly - ym[None]), 0.0)).sum(0) / sxx
            pred = ym[None] + slope[None] * (t - tm[None])
        ss_res = (np.where(use, ly - pred, 0.0) ** 2).sum(0)
        ss_tot = (np.where(use, ly - (ly.sum(0) / n)[None], 0.0) ** 2).sum(0)
        r2 = 1 - ss_res / ss_tot
    bad = n < min_frames
    lam = np.where(bad, np.nan, -slope)
    return lam, np.where(bad, np.nan, r2), n


def half_time(Y: np.ndarray, dt: float, A: np.ndarray | None = None) -> np.ndarray:
    """Time (s) at which each column of Y (n, M) first falls to half its starting amplitude; NaN if it never does."""
    Y = np.asarray(Y, float)
    A = Y[0] if A is None else np.asarray(A, float)
    with np.errstate(invalid='ignore'):
        below = np.isfinite(Y) & (Y <= 0.5 * A[None]) & (A[None] > 0)
    i = np.argmax(below, 0)
    out = np.full(Y.shape[1], np.nan)
    has = below.any(0) & (i > 0)
    j = np.flatnonzero(has)
    y0, y1 = Y[i[j] - 1, j], Y[i[j], j]
    with np.errstate(invalid='ignore', divide='ignore'):
        fr = np.where(np.isfinite(y0) & (y0 > y1), (y0 - 0.5 * A[j]) / (y0 - y1), 1.0)
    out[j] = (i[j] - 1 + np.clip(fr, 0, 1)) * dt
    return out


def fall_rates(S: np.ndarray, falls: pd.DataFrame, dt: float, kc: KinCfg | None = None, ok=None, smooth_um: float = 6.0) -> dict:
    """Decay of every fall at every A-P position of the kymograph S (T, W).

    Returns dict(lam (E, W) 1/s, r2, t_half (s), amp (E, W) = signal above the floor at the peak, floor (W,),
    lam_global (E,) = rate of the A-P mean, ids). Positions whose amplitude is below ``min_amp_frac`` × the largest
    of that fall are NaN."""
    kc = KinCfg() if kc is None else kc
    Ss = R.smooth_profile(S, smooth_um)
    b_pct = floor_of(Ss, ok, kc.floor_pct)
    n = len(falls)
    W = S.shape[1]
    lam, r2, th, amp = (np.full((n, W), np.nan) for _ in range(4))
    lg = np.full(n, np.nan)
    for k, e in enumerate(falls.itertuples()):
        f0, f1 = int(e.f0), int(e.f1)
        b = b_pct if kc.floor == 'pct' else np.minimum(_level(Ss, f1, kc.pad_frames), _level(Ss, f0, kc.pad_frames)) - 1e-9
        Y = Ss[f0:f1 + 1] - b[None]
        A = _level(Ss, f0, kc.pad_frames) - b
        good = np.isfinite(A) & (A >= kc.min_amp_frac * np.nanmax(A)) if np.isfinite(A).any() else np.zeros(W, bool)
        l, r, _ = log_slope(Y, dt, A, min_frames=kc.min_frames)
        lam[k], r2[k], th[k], amp[k] = np.where(good, l, np.nan), np.where(good, r, np.nan), np.where(good, half_time(Y, dt, A), np.nan), A
        yg = _nanmean(np.where(good[None], Y, np.nan), 1)[:, None]
        lg[k] = log_slope(yg, dt, min_frames=kc.min_frames)[0][0]
    return dict(lam=lam, r2=r2, t_half=th, amp=amp, floor=b_pct, lam_global=lg, ids=list(falls['id']))


def rise_rates(S: np.ndarray, rises: pd.DataFrame, dt: float, kc: KinCfg | None = None, smooth_um: float = 6.0) -> dict:
    """Each rise at every A-P position: local increment ``amp`` (E, W), time to half of it ``t_half`` (s from the
    rise start), and mean slope amp / duration."""
    kc = KinCfg() if kc is None else kc
    Ss = R.smooth_profile(S, smooth_um)
    n, W = len(rises), S.shape[1]
    amp, th, sl = (np.full((n, W), np.nan) for _ in range(3))
    for k, e in enumerate(rises.itertuples()):
        f0, f1 = int(e.f0), int(e.f1)
        a0, a1 = _level(Ss, f0, kc.pad_frames), _level(Ss, f1, kc.pad_frames)
        d = a1 - a0
        good = np.isfinite(d) & (d >= kc.min_amp_frac * np.nanmax(d)) if np.isfinite(d).any() else np.zeros(W, bool)
        Y = a1[None] - Ss[f0:f1 + 1]                       # remaining rise: falls from d to 0
        amp[k] = d
        th[k] = np.where(good, half_time(Y, dt, d), np.nan)
        sl[k] = np.where(good, d / max((f1 - f0) * dt, dt), np.nan)
    return dict(amp=amp, t_half=th, slope=sl, ids=list(rises['id']))


def coarsen(A: np.ndarray, x: np.ndarray, k: int = 6, min_n: int = 3) -> tuple:
    """Median over blocks of ``k`` positions along the last axis: (A_coarse, x_coarse)."""
    W = A.shape[-1]
    nb = W // k
    B = A[..., :nb * k].reshape(A.shape[:-1] + (nb, k))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        C = np.nanmedian(B, -1)
    C = np.where(np.isfinite(B).sum(-1) >= min_n, C, np.nan)
    return C, x[:nb * k].reshape(nb, k).mean(1)


def heterogeneity(lam: np.ndarray, n_perm: int = 500, min_events: int = 2, seed: int = 0) -> dict:
    """Does the rate vary along A-P consistently across events? ``lam`` is (E, B) (coarse bins).

    profile  median over events at each position (positions with ≥ min_events values)
    cv       robust spread of the profile (IQR / median); ratio = 90th / 10th percentile of the profile
    split_r  mean Spearman correlation of the profiles of two random halves of the events (reproducibility)
    p        permutation p of the between-position variance of the profile, each event's profile circularly shifted
             along A-P by a random amount (keeps every event's values and smoothness, destroys shared position)
    icc      fraction of the variance of event-centred rates explained by position (two-way layout)"""
    lam = np.asarray(lam, float)
    rng = np.random.default_rng(seed)
    keep = np.isfinite(lam).sum(0) >= min_events
    L = lam[:, keep]
    out = dict(n_events=int(lam.shape[0]), n_pos=int(keep.sum()), keep=keep, profile=np.where(keep, _nanmedian(lam, 0), np.nan),
               cv=np.nan, ratio=np.nan, split_r=np.nan, p=np.nan, icc=np.nan)
    if L.shape[0] < 2 or L.shape[1] < 4:
        return out
    prof = _nanmedian(L, 0)
    q10, q25, q50, q75, q90 = np.nanpercentile(prof, [10, 25, 50, 75, 90])
    out['cv'], out['ratio'] = float((q75 - q25) / q50) if q50 else np.nan, float(q90 / q10) if q10 > 0 else np.nan
    rs = []
    for _ in range(100):
        perm = rng.permutation(L.shape[0])
        a, b = _nanmedian(L[perm[:L.shape[0] // 2]], 0), _nanmedian(L[perm[L.shape[0] // 2:]], 0)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() >= 4:
            rs.append(stats.spearmanr(a[m], b[m])[0])
    out['split_r'] = float(np.nanmean(rs)) if rs else np.nan
    obs = np.nanvar(prof)
    null = np.empty(n_perm)
    for i in range(n_perm):
        sh = np.stack([np.roll(r, rng.integers(1, L.shape[1])) for r in L])
        null[i] = np.nanvar(_nanmedian(sh, 0))
    out['p'] = float((1 + (null >= obs).sum()) / (1 + n_perm))
    Z = L - _nanmean(L, 1)[:, None]
    tot = np.nansum(Z ** 2)
    out['icc'] = float(np.nansum(np.isfinite(Z).sum(0) * _nanmean(Z, 0) ** 2) / tot) if tot > 0 else np.nan
    return out


def pixel_rates(B: dict, falls: pd.DataFrame, kc: KinCfg | None = None) -> dict:
    """Decay rate of every pixel in every fall (through-origin log slope above the percentile floor):
    dict(lam (E, H, W), lam_map = median over falls, n = falls contributing, floor (H, W), amp (E, H, W))."""
    kc = KinCfg() if kc is None else kc
    X, m, dt = B['X'], B['mask'], B['dt']
    b = floor_of(X, B['ok'], kc.floor_pct)
    H, W = m.shape
    lam = np.full((len(falls), H, W), np.nan, np.float32)
    amp = np.full((len(falls), H, W), np.nan, np.float32)
    for k, e in enumerate(falls.itertuples()):
        f0, f1 = int(e.f0), int(e.f1)
        A = (_level(X, f0, kc.pad_frames) - b)[m]
        Y = X[f0:f1 + 1][:, m] - b[m][None]
        good = np.isfinite(A) & (A >= kc.min_amp_frac * np.nanpercentile(A, 99)) if np.isfinite(A).any() else np.zeros(A.size, bool)
        l, _, _ = log_slope(Y, dt, A, min_frames=kc.min_frames, through_origin=True)
        lam[k][m] = np.where(good, l, np.nan)
        amp[k][m] = A
    return dict(lam=lam, lam_map=_nanmedian(lam, 0), n=np.isfinite(lam).sum(0), floor=b, amp=amp)


# ----------------------------------------------------------------------------- no-transport models
def model_movies(B: dict, EV: dict, kc: KinCfg | None = None, models=MODELS, PR: dict | None = None) -> dict:
    """The real movie with every used rise and fall replaced by a no-transport model (see the module docstring).
    Returns {model: (T, H, W) float32} plus '_windows' = DataFrame(kind, id, f0, f1) of the replaced windows."""
    kc = KinCfg() if kc is None else kc
    X, m, dt, ok = B['X'], B['mask'], B['dt'], B['ok']
    sup = B['support']
    ev = EV['used']
    falls, rises = ev[ev.kind == 'fall'], ev[ev.kind == 'rise']
    PR = pixel_rates(B, falls, kc) if PR is None else PR
    b = floor_of(X, ok, kc.floor_pct)
    out = {k: X.copy() for k in models}
    # rises: separable ramp between the trough and peak frames, in every model
    for e in rises.itertuples():
        f0, f1 = int(e.f0), int(e.f1)
        X0, X1 = _level(X, f0, kc.pad_frames), _level(X, f1, kc.pad_frames)
        d = np.where(sup, X1 - X0, 0.0)
        d = np.nan_to_num(d)
        den = np.sum(d[m] ** 2)
        seg = np.nan_to_num(X[f0:f1 + 1] - X0[None])
        a = (seg[:, m] * d[m][None]).sum(1) / den if den > 0 else np.zeros(f1 - f0 + 1)
        mod = X0[None] + a[:, None, None] * d[None]
        for k in models:
            out[k][f0:f1 + 1] = np.where(sup[None], mod, np.nan)
    for k_ev, e in enumerate(falls.itertuples()):
        f0, f1 = int(e.f0), int(e.f1)
        tau = np.arange(f1 - f0 + 1) * dt
        A = np.nan_to_num(np.where(sup, _level(X, f0, kc.pad_frames) - b, 0.0))
        A = np.clip(A, 0, None)
        den = np.sum(A[m] ** 2)
        seg = np.nan_to_num(X[f0:f1 + 1] - b[None])
        a = (seg[:, m] * A[m][None]).sum(1) / den if den > 0 else np.ones(tau.size)
        lbar = log_slope(np.clip(a, 1e-9, None)[:, None], dt, np.array([max(a[0], 1e-9)]), min_frames=3, through_origin=True)[0][0]
        lbar = float(lbar) if np.isfinite(lbar) else 0.0
        sep = b[None] + a[:, None, None] * A[None]
        for k in models:
            if k == 'separable':
                mod = sep
            elif k == 'uniform':
                mod = b[None] + A[None] * np.exp(-lbar * tau)[:, None, None]
            else:
                if k == 'local':
                    lam = PR['lam'][k_ev]
                else:
                    others = np.delete(PR['lam'], k_ev, axis=0)
                    lam = _nanmedian(others, 0) if others.shape[0] else np.full(A.shape, np.nan)
                    # same overall speed as this fall: only the *spatial pattern* of the rate is carried over
                    sc = lbar / _nanmedian(lam[m]) if np.isfinite(_nanmedian(lam[m])) and _nanmedian(lam[m]) > 0 else 1.0
                    lam = lam * sc
                lam = np.where(np.isfinite(lam), np.clip(lam, 0, None), lbar)
                mod = b[None] + A[None] * np.exp(-lam[None] * tau[:, None, None])
            out[k][f0:f1 + 1] = np.where(sup[None], mod, np.nan).astype(np.float32)
    win = pd.DataFrame([dict(kind=e.kind, id=e.id, f0=int(e.f0), f1=int(e.f1)) for e in ev.itertuples()])
    out['_windows'] = win
    return out


def model_flows(B: dict, movies: dict, cfg: Config | None = None) -> dict:
    """Apparent flow of each model movie through the same estimator: {model: kymos dict (ux, uy, div, S, x, t)}."""
    cfg = Config() if cfg is None else cfg
    out = {}
    for k, M in movies.items():
        if k.startswith('_'):
            continue
        u = E.flow_of_movie(M, B, cfg.flow)
        Bm = dict(B, X=M, u=dict(u_x=u['u_x'], u_y=u['u_y'], cls=u['cls'], conf=u['conf']))
        out[k] = P.kymos(Bm, cfg, 'u')
    return out


def _r2(o, mdl):
    ok = np.isfinite(o) & np.isfinite(mdl)
    if ok.sum() < 20:
        return np.nan, np.nan, int(ok.sum())
    r2 = 1 - np.sum((o[ok] - mdl[ok]) ** 2) / np.sum(o[ok] ** 2)
    return float(r2), float(np.corrcoef(o[ok], mdl[ok])[0, 1]), int(ok.sum())


def compare(K: dict, KM: dict, windows: pd.DataFrame, key: str = 'ux') -> pd.DataFrame:
    """How much of the measured kymograph of u_x each model's apparent flow reproduces, per event and pooled per
    kind: r2 = 1 − Σ(obs − model)² / Σ obs² (the reference is "no flow"), r = correlation, n = points compared."""
    rows = []
    for name, Km in KM.items():
        for kind in ('rise', 'fall'):
            w = windows[windows.kind == kind]
            O, M = [], []
            for e in w.itertuples():
                o, mm = K[key][e.f0:e.f1 + 1], Km[key][e.f0:e.f1 + 1]
                r2, r, n = _r2(o, mm)
                rows.append(dict(model=name, kind=kind, id=e.id, r2=r2, r=r, n=n))
                O.append(o.ravel())
                M.append(mm.ravel())
            if O:
                r2, r, n = _r2(np.concatenate(O), np.concatenate(M))
                rows.append(dict(model=name, kind=kind, id='pooled', r2=r2, r=r, n=n))
    return pd.DataFrame(rows)


def net_flow(K: dict, KM: dict, windows: pd.DataFrame) -> pd.DataFrame:
    """Mean u_x (µm/s, + = to the tail) over the rise and the fall windows: measured, each model's, and the residual.
    A model with no transport has (almost) no net direction when the profile is symmetric about its peak; a measured
    net direction it does not reproduce is a progression of the signal along A-P that a rank-1 change cannot make."""
    rows = []
    for kind in ('rise', 'fall'):
        w = windows[windows.kind == kind]
        if not len(w):
            continue
        idx = np.concatenate([np.arange(e.f0, e.f1 + 1) for e in w.itertuples()])
        o = K['ux'][idx]
        for name, Km in KM.items():
            mm = Km['ux'][idx]
            ok = np.isfinite(o) & np.isfinite(mm)
            rows.append(dict(kind=kind, model=name, measured=float(o[ok].mean()) if ok.any() else np.nan,
                             model_ux=float(mm[ok].mean()) if ok.any() else np.nan,
                             residual=float((o[ok] - mm[ok]).mean()) if ok.any() else np.nan,
                             rms_measured=float(np.sqrt((o[ok] ** 2).mean())) if ok.any() else np.nan))
    return pd.DataFrame(rows)


def model_sinks(B: dict, KM: dict, Fa: pd.DataFrame, Ri: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Sink (per fall) and source (per rise) position found in each model's apparent flow, next to the measured one."""
    cfg = Config() if cfg is None else cfg
    rows = []
    for name, Km in KM.items():
        for kind, T, sign, f1c in (('fall', Fa, -1, 'fw'), ('rise', Ri, +1, 'f1')):
            for k, e in enumerate(T.itertuples()):
                r = R.locate(Km['ux'][int(e.f0):int(getattr(e, f1c)) + 1], Km['x'], sign, cfg.release, seed=k)
                rows.append(dict(model=name, kind=kind, id=e.id, x_obs=e.x_flow, x_model=r['x'], jump_obs=e.jump, jump_model=r['score']))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- transport signatures
def redistribution(S: np.ndarray, f0: int, f1: int, pad: int = 2, smooth_um: float = 6.0) -> dict:
    """Over f0 → f1: Δ(x) = S(f1) − S(f0). index = 1 − |Σ Δ| / Σ |Δ|: 0 when every position changes in the same
    direction (pure loss or pure gain: what first-order kinetics give), → 1 when gains and losses cancel (signal moved).
    Also the fraction of positions that gained (by more than 5 % of the largest change), and gain_frac = Σ gains / Σ losses."""
    d = R.smooth_profile(_level(S, f1, pad) - _level(S, f0, pad), smooth_um)
    d = d[np.isfinite(d)]
    if not d.size or np.abs(d).sum() == 0:
        return dict(index=np.nan, frac_gain=np.nan, gain_frac=np.nan)
    g, l = d[d > 0].sum(), -d[d < 0].sum()
    return dict(index=float(1 - abs(d.sum()) / np.abs(d).sum()), frac_gain=float((d > 0.05 * np.abs(d).max()).mean()),
                gain_frac=float(g / l) if l > 0 else np.inf)


def gain_at(S: np.ndarray, f0: int, f1: int, x: np.ndarray, x0: float, b: np.ndarray, dt: float, half_um: float = 8.0,
            flank_um: tuple = (20.0, 40.0)) -> dict:
    """Relative rate of change (1/s; (dS/dt) / (S − b), mean over f0 → f1) at x0 ± half_um and in the two flanks
    |x − x0| in flank_um. Transport into x0 predicts a rate at the sink above the flanks' (less negative, or > 0)."""
    if not np.isfinite(x0):
        return dict(rate_sink=np.nan, rate_flank=np.nan, slope_sink=np.nan)
    c = np.abs(x - x0) <= half_um
    fl = (np.abs(x - x0) >= flank_um[0]) & (np.abs(x - x0) <= flank_um[1])

    def rate(cols):
        if not cols.any() or f1 - f0 < 3:
            return np.nan, np.nan
        y = _nanmean(S[f0:f1 + 1][:, cols], 1)
        base = float(_nanmean(b[cols]))
        t = np.arange(y.size) * dt
        ok = np.isfinite(y)
        if ok.sum() < 3:
            return np.nan, np.nan
        sl = np.polyfit(t[ok], y[ok], 1)[0]
        lvl = np.nanmean(y) - base
        return (sl / lvl if lvl > 0 else np.nan), sl
    rs, ss = rate(c)
    rf, _ = rate(fl)
    return dict(rate_sink=rs, rate_flank=rf, slope_sink=ss)


def width_amp(S: np.ndarray, b: np.ndarray, f0: int, f1: int, x: np.ndarray, smooth_um: float = 6.0, x_ref=None,
              win_um: float = 45.0) -> pd.DataFrame:
    """Per frame f0 … f1: amplitude (maximum above the floor), half-maximum width and peak position of the profile;
    with ``x_ref``, of the bump within ``win_um`` of it."""
    rows = []
    for f in range(int(f0), int(f1) + 1):
        p = R.near(R.smooth_profile(S[f] - b, smooth_um), x, x_ref, win_um)
        rows.append(dict(f=f, amp=np.nanmax(p) if np.isfinite(p).any() else np.nan, width=R.half_width(p, x), x_peak=R.peak_pos(p, x)))
    return pd.DataFrame(rows)


def _xcorr_shift(A: np.ndarray, Bm: np.ndarray, max_shift: int = 8) -> tuple:
    """Shift (columns, + = B is A moved to larger x) maximising the mean correlation of rows of A and B; peak value."""
    sh = np.arange(-max_shift, max_shift + 1)
    c = np.full(sh.size, np.nan)
    for k, s in enumerate(sh):
        a = A[:, max(0, -s):A.shape[1] - max(0, s)]
        b = Bm[:, max(0, s):Bm.shape[1] - max(0, -s)]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 10:
            aa, bb = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
            den = np.sqrt((aa ** 2).sum() * (bb ** 2).sum())
            c[k] = (aa * bb).sum() / den if den > 0 else np.nan
    if not np.isfinite(c).any():
        return np.nan, np.nan
    i = int(np.nanargmax(c))
    o = 0.0
    if 0 < i < sh.size - 1 and np.isfinite(c[i - 1]) and np.isfinite(c[i + 1]):
        d = c[i - 1] - 2 * c[i] + c[i + 1]
        o = float(np.clip(0.5 * (c[i - 1] - c[i + 1]) / d, -1, 1)) if d < 0 else 0.0
    return float(sh[i] + o), float(c[i])


def feature_shift(S: np.ndarray, f0: int, f1: int, x: np.ndarray, x0: float, dt: float, kc: KinCfg | None = None,
                  side_um: float = 45.0) -> dict:
    """Displacement of fine A-P structure during f0 → f1, on each side of x0.

    The kymograph is high-passed along A-P (minus a Gaussian of SD ``hp_um``) and each profile is divided by its own
    RMS, so a feature that only fades in place has zero shift; profiles ``disp_lag_s`` apart are cross-correlated.
    Returns v_ant, v_post (µm/s, + = posterior), their peak correlations, and ``conv`` = (v_ant − v_post) / 2:
    > 0 = structure on both sides moves towards x0 (transport into the sink); ≈ 0 = structure stays put."""
    kc = KinCfg() if kc is None else kc
    out = dict(v_ant=np.nan, v_post=np.nan, c_ant=np.nan, c_post=np.nan, conv=np.nan)
    if not np.isfinite(x0):
        return out
    k = max(1, int(round(kc.disp_lag_s / dt)))
    seg = S[int(f0):int(f1) + 1]
    if seg.shape[0] <= k + 1:
        return out
    hp = seg - R.smooth_profile(seg, kc.hp_um)
    for name, cols in (('ant', (x >= x0 - side_um) & (x < x0)), ('post', (x > x0) & (x <= x0 + side_um))):
        if cols.sum() < 12:
            continue
        A = hp[:, cols]
        with np.errstate(invalid='ignore', divide='ignore'):
            A = A / np.sqrt(_nanmean(A ** 2, 1))[:, None]
        s, c = _xcorr_shift(A[:-k], A[k:])
        out[f'v_{name}'], out[f'c_{name}'] = (s * PX_UM / (k * dt) if np.isfinite(s) else np.nan), c
    out['conv'] = 0.5 * (out['v_ant'] - out['v_post'])
    return out


def signatures(B: dict, K: dict, Fa: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """One row per fall, over its sink window f0 … fw: redistribution index / fraction of positions gaining,
    relative rate at the sink vs the flanks, the flow's own convergence speed (mean u_x in front of the sink minus
    behind it, / 2), the feature displacement towards the sink, and the change of profile width with amplitude."""
    cfg = Config() if cfg is None else cfg
    kc, x, S = cfg.kin, K['x'], K['S']
    b = floor_of(R.smooth_profile(S, cfg.release.smooth_um), B['ok'], kc.floor_pct)
    rows = []
    for e in Fa.itertuples():
        f0, fw = int(e.f0), int(e.fw)
        r = dict(id=e.id, x_sink=e.x_flow)
        r.update(redistribution(S, f0, fw, kc.pad_frames))
        r.update(gain_at(S, f0, fw, x, e.x_flow, b, B['dt']))
        u = _nanmean(K['ux'][f0:fw + 1], 0)
        if np.isfinite(e.x_flow):
            ant, post = (x >= e.x_flow - 45) & (x < e.x_flow), (x > e.x_flow) & (x <= e.x_flow + 45)
            r['u_conv'] = 0.5 * (_nanmean(u[ant]) - _nanmean(u[post]))
        else:
            r['u_conv'] = np.nan
        fs = feature_shift(S, f0, fw, x, e.x_flow, B['dt'], kc)
        r.update(feat_conv=fs['conv'], feat_v_ant=fs['v_ant'], feat_v_post=fs['v_post'], feat_c=_nanmean([fs['c_ant'], fs['c_post']]))
        # shape of the part that decays in this fall: the profile minus the profile at the trough that ends it
        fs = int(min(fw, f0 + 0.6 * (int(e.f1) - f0)))
        b_ev = _level(R.smooth_profile(S, cfg.release.smooth_um), int(e.f1), kc.pad_frames)
        wa = width_amp(S, b_ev, f0, fs, x, cfg.release.smooth_um, e.x_flow, cfg.release.peak_win_um)
        ok = np.isfinite(wa['width']) & np.isfinite(wa['amp'])
        if ok.sum() >= 4:
            t = (wa['f'] - f0).to_numpy(float)[ok] * B['dt']
            r['dwidth_dt'] = float(np.polyfit(t, wa['width'].to_numpy(float)[ok], 1)[0])
            r['damp_dt'] = float(np.polyfit(t, wa['amp'].to_numpy(float)[ok], 1)[0])
            r['width0'], r['width1'] = float(wa['width'][ok].iloc[0]), float(wa['width'][ok].iloc[-1])
        rows.append(r)
    return pd.DataFrame(rows)


def verdict(cmp: pd.DataFrame, MS: pd.DataFrame, SG: pd.DataFrame, het: dict, C: pd.DataFrame, net: pd.DataFrame | None = None) -> pd.DataFrame:
    """The numbers the interpretation rests on, one row each (value, and what it would be under each reading)."""
    rows = []

    def add(q, v, kin, tr):
        rows.append({'quantity': q, 'value': v, 'kinetics only predicts': kin, 'transport predicts': tr})
    for mdl in cmp['model'].unique() if len(cmp) else []:
        p = cmp[(cmp.model == mdl) & (cmp.id == 'pooled')].set_index('kind')
        for kind in ('rise', 'fall'):
            if kind in p.index:
                add(f'u_x variance reproduced, {kind}s, {mdl} model (R²)', round(float(p.loc[kind, 'r2']), 3), '→ 1', '< 1 (a residual remains)')
    if net is not None and len(net):
        for r in net[net.model == 'separable'].itertuples():
            add(f'net u_x during {r.kind}s: measured vs separable model (µm/s)', f'{r.measured:+.3f} vs {r.model_ux:+.3f}', 'equal', 'differ (a net direction)')
    if len(MS):
        for mdl in MS['model'].unique():
            d = MS[(MS.model == mdl) & (MS.kind == 'fall')]
            e = (d['x_model'] - d['x_obs']).abs()
            add(f'|sink(model) − sink(measured)|, {mdl} (µm, median)', round(float(e.median()), 1) if e.notna().any() else np.nan, '≈ 0', 'large')
    if len(C):
        s = R.paired_stats(C['offset_flow'])
        add('sink − source, flow (µm, median [95 % CI])', f"{s['median']:.1f} [{s['lo']:.1f}, {s['hi']:.1f}], p={s['p_sign']:.3g}", 'any (peak drift)', 'any')
        s = R.paired_stats(C['sink_minus_peak'])
        add('sink − signal-profile peak (µm, median [CI])', f"{s['median']:.1f} [{s['lo']:.1f}, {s['hi']:.1f}]", '≈ 0', '≈ 0 or not')
    if len(SG):
        add('redistribution index in the sink window (median)', round(float(SG['index'].median()), 3), '≈ 0', '> 0')
        add('fraction of positions gaining signal (median)', round(float(SG['frac_gain'].median()), 3), '≈ 0', '> 0 (at the sink)')
        add('relative rate at sink − flanks (1/s, median)', round(float((SG['rate_sink'] - SG['rate_flank']).median()), 4), 'any (= λ difference)', '> 0')
        add('falls with rising signal at the sink', f"{int((SG['slope_sink'] > 0).sum())} / {int(SG['slope_sink'].notna().sum())}", '0', 'most')
        add('feature convergence (µm/s, median) vs flow convergence', f"{SG['feat_conv'].median():.3f} vs {SG['u_conv'].median():.3f}", '≈ 0 vs > 0', 'equal')
        add('profile width change during the fall (µm/s, median)', round(float(SG['dwidth_dt'].median()), 3), '< 0 if flanks decay faster', '< 0')
    if het and 'r2_med' in het:
        add('per-position decay is exponential (median R² of ln S vs t)', round(het['r2_med'], 3), '→ 1', 'lower (non-exponential near the sink)')
    if het:
        add('decay rate varies along A-P: IQR / median, split-half r, p', f"{het['cv']:.2f}, {het['split_r']:.2f}, {het['p']:.3g}", 'spread > 0, reproducible', 'not required')
    return pd.DataFrame(rows)


def rate_kymo(S: np.ndarray, dt: float, ok=None, floor_pct: float = 2.0, smooth_um: float = 6.0, smooth_frames: float = 6.0,
              min_amp_frac: float = 0.2) -> dict:
    """Rate of change of the signal at every A-P position and time, as a fraction of the signal there:
    r(x, t) = (dS/dt) / (S − b), in 1/s. r > 0: growing; r < 0: decaying (decay rate = −r; half-time = ln 2 / −r).

    Uses only the signal kymograph S (T, W): no flow estimate is involved. S is smoothed along A-P (``smooth_um``) and
    in time (Gaussian, ``smooth_frames``: the temporal window of the flow estimator, so the two are comparable).
    Positions and times where the signal above its floor is below ``min_amp_frac`` × its 99th percentile are left
    blank (the ratio is meaningless there). Returns dict(rate (T, W), dSdt (T, W), amp (T, W), floor (W,))."""
    from scipy import ndimage
    Ss = R.smooth_profile(S, smooth_um)
    m = np.isfinite(Ss)
    num = ndimage.gaussian_filter1d(np.where(m, Ss, 0.0), smooth_frames, axis=0, mode='nearest')
    den = ndimage.gaussian_filter1d(m.astype(float), smooth_frames, axis=0, mode='nearest')
    with np.errstate(invalid='ignore', divide='ignore'):
        St = np.where(den > 0.5, num / den, np.nan)
    b = floor_of(St, ok, floor_pct)
    amp = St - b[None]
    dS = np.gradient(St, axis=0) / dt
    thr = min_amp_frac * np.nanpercentile(amp, 99) if np.isfinite(amp).any() else np.inf
    with np.errstate(invalid='ignore', divide='ignore'):
        rate = np.where(amp >= thr, dS / amp, np.nan)
    if ok is not None:
        rate[~np.asarray(ok, bool)] = np.nan
    return dict(rate=rate, dSdt=dS, amp=amp, floor=b)


def rate_at_marks(K: dict, RK: dict, Ri: pd.DataFrame, Fa: pd.DataFrame, half_um: float = 8.0, flank_um=(20.0, 40.0)) -> pd.DataFrame:
    """Mean fractional rate of change (1/s) at each source (over its rise) and each sink (over its sink window),
    within ± half_um, and in the flanks |x − x0| in ``flank_um``. A sink that receives signal would decay more slowly
    than its flanks (rate less negative, or positive)."""
    x = K['x']
    rows = []
    for kind, T, f1c in (('source (rise)', Ri, 'f1'), ('sink (fall)', Fa, 'fw')):
        for e in T.itertuples():
            if not np.isfinite(e.x_flow):
                continue
            r = RK['rate'][int(e.f0):int(getattr(e, f1c)) + 1]
            near, fl = np.abs(x - e.x_flow) <= half_um, (np.abs(x - e.x_flow) >= flank_um[0]) & (np.abs(x - e.x_flow) <= flank_um[1])
            rows.append(dict(where=kind, id=e.id, x_um=e.x_flow, rate_here=_nanmean(r[:, near]), rate_flanks=_nanmean(r[:, fl])))
    out = pd.DataFrame(rows)
    if len(out):
        out['difference'] = out['rate_here'] - out['rate_flanks']
    return out
