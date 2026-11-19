"""S against the motion energy (notebook 19 §7b): at what amount of movement is S high or low, rising or falling,
and does the movement come before or after the change in S?

Everything works on a plain per-volume table with columns t, S (smoothed), dS (its slope, units/s) and m (motion
energy), so the same code runs on one recording (``table(d)``) and on every recording's ``<worm>_frames.csv``
(``frames_tables()``).

Motion energy is used as its **percentile within the recording** (0 = the stillest volume, 100 = the most vigorous),
so recordings are comparable and "the 60th percentile" means the same thing everywhere. ``quantiles`` converts back.

What S does, relative to the motion at time t (``target``):
    level   S(t) minus the recording's median S            "positive" = S above its median
    prev    S(t) - S(t - h): the change over the h s BEFORE  "positive" = S rose
    now     dS/dt at t (centred Savitzky-Golay slope)        "positive" = S rising
    next    S(t + h) - S(t): the change over the h s AFTER   "positive" = S rises

    curves      per motion-percentile bin: mean and P(positive) of each target, chance bands, crossover percentiles
    sweep       split at every threshold percentile p: P(positive) above vs below p
    lag_curves  P(S rising at t + lag) for the stillest and the most vigorous volumes, lag -30..30 s
    lag_map     mean dS/dt at t + lag by motion bin (the full picture behind lag_curves)
    summary     one row of numbers per recording
    across      the same for every recording, sign-flip tests across worms (the worm is the unit)

Chance: the motion trace is shifted circularly against S by at least ``min_shift_s`` (each trace keeps its own slow
structure; only their alignment is destroyed). Bands = 2.5-97.5 % of the shifts; p = fraction of shifts with a rank
correlation at least as large in size.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from ..common.stats import shift_idx

N_BINS = 10
N_SHIFT = 300
MIN_SHIFT_S = 60.0
HORIZON_S = 10.0
Q = 20.0                     # "still" = bottom Q %, "vigorous" = top Q % of the motion energy
TARGETS = ('level', 'prev', 'now', 'next')
LABEL = {'level': 'S above its median', 'prev': 'S rose over the previous {h:g} s', 'now': 'S rising now (dS/dt > 0)',
         'next': 'S rises over the next {h:g} s'}
UNITS = {'level': 'S − median S', 'prev': 'ΔS, previous {h:g} s', 'now': 'dS/dt (units/s)', 'next': 'ΔS, next {h:g} s'}


# ----------------------------------------------------------------------------- inputs
def table(d, col: str = 'motion') -> pd.DataFrame:
    D = d.D
    return pd.DataFrame(dict(t=D['t'].to_numpy(float), S=D['S_s'].to_numpy(float), dS=D['dS'].to_numpy(float),
                             m=D[col].to_numpy(float)))


def frames_tables(col: str = 'motion') -> dict:
    """{worm: (group, table)} from cache/sigbeh/summary/<worm>_frames.csv (written by the summary stage)."""
    import glob
    import os
    from . import run_sigbeh as RUN
    out = {}
    for f in sorted(glob.glob(os.path.join(RUN.out_dir(), '*_frames.csv'))):
        F = pd.read_csv(f)
        if col not in F or not np.isfinite(F[col]).any():
            continue
        out[str(F.worm.iloc[0])] = (str(F.group.iloc[0]),
                                    pd.DataFrame(dict(t=F.t, S=F.S, dS=F.dS, m=F[col])).astype(float))
    return out


def _dt(T) -> float:
    return float(np.nanmedian(np.diff(T.t.to_numpy(float))))


def _pct(m: np.ndarray) -> np.ndarray:
    """Percentile rank 0-100 within the recording (NaN stays NaN)."""
    out = np.full(len(m), np.nan)
    ok = np.isfinite(m)
    r = pd.Series(m[ok]).rank(method='average').to_numpy()
    out[ok] = 100.0 * (r - 0.5) / ok.sum()
    return out


def _shift(y: np.ndarray, k: int) -> np.ndarray:
    """y(t + k) (NaN beyond the ends)."""
    out = np.full(len(y), np.nan)
    if k >= 0:
        out[:len(y) - k] = y[k:]
    else:
        out[-k:] = y[:k]
    return out


def target(T: pd.DataFrame, kind: str, horizon_s: float = HORIZON_S) -> np.ndarray:
    """What S does relative to time t (see the module docstring)."""
    S, k = T.S.to_numpy(float), int(round(horizon_s / _dt(T)))
    if kind == 'level':
        return S - np.nanmedian(S)
    if kind == 'prev':
        return S - _shift(S, -k)
    if kind == 'next':
        return _shift(S, k) - S
    if kind == 'now':
        return T.dS.to_numpy(float)
    raise ValueError(kind)


def quantiles(T: pd.DataFrame, q=(10, 20, 30, 40, 50, 60, 70, 80, 90)) -> pd.Series:
    """Motion energy at each percentile of this recording (to translate percentiles back to energy)."""
    return pd.Series(np.nanpercentile(T.m.to_numpy(float), q), index=pd.Index(q, name='percentile'), name='motion energy')


def _shifts(T: pd.DataFrame, n_shift: int, min_shift_s: float, seed: int = 0) -> np.ndarray:
    return shift_idx(len(T), _dt(T), n_shift, np.random.default_rng(seed), min_shift_s)


def _bins(p: np.ndarray, nb: int) -> np.ndarray:
    return np.where(np.isfinite(p), np.minimum((np.nan_to_num(p) / (100.0 / nb)).astype(int), nb - 1), -1)


def _bin_mean(k: np.ndarray, y: np.ndarray, nb: int) -> np.ndarray:
    ok = (k >= 0) & np.isfinite(y)
    s, n = np.bincount(k[ok], y[ok], nb), np.bincount(k[ok], minlength=nb)
    with np.errstate(all='ignore'):
        return np.where(n > 0, s / n, np.nan)


def _pos(y: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(y), (y > 0).astype(float), np.nan)


def _crossing(x: np.ndarray, y: np.ndarray, level: float = 0.0) -> float:
    """The x where y crosses ``level`` (linear interpolation). With several crossings: the one with the largest
    change across it (mean of up to 3 bins on each side), so a wiggle near the level does not win over the main
    transition. NaN if it never crosses."""
    s = np.asarray(y, float) - level
    best, val = 0.0, np.nan
    for i in range(len(s) - 1):
        a, b = s[i], s[i + 1]
        if np.isfinite(a) and np.isfinite(b) and a * b < 0:
            jump = abs(np.nanmean(s[i + 1:i + 4]) - np.nanmean(s[max(0, i - 2):i + 1]))
            if jump > best:
                best, val = jump, float(x[i] + (x[i + 1] - x[i]) * a / (a - b))
    return val


def _rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return np.nan
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))


# ----------------------------------------------------------------------------- the analyses
def curves(T: pd.DataFrame, horizon_s: float = HORIZON_S, n_bins: int = N_BINS, n_shift: int = N_SHIFT,
           min_shift_s: float = MIN_SHIFT_S, seed: int = 0) -> dict:
    """For each target: per motion-percentile bin the mean (+ SEM) and P(positive), each with a chance band; the rank
    correlation with the motion percentile and its p; the crossover = the percentile where P(positive) passes one
    half (where the mean passes 0 for ``x_mean``), translated to motion energy as ``x_E``."""
    m = T.m.to_numpy(float)
    p = _pct(m)
    k = _bins(p, n_bins)
    sh = _shifts(T, n_shift, min_shift_s, seed)
    pct = (np.arange(n_bins) + 0.5) * 100.0 / n_bins
    out = dict(pct=pct, horizon_s=horizon_s, n_bins=n_bins)
    for kind in TARGETS:
        y = target(T, kind, horizon_s)
        u = _pos(y)
        ok = (k >= 0) & np.isfinite(y)
        g = pd.DataFrame(dict(k=k[ok], y=y[ok], u=u[ok])).groupby('k')
        col = lambda s: s.reindex(range(n_bins)).to_numpy(float)                       # noqa: E731
        tab = pd.DataFrame(dict(pct=pct, mean=col(g.y.mean()), sem=col(g.y.sem()), p_pos=col(g.u.mean()),
                                n=col(g.y.size())))
        Nm = np.array([_bin_mean(np.roll(k, s), y, n_bins) for s in sh])
        Np = np.array([_bin_mean(np.roll(k, s), u, n_bins) for s in sh])
        tab['mean_lo'], tab['mean_hi'] = np.nanpercentile(Nm, 2.5, 0), np.nanpercentile(Nm, 97.5, 0)
        tab['p_lo'], tab['p_hi'] = np.nanpercentile(Np, 2.5, 0), np.nanpercentile(Np, 97.5, 0)
        tab['beyond'] = (tab.p_pos > tab.p_hi) | (tab.p_pos < tab.p_lo)
        rho = _rho(p, y)
        rn = np.array([_rho(np.roll(p, s), y) for s in sh])
        x = _crossing(pct, tab.p_pos.to_numpy(), 0.5)
        out[kind] = dict(bins=tab, rho=rho, p=float((1 + (np.abs(rn) >= abs(rho)).sum()) / (1 + np.isfinite(rn).sum())),
                         x=x, x_E=float(np.nanpercentile(m, x)) if np.isfinite(x) else np.nan,
                         x_mean=_crossing(pct, tab['mean'].to_numpy(), 0.0), p_all=float(np.nanmean(u)),
                         label=LABEL[kind].format(h=horizon_s), units=UNITS[kind].format(h=horizon_s))
    return out


def sweep(T: pd.DataFrame, kind: str = 'next', horizon_s: float = HORIZON_S, thresholds=None, n_shift: int = N_SHIFT,
          min_shift_s: float = MIN_SHIFT_S, seed: int = 0) -> pd.DataFrame:
    """Split the recording at each threshold percentile p of the motion energy: P(positive) for the volumes above p
    and below p; diff = above - below, with its chance band. ``best`` = the threshold with the largest |diff|."""
    thr = np.arange(5, 96, 5.0) if thresholds is None else np.asarray(thresholds, float)
    p = _pct(T.m.to_numpy(float))
    u = _pos(target(T, kind, horizon_s))

    def split(pp):
        ok = np.isfinite(pp) & np.isfinite(u)
        hi, lo = ok & (pp >= thr[:, None]), ok & (pp < thr[:, None])
        uu = np.nan_to_num(u)
        with np.errstate(all='ignore'):
            return (uu * hi).sum(1) / hi.sum(1), (uu * lo).sum(1) / lo.sum(1)

    a, b = split(p)
    N = np.array([np.subtract(*split(np.roll(p, s))) for s in _shifts(T, n_shift, min_shift_s, seed)])
    W = pd.DataFrame(dict(threshold=thr, above=a, below=b, diff=a - b, diff_lo=np.nanpercentile(N, 2.5, 0),
                          diff_hi=np.nanpercentile(N, 97.5, 0)))
    W['beyond'] = (W['diff'] > W.diff_hi) | (W['diff'] < W.diff_lo)
    W['best'] = False
    if np.isfinite(W['diff']).any():
        W.loc[W['diff'].abs().idxmax(), 'best'] = True
    W.attrs.update(kind=kind, horizon_s=horizon_s, label=LABEL[kind].format(h=horizon_s))
    return W


def lag_curves(T: pd.DataFrame, lags_s=None, q: float = Q, n_shift: int = N_SHIFT, min_shift_s: float = MIN_SHIFT_S,
               seed: int = 0) -> pd.DataFrame:
    """P(S rising at t + lag), i.e. dS/dt(t + lag) > 0, for the stillest ``q`` % and the most vigorous ``q`` % of
    volumes t; diff = vigorous - still with its chance band. lag < 0 = before the movement, > 0 = after it."""
    lags = np.arange(-30, 31, 1.0) if lags_s is None else np.asarray(lags_s, float)
    p = _pct(T.m.to_numpy(float))
    U = np.array([_pos(_shift(T.dS.to_numpy(float), int(round(L / _dt(T))))) for L in lags])     # (lags, n)

    def two(pp):
        lo, hi = pp < q, pp >= 100 - q
        with np.errstate(all='ignore'):
            return np.nanmean(np.where(lo, U, np.nan), 1), np.nanmean(np.where(hi, U, np.nan), 1)

    still, vig = two(p)
    N = np.array([np.subtract(*two(np.roll(p, s))[::-1]) for s in _shifts(T, n_shift, min_shift_s, seed)])
    L = pd.DataFrame(dict(lag_s=lags, still=still, vigorous=vig, diff=vig - still, diff_lo=np.nanpercentile(N, 2.5, 0),
                          diff_hi=np.nanpercentile(N, 97.5, 0)))
    L['beyond'] = (L['diff'] > L.diff_hi) | (L['diff'] < L.diff_lo)
    L.attrs['q'] = q
    return L


def lag_map(T: pd.DataFrame, lags_s=None, n_bins: int = N_BINS) -> dict:
    """mean dS/dt at t + lag (rows) for the volumes whose motion at t is in each percentile bin (columns)."""
    lags = np.arange(-30, 31, 1.0) if lags_s is None else np.asarray(lags_s, float)
    k = _bins(_pct(T.m.to_numpy(float)), n_bins)
    dS = T.dS.to_numpy(float)
    M = np.array([_bin_mean(k, _shift(dS, int(round(L / _dt(T)))), n_bins) for L in lags])
    return dict(lags=lags, pct=(np.arange(n_bins) + 0.5) * 100.0 / n_bins, mean=M)


def _flip_p(x, n_max: int = 4096, seed: int = 0) -> float:
    """Two-sided sign-flip p of the mean of x (exact when 2^n <= n_max)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.nan
    s = (np.array(list(itertools.product((1.0, -1.0), repeat=n))) if 2 ** n <= n_max
         else np.random.default_rng(seed).choice((1.0, -1.0), size=(n_max, n)))
    return float((np.abs((s * x).mean(1)) >= abs(x.mean()) - 1e-12).mean())


def summary(T: pd.DataFrame, R: dict, Lc: pd.DataFrame, q: float = Q) -> dict:
    """One row: per target the rank correlation with the motion percentile, its p, the crossover percentile (and
    energy), P(positive) in the stillest and most vigorous ``q`` %; from the lag curves the lag at which vigorous
    movement goes most with S falling and most with S rising."""
    p = _pct(T.m.to_numpy(float))
    row = {}
    for kind in TARGETS:
        u = _pos(target(T, kind, R['horizon_s']))
        row.update({f'{kind}_rho': R[kind]['rho'], f'{kind}_p': R[kind]['p'], f'{kind}_cross_pct': R[kind]['x'],
                    f'{kind}_cross_E': R[kind]['x_E'], f'{kind}_still': float(np.nanmean(u[p < q])),
                    f'{kind}_vigorous': float(np.nanmean(u[p >= 100 - q]))})
    d = Lc['diff'].to_numpy()
    row.update(lag_most_falling_s=float(Lc.lag_s.iloc[np.nanargmin(d)]), diff_most_falling=float(np.nanmin(d)),
               lag_most_rising_s=float(Lc.lag_s.iloc[np.nanargmax(d)]), diff_most_rising=float(np.nanmax(d)),
               n=int(np.isfinite(p).sum()))
    return row


def explore(T: pd.DataFrame, horizon_s: float = HORIZON_S, n_bins: int = N_BINS, n_shift: int = N_SHIFT,
            min_shift_s: float = MIN_SHIFT_S) -> dict:
    """Everything for one recording."""
    R = curves(T, horizon_s, n_bins, n_shift, min_shift_s)
    Lc = lag_curves(T, n_shift=n_shift, min_shift_s=min_shift_s)
    W = {k: sweep(T, k, horizon_s, n_shift=n_shift, min_shift_s=min_shift_s) for k in ('level', 'next')}
    return dict(curves=R, sweep=W, lag_curves=Lc, lag_map=lag_map(T, n_bins=n_bins), quantiles=quantiles(T),
                summary=summary(T, R, Lc), horizon_s=horizon_s)


def table_one(X: dict) -> pd.DataFrame:
    """The per-target numbers of ``explore`` as a small table (rows = what S does)."""
    R, rows = X['curves'], {}
    for kind in TARGETS:
        r, b = R[kind], R[kind]['bins']
        rows[r['label']] = {'rank corr. with motion': r['rho'], 'p (shifts)': r['p'], 'P overall': r['p_all'],
                            f'P, stillest {Q:g} %': X['summary'][f'{kind}_still'],
                            f'P, most vigorous {Q:g} %': X['summary'][f'{kind}_vigorous'],
                            'mean crosses 0 at (pct)': r['x_mean'], 'P crosses 0.5 at (pct)': r['x'],
                            'bins beyond chance': f"{int(b.beyond.sum())} / {len(b)}"}
    return pd.DataFrame(rows).T


def across(tables: dict | None = None, horizon_s: float = HORIZON_S, n_bins: int = N_BINS, n_shift: int = 200,
           min_shift_s: float = MIN_SHIFT_S) -> dict:
    """Every recording: per-bin P(positive) and mean for each target (worm x bin), the lag curves (worm x lag), the
    summary table, and sign-flip tests across the worms of each group (vigorous vs still; rank correlation)."""
    tables = frames_tables() if tables is None else tables
    rows, grp, LD, LS, LV = [], [], [], [], []
    P, Mn = {k: [] for k in TARGETS}, {k: [] for k in TARGETS}
    for w, (g, T) in tables.items():
        R = curves(T, horizon_s, n_bins, n_shift, min_shift_s)
        Lc = lag_curves(T, n_shift=n_shift, min_shift_s=min_shift_s)
        rows.append(dict(worm=w, group=g, **summary(T, R, Lc)))
        grp.append(g)
        for k in TARGETS:
            P[k].append(R[k]['bins'].p_pos.to_numpy()); Mn[k].append(R[k]['bins']['mean'].to_numpy())
        LD.append(Lc['diff'].to_numpy()); LS.append(Lc.still.to_numpy()); LV.append(Lc.vigorous.to_numpy())
    S, grp = pd.DataFrame(rows), np.array(grp)
    tests = []
    for g in dict.fromkeys(grp):
        sel = grp == g
        for k in TARGETS:
            dv = (S.loc[sel, f'{k}_vigorous'] - S.loc[sel, f'{k}_still']).to_numpy()
            rh = S.loc[sel, f'{k}_rho'].to_numpy()
            tests.append(dict(group=g, n_worms=int(sel.sum()), what_S_does=LABEL[k].format(h=horizon_s),
                              rho_mean=np.nanmean(rh), n_rho_positive=int((rh > 0).sum()), p_rho=_flip_p(rh),
                              vigorous_minus_still=np.nanmean(dv), n_positive=int((dv > 0).sum()), p=_flip_p(dv),
                              crossover_pct_median=np.nanmedian(S.loc[sel, f'{k}_cross_pct']),
                              p_min=2.0 / 2 ** int(sel.sum()) if sel.sum() > 1 else np.nan))
    return dict(summary=S, group=grp, p_pos={k: np.array(v) for k, v in P.items()},
                mean={k: np.array(v) for k, v in Mn.items()}, lag_diff=np.array(LD), lag_still=np.array(LS),
                lag_vig=np.array(LV), lags=np.arange(-30, 31, 1.0), pct=(np.arange(n_bins) + 0.5) * 100.0 / n_bins,
                horizon_s=horizon_s, tests=pd.DataFrame(tests))
