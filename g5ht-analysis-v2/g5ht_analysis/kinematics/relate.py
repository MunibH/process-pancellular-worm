"""How the global signal S relates to posture velocity and movement probability.

Plain words
    Correlation: does S tend to be high when v_posture (or P(move)) is high? Pearson r measures a straight-line
    relation, Spearman rho any monotonic one. Neighbouring volumes are not independent (both traces are slow),
    so the uncertainty comes from a block bootstrap (resample whole ``block_s`` chunks) and the p-value from
    circular shifts (slide one trace against the other by >= ``min_shift_s``: keeps each trace's slowness,
    destroys their alignment).
    Lagged correlation r(tau) = corr(S(t), y(t + tau)): tau > 0 means the kinematic variable FOLLOWS S
    (same convention as notebook 15 lag_correlations).
    Triggered average: S around every movement onset / offset (from P(move)), against random times.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ..common.signals import lagged_corr
from ..common.stats import shift_idx
from .config import RelateCfg

LABELS = {'v_post': 'v_posture (rad/s)', 'p_move': 'P(move)', 'p_head': 'P(move_head)', 'p_speed': 'P(speed)',
          'p_all': 'P(move_all)',
          'nose_rel_speed': 'nose speed rel. grinder (µm/s)', 'head_vpost': 'head shape velocity (rad/s)', 'curv': '|κ| (rad/mm)', 'k_speed': 'NIR speed (mm/s)',
          'speed_lp': 'speed (mm/s)', 'vel_lp': 'velocity (mm/s)', 'S': 'S', 'dS': 'dS/dt', 'S_s': 'S (smoothed)'}


def _pair(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def corr_table(D: pd.DataFrame, dt: float, rc: RelateCfg, sig: str = 'S',
               cols=('p_move', 'p_head', 'p_all', 'k_speed', 'vel_lp'), seed: int = 0) -> pd.DataFrame:
    """Pearson / Spearman of D[sig] with each column, block-bootstrap 95 % CIs, circular-shift p-values."""
    rng = np.random.default_rng(seed)
    s = D[sig].to_numpy(float)
    n = len(s)
    blk = max(2, int(round(rc.block_s / dt)))
    nb = int(np.ceil(n / blk))
    starts = rng.integers(0, max(1, n - blk), size=(rc.n_boot, nb))
    boot_idx = np.concatenate([(starts[:, :, None] + np.arange(blk)).reshape(rc.n_boot, -1)[:, :n]], 0)
    shifts = shift_idx(n, dt, rc.n_shift, rng, rc.min_shift_s)
    rows = []
    for c in cols:
        if c not in D:
            continue
        y = D[c].to_numpy(float)
        a, b = _pair(s, y)
        if a.size < 30:
            continue
        r = np.corrcoef(a, b)[0, 1]
        rho = stats.spearmanr(a, b).statistic
        br, brho = [], []
        for idx in boot_idx:
            aa, bb = _pair(s[idx], y[idx])
            if aa.size > 30 and aa.std() > 0 and bb.std() > 0:
                br.append(np.corrcoef(aa, bb)[0, 1])
                brho.append(stats.spearmanr(aa, bb).statistic)
        nr, nrho = [], []
        for k in shifts:
            aa, bb = _pair(s, np.roll(y, k))
            nr.append(np.corrcoef(aa, bb)[0, 1])
            nrho.append(stats.spearmanr(aa, bb).statistic)
        nr, nrho = np.abs(nr), np.abs(nrho)
        rows.append(dict(variable=c, label=LABELS.get(c, c), n=a.size, pearson=r,
                         pearson_lo=np.percentile(br, 2.5), pearson_hi=np.percentile(br, 97.5),
                         p_shift=(1 + (nr >= abs(r)).sum()) / (1 + nr.size), spearman=rho,
                         spearman_lo=np.percentile(brho, 2.5), spearman_hi=np.percentile(brho, 97.5),
                         p_shift_spearman=(1 + (nrho >= abs(rho)).sum()) / (1 + nrho.size),
                         null95_abs_r=np.percentile(nr, 95)))
    return pd.DataFrame(rows).set_index('variable')


def lagged(D: pd.DataFrame, dt: float, rc: RelateCfg, x: str = 'S', y: str = 'v_post', seed: int = 0) -> pd.DataFrame:
    """r(tau) = corr(x(t), y(t + tau)) with a pointwise 2.5-97.5 % circular-shift band. tau > 0: y follows x."""
    rng = np.random.default_rng(seed)
    a, b = D[x].to_numpy(float), D[y].to_numpy(float)
    L = int(round(rc.max_lag_s / dt))
    r = lagged_corr(a, b, L)
    null = np.array([lagged_corr(a, np.roll(b, k), L) for k in shift_idx(len(a), dt, rc.n_shift, rng, rc.min_shift_s)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(null, 2.5, 0), np.nanpercentile(null, 97.5, 0)
        mx = np.nanpercentile(np.nanmax(np.abs(null), 1), 95)
    out = pd.DataFrame(dict(lag_s=np.arange(-L, L + 1) * dt, r=r, null_lo=lo, null_hi=hi))
    out.attrs.update(x=x, y=y, fwer=mx)
    return out


def lag_summary(tabs: list) -> pd.DataFrame:
    rows = []
    for T in tabs:
        i0 = int(np.argmin(np.abs(T.lag_s)))
        j = int(np.nanargmax(np.abs(T.r)))
        rows.append(dict(x=T.attrs['x'], y=T.attrs['y'], r_at_0=T.r.iloc[i0], best_lag_s=T.lag_s.iloc[j],
                         r_best=T.r.iloc[j], fwer_abs_r=T.attrs['fwer'], significant=abs(T.r.iloc[j]) > T.attrs['fwer']))
    return pd.DataFrame(rows)


def binned(D: pd.DataFrame, x: str, y: str = 'S', n_bins: int = 10, bw: float = 0.15) -> dict:
    """Quantile-binned mean +- SEM of y against x, a Gaussian-kernel smoother, and a least-squares line."""
    a, b = _pair(D[x].to_numpy(float), D[y].to_numpy(float))
    edges = np.unique(np.quantile(a, np.linspace(0, 1, n_bins + 1)))
    k = np.clip(np.digitize(a, edges[1:-1]), 0, len(edges) - 2)
    tab = pd.DataFrame(dict(x=a, y=b, k=k)).groupby('k').agg(x=('x', 'mean'), y=('y', 'mean'), sem=('y', 'sem'),
                                                             n=('y', 'size'))
    grid = np.linspace(np.percentile(a, 1), np.percentile(a, 99), 100)
    h = bw * (grid[-1] - grid[0]) or 1.0
    w = np.exp(-0.5 * ((grid[:, None] - a[None]) / h) ** 2)
    ks = (w * b[None]).sum(1) / w.sum(1)
    slope, icpt = np.polyfit(a, b, 1)
    return dict(x=a, y=b, bins=tab, grid=grid, kernel=ks, line=(slope, icpt))


def triggered(D: pd.DataFrame, dt: float, idx: np.ndarray, rc: RelateCfg, col: str = 'S', seed: int = 0) -> dict:
    """Event-triggered matrix of D[col] around ``idx`` (baseline-subtracted over baseline_s before the event), its
    mean, and a 2.5-97.5 % band of the mean over random event times (same number of events)."""
    y = D[col].to_numpy(float)
    pre, post = int(round(rc.trig_pre_s / dt)), int(round(rc.trig_post_s / dt))
    nb = int(round(rc.baseline_s / dt))
    lags = np.arange(-pre, post + 1)

    def mat(ix):
        M = np.full((len(ix), lags.size), np.nan)
        for r, i in enumerate(ix):
            j = i + lags
            ok = (j >= 0) & (j < len(y))
            M[r, ok] = y[j[ok]]
            if nb > 0:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    M[r] -= np.nanmean(M[r, pre - nb:pre])
        return M

    M = mat(np.asarray(idx, int))
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(M, 0) if len(M) else np.full(lags.size, np.nan)
        sem = np.nanstd(M, 0) / np.sqrt(np.maximum(1, np.isfinite(M).sum(0))) if len(M) else mean
        if len(idx):
            null = np.array([np.nanmean(mat(rng.integers(pre, len(y) - post, len(idx))), 0) for _ in range(rc.n_null)])
            lo, hi = np.nanpercentile(null, 2.5, 0), np.nanpercentile(null, 97.5, 0)
        else:
            lo = hi = np.full(lags.size, np.nan)
    return dict(t=lags * dt, M=M, mean=mean, sem=sem, null_lo=lo, null_hi=hi, n=len(idx), col=col)


def in_excursions(d, ev: pd.DataFrame | None = None, col: str = 'p_move') -> pd.DataFrame:
    """Mean ``col`` inside every kept rise / fall of S (global1d zigzag detector), in the equally long window just
    before it, and the change."""
    from ..global1d import excursions as X
    if ev is None:
        _, ev = X.run(d)
    ev = X.kept(ev, d.cfg.metrics)
    t, y = d.t, d.D[col].to_numpy(float)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for e in ev.itertuples():
            inside = (t >= e.t0) & (t <= e.t1)
            before = (t >= e.t0 - (e.t1 - e.t0)) & (t < e.t0)
            rows.append(dict(id=e.id, kind=e.kind, t0=e.t0, duration_s=e.t1 - e.t0, amp=e.amp,
                             inside=np.nanmean(y[inside]), before=np.nanmean(y[before])))
    out = pd.DataFrame(rows)
    if len(out):
        out['change'] = out.inside - out.before
    return out
