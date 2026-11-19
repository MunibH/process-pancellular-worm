"""The 1-D analyses of notebook 19: S (and dS/dt) against each behaviour column of ``d.D``.

Conventions used everywhere
    r(tau) = corr(S(t), behaviour(t + tau)): tau > 0 means the behaviour comes AFTER the signal.
    Nulls: the behaviour (or the event train) is shifted in time, circularly, by at least an.min_shift_s. That
    keeps each trace's own slow structure and destroys only their alignment. "p" = fraction of shifts with an
    effect at least as large; bands = the 2.5-97.5 % range of the shifts.

    corr_table        Pearson / Spearman of S and dS/dt with each behaviour
    lagged, lag_table  r(tau) with a pointwise band and a whole-curve threshold
    binned            mean of y in quantile bins of x
    phase_plane       mean behaviour in cells of (S, dS/dt): what the worm does at each point of the signal's orbit
    cycle_tuning      mean behaviour at each phase of the slow cycle of S (peak -> decay -> trough -> rise)
    integration       r of S with the leaky integral of the behaviour, for a range of time constants tau
    deintegration     the same statement without smoothing the behaviour (see the function)
    triggered         event-triggered average with a random-time null
    in_excursions     behaviour inside each rise / fall of S against just before it
    hazard            probability that a bout starts in the next few seconds, by the slope / level / phase of S
    hazard_map        the same against a range of horizons, or of lags before and after
    hazard_joint      the same in cells of (S, dS/dt)
    coherence         frequency-resolved coupling of S and a behaviour, and which leads
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ..common.signals import lagged_corr, leaky_integral
from ..common.stats import shift_idx
from . import data as SD


def _shifts(d, seed=0, extra_s: float = 0.0):
    """Circular shifts (in volumes) of at least an.min_shift_s + extra_s. Lagged analyses pass their lag range as
    extra_s: otherwise a shift smaller than the lag range is simply undone by one of the lags, and the 'null'
    contains the real effect."""
    ac = d.cfg.an
    return shift_idx(len(d.D), d.dt, ac.n_shift, np.random.default_rng(seed), ac.min_shift_s + extra_s)


def _r(a, b, kind='pearson'):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if kind == 'pearson' else float(stats.spearmanr(a[ok], b[ok]).statistic)


def _p(null, obs):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    return float((1 + (np.abs(null) >= abs(obs)).sum()) / (1 + null.size)) if np.isfinite(obs) and null.size else np.nan


# ----------------------------------------------------------------------------- correlations
def corr_table(d, cols, sigs=('S', 'dS')) -> pd.DataFrame:
    """Per behaviour: Pearson and Spearman r with S and with dS/dt at lag 0, the 95th percentile of |r| under time
    shifts, and the shift p-value."""
    sh = _shifts(d)
    rows = []
    for c in cols:
        y = d.D[c].to_numpy(float)
        row = dict(behaviour=SD.info(c)['short'], column=c, n=int(np.isfinite(y).sum()))
        for s in sigs:
            x = d.D[s].to_numpy(float)
            r = _r(x, y)
            null = np.array([_r(x, np.roll(y, k)) for k in sh])
            row.update({f'r_{s}': r, f'spearman_{s}': _r(x, y, 'spearman'),
                        f'null95_{s}': float(np.nanpercentile(np.abs(null), 95)), f'p_{s}': _p(null, r)})
        rows.append(row)
    return pd.DataFrame(rows).set_index('column')


def lagged(d, col: str, sig: str = 'S') -> pd.DataFrame:
    """r(tau) = corr(sig(t), col(t + tau)) for |tau| <= an.max_lag_s. Columns lag_s, r, null_lo, null_hi; attrs
    fwer (95th percentile of the largest |r| anywhere on a shifted curve), x, y."""
    ac = d.cfg.an
    x, y = d.D[sig].to_numpy(float), d.D[col].to_numpy(float)
    L = int(round(ac.max_lag_s / d.dt))
    r = lagged_corr(x, y, L)
    null = np.array([lagged_corr(x, np.roll(y, k), L) for k in _shifts(d, extra_s=ac.max_lag_s)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo, hi = np.nanpercentile(null, 2.5, 0), np.nanpercentile(null, 97.5, 0)
        fwer = float(np.nanpercentile(np.nanmax(np.abs(null), 1), 95))
    out = pd.DataFrame(dict(lag_s=np.arange(-L, L + 1) * d.dt, r=r, null_lo=lo, null_hi=hi))
    out.attrs.update(x=sig, y=col, fwer=fwer)
    return out


def lag_table(tabs: dict) -> pd.DataFrame:
    """Per curve: r at lag 0, the lag of the largest |r| and its value, the whole-curve threshold, beyond it or not."""
    rows = []
    for (sig, col), T in tabs.items():
        if not np.isfinite(T.r).any():
            continue
        i0, j = int(np.argmin(np.abs(T.lag_s))), int(np.nanargmax(np.abs(T.r)))
        rows.append(dict(signal=sig, behaviour=SD.info(col)['short'], column=col, r_at_0=T.r.iloc[i0],
                         best_lag_s=T.lag_s.iloc[j], r_best=T.r.iloc[j], threshold=T.attrs['fwer'],
                         beyond_chance=bool(abs(T.r.iloc[j]) > T.attrs['fwer'])))
    return pd.DataFrame(rows)


def binned(d, x: str, y: str, n_bins: int | None = None) -> dict:
    """Mean +- SEM of D[y] in quantile bins of D[x], the least-squares line, Pearson and Spearman r."""
    n_bins = n_bins or d.cfg.an.n_bins
    a, b = d.D[x].to_numpy(float), d.D[y].to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    edges = np.unique(np.quantile(a, np.linspace(0, 1, n_bins + 1)))
    k = np.clip(np.digitize(a, edges[1:-1]), 0, max(0, len(edges) - 2))
    tab = pd.DataFrame(dict(x=a, y=b, k=k)).groupby('k').agg(x=('x', 'mean'), y=('y', 'mean'), sem=('y', 'sem'),
                                                             n=('y', 'size'))
    line = np.polyfit(a, b, 1) if len(a) > 2 and np.std(a) > 0 else (np.nan, np.nan)
    return dict(x=a, y=b, bins=tab, line=tuple(line), r=_r(a, b), rho=_r(a, b, 'spearman'), xcol=x, ycol=y)


# ----------------------------------------------------------------------------- phase plane, slow cycle
def phase_plane(d, col: str, nbins: int | None = None, min_count: int | None = None) -> dict:
    """Mean of D[col] in cells of (S smoothed, dS/dt). Returns xe, ye (edges), mean (ny, nx; NaN where a cell has
    fewer than min_count volumes), count, and the trajectory x, y."""
    ac = d.cfg.an
    nb, mc = nbins or ac.pp_bins, ac.pp_min_count if min_count is None else min_count
    x, y, z = d.D['S_s'].to_numpy(float), d.D['dS'].to_numpy(float), d.D[col].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    xe = np.linspace(*np.nanpercentile(x[ok], [1, 99]), nb + 1)
    ye = np.linspace(*np.nanpercentile(y[ok], [1, 99]), nb + 1)
    cnt, _, _ = np.histogram2d(y[ok], x[ok], [ye, xe])
    tot, _, _ = np.histogram2d(y[ok], x[ok], [ye, xe], weights=z[ok])
    with np.errstate(all='ignore'):
        mean = np.where(cnt >= mc, tot / cnt, np.nan)
    return dict(xe=xe, ye=ye, mean=mean, count=cnt, x=x, y=y, col=col)


def phase_names() -> dict:
    """The phase convention of D['phase'] (Hilbert phase of the band-passed S)."""
    return {0.0: 'peak', np.pi / 2: 'falling', np.pi: 'trough', -np.pi / 2: 'rising'}


def cycle_tuning(d, col: str, nbins: int | None = None) -> dict:
    """Mean of D[col] in bins of the slow-cycle phase, averaged over cycles (D['cycle']), with:
    depth = max - min of the binned means, preferred phase (of the first harmonic), a shift null for the depth."""
    nb = nbins or d.cfg.an.cycle_bins
    ph, cyc, z = d.D['phase'].to_numpy(float), d.D['cycle'].to_numpy(float), d.D[col].to_numpy(float)
    edges = np.linspace(-np.pi, np.pi, nb + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    ok = np.isfinite(ph) & np.isfinite(z)
    k = np.clip(np.digitize(ph, edges) - 1, 0, nb - 1)

    def prof(zz, good):
        s = np.bincount(k[good], weights=zz[good], minlength=nb)
        n = np.bincount(k[good], minlength=nb)
        with np.errstate(all='ignore'):
            return s / n

    mean = prof(z, ok)
    per = []
    for c in np.unique(cyc[ok]):
        g = ok & (cyc == c)
        if g.sum() >= nb:
            per.append(prof(z, g))
    per = np.array(per) if per else np.full((0, nb), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        sem = np.nanstd(per, 0) / np.sqrt(np.maximum(1, np.isfinite(per).sum(0))) if len(per) else np.full(nb, np.nan)
    depth = float(np.nanmax(mean) - np.nanmin(mean))
    h = np.nansum((mean - np.nanmean(mean)) * np.exp(1j * centres))
    null = []
    for s in _shifts(d):
        zz = np.roll(z, s)
        m = prof(zz, np.isfinite(ph) & np.isfinite(zz))
        null.append(np.nanmax(m) - np.nanmin(m))
    null = np.array(null)
    return dict(phase=centres, mean=mean, sem=sem, per_cycle=per, n_cycles=len(per), depth=depth,
                preferred_phase=float(np.angle(h)), null95=float(np.nanpercentile(null, 95)),
                p=float((1 + (null >= depth).sum()) / (1 + null.size)), col=col)


# ----------------------------------------------------------------------------- integration
def integration(d, col: str, taus=None) -> pd.DataFrame:
    """r of S with the leaky integral of the behaviour (a running average that forgets with time constant tau;
    tau = 0 is the behaviour itself), for each tau, with the shift band and p."""
    taus = d.cfg.an.taus if taus is None else taus
    S, b = d.D['S'].to_numpy(float), d.D[col].to_numpy(float)
    sh = _shifts(d)
    rows = []
    for tau in taus:
        r = _r(S, leaky_integral(b, d.dt, tau))
        null = np.array([_r(S, leaky_integral(np.roll(b, k), d.dt, tau)) for k in sh[:min(len(sh), 100)]])
        rows.append(dict(tau=tau, r=r, null_lo=float(np.nanpercentile(null, 2.5)),
                         null_hi=float(np.nanpercentile(null, 97.5)), p=_p(null, r)))
    out = pd.DataFrame(rows)
    out.attrs['col'] = col
    return out


def best_tau(I: pd.DataFrame) -> dict:
    j = int(np.nanargmax(np.abs(I.r))) if np.isfinite(I.r).any() else 0
    r0 = float(I.r[I.tau == 0].iloc[0]) if (I.tau == 0).any() else np.nan
    return dict(tau=float(I.tau.iloc[j]), r=float(I.r.iloc[j]), p=float(I.p.iloc[j]), r_tau0=r0)


def leaky(d, col: str, tau: float) -> np.ndarray:
    return leaky_integral(d.D[col].to_numpy(float), d.dt, tau)


def deintegrated(d, tau: float) -> np.ndarray:
    """If S were a leaky integral of a behaviour b with time constant tau (dS/dt = -S/tau + g b), then
    dS/dt + S/tau is proportional to b. This returns that 'de-integrated' signal: what the behaviour would have had
    to be, moment by moment, for S to be its leaky integral. tau = inf gives dS/dt alone (a perfect integrator).
    Comparing it with the RAW behaviour tests the same model as ``integration`` without smoothing the behaviour."""
    S = d.D['S_s'].to_numpy(float)
    dS = d.D['dS'].to_numpy(float)
    return dS if not np.isfinite(tau) or tau <= 0 else dS + (S - np.nanmean(S)) / tau


def deintegration(d, col: str, taus=None) -> pd.DataFrame:
    """r between the raw behaviour and the de-integrated signal for each tau (inf = dS/dt), with shift band and p."""
    taus = [t for t in (d.cfg.an.taus if taus is None else taus) if t > 0] + [np.inf]
    b = d.D[col].to_numpy(float)
    sh = _shifts(d)
    rows = []
    for tau in taus:
        x = deintegrated(d, tau)
        r = _r(x, b)
        null = np.array([_r(x, np.roll(b, k)) for k in sh])
        rows.append(dict(tau=tau, r=r, null_lo=float(np.nanpercentile(null, 2.5)),
                         null_hi=float(np.nanpercentile(null, 97.5)), p=_p(null, r)))
    out = pd.DataFrame(rows)
    out.attrs['col'] = col
    return out


# ----------------------------------------------------------------------------- event-triggered averages
def triggered(d, idx, col: str = 'S', baseline: bool = True, seed: int = 0) -> dict:
    """D[col] around the rows ``idx``: matrix M (events x time), mean, SEM, and the 2.5-97.5 % band of the mean for
    the same number of random times. With ``baseline`` the mean over an.baseline_s is subtracted per event."""
    ac, dt = d.cfg.an, d.dt
    y = d.D[col].to_numpy(float)
    pre, post = int(round(ac.trig_pre_s / dt)), int(round(ac.trig_post_s / dt))
    lags = np.arange(-pre, post + 1)
    b0, b1 = (int(round(v / dt)) + pre for v in ac.baseline_s)

    def mat(ix):
        ix = np.asarray(ix, int)
        j = ix[:, None] + lags[None, :]
        ok = (j >= 0) & (j < len(y))
        M = np.where(ok, y[np.clip(j, 0, len(y) - 1)], np.nan)
        if baseline and len(M):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                M = M - np.nanmean(M[:, max(0, b0):max(1, b1)], axis=1, keepdims=True)
        return M

    idx = np.asarray(idx, int)
    M = mat(idx) if len(idx) else np.full((0, lags.size), np.nan)
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        if len(idx):
            mean = np.nanmean(M, 0)
            sem = np.nanstd(M, 0) / np.sqrt(np.maximum(1, np.isfinite(M).sum(0)))
            null = np.array([np.nanmean(mat(rng.integers(pre, max(pre + 1, len(y) - post), len(idx))), 0)
                             for _ in range(ac.n_null)])
            lo, hi = np.nanpercentile(null, 2.5, 0), np.nanpercentile(null, 97.5, 0)
        else:
            mean = sem = lo = hi = np.full(lags.size, np.nan)
    return dict(t=lags * dt, M=M, mean=mean, sem=sem, null_lo=lo, null_hi=hi, n=len(idx), col=col, baseline=baseline)


def response(tr: dict, win=None, d=None) -> dict:
    """Mean of a triggered average over ``win`` (default an.resp_s) and whether it is outside the null band there."""
    win = win or (d.cfg.an.resp_s if d is not None else (0.0, 20.0))
    w = (tr['t'] >= win[0]) & (tr['t'] <= win[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m, lo, hi = np.nanmean(tr['mean'][w]), np.nanmean(tr['null_lo'][w]), np.nanmean(tr['null_hi'][w])
    return dict(resp=float(m), null_lo=float(lo), null_hi=float(hi), outside=bool(m < lo or m > hi), n=tr['n'])


# ----------------------------------------------------------------------------- slope of S
def in_excursions(d, ev: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per rise / fall: mean of D[col] inside it, in the equally long window just before, and the change."""
    t, y = d.t, d.D[col].to_numpy(float)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for e in ev.itertuples():
            ins = (t >= e.t0) & (t <= e.t1)
            bef = (t >= e.t0 - (e.t1 - e.t0)) & (t < e.t0)
            rows.append(dict(id=e.id, kind=e.kind, t0=e.t0, duration_s=e.t1 - e.t0, amp=e.amp,
                             inside=np.nanmean(y[ins]), before=np.nanmean(y[bef]) if bef.any() else np.nan))
    out = pd.DataFrame(rows)
    if len(out):
        out['change'] = out.inside - out.before
    return out


def excursion_summary(d, ev: pd.DataFrame, cols) -> pd.DataFrame:
    """Per behaviour and kind (rise / fall): median inside, median just before, median change, how many events
    increased, and a sign-test p for 'changes are equally often up and down'."""
    rows = []
    for c in cols:
        T = in_excursions(d, ev, c)
        for kind in ('rise', 'fall'):
            ch = T.loc[T.kind == kind, 'change'].dropna() if len(T) else pd.Series(dtype=float)
            n, up = len(ch), int((ch > 0).sum())
            rows.append(dict(behaviour=SD.info(c)['short'], during=kind, n=n,
                             inside=T.loc[T.kind == kind, 'inside'].median() if n else np.nan,
                             before=T.loc[T.kind == kind, 'before'].median() if n else np.nan,
                             change=ch.median() if n else np.nan, n_increase=up,
                             p_sign=float(stats.binomtest(up, n, 0.5).pvalue) if n else np.nan))
    return pd.DataFrame(rows).set_index(['behaviour', 'during'])


def state_by_excursion(d, ev: pd.DataFrame, M: dict) -> pd.DataFrame:
    """Fraction of time in each bout kind inside rises, inside falls, and outside both."""
    t = d.t
    where = np.zeros(len(t), int)
    for e in ev.itertuples():
        where[(t >= e.t0) & (t <= e.t1)] = 1 if e.kind == 'rise' else 2
    rows = {}
    for code, name in ((1, 'during rises'), (2, 'during falls'), (0, 'outside')):
        w = where == code
        rows[name] = {'time (s)': round(w.sum() * d.dt, 1), **{k: float(m[w].mean()) if w.any() else np.nan
                                                                for k, m in M.items()}}
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- hazard of starting a behaviour
XCOL = {'S': 'S_s'}                 # 'S' is binned on the smoothed trace (the one dS/dt is the slope of)
XLABEL = {'S': 'S (pooled SD):  ← low | high →', 'dS': 'dS/dt (units/s):  ← falling | rising →',
          'phase': 'phase of the slow cycle of S'}


def _train(n: int, onsets) -> np.ndarray:
    onsets = np.asarray(onsets, int)
    tr = np.zeros(n)
    tr[onsets[(onsets >= 0) & (onsets < n)]] = 1
    return tr


def _follows(tr: np.ndarray, a: int, b: int) -> np.ndarray:
    """(n,) bool: an onset in the volumes (i + a, i + b] (a < b; negative = before volume i)."""
    n = len(tr)
    c = np.r_[0, np.cumsum(tr)]
    i = np.arange(n)
    return (c[np.clip(i + b + 1, 0, n)] - c[np.clip(i + a + 1, 0, n)]) > 0


def _xvalues(d, x: str) -> np.ndarray:
    col = XCOL.get(x, x) if XCOL.get(x, x) in d.D else x
    return d.D[col].to_numpy(float)


def _qbins(v: np.ndarray, use: np.ndarray, nb: int, circular: bool = False) -> tuple:
    """Bin index (n,) (-1 where v is not finite), edges (nb + 1,). Equal-count bins over the volumes in ``use``;
    equal-width bins over [-pi, pi] when ``circular``."""
    fin = np.isfinite(v)
    if circular:
        edges = np.linspace(-np.pi, np.pi, nb + 1)
    else:
        g = use & fin
        edges = np.quantile(v[g], np.linspace(0, 1, nb + 1)) if g.sum() > nb else np.full(nb + 1, np.nan)
    k = np.clip(np.digitize(np.where(fin, v, 0.0), edges[1:-1]), 0, nb - 1)
    k[~fin | ~np.isfinite(edges).all()] = -1
    return k, edges


def _hazard_core(d, onsets, k: np.ndarray, nb: int, windows: list, use: np.ndarray, seed: int = 0,
                 extra_s: float = 0.0, min_count: int = 1) -> dict:
    """The shared computation. ``k`` = bin of every volume (-1 = unusable), ``windows`` = [(a, b)] in volumes: the
    event is 'an onset in (i + a, i + b]'. Returns p (nb, nW) = fraction of the usable volumes of each bin with the
    event; chance (nW,) = the same over all usable volumes; the null from the onset train shifted in time
    (null_mean, null_sd, null_lo, null_hi); z = (p - null_mean) / null_sd; fwer = 95th percentile of the largest
    |z| anywhere on a shifted map; ratio = p / chance; excess = (p - null_mean) / chance."""
    n = len(k)
    tr = _train(n, onsets)
    i = np.arange(n)
    amin, bmax = min(a for a, _ in windows), max(b for _, b in windows)
    use = np.asarray(use, bool) & (k >= 0) & (i + amin + 1 >= 0) & (i + bmax <= n - 1)
    kk = k[use]
    cnt = np.bincount(kk, minlength=nb).astype(float)

    def per_bin(t):
        F = np.stack([_follows(t, a, b)[use] for a, b in windows], 1).astype(float)
        P = np.stack([np.bincount(kk, weights=F[:, j], minlength=nb) for j in range(F.shape[1])], 1)
        with np.errstate(all='ignore'):
            return np.where(cnt[:, None] >= max(1, min_count), P / cnt[:, None], np.nan), F.mean(0)

    if not use.any():
        nan = np.full((nb, len(windows)), np.nan)
        return dict(p=nan, n=cnt, chance=np.full(len(windows), np.nan), null_mean=nan, null_sd=nan, null_lo=nan,
                    null_hi=nan, z=nan, fwer=np.nan, ratio=nan, excess=nan, n_onsets=int(tr.sum()), _null=nan[None])
    p, chance = per_bin(tr)
    null = np.array([per_bin(np.roll(tr, s))[0] for s in _shifts(d, seed, extra_s)])
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        mu, sd = np.nanmean(null, 0), np.nanstd(null, 0)
        sd = np.where(sd > 0, sd, np.nan)
        z, nz = (p - mu) / sd, (null - mu) / sd
        mx = np.nanmax(np.abs(np.where(np.isfinite(nz), nz, np.nan)).reshape(len(null), -1), 1)
        fwer = float(np.nanpercentile(mx, 100 * (1 - d.cfg.an.alpha))) if np.isfinite(mx).any() else np.nan
        out = dict(p=p, n=cnt, chance=chance, null_mean=mu, null_sd=sd, null_lo=np.nanpercentile(null, 2.5, 0),
                   null_hi=np.nanpercentile(null, 97.5, 0), z=z, fwer=fwer, ratio=p / chance[None],
                   excess=(p - mu) / chance[None], n_onsets=int(tr.sum()), _null=null)
    return out


def _trend(P: np.ndarray) -> np.ndarray:
    """Spearman correlation of P with the bin index along axis -2 (NaN if a bin is missing)."""
    P = np.asarray(P, float)
    nb = P.shape[-2]
    r = stats.rankdata(np.where(np.isfinite(P), P, 0.0), axis=-2)
    b = np.arange(nb, dtype=float).reshape((nb, 1))
    rc, bc = r - r.mean(-2, keepdims=True), b - b.mean()
    with np.errstate(all='ignore'):
        rho = (rc * bc).sum(-2) / np.sqrt((rc ** 2).sum(-2) * (bc ** 2).sum())
    return np.where(np.isfinite(P).all(-2), rho, np.nan)


def hazard(d, onsets, at_risk=None, horizon_s: float | None = None, nbins: int | None = None, seed: int = 0,
           x: str = 'dS') -> pd.DataFrame:
    """P(a bout starts within the next horizon_s) by the slope of S (``x='dS'``), its level (``x='S'``), the phase of
    its slow cycle (``x='phase'``), or any column of d.D.

    Volumes are sorted into equal-count bins of x (equal-width bins for the phase). In each bin: of the volumes
    where a bout could start (``at_risk``; default all), the fraction followed by an onset within horizon_s. Null:
    the onset train shifted in time (same onsets, same intervals, wrong alignment with S). Columns x_lo, x_hi,
    x_mid (also as dS_lo, dS_hi, dS_mid), n, p_onset, null_mean, null_lo, null_hi; attrs: x, chance (overall
    probability), n_onsets, trend (Spearman of p_onset with the bin index) and its shift p, depth (highest minus
    lowest bin) and its shift p (the one to read for the phase, which has no 'trend')."""
    ac, dt = d.cfg.an, d.dt
    H = max(1, int(round((horizon_s or ac.hazard_horizon_s) / dt)))
    circ = x == 'phase'
    nb = nbins or (ac.hazard_phase_bins if circ else ac.hazard_bins)
    v = _xvalues(d, x)
    n = len(v)
    risk = np.ones(n, bool) if at_risk is None else np.asarray(at_risk, bool)
    use = risk & np.isfinite(v)
    use[max(0, n - H):] = False
    k, edges = _qbins(v, use, nb, circ)
    c = _hazard_core(d, onsets, k, nb, [(0, H)], use, seed)
    use &= k >= 0
    p, null = c['p'][:, 0], c['_null'][:, :, 0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        t0, tn = float(_trend(p[:, None])[0]), _trend(null[:, :, None])[:, 0]
        dep = lambda q: np.nanmax(q, -1) - np.nanmin(q, -1)                 # noqa: E731
        d0, dn = float(dep(p)) if np.isfinite(p).any() else np.nan, dep(null)
        mid = [np.nanmean(v[use & (k == b)]) if (use & (k == b)).any() else np.nan for b in range(nb)]
        if circ:
            mid = (edges[:-1] + edges[1:]) / 2
        out = pd.DataFrame(dict(x_lo=edges[:-1], x_hi=edges[1:], x_mid=mid, n=c['n'].astype(int), p_onset=p,
                                null_mean=c['null_mean'][:, 0], null_lo=c['null_lo'][:, 0],
                                null_hi=c['null_hi'][:, 0]))
    for s in ('lo', 'hi', 'mid'):
        out[f'dS_{s}'] = out[f'x_{s}']
    dn = dn[np.isfinite(dn)]
    out.attrs.update(x=x, chance=float(c['chance'][0]), n_onsets=c['n_onsets'],
                     trend=t0 if np.isfinite(t0) else np.nan, trend_p=_p(tn, t0), horizon_s=H * dt, depth=d0,
                     depth_p=float((1 + (dn >= d0).sum()) / (1 + dn.size)) if np.isfinite(d0) and dn.size else np.nan)
    return out


def hazard_map(d, onsets, x: str = 'dS', at_risk=None, kind: str = 'horizons', nbins: int | None = None,
               seed: int = 0) -> dict:
    """The hazard of ``hazard`` as a map: bins of x (rows) against time windows (columns).

    kind='horizons'   P(an onset within the next h) for every h of an.hazard_horizons_s. Cumulative: a long horizon
                      contains the short ones, so columns are not independent and the map flattens towards chance
                      at long horizons (sooner or later a bout starts whatever S did).
    kind='intervals'  P(an onset between consecutive horizons): WHEN after a given x the onsets come.
    kind='lags'       P(an onset in a window an.hazard_lag_step_s long, centred lag s after (lag > 0) or before
                      (lag < 0) the volume), from -an.hazard_lag_max_s to +an.hazard_lag_max_s. Columns at
                      negative lags show what the signal looks like AFTER an onset: a pattern only there means
                      the behaviour precedes the change in S, not the other way round.
    Returns kind, x, x_mid (nb,), x_edges, w (nW,) s (horizon, or window centre), w_lo, w_hi (nW,) s, and the
    fields of ``_hazard_core`` (p, n, chance, ratio, excess, z, fwer, null_*), plus trend (nW,) = Spearman of each
    column with the bin index and trend_p (shift p). Smoothing caveat: S smoothed and dS/dt come from a symmetric
    window of prep.smooth_s, so each volume's x already contains up to half that window of the future."""
    ac, dt = d.cfg.an, d.dt
    circ = x == 'phase'
    nb = nbins or (ac.hazard_phase_bins if circ else ac.hazard_bins)
    if kind == 'lags':
        e = np.arange(-ac.hazard_lag_max_s, ac.hazard_lag_max_s + ac.hazard_lag_step_s / 2, ac.hazard_lag_step_s)
        ef = np.round(e / dt).astype(int)
        windows = [(a, b) for a, b in zip(ef[:-1], ef[1:]) if b > a]
    else:
        hf = sorted({max(1, int(round(h / dt))) for h in ac.hazard_horizons_s})
        windows = [(0, h) for h in hf] if kind == 'horizons' else list(zip([0] + hf[:-1], hf))
    v = _xvalues(d, x)
    n = len(v)
    use = (np.ones(n, bool) if at_risk is None else np.asarray(at_risk, bool)) & np.isfinite(v)
    i = np.arange(n)
    inside = (i + min(a for a, _ in windows) + 1 >= 0) & (i + max(b for _, b in windows) <= n - 1)
    k, edges = _qbins(v, use & inside, nb, circ)
    span = max(abs(a) for w in windows for a in w) * dt
    c = _hazard_core(d, onsets, k, nb, windows, use, seed, extra_s=span)
    g = use & inside & (k >= 0)
    null = c.pop('_null')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mid = ((edges[:-1] + edges[1:]) / 2 if circ else
               np.array([np.nanmean(v[g & (k == b)]) if (g & (k == b)).any() else np.nan for b in range(nb)]))
        tr, tn = _trend(c['p']), _trend(null)
        tp = np.array([_p(tn[:, j], tr[j]) for j in range(len(windows))])
    lo, hi = np.array([a for a, _ in windows]) * dt, np.array([b for _, b in windows]) * dt
    return dict(kind=kind, x=x, x_mid=mid, x_edges=edges, w=hi if kind == 'horizons' else (lo + hi) / 2, w_lo=lo,
                w_hi=hi, trend=tr, trend_p=tp, **c)


def hazard_joint(d, onsets, at_risk=None, horizon_s: float | None = None, nbins: int | None = None,
                 seed: int = 0) -> dict:
    """P(an onset within horizon_s) in cells of (S smoothed, dS/dt): equal-count bins along each axis, so the cells
    follow the signal's orbit (bottom = falling, top = rising, left = low, right = high). Returns x_edges, y_edges,
    x_mid, y_mid, and p, n, ratio, excess, z (all (ny, nx)), chance, fwer, n_onsets. Cells with fewer than
    an.pp_min_count usable volumes are NaN."""
    ac, dt = d.cfg.an, d.dt
    H = max(1, int(round((horizon_s or ac.hazard_horizon_s) / dt)))
    nb = nbins or ac.hazard_joint_bins
    xs, ys = _xvalues(d, 'S'), d.D['dS'].to_numpy(float)
    n = len(xs)
    use = (np.ones(n, bool) if at_risk is None else np.asarray(at_risk, bool)) & np.isfinite(xs) & np.isfinite(ys)
    use[max(0, n - H):] = False
    kx, xe = _qbins(xs, use, nb)
    ky, ye = _qbins(ys, use, nb)
    k = np.where((kx >= 0) & (ky >= 0), ky * nb + kx, -1)
    c = _hazard_core(d, onsets, k, nb * nb, [(0, H)], use, seed, min_count=ac.pp_min_count)
    c.pop('_null')
    out = {key: (val[:, 0].reshape(nb, nb) if isinstance(val, np.ndarray) and val.ndim == 2 else val)
           for key, val in c.items()}
    out['n'] = c['n'].reshape(nb, nb)
    mids = lambda v, kk: np.array([np.nanmean(v[use & (kk == b)]) if (use & (kk == b)).any() else np.nan  # noqa: E731
                                   for b in range(nb)])
    out.update(x_edges=xe, y_edges=ye, x_mid=mids(xs, kx), y_mid=mids(ys, ky), chance=float(c['chance'][0]),
               horizon_s=H * dt)
    return out


# ----------------------------------------------------------------------------- coherence
def coherence(d, col: str, sig: str = 'S', seed: int = 0) -> dict:
    """Frequency by frequency: how consistently do S and a behaviour oscillate together, and which one leads?

    Multitaper estimate over the whole recording (an.coh_nw; gaps are interpolated, the linear trend removed).
    coh (nf,) in 0-1 = squared coherence; phase (nf,) rad and lag_s (nf,) = phase / (2 pi f): > 0 means the
    behaviour comes AFTER the signal (same sign as r(tau)); a phase near +-pi means the two are in anti-phase and
    the 'lag' is then ambiguous by half a period. Null: the behaviour shifted in time -> null95 (nf,) per
    frequency and fwer (largest coherence anywhere in the band). With few tapers coherence is high by chance
    (about 0.5), which is why only the comparison with the null means anything. f_osc = the frequency within
    prep.band_s where S has most power; coh_osc, phase_osc, lag_osc, p_osc are read there. bw_hz = the frequency
    resolution (half-bandwidth): features closer than this are not separable."""
    from scipy.signal import detrend
    from scipy.signal.windows import dpss
    ac, dt = d.cfg.an, d.dt
    x, y = d.D[sig].to_numpy(float), d.D[col].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    i = np.arange(len(x))
    if ok.sum() < 64:
        return dict(f=np.array([]), coh=np.array([]), col=col, coh_osc=np.nan, p_osc=np.nan, lag_osc=np.nan,
                    phase_osc=np.nan, f_osc=np.nan)
    a, b = np.flatnonzero(ok)[[0, -1]]
    fill = lambda v: detrend(np.interp(i[a:b + 1], i[np.isfinite(v)], v[np.isfinite(v)]))   # noqa: E731
    x, y = fill(x), fill(y)
    n = len(x)
    K = max(2, int(2 * ac.coh_nw) - 1)
    tap = dpss(n, ac.coh_nw, K)
    f = np.fft.rfftfreq(n, dt)
    X = np.fft.rfft(tap * x[None], axis=1)
    Sxx = (np.abs(X) ** 2).mean(0)

    def est(yy):
        Y = np.fft.rfft(tap * yy[None], axis=1)
        Sxy = (X * np.conj(Y)).mean(0)
        with np.errstate(all='ignore'):
            return np.abs(Sxy) ** 2 / (Sxx * (np.abs(Y) ** 2).mean(0)), np.angle(Sxy)

    lo, hi = 1.0 / max(ac.coh_band_s), 1.0 / min(ac.coh_band_s)
    band = (f >= lo) & (f <= hi)
    coh, ph = est(y)
    rng = np.random.default_rng(seed)
    null = np.array([est(np.roll(y, s))[0][band] for s in shift_idx(n, dt, ac.n_shift, rng, ac.min_shift_s)])
    f, coh, ph, Sx = f[band], coh[band], ph[band], Sxx[band]
    pb = d.cfg.prep.band_s
    osc = (f >= 1.0 / max(pb)) & (f <= 1.0 / min(pb))
    j = int(np.flatnonzero(osc)[np.argmax(Sx[osc])]) if osc.any() else int(np.argmax(Sx))
    return dict(f=f, period_s=1.0 / f, coh=coh, phase=ph, lag_s=ph / (2 * np.pi * f), null95=np.percentile(null, 95, 0),
                fwer=float(np.percentile(null.max(1), 95)), power_S=Sx, f_osc=float(f[j]), period_osc=float(1 / f[j]),
                coh_osc=float(coh[j]), phase_osc=float(ph[j]), lag_osc=float(ph[j] / (2 * np.pi * f[j])),
                p_osc=float((1 + (null[:, j] >= coh[j]).sum()) / (1 + len(null))), bw_hz=float(ac.coh_nw / (n * dt)),
                n_tapers=K, col=col, sig=sig)


# ----------------------------------------------------------------------------- summary of one recording
def summary(d, B: pd.DataFrame, kept: pd.DataFrame) -> pd.DataFrame:
    """One row per behaviour column: correlations with S and dS/dt, the best lag, the best integration time
    constant, slow-cycle depth, and the behaviour's change during rises and falls."""
    from ..common.registry import ALL
    cols = SD.behaviours(d, verbose=False)
    C = corr_table(d, cols)
    rows = []
    for c in cols:
        L = lagged(d, c, 'S')
        j = int(np.nanargmax(np.abs(L.r))) if np.isfinite(L.r).any() else 0
        bt = best_tau(integration(d, c))
        cy = cycle_tuning(d, c)
        ex = excursion_summary(d, kept, [c]).reset_index().set_index('during')
        rows.append(dict(worm=d.name, group=ALL[d.name].group, column=c, behaviour=SD.info(c)['short'],
                         r_S=C.r_S[c], p_S=C.p_S[c], r_dS=C.r_dS[c], p_dS=C.p_dS[c],
                         best_lag_s=float(L.lag_s.iloc[j]), r_best=float(L.r.iloc[j]),
                         lag_beyond_chance=bool(abs(L.r.iloc[j]) > L.attrs['fwer']),
                         tau_best=bt['tau'], r_tau=bt['r'], p_tau=bt['p'],
                         cycle_depth=cy['depth'], cycle_p=cy['p'], cycle_pref_deg=float(np.degrees(cy['preferred_phase'])),
                         change_in_rise=ex.change.get('rise', np.nan), p_rise=ex.p_sign.get('rise', np.nan),
                         change_in_fall=ex.change.get('fall', np.nan), p_fall=ex.p_sign.get('fall', np.nan)))
    out = pd.DataFrame(rows)
    out.attrs['n_rise'], out.attrs['n_fall'] = int((kept.kind == 'rise').sum()), int((kept.kind == 'fall').sum())
    return out


def event_summary(d, B: pd.DataFrame) -> pd.DataFrame:
    """One row per bout kind: counts, durations, the S response after its onsets, the hazard trend with dS/dt."""
    from ..common.registry import ALL
    from . import events as EV
    M, _ = EV.masks(d)
    rows = []
    for kind, on in EV.all_onsets(d, B).items():
        b = B[B.kind == kind]
        row = dict(worm=d.name, group=ALL[d.name].group, kind=kind, n_bouts=len(b), n_onsets=len(on),
                   median_dur_s=float(b.dur_s.median()), median_interval_s=float(b.interval_s.median()),
                   frac_time=float(b.dur_s.sum() / (len(d.D) * d.dt)))
        if len(on) >= d.cfg.ev.min_events:
            rr = response(triggered(d, on, 'S'), d=d)
            hz = hazard(d, on, at_risk=~M[kind])
            row.update(resp=rr['resp'], resp_outside_null=rr['outside'], hazard_trend=hz.attrs['trend'],
                       hazard_trend_p=hz.attrs['trend_p'], hazard_chance=hz.attrs['chance'])
        rows.append(row)
    return pd.DataFrame(rows)
