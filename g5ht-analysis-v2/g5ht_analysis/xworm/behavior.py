"""Signal vs behaviour on the common A-P axis, pooled across worms (notebook 26, sections 11 - 13).

The question. The signal at different A-P positions is strongly correlated, with time offsets. A relation between
"where the signal is" and behaviour may therefore be no more than "one time course, plus a delay per position".
To test what is left that is truly spatial, each position's signal is taken in three STAGES:

    'raw'    as recorded (its own mean removed)
    'zero'   minus beta(x) * m(t): the common component m (median of the OTHER positions) at the same moment
    'lag'    minus the best copy of m that may be delayed / filtered over ``beh.m_lags_s`` for that position

and the same analyses run on each stage.

    load(cfg)                    the bundle ``Bh``: one record per worm on its own volume times
    stages(K, dt, cfg)           the three stages of one kymograph
    tuning(rec, stage, col)      mean behaviour in bins of each position's own phase, with a time-shift chance level
    phase_kymo(rec, stage)       the signal (and behaviour) in bins of the whole-head phase: which position leads
    xcorr(rec, stage, col)       correlation of behaviour with the signal at every delay
    encode(rec)                  held-out R2 of each position from behaviour, from the delayed common component,
                                 from both: ``unique`` = what behaviour adds beyond the common component
    triggered(rec, stage)        the signal around reversal starts
    pool_*(Bh, which, ...)       the same across the worms of one group ('main' = sensor worms, 'ctrl' = controls)
    signflip(X)                  across-worm test of "mean differs from 0", corrected over the whole map
    synthetic(...)               made-up worms with a known answer (notebook demo and tests)

A record ``rec``
    worm, group, flag, ctrl      t (T,) s from the encounter (controls: from the recording start), dt
    x (B,)  um on worm001        X {stage: (T, B)}      st: the fit numbers of ``stages``
    ph / bp / amp {stage: (T, B)}   slow-band phase (0 = peak, -pi/2 = rising, +-pi = trough, +pi/2 = falling),
                                 band-passed signal, its envelope
    g (T,) whole-head trace = mean over positions of 'raw'      g_ph, g_bp   its phase / band-passed version
    period_s                     median length of one whole-head cycle
    lead_s / lock {stage: (B,)}  how far each position's phase runs ahead of the whole-head phase (s; + = earlier),
                                 and how tightly it is locked to it (0 - 1)
    beh {name: (T,)}             'velocity' (um/s, + forward), 'speed', 'motion' (1 = 95th percentile of the window),
                                 'reversal' (0 / 1)

Times: sensor worms use the stretch from ``beh.t_from_s`` after the encounter to the end; controls their whole
recording. Nothing here is put on a common time grid: pooling is done on phase bins, delays and A-P positions.
"""
from __future__ import annotations

import warnings

import numpy as np

from ..apalign import mapping as AM
from ..common import registry
from ..common import signals as S
from ..common.stats import ALPHAS, block_centre, blocked_cv, folds, ridge_coef, ridge_multi, shift_idx
from . import baseline as B
from . import data as XD
from .config import Config

STAGES = ('raw', 'zero', 'lag')
STAGE_LABEL = {'raw': 'as recorded', 'zero': 'minus common component', 'lag': 'minus common component,\ndelays allowed'}
BEH_LABEL = {'velocity': 'velocity (µm/s, + forward)', 'speed': 'speed (µm/s)',
             'motion': 'motion energy (1 = 95th pct)', 'reversal': 'fraction of time reversing'}
PHASE_TICKS = ([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ['trough', 'rising', 'peak', 'falling', 'trough'])


def _nan(fn, a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, **kw)


# ----------------------------------------------------------------------------- small tools
def bin_edges(cfg: Config) -> list:
    """Column ranges of worm001's A-P axis that make one position each (the same for every worm)."""
    x = AM.col_um()
    n = max(1, int(round(cfg.beh.bin_um / float(np.median(np.diff(x))))))
    return [(a, min(a + n, len(x))) for a in range(0, len(x), n) if min(a + n, len(x)) - a >= max(1, n // 2)]


def coarsen(K, cfg: Config) -> tuple:
    """(T, 166) on worm001's columns -> (T, B) positions and their centres in um. A position needs half of its
    columns at a given time."""
    x = AM.col_um()
    out, xs = [], []
    for a, b in bin_edges(cfg):
        seg = K[:, a:b]
        v = _nan(np.nanmean, seg, axis=1)
        out.append(np.where(np.isfinite(seg).mean(1) >= 0.5, v, np.nan))
        xs.append(float(x[a:b].mean()))
    return np.column_stack(out), np.array(xs)


def shifted(v, ks) -> np.ndarray:
    """(T, len(ks)): column j is ``v`` delayed by ks[j] samples (v[t - k]); NaN where that reaches outside."""
    v = np.asarray(v, float)
    out = np.full((len(v), len(ks)), np.nan)
    for j, k in enumerate(ks):
        k = int(k)
        if k > 0:
            out[k:, j] = v[:-k]
        elif k < 0:
            out[:k, j] = v[-k:]
        else:
            out[:, j] = v
    return out


def _steps(lo_hi, step_s: float, dt: float) -> np.ndarray:
    lo, hi = lo_hi
    return np.unique(np.round(np.arange(lo, hi + step_s / 2, step_s) / dt).astype(int))


def cv_r2(X, y, dt: float) -> tuple:
    """Held-out R2 (blocks of time, each block's mean removed) of a ridge fit of ``y`` on ``X``, at the best ridge
    strength, and that strength. NaN when the recording is too short to hold blocks out."""
    pred, bid = blocked_cv(X, y, dt)
    yc = block_centre(y, bid)
    den = np.nansum(yc ** 2)
    if not den > 0:
        return np.nan, float(ALPHAS[len(ALPHAS) // 2])
    r2 = np.array([1.0 - np.nansum((yc - block_centre(p, bid)) ** 2) / den for p in pred])
    k = int(np.nanargmax(r2)) if np.isfinite(r2).any() else len(ALPHAS) // 2
    return float(r2[k]), float(ALPHAS[k])


# ----------------------------------------------------------------------------- the three stages
def common(K, loo: bool = True, how: str = 'median') -> tuple:
    """(Kc, g, M): the kymograph with each position's mean removed, the whole-head trace g (T,) = plain mean over
    positions, and M (T, B) = the common component each position is compared with: the ``how`` ('median' | 'mean')
    over the other positions (all positions when not ``loo``), each first divided by its own s.d. so that no
    position counts more than another."""
    if how not in ('median', 'mean'):
        raise ValueError(f"beh.common must be 'median' or 'mean', not {how!r}")
    fn = np.nanmedian if how == 'median' else np.nanmean
    Kc = K - _nan(np.nanmean, K, axis=0)
    ok = np.isfinite(Kc)
    val = ok.any(0)
    nv = max(int(val.sum()), 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        g = np.where(ok.sum(1) >= 0.7 * nv, _nan(np.nanmean, Kc, axis=1), np.nan)
        sd = _nan(np.nanstd, Kc, axis=0)
        Z = Kc / np.where(sd > 0, sd, np.nan)
    scale = float(np.nanmedian(sd[val])) if val.any() else 1.0
    M = np.full(Kc.shape, np.nan)
    if loo:
        for x in np.flatnonzero(val):
            others = val.copy()
            others[x] = False
            if others.sum() < 2:
                continue
            Zo = Z[:, others]
            M[:, x] = np.where(np.isfinite(Zo).sum(1) >= 0.7 * others.sum(), _nan(fn, Zo, axis=1), np.nan) * scale
    else:
        mm = np.where(ok.sum(1) >= 0.7 * nv, _nan(fn, Z, axis=1), np.nan) * scale
        M[:, val] = mm[:, None]
    return Kc, g, M


def stages(K, dt: float, cfg: Config) -> dict:
    """The three stages of one kymograph ``K`` (T, B).

        X {stage: (T, B)}    'raw' | 'zero' | 'lag' (module docstring); 'lag' is NaN for the first / last seconds
                             (the delayed copies do not reach there)
        m (T,)               the whole-head trace (plain mean over positions): the clock of ``phase_kymo``
        M (T, B)             the common component each position is compared with (``common``)
        beta (B,)            weight of the common component at each position ('zero')
        share0, share1 (B,)  fraction of the position's variance removed by 'zero' and by 'lag' (in sample)
        r2_zero, r2_lag (B,) the same fits judged on held-out blocks of time
        delay_s (B,)         the single delay at which the position best matches the common component
                             (+ = the position is later)
        kernel (B, n_lag), kernel_s    the weights of the delayed copies"""
    b = cfg.beh
    Kc, m, M = common(np.asarray(K, float), b.loo, b.common)
    T, nB = Kc.shape
    ks = _steps(b.m_lags_s, b.m_lag_step_s, dt)
    L = int(round(max(abs(b.m_lags_s[0]), abs(b.m_lags_s[1])) / dt))
    out = {k: np.full(nB, np.nan) for k in ('beta', 'share0', 'share1', 'r2_zero', 'r2_lag', 'delay_s')}
    R0, R1 = np.full(Kc.shape, np.nan), np.full(Kc.shape, np.nan)
    kern = np.full((nB, len(ks)), np.nan)
    for x in range(nB):
        y, mm = Kc[:, x], M[:, x]
        f = np.isfinite(y) & np.isfinite(mm)
        if f.sum() < 60:
            continue
        mc = mm - mm[f].mean()
        yc = y - y[f].mean()
        beta = float(np.sum(yc[f] * mc[f]) / max(np.sum(mc[f] ** 2), 1e-12))
        R0[:, x] = yc - beta * mc
        X = shifted(mm, ks)
        fx = np.isfinite(X).all(1) & np.isfinite(y)
        if fx.sum() < 60:
            continue
        r2l, alpha = cv_r2(X, y, dt)
        coef, b0 = ridge_coef(X[fx], y[fx], alpha)
        R1[:, x] = np.where(fx, y - (X @ coef + b0), np.nan)
        R1[fx, x] -= R1[fx, x].mean()
        r = S.lagged_corr(mm, y, L)                       # r of m(t) with y(t + lag): + = the position is later
        var = np.var(yc[f])
        out['beta'][x] = beta
        out['share0'][x] = 1.0 - np.var(R0[f, x]) / var
        out['share1'][x] = 1.0 - np.var(R1[fx, x]) / np.var(y[fx])
        out['r2_zero'][x] = cv_r2(mm[:, None], y, dt)[0]
        out['r2_lag'][x] = r2l
        out['delay_s'][x] = (int(np.nanargmax(r)) - L) * dt if np.isfinite(r).any() else np.nan
        kern[x] = coef
    return {'X': {'raw': Kc, 'zero': R0, 'lag': R1}, 'm': m, 'M': M, 'kernel': kern, 'kernel_s': ks * dt, **out}


# ----------------------------------------------------------------------------- phase
def phases(X, dt: float, cfg: Config) -> tuple:
    """(band-passed, phase, envelope), each (T, B) (or (T,) for a single trace), of the slow band ``beh.band_s``."""
    X = np.asarray(X, float)
    one = X.ndim == 1
    X2 = X[:, None] if one else X
    min_len = int(max(cfg.beh.band_s) / dt / 2)
    res = [S.band_phase(X2[:, b], dt, cfg.beh.band_s, min_len) for b in range(X2.shape[1])]
    out = tuple(np.column_stack([r[i] for r in res]) for i in range(3))
    return tuple(o[:, 0] for o in out) if one else out


def period_of(ph, dt: float) -> float:
    """Median length (s) of one cycle of a phase trace."""
    d = np.diff(np.unwrap(ph[np.isfinite(ph)])) if np.isfinite(ph).sum() > 3 else np.array([])
    d = d[d > 0]
    return float(2 * np.pi * dt / np.median(d)) if d.size else np.nan


def lead_lock(PH, ref, period_s: float) -> tuple:
    """(lead_s, lock) of every column's phase relative to ``ref``: + = the column reaches each phase earlier."""
    z = _nan(np.nanmean, np.exp(1j * (PH - ref[:, None])), axis=0)
    return np.angle(z) / (2 * np.pi) * period_s, np.abs(z)


def _onehot(ph, nb: int) -> np.ndarray:
    """(B, nb, T) float32: 1 where sample t of column b falls in phase bin n."""
    ph = np.asarray(ph, float)
    ph = ph[:, None] if ph.ndim == 1 else ph
    T, nB = ph.shape
    ok = np.isfinite(ph)
    idx = np.clip(np.floor((np.where(ok, ph, 0.0) + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1)
    O = np.zeros((nB, nb, T), np.float32)
    tt = np.arange(T)
    for b in range(nB):
        O[b, idx[ok[:, b], b], tt[ok[:, b]]] = 1.0
    return O


def centres(nb: int) -> np.ndarray:
    return -np.pi + (np.arange(nb) + 0.5) * 2 * np.pi / nb


def _harmonic(mean) -> np.ndarray:
    """Complex first harmonic of binned means (..., nb): |z| = amplitude of the best-fitting cosine over the cycle
    (peak-to-trough = 2 |z|), angle(z) = the phase at which the cosine peaks."""
    nb = mean.shape[-1]
    c = mean - _nan(np.nanmean, mean, axis=-1)[..., None]
    return np.nansum(c * np.exp(1j * centres(nb)), axis=-1) * 2.0 / nb


def _memo(rec: dict, key, fn):
    c = rec.setdefault('_memo', {})
    if key not in c:
        c[key] = fn()
    return c[key]


def tuning(rec: dict, stage: str = 'raw', col: str = 'velocity', clock: str = 'own', seed: int = 0) -> dict:
    """Mean behaviour in bins of the phase of each position's signal (``clock='own'``) or of the whole-head trace
    (``clock='one'``: a single row).

        mean (B, nb)      mean behaviour per phase bin (NaN below ``beh.min_count`` volumes)     phase (nb,)
        z (B,) complex    first harmonic: amp = |z| (half the peak-to-trough depth of the best cosine),
                          pref = angle(z) = the phase at which the behaviour is highest
        null95 (B,)       95th percentile of amp when the behaviour is shifted in time (``beh.n_shift`` shifts of at
                          least ``beh.min_shift_s``): the chance level of that position in that worm
        p (B,)            fraction of shifts with an amp at least as large
        fwer              95th percentile of the LARGEST amp over all positions under the shifts
        sig (B,) bool     amp > fwer: beyond chance even after looking at every position"""
    def run():
        cfg = rec['cfg']
        b = cfg.beh
        ph = rec['ph'][stage] if clock == 'own' else rec['g_ph']
        O = _onehot(ph, b.phase_bins)
        v = np.asarray(rec['beh'][col], float)
        fin = np.isfinite(v)
        v0 = np.where(fin, v, 0.0)
        rng = np.random.default_rng(seed)
        sh = np.r_[0, shift_idx(len(v), rec['dt'], b.n_shift, rng, b.min_shift_s)]
        V = np.stack([np.roll(v0, k) for k in sh]).astype(np.float32)
        Fm = np.stack([np.roll(fin, k) for k in sh]).astype(np.float32)
        num = np.einsum('bnt,st->sbn', O, V)
        den = np.einsum('bnt,st->sbn', O, Fm)
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = np.where(den >= b.min_count, num / den, np.nan)
        z = _harmonic(mean)                                   # (1 + n_shift, B)
        dead = ~np.isfinite(mean).any(-1)
        z[dead] = np.nan
        amp, null = np.abs(z[0]), np.abs(z[1:])
        null95 = _nan(np.nanpercentile, null, q=95, axis=0)
        fwer = float(np.nanpercentile(_nan(np.nanmax, null, axis=1), 95)) if np.isfinite(null).any() else np.nan
        with np.errstate(invalid='ignore'):
            p = np.where(np.isfinite(amp), (1 + (null >= amp).sum(0)) / (1 + len(null)), np.nan)
            sig = amp > fwer
        return {'mean': mean[0].astype(float), 'phase': centres(b.phase_bins), 'z': z[0], 'amp': amp,
                'pref': np.angle(z[0]), 'null95': null95, 'null_med': _nan(np.nanmedian, null, axis=0), 'p': p,
                'fwer': fwer, 'sig': sig, 'beh_mean': float(np.nanmean(v)) if fin.any() else np.nan}
    return _memo(rec, ('tuning', stage, col, clock, seed), run)


def phase_kymo(rec: dict, stage: str = 'raw') -> dict:
    """The signal of every position in bins of the WHOLE-HEAD phase (one clock for all positions).

        mean (B, nb)     mean of the stage's signal per bin         phase (nb,)
        peak (B,)        the whole-head phase at which the position is highest (first harmonic)
        ahead_s (B,)     the same as a time: + = the position peaks before the whole head does
        amp (B,)         size of the position's swing over the cycle
        beh {col: (nb,)} mean behaviour on the same bins"""
    def run():
        b = rec['cfg'].beh
        O = _onehot(rec['g_ph'], b.phase_bins)[0]              # (nb, T)
        X = rec['X'][stage]
        fin = np.isfinite(X)
        num, den = O @ np.where(fin, X, 0.0), O @ fin.astype(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = np.where(den >= b.min_count, num / den, np.nan).T
        z = _harmonic(mean)
        z[~np.isfinite(mean).any(-1)] = np.nan
        beh = {}
        for c, v in rec['beh'].items():
            f = np.isfinite(v)
            n = O @ f.astype(float)
            with np.errstate(invalid='ignore', divide='ignore'):
                beh[c] = np.where(n >= b.min_count, (O @ np.where(f, v, 0.0)) / n, np.nan)
        return {'mean': mean, 'phase': centres(b.phase_bins), 'peak': np.angle(z), 'amp': np.abs(z),
                'ahead_s': -np.angle(z) / (2 * np.pi) * rec['period_s'], 'beh': beh}
    return _memo(rec, ('phase_kymo', stage), run)


# ----------------------------------------------------------------------------- delays / encoding / events
def xcorr_lags(cfg: Config) -> np.ndarray:
    return np.arange(-cfg.beh.xcorr_s, cfg.beh.xcorr_s + 0.5, 1.0)


def xcorr(rec: dict, stage: str = 'raw', col: str = 'velocity') -> np.ndarray:
    """(B, n_lag) correlation of the behaviour at time t with the signal at t + lag (``xcorr_lags``): at positive
    lags the signal comes after the behaviour."""
    def run():
        lags = xcorr_lags(rec['cfg'])
        L = int(np.ceil(lags[-1] / rec['dt'])) + 1
        own = np.arange(-L, L + 1) * rec['dt']
        v, X = rec['beh'][col], rec['X'][stage]
        out = np.full((X.shape[1], len(lags)), np.nan)
        for b in range(X.shape[1]):
            if np.isfinite(X[:, b]).sum() > 60:
                out[b] = np.interp(lags, own, S.lagged_corr(v, X[:, b], L))
        return out
    return _memo(rec, ('xcorr', stage, col), run)


def _beh_design(rec: dict, cols) -> np.ndarray:
    b = rec['cfg'].beh
    ks = _steps(b.beh_lags_s, b.beh_lag_step_s, rec['dt'])
    n = max(1, int(round(b.beh_win_s / rec['dt'])))
    return np.column_stack([shifted(B.smooth(S.fill_short_gaps(rec['beh'][c], int(b.max_gap_s / rec['dt'])), n), ks)
                            for c in cols])


def _two_step(Xm, Xbs: list, y, dt: float, alpha_m: float) -> tuple:
    """Held-out R2 of ``y`` from the common-component design ``Xm`` alone, and from ``Xm`` plus each behaviour
    design of ``Xbs`` (the behaviour is fitted to the training residual of the ``Xm`` fit). Blocks of time are
    held out and each block's mean is removed before scoring; the behaviour's ridge strength is the best one."""
    ok = np.isfinite(Xm).all(1) & np.isfinite(y)
    pm = np.full(len(y), np.nan)
    pb = np.full((len(Xbs), len(ALPHAS), len(y)), np.nan)
    bid = np.full(len(y), -1)
    for i, (train, blk) in enumerate(folds(len(y), dt)):
        tr, te = train & ok, blk[ok[blk]]
        if te.size == 0 or tr.sum() < max(30, Xm.shape[1] + 5):
            continue
        coef, b0 = ridge_coef(Xm[tr], y[tr], alpha_m)
        pm[te] = Xm[te] @ coef + b0
        res = y[tr] - (Xm[tr] @ coef + b0)
        for j, Xb in enumerate(Xbs):
            pb[j, :, te] = ridge_multi(Xb[tr], res, Xb[te], ALPHAS).T
        bid[te] = i
    yc = block_centre(y, bid)
    den = np.nansum(yc ** 2)
    if not den > 0:
        return np.nan, np.full(len(Xbs), np.nan)
    pmc = block_centre(pm, bid)
    r2m = 1.0 - np.nansum((yc - pmc) ** 2) / den
    r2b = np.array([max(1.0 - np.nansum((yc - pmc - block_centre(p, bid)) ** 2) / den for p in pj) for pj in pb])
    return float(r2m), r2b


def encode(rec: dict, cols=None, seed: int = 0) -> dict:
    """How well each position's signal is predicted on held-out stretches of time (ridge regression, blocks of time
    held out, R2 after removing each block's mean) from

        r2_beh (B,)    the behaviours ``cols`` at delays ``beh.beh_lags_s``
        r2_m (B,)      the common component (other positions) at delays ``beh.m_lags_s``
        r2_both (B,)   both together
        unique (B,)    r2_both - r2_m: what behaviour adds beyond "one time course plus a delay"
        null (n, B), null95 (B,), fwer, sig (B,)   ``unique`` with the behaviour shifted in time

    "Both" is fitted in two steps inside every training set: the common component first, then the behaviour on
    what that leaves. A behaviour that adds nothing is then shrunk to no contribution (unique = 0) instead of
    lowering the fit."""
    cols = tuple(cols or rec['cfg'].beh.cols)

    def run():
        b, dt = rec['cfg'].beh, rec['dt']
        Kc, M = rec['X']['raw'], rec['st']['M']
        Xb = _beh_design(rec, cols)
        Xb0 = np.where(np.isfinite(Xb), Xb, _nan(np.nanmean, Xb, axis=0))    # gaps -> the mean (no information)
        ks = _steps(b.m_lags_s, b.m_lag_step_s, dt)
        rng = np.random.default_rng(seed)
        sh = shift_idx(len(Kc), dt, b.n_shift_fit, rng, b.min_shift_s)
        nB = Kc.shape[1]
        out = {k: np.full(nB, np.nan) for k in ('r2_beh', 'r2_m', 'r2_both', 'unique')}
        null = np.full((len(sh), nB), np.nan)
        for x in range(nB):
            y = Kc[:, x]
            if np.isfinite(y).sum() < 60:
                continue
            Xm = shifted(M[:, x], ks)
            out['r2_beh'][x] = cv_r2(Xb, y, dt)[0]
            r2m, r2b = _two_step(Xm, [Xb0] + [np.roll(Xb0, k, axis=0) for k in sh], y, dt, cv_r2(Xm, y, dt)[1])
            out['r2_m'][x], out['r2_both'][x] = r2m, r2b[0]
            out['unique'][x] = r2b[0] - r2m
            null[:, x] = r2b[1:] - r2m
        null95 = _nan(np.nanpercentile, null, q=95, axis=0)
        fwer = float(np.nanpercentile(_nan(np.nanmax, null, axis=1), 95)) if np.isfinite(null).any() else np.nan
        with np.errstate(invalid='ignore'):
            sig = out['unique'] > fwer
        return {**out, 'null': null, 'null95': null95, 'fwer': fwer, 'sig': sig, 'cols': cols}
    return _memo(rec, ('encode', cols, seed), run)


def trig_lags(cfg: Config) -> np.ndarray:
    return np.arange(cfg.beh.trig_s[0], cfg.beh.trig_s[1] + 0.5, 1.0)


def reversal_starts(rec: dict) -> np.ndarray:
    """Sample indices where a reversal starts after at least ``beh.trig_free_s`` without one."""
    r = np.nan_to_num(np.asarray(rec['beh']['reversal'], float)) > 0.5
    n = max(1, int(round(rec['cfg'].beh.trig_free_s / rec['dt'])))
    on = np.flatnonzero(r[1:] & ~r[:-1]) + 1
    return np.array([i for i in on if i >= n and not r[i - n:i].any()], int)


def triggered(rec: dict, stage: str = 'raw') -> dict:
    """Mean of the stage's signal around reversal starts: ``mean`` (n_lag, B) on ``trig_lags`` (s), each event minus
    its own mean in ``beh.trig_base_s``; ``n`` events."""
    def run():
        b, dt = rec['cfg'].beh, rec['dt']
        lags = trig_lags(rec['cfg'])
        X = rec['X'][stage]
        a, z = int(np.floor(b.trig_s[0] / dt)), int(np.ceil(b.trig_s[1] / dt))
        own = np.arange(a, z + 1) * dt
        base = (own >= b.trig_base_s[0]) & (own <= b.trig_base_s[1])
        ev = [X[i + a:i + z + 1] for i in reversal_starts(rec) if i + a >= 0 and i + z + 1 <= len(X)]
        if len(ev) < 3:
            return {'mean': np.full((len(lags), X.shape[1]), np.nan), 'n': len(ev), 'lags': lags}
        E = np.stack(ev)
        E = E - _nan(np.nanmean, E[:, base], axis=1)[:, None]
        m = _nan(np.nanmean, E, axis=0)
        mean = np.column_stack([np.interp(lags, own, m[:, j]) if np.isfinite(m[:, j]).all() else np.full(len(lags), np.nan)
                                for j in range(m.shape[1])])
        return {'mean': mean, 'n': len(ev), 'lags': lags}
    return _memo(rec, ('triggered', stage), run)


# ----------------------------------------------------------------------------- across worms
def group(Bh: dict, which: str = 'main') -> list:
    """Records of the sensor worms ('main') or of the controls ('ctrl')."""
    if which not in ('main', 'ctrl'):
        raise ValueError("which must be 'main' or 'ctrl'")
    return [r for r in Bh['recs'] if r['ctrl'] == (which == 'ctrl')]


def signflip(X, n_perm: int = 2000, min_worms: int = 3, seed: int = 0) -> dict:
    """Across-worm test that the mean of ``X`` (W, ...) differs from 0, corrected over every entry.

    Each worm's whole map is multiplied by +1 or -1 at random (if the mean were 0, flipping a worm would change
    nothing); ``thr`` is the 95th percentile of the largest |t| in the map over those flips, ``sig`` = |t| > thr.
    Entries with fewer than ``min_worms`` worms are NaN."""
    X = np.asarray(X, float)
    fin = np.isfinite(X)
    n = fin.sum(0).astype(float)
    X0 = np.where(fin, X, 0.0)
    ok = n >= max(min_worms, 2)
    ss = (X0 ** 2).sum(0)

    def tstat(sums):
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = sums / n
            var = (ss - n * mean ** 2) / (n - 1)
            return np.where(ok & (var > 0), mean / np.sqrt(var / n), np.nan)
    t = tstat(X0.sum(0))
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(ok, X0.sum(0) / n, np.nan)
    thr = np.nan
    if ok.any() and len(X) >= 2:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(X)))
        tp = tstat(np.tensordot(signs, X0, axes=1))
        mx = _nan(np.nanmax, np.abs(tp).reshape(n_perm, -1), axis=1)
        thr = float(np.nanpercentile(mx, 95)) if np.isfinite(mx).any() else np.nan
    with np.errstate(invalid='ignore'):
        return {'mean': mean, 't': t, 'thr': thr, 'sig': np.abs(t) > thr, 'n': n}


def pool_tuning(Bh: dict, which: str = 'main', stage: str = 'raw', col: str = 'velocity', clock: str = 'own',
                seed: int = 0) -> dict:
    """``tuning`` of every worm of a group, stacked on the shared positions.

        names             mean (W, B, nb) per worm        map (B, nb) across-worm mean (>= ``beh.min_worms`` worms)
        amp, null95, eff (W, B)    eff = amp / null95: > 1 = beyond that worm's own chance level at that position
        sig (W, B) bool   beyond the worm's map-wide chance level       frac_sig (B,)
        stat (B,)         length of the across-worm mean of eff * exp(i pref): large when worms are tuned AND agree
                          on the phase
        thr               its 95 % chance level over all positions when each worm's phases are rotated by a random
                          angle (worms tuned, but each to a different phase)
        agree (B,) bool   stat > thr          pref (B,)  the pooled preferred phase"""
    cfg = Bh['cfg']
    rs = group(Bh, which)
    res = [tuning(r, stage, col, clock, seed) for r in rs]
    nb = cfg.beh.phase_bins
    nB = 1 if clock == 'one' else len(Bh['x'])
    if not rs:
        e = np.full((0, nB), np.nan)
        return {'names': [], 'mean': np.full((0, nB, nb), np.nan), 'map': np.full((nB, nb), np.nan), 'amp': e,
                'null95': e, 'eff': e, 'sig': e.astype(bool), 'frac_sig': np.full(nB, np.nan),
                'stat': np.full(nB, np.nan), 'thr': np.nan, 'agree': np.zeros(nB, bool), 'pref': np.full(nB, np.nan),
                'phase': centres(nb), 'n': np.zeros(nB)}
    mean = np.stack([r['mean'] for r in res])
    amp = np.stack([r['amp'] for r in res])
    null95 = np.stack([r['null95'] for r in res])
    with np.errstate(invalid='ignore', divide='ignore'):
        eff = amp / null95
        zn = np.stack([r['z'] for r in res]) / null95
    fin = np.isfinite(zn)
    n = fin.sum(0)
    ok = n >= cfg.beh.min_worms
    Z0 = np.where(fin, zn, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        zbar = np.where(ok, Z0.sum(0) / n, np.nan)
        rng = np.random.default_rng(seed)
        rot = np.exp(1j * rng.uniform(-np.pi, np.pi, (cfg.beh.n_perm, len(rs))))
        null = np.abs(rot @ Z0) / n
    thr = float(np.percentile(null[:, ok].max(1), 95)) if ok.any() else np.nan
    sig = np.stack([r['sig'] for r in res])
    nmap = np.isfinite(mean).sum(0)
    with np.errstate(invalid='ignore'):
        return {'names': [r['worm'] for r in rs], 'mean': mean,
                'map': np.where(nmap >= cfg.beh.min_worms, _nan(np.nanmean, mean, axis=0), np.nan), 'amp': amp,
                'null95': null95, 'eff': eff, 'sig': sig,
                'frac_sig': np.where(ok, np.where(fin, sig, False).sum(0) / np.maximum(n, 1), np.nan),
                'stat': np.abs(zbar), 'thr': thr, 'agree': np.abs(zbar) > thr, 'pref': np.angle(zbar),
                'phase': centres(nb), 'n': n}


def pool_phase_kymo(Bh: dict, which: str = 'main', stage: str = 'raw') -> dict:
    """``phase_kymo`` across a group: ``map`` (B, nb) mean, ``ahead_s`` (W, B), ``beh`` {col: (W, nb)}."""
    cfg = Bh['cfg']
    rs = group(Bh, which)
    res = [phase_kymo(r, stage) for r in rs]
    nb, nB = cfg.beh.phase_bins, len(Bh['x'])
    if not rs:
        return {'names': [], 'mean': np.full((0, nB, nb), np.nan), 'map': np.full((nB, nb), np.nan),
                'ahead_s': np.full((0, nB), np.nan), 'beh': {}, 'phase': centres(nb)}
    mean = np.stack([r['mean'] for r in res])
    n = np.isfinite(mean).sum(0)
    return {'names': [r['worm'] for r in rs], 'mean': mean,
            'map': np.where(n >= cfg.beh.min_worms, _nan(np.nanmean, mean, axis=0), np.nan),
            'ahead_s': np.stack([r['ahead_s'] for r in res]), 'amp': np.stack([r['amp'] for r in res]),
            'beh': {c: np.stack([r['beh'][c] for r in res]) for c in res[0]['beh']}, 'phase': centres(nb)}


def pool_xcorr(Bh: dict, which: str = 'main', stage: str = 'raw', col: str = 'velocity') -> dict:
    """``xcorr`` across a group: per-worm maps ``r`` (W, B, n_lag) and the across-worm ``signflip`` test (on
    Fisher-z values; ``map`` is back in r)."""
    cfg = Bh['cfg']
    rs = group(Bh, which)
    lags = xcorr_lags(cfg)
    if not rs:
        e = np.full((len(Bh['x']), len(lags)), np.nan)
        return {'names': [], 'r': e[None][:0], 'map': e, 'sig': np.zeros(e.shape, bool), 'thr': np.nan, 'lags': lags}
    r = np.stack([xcorr(q, stage, col) for q in rs])
    sf = signflip(np.arctanh(np.clip(r, -0.999, 0.999)), cfg.beh.n_perm, cfg.beh.min_worms)
    return {'names': [q['worm'] for q in rs], 'r': r, 'map': np.tanh(sf['mean']), 'sig': sf['sig'], 'thr': sf['thr'],
            't': sf['t'], 'lags': lags}


def pool_encode(Bh: dict, which: str = 'main', cols=None) -> dict:
    """``encode`` across a group: each number (W, B), plus ``frac_sig`` (B,) and the across-worm ``signflip`` test
    of ``unique`` minus each worm's own shifted-behaviour mean."""
    cfg = Bh['cfg']
    rs = group(Bh, which)
    keys = ('r2_beh', 'r2_m', 'r2_both', 'unique', 'null95')
    if not rs:
        e = np.full((0, len(Bh['x'])), np.nan)
        return {'names': [], **{k: e for k in keys}, 'excess': e, 'sig': e.astype(bool), 'test': signflip(e)}
    res = [encode(r, cols) for r in rs]
    out = {k: np.stack([r[k] for r in res]) for k in keys}
    out['excess'] = out['unique'] - np.stack([_nan(np.nanmean, r['null'], axis=0) for r in res])
    out['sig'] = np.stack([r['sig'] for r in res])
    out['test'] = signflip(out['excess'], cfg.beh.n_perm, cfg.beh.min_worms)
    out['names'] = [r['worm'] for r in rs]
    return out


def pool_triggered(Bh: dict, which: str = 'main', stage: str = 'raw') -> dict:
    """``triggered`` across a group: ``mean`` (W, n_lag, B), ``n`` events per worm, and the ``signflip`` test."""
    cfg = Bh['cfg']
    rs = group(Bh, which)
    lags = trig_lags(cfg)
    if not rs:
        e = np.full((len(lags), len(Bh['x'])), np.nan)
        return {'names': [], 'mean': e[None][:0], 'map': e, 'sig': np.zeros(e.shape, bool), 'n': np.zeros(0, int),
                'lags': lags, 'thr': np.nan}
    res = [triggered(r, stage) for r in rs]
    m = np.stack([r['mean'] for r in res])
    sf = signflip(m, cfg.beh.n_perm, cfg.beh.min_worms)
    return {'names': [r['worm'] for r in rs], 'mean': m, 'map': sf['mean'], 'sig': sf['sig'], 'thr': sf['thr'],
            'n': np.array([r['n'] for r in res]), 'lags': lags}


# ----------------------------------------------------------------------------- loading
def beh_raw(worm: str, cfg: Config) -> dict:
    """Behaviour of one worm per volume, from notebook 25's QC cache: ``t`` (s from the recording start),
    ``velocity`` / ``speed`` (um/s), ``motion``, ``reversal``."""
    from ..recqc import data as RQ
    b = RQ.load(worm)
    if not b.has_behaviour or 'beh_velocity' not in b:
        raise FileNotFoundError(f'{worm}: no behaviour in the QC cache')
    out = {'t': b.t, 'velocity': b['beh_velocity'].astype(float) * 1000.0}
    out['speed'] = b['beh_speed'].astype(float) * 1000.0 if 'beh_speed' in b else np.abs(out['velocity'])
    out['motion'] = b['motion'].astype(float) if 'motion' in b else np.full(b.T, np.nan)
    out['reversal'] = b['beh_reversal'].astype(float) if 'beh_reversal' in b else np.full(b.T, np.nan)
    return out


def _to(v, tb, t, nearest: bool = False):
    """Behaviour ``v`` on times ``tb`` -> the volume times ``t`` (same clock)."""
    v = np.asarray(v, float)
    if len(tb) == len(t) and np.nanmax(np.abs(tb - t)) < 0.5 * np.nanmedian(np.diff(t)):
        return v.copy()
    i = np.clip(np.searchsorted(tb, t), 1, len(tb) - 1)
    i = np.where(np.abs(tb[i - 1] - t) <= np.abs(tb[i] - t), i - 1, i)
    out = v[i]
    out[np.abs(tb[i] - t) > np.nanmedian(np.diff(t))] = np.nan
    return out


def record(worm: str, cfg: Config, ctrl: bool = False, raw_fn=None, beh_fn=None) -> dict:
    """One worm's record (module docstring), or ``{'worm', 'why'}`` when it cannot be analysed."""
    b = cfg.beh
    raw_fn, beh_fn = raw_fn or XD.raw, beh_fn or beh_raw
    base = {'worm': worm, 'ctrl': ctrl, 'group': registry.ALL[worm].group if worm in registry.ALL else ''}
    try:
        r = raw_fn(worm, cfg, ('ap',))
    except FileNotFoundError as e:
        return {**base, 'why': str(e)[:120]}
    if r['apmap'] is None:
        return {**base, 'why': 'no A-P map (notebook 22)'}
    t0 = np.asarray(r['t'], float)
    dt = float(np.nanmedian(np.diff(t0)))
    K = np.asarray(r['K'], float)
    if ctrl:
        t = t0 - t0[0]
        keep = t >= b.ctrl_skip_s
    else:
        if not np.isfinite(r['t_enc']):
            return {**base, 'why': 'no encounter'}
        t = t0 - r['t_enc']
        K = B.lowpass(K, t, cfg)
        win = B.quiet_window(_nan(np.nanmean, K, axis=1), t, cfg, worm)
        K = B.rebase(K, t, cfg, win)['X']
        keep = (t >= b.t_from_s) & ((t <= b.t_to_s) if b.t_to_s else True)
    try:
        bh = beh_fn(worm, cfg)
    except (FileNotFoundError, KeyError) as e:
        return {**base, 'why': f'no behaviour ({str(e)[:80]})'}
    window = float(keep.sum() * dt)
    base['window_s'] = window
    if window < b.min_window_s:
        return {**base, 'why': f'window of {window:.0f} s is shorter than beh.min_window_s = {b.min_window_s:.0f} s'}
    Kw = AM.warp_columns(K, r['apmap'])
    Kb, x = coarsen(Kw, cfg)
    Kb = S.fill_gaps_cols(Kb, dt, b.max_gap_s)[keep]
    cover = np.isfinite(Kb).mean(0)
    Kb[:, cover < b.min_cover] = np.nan
    if np.isfinite(Kb).any(0).sum() < 4:
        return {**base, 'why': f'too many dropped volumes: the best A-P position has data in {100 * cover.max():.0f} % '
                               f'of the window (beh.min_cover = {100 * b.min_cover:.0f} %)'}
    tb = np.asarray(bh['t'], float)
    tr = t0 - t0[0]
    vel = _to(bh['velocity'], tb, tr)
    if b.vel_lowpass_hz:
        vel = S.lowpass(vel, dt, b.vel_lowpass_hz)
    beh = {'velocity': vel[keep], 'speed': np.abs(vel)[keep], 'reversal': _to(bh['reversal'], tb, tr, True)[keep]}
    mo = _to(bh['motion'], tb, tr)[keep]
    p95 = _nan(np.nanpercentile, mo, q=95) if np.isfinite(mo).any() else np.nan
    beh['motion'] = mo / p95 if p95 and np.isfinite(p95) and p95 > 0 else mo
    rec = {**base, 'cfg': cfg, 't': t[keep], 'dt': dt, 'x': x, 'beh': beh, 'why': '', 'Kw': Kw[keep],
           'clock': 'recording start' if ctrl else 'encounter'}
    rec = finish(rec, Kb)
    if not rec['cycles'] >= b.min_cycles:
        return {**base, 'cycles': rec['cycles'], 'period_s': rec['period_s'],
                'why': f"{rec['cycles']:.1f} slow cycles in the window, fewer than beh.min_cycles = {b.min_cycles:g}"}
    return rec


def finish(rec: dict, K) -> dict:
    """Add the stages, the phases and the whole-head clock to a record that has ``t, dt, x, beh, cfg``."""
    cfg, dt = rec['cfg'], rec['dt']
    st = stages(K, dt, cfg)
    rec['st'] = st
    rec['X'] = st['X']
    rec['g'] = st['m']
    rec['g_bp'], rec['g_ph'], rec['g_amp'] = phases(st['m'], dt, cfg)
    rec['period_s'] = period_of(rec['g_ph'], dt)
    rec['ph'], rec['bp'], rec['amp'], rec['lead_s'], rec['lock'] = {}, {}, {}, {}, {}
    for s in STAGES:
        rec['bp'][s], rec['ph'][s], rec['amp'][s] = phases(st['X'][s], dt, cfg)
        rec['lead_s'][s], rec['lock'][s] = lead_lock(rec['ph'][s], rec['g_ph'], rec['period_s'])
    rec['cycles'] = float(np.isfinite(rec['g_ph']).sum() * dt / rec['period_s']) if np.isfinite(rec['period_s']) else 0.0
    return rec


def load(cfg: Config | None = None, names=None, ctrl=None, raw_fn=None, beh_fn=None, verbose: bool = True) -> dict:
    """The bundle ``Bh``.

        recs      the records analysed (sensor worms first, then controls)        names
        x (B,)    A-P position centres, um on worm001                             cfg
        status    DataFrame, one row per candidate: group, role, window_s, cycles, used, why

    Sensor worms = the worms notebook 26 uses (``load.groups``, notebook-25 decision). Controls = the worms of
    ``beh.ctrl_groups`` that have an A-P map and are not decided "not usable"; they need no encounter.
    ``names`` / ``ctrl`` / ``raw_fn`` / ``beh_fn`` replace the selection and the readers (tests, ``synthetic``)."""
    import pandas as pd
    cfg = cfg or Config()
    flags = {}
    if names is None:
        tab = XD.table(cfg)
        names = [w for w, r in tab.iterrows() if r['used']]
        flags = {w: r['flag'] for w, r in tab.iterrows()}
        if ctrl is None and cfg.beh.ctrl_groups:
            ct = XD.table(cfg.with_(load=dict(groups=tuple(cfg.beh.ctrl_groups), worms=())))
            ctrl = [w for w, r in ct.iterrows() if r['ap_map'] and not str(r['decision']).startswith('not usable')
                    and w not in names]
    ctrl = list(ctrl or [])
    recs, rows = [], []
    for w, is_c in [(w, False) for w in names] + [(w, True) for w in ctrl]:
        r = record(w, cfg, is_c, raw_fn, beh_fn)
        r['flag'] = flags.get(w, '')
        rows.append({'worm': w, 'group': r['group'], 'role': 'control' if is_c else 'sensor',
                     'window_s': r.get('window_s', np.nan), 'cycles': r.get('cycles', np.nan),
                     'period_s': r.get('period_s', np.nan), 'used': not r['why'], 'why': r['why']})
        if r['why']:
            if verbose:
                print(f"[xworm.behavior] {w}: left out ({r['why']})")
        else:
            recs.append(r)
    x = recs[0]['x'] if recs else coarsen(np.zeros((1, AM.N_COL)), cfg)[1]
    return {'recs': recs, 'names': [r['worm'] for r in recs], 'x': x, 'cfg': cfg,
            'status': pd.DataFrame(rows).set_index('worm') if rows else pd.DataFrame()}


def rec_of(Bh: dict, worm: str) -> dict:
    for r in Bh['recs']:
        if r['worm'] == worm:
            return r
    raise KeyError(f"{worm} is not in the bundle; it holds {Bh['names']}")


def summary(Bh: dict):
    """One row per worm: window, cycles, how much of the signal is common, and whether behaviour follows the
    whole-head cycle (p of the time-shift test)."""
    import pandas as pd
    rows = []
    for r in Bh['recs']:
        row = {'worm': r['worm'], 'role': 'control' if r['ctrl'] else 'sensor', 'window_s': r['window_s'],
               'period_s': r['period_s'], 'cycles': r['cycles'],
               'common_share': float(np.nanmedian(r['st']['share0'])),
               'common_share_delays': float(np.nanmedian(r['st']['share1'])),
               'common_r2_heldout': float(np.nanmedian(r['st']['r2_lag'])),
               'reversal_starts': len(reversal_starts(r))}
        for c in Bh['cfg'].beh.cols:
            tu = tuning(r, 'raw', c, 'one')
            row[f'{c}_amp'] = float(tu['amp'][0])
            row[f'{c}_p'] = float(tu['p'][0])
        rows.append(row)
    return pd.DataFrame(rows).set_index('worm') if rows else pd.DataFrame()


# ----------------------------------------------------------------------------- made-up worms with a known answer
REF = {'1': 40.0, '2': 400.0}


def _slow(rng, T: int, dt: float, band_s=(60.0, 150.0)) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(2, [1.0 / band_s[1], 1.0 / band_s[0]], btype='band', fs=1.0 / dt, output='sos')
    y = sosfiltfilt(sos, rng.normal(size=T + 400))[200:-200]
    return y / y.std()


def synthetic(n: int = 6, seed: int = 0, T: int = 1500, dt: float = 0.5, enc: float = 60.0, local=(100, 118),
              max_delay_s: float = 10.0, noise: float = 0.03, own_noise: float = 0.05) -> tuple:
    """Made-up worms: ``(names, raw_fn, beh_fn, truth)`` for ``load(cfg, names=names, ctrl=[], raw_fn=, beh_fn=)``.

    Every position carries ONE slow time course m(t), with a delay that grows from the middle of the head to both
    ends (up to ``max_delay_s``). The velocity follows m (it is fastest forward while m rises). In columns
    ``local`` a second, independent slow signal is added, and the motion energy follows THAT signal. Every place
    also has slow noise of its own (``own_noise``).
    Known answer: the velocity is tuned to the phase everywhere in 'raw', still in 'zero' (a delay leaves a
    residual that is locked to the cycle), and nowhere in 'lag'. The motion energy stays tuned in the ``local``
    columns in every stage."""
    from ..apalign.mapping import ApMap
    names = [f's{i + 1:02d}' for i in range(n)]
    store = {}
    cols = np.arange(AM.N_COL)
    delay = max_delay_s * np.abs(cols - 83) / 83.0
    beta = 0.25 + 0.15 * np.exp(-0.5 * ((cols - 100) / 30.0) ** 2)
    for i, w in enumerate(names):
        rng = np.random.default_rng(seed + 17 * i)
        t = dt * np.arange(T)
        post = 1.0 / (1.0 + np.exp(-(t - enc)))
        m = _slow(rng, T, dt)
        loc = _slow(rng, T, dt)
        K = np.empty((T, AM.N_COL))
        for c in cols:
            K[:, c] = beta[c] * np.interp(t - delay[c], t, m)
        K[:, local[0]:local[1]] += 0.2 * loc[:, None]
        own = np.repeat(np.column_stack([_slow(rng, T, dt, (30.0, 200.0)) for _ in range(AM.N_COL // 6 + 1)]), 6,
                        axis=1)[:, :AM.N_COL]                      # slow noise of each place (movement, focus)
        K = (0.6 + K + own_noise * own) * post[:, None] + rng.normal(0, noise, K.shape)
        K[:, :8] = np.nan
        dm = np.gradient(m, dt)
        vel = 30.0 * dm / dm.std() + rng.normal(0, 8.0, T)
        mot = np.clip(0.5 + 0.25 * np.interp(t - 3.0, t, loc) + rng.normal(0, 0.1, T), 0, None)
        store[w] = ({'worm': w, 't': t, 't_enc': enc, 'K': K, 'apmap': ApMap.identity(REF, w), 'img': None,
                     'sec': None, 'ringmap': None, 'r0': None},
                    {'t': t, 'velocity': vel, 'speed': np.abs(vel), 'motion': mot,
                     'reversal': (vel < -25).astype(float)})
    truth = {'local_um': tuple(float(v) for v in AM.col_um()[[local[0], local[1] - 1]]), 'max_delay_s': max_delay_s}
    return names, (lambda w, cfg, what: dict(store[w][0])), (lambda w, cfg: dict(store[w][1])), truth
