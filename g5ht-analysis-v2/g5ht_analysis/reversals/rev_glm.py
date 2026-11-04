"""P(reverse) from the signal with a plain per-worm logistic GLM: level vs spatiotemporal kymograph
(used by ``notebooks/07_reversal_glm.ipynb``; driver ``run_rev_glm``).

Reversal labels: a frame is reversing when the per-volume velocity is below -V_NEG (anything negative beyond the
measurement noise), reversal frames closer than MERGE_S are stitched into one bout, and bouts shorter than MIN_DUR_S
are dropped. Forward is defined the same way on +v; everything else is pause (``common.events.merged_reverse`` /
``merged_states3``; this module keeps the historical names).

Models per worm (logistic regression, L2, C chosen by blocked CV on held-out log-loss):
    level     the A-P mean m0 at the lags of the window
    kymo      every coarse bin at those lags (the spatiotemporal data, 23 x n_lags features)
Windows: 'causal' = the signal 0 ... 60 s before the frame; 'around' = the signal 30 s before to 30 s after.
Reported per worm: AUC and McFadden pseudo-R2 in-sample and cross-validated (5 contiguous blocks, 60 s gaps),
the CV predicted P(reverse) series, and reliability (calibration) curves.

Why a clear triggered average can go with weak predictability is quantified in ``drop_vs_reversal``: of the signal
drops, how many are followed by a reversal (precision) and of the reversals, how many are preceded by a drop (recall).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ..common import events as ev
from ..common.events import MERGE_S, MIN_DUR_S, V_NEG  # noqa: F401  (re-exported constants)
from ..common.io import load_npz, save_npz
from ..common.paths import cache_dir
from ..common.signals import fill_short_gaps as _fill_short_gaps, runs as _runs, savgol as _savgol
from ..common.stats import auc, folds as _folds, logistic_fit as _fit, pseudo_r2 as _pseudo_r2  # noqa: F401
from ..spatial import space_info as si
from ..spatial import spatiotemporal as st

CACHE_DIR = cache_dir('rev_glm', create=False)
WINDOWS = {'causal': np.arange(0.0, 60.1, 4.0), 'around': np.arange(-28.0, 30.1, 4.0)}
CS = np.logspace(-4, 1, 6)
MODELS = ('level', 'kymo')                 # ('modes' = m0 + 3 deviation modes is available in designs() but not compared)


# ----------------------------------------------------------------------------- labels
def stitched_mask(cond: np.ndarray, dt: float, merge_s: float = MERGE_S, min_dur_s: float = MIN_DUR_S) -> np.ndarray:
    """Fill gaps shorter than ``merge_s`` between True runs, then drop runs shorter than ``min_dur_s``."""
    return ev.stitched_mask(cond, dt, merge_s, min_dur_s)


def label_reverse(v: np.ndarray, dt: float, v_neg: float = V_NEG, merge_s: float = MERGE_S, min_dur_s: float = MIN_DUR_S) -> np.ndarray:
    """1 while reversing (stitched), 0 otherwise, NaN where the velocity is missing."""
    return ev.merged_reverse(v, dt, v_neg, merge_s, min_dur_s)


def label_states3(v: np.ndarray, dt: float, v_neg: float = V_NEG, merge_s: float = MERGE_S, min_dur_s: float = MIN_DUR_S) -> np.ndarray:
    """-1 reverse (stitched), +1 forward (stitched on +v, where not reversing), 0 otherwise."""
    return ev.merged_states3(v, dt, v_neg, merge_s, min_dur_s)


def bout_table(rev: np.ndarray, dt: float) -> pd.DataFrame:
    return ev.bout_table(rev, dt)


def bout_summary_table(preps: dict, revs: dict = None) -> pd.DataFrame:
    """Per worm: number of reversal bouts, median bout duration and the fraction of time reversing (the stitched
    labels; was an inline cell of the reversal notebook)."""
    rows = []
    for n, P in preps.items():
        rev = revs[n] if revs is not None else label_reverse(P['T']['velocity'].to_numpy(float), P['dt'])
        B = bout_table(rev, P['dt'])
        rows.append({'worm': n, 'reversal bouts': len(B), 'median bout (s)': round(B.duration_s.median(), 1),
                     'time reversing': round(float(np.nanmean(rev)), 2)})
    return pd.DataFrame(rows).set_index('worm')


# ----------------------------------------------------------------------------- why weak: drops vs reversals
def drop_vs_reversal(m0: np.ndarray, rev: np.ndarray, dt: float, drop_thr: float = -0.05, horizon_s: float = 10.0) -> dict:
    """Signal 'drops' = onsets of runs where dm0/dt < drop_thr (pooled SD / s, 5 s Savitzky-Golay). Precision = the
    fraction of drops followed by a reversal onset within ``horizon_s``; recall = the fraction of reversal onsets
    preceded by a drop within ``horizon_s``; plus the chance rate (a reversal onset within horizon_s of a random
    frame) and the counts."""
    dm = _savgol(_fill_short_gaps(m0, int(round(si.MAX_GAP_S / dt))), int(round(5.0 / dt)), dt, deriv=1)
    drops = np.array([a for a, b in _runs(np.isfinite(dm) & (dm < drop_thr))])
    ons = np.array([a for a, b in _runs(rev == 1)])
    h = int(round(horizon_s / dt))
    T = len(m0)
    prec = np.mean([np.any((ons > d) & (ons <= d + h)) for d in drops]) if drops.size else np.nan
    rec = np.mean([np.any((drops >= o - h) & (drops < o)) for o in ons]) if ons.size else np.nan
    y = np.zeros(T, bool)
    for o in ons:
        y[max(0, o - h):o] = True
    return dict(n_drops=int(drops.size), n_reversals=int(ons.size), precision=prec, recall=rec, chance=float(y.mean()),
                drop_thr=drop_thr, horizon_s=horizon_s, dm0=dm)


def drops_table(out: dict) -> pd.DataFrame:
    """The ``drop_vs_reversal`` numbers of every fitted worm (without the dm0 trace)."""
    return pd.DataFrame([{'worm': n, **{k: v for k, v in d['drops'].items() if k != 'dm0'}} for n, d in out.items()]).set_index('worm').round(2)


# ----------------------------------------------------------------------------- GLM
def designs(P: dict, sep: dict, window: str) -> dict:
    dt = P['dt']
    lags = WINDOWS[window]
    W = si.prep_worm(P, sep)
    c = si._nan_proj(W['R'], W['V0'])[:, :3]
    return {'level': si.lag_matrix(W['m0'], dt, lags),
            'kymo': si.lag_matrix(W['K'], dt, lags),
            'modes': np.column_stack([si.lag_matrix(W['m0'], dt, lags), si.lag_matrix(c, dt, lags)])}


def fit_worm(P: dict, sep: dict, y: np.ndarray, window: str, models=MODELS, Cs=CS) -> tuple:
    """Per model: in-sample AUC / pseudo-R2 at the CV-chosen C, cross-validated AUC / pseudo-R2, the CV prediction."""
    dt, T = P['dt'], len(y)
    D = designs(P, sep, window)
    ok_all = np.isfinite(y)
    for X in D.values():
        ok_all &= np.isfinite(X).all(1)
    fl = _folds(T, dt)
    rows, preds = [], {}
    for m in models:
        X = D[m]
        cv = np.full((len(Cs), T), np.nan)
        for train, blk in fl:
            tr = train & ok_all
            te = blk[ok_all[blk]]
            if te.size == 0 or tr.sum() < 60 or len(np.unique(y[tr])) < 2:
                continue
            for i, C in enumerate(Cs):
                cv[i, te] = _fit(X[tr], y[tr], C)(X[te])
        prior = float(np.nanmean(y[ok_all]))
        ll = [(-np.nanmean(np.where(y == 1, np.log(np.clip(cv[i], 1e-6, 1)), np.log(np.clip(1 - cv[i], 1e-6, 1)))[ok_all & np.isfinite(cv[i])])) if np.isfinite(cv[i]).any() else np.inf for i in range(len(Cs))]
        ic = int(np.argmin(ll))
        p_in = _fit(X[ok_all], y[ok_all], Cs[ic])(X[ok_all]) if ok_all.sum() > 60 else np.full(ok_all.sum(), np.nan)
        pin = np.full(T, np.nan); pin[ok_all] = p_in
        rows.append({'model': m, 'window': window, 'C': Cs[ic], 'n_features': X.shape[1], 'n_frames': int(ok_all.sum()), 'prior': prior,
                     'auc_in': auc(y, pin), 'r2_in': _pseudo_r2(y, pin, prior), 'auc_cv': auc(y, cv[ic]), 'r2_cv': _pseudo_r2(y, cv[ic], prior)})
        preds[m] = dict(cv=cv[ic].astype(np.float32), insample=pin.astype(np.float32))
    return rows, preds


def run_all(preps: dict, seps: dict, windows=('causal', 'around'), log=print) -> dict:
    out = {}
    for n in st.fit_names(preps):
        P, sep = preps[n], seps[n]
        v = P['T']['velocity'].to_numpy(float)
        rev = label_reverse(v, P['dt'])
        res = dict(rev=rev, states3=label_states3(v, P['dt']), rows=[], preds={}, t=P['T']['t'].to_numpy(float), velocity=v,
                   m0=si.prep_worm(P, sep)['m0'], drops=drop_vs_reversal(si.prep_worm(P, sep)['m0'], rev, P['dt']))
        for w in windows:
            rows, preds = fit_worm(P, sep, rev, w)
            for r in rows:
                r.update(worm=n, group=P['group'])
            res['rows'] += rows
            res['preds'][w] = preds
        out[n] = res
        h = pd.DataFrame(res['rows'])
        log(f"  [{n}] reversal frames {np.nanmean(rev):.2f}, bouts {len(bout_table(rev, P['dt']))}; causal CV AUC: " +
            ', '.join(f"{r.model} {r.auc_cv:.2f}" for r in h[h.window == 'causal'].itertuples()))
    return out


def table(out: dict) -> pd.DataFrame:
    return pd.DataFrame([r for d in out.values() for r in d['rows']])


def auc_difference_table(tab: pd.DataFrame, windows=None) -> pd.DataFrame:
    """Cross-validated AUC of the kymograph model minus the level model per window, over the sensor worms: the mean
    difference and how many sensor worms are positive (was an inline cell of the reversal notebook)."""
    windows = windows or list(WINDOWS)
    d = tab[tab.model == 'kymo'].set_index(['window', 'worm']).auc_cv - tab[tab.model == 'level'].set_index(['window', 'worm']).auc_cv
    groups = tab.drop_duplicates('worm').set_index('worm').group
    rows = []
    for w in windows:
        dd = d.loc[w][[n for n in d.loc[w].index if groups.get(n) == 'g5ht']]
        rows.append({'window': w, 'kymo − level (mean CV AUC)': round(float(dd.mean()), 3),
                     'sensor worms > 0': int((dd > 0).sum()), 'sensor worms': int(dd.notna().sum())})
    return pd.DataFrame(rows).set_index('window')


def save(out: dict, cache_dir_: str = None):
    cache_dir_ = cache_dir_ or cache_dir('rev_glm')
    os.makedirs(cache_dir_, exist_ok=True)
    for n, d in out.items():
        save_npz(dict(d, rows=pd.DataFrame(d['rows'])), os.path.join(cache_dir_, f'{n}.npz'))


def load(names, cache_dir_: str = None) -> dict:
    cache_dir_ = cache_dir_ or cache_dir('rev_glm')
    out = {}
    for n in names:
        f = os.path.join(cache_dir_, f'{n}.npz')
        if os.path.exists(f):
            d = load_npz(f)
            d['rows'] = d['rows'].to_dict('records')
            out[n] = d
    return out
