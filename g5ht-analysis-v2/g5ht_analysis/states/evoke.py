"""Behaviour states and bending against the global signal S (volume clock).

Plain words
    by_state            is S (or dS/dt) higher or lower while the worm is in a state than on average? The null
                        shifts the state labels in time (circularly, >= evoke.min_shift_s), which keeps how long
                        states last but breaks their timing relative to the signal.
    triggered_signal    BEHAVIOUR-triggered signal: S around every onset of a state (baseline before the onset
                        subtracted), averaged; grey band = the same number of random times. "What does the signal
                        do after the worm starts this behaviour?"
    signal_triggered    SIGNAL-triggered behaviour: the probability of each state around the start of every rise /
                        fall of S (global1d detector). "Which behaviours come before a rise, which after?"
    lags                r(tau) of S with each occupancy / bending trace: who leads.
    regress             cross-validated ridge regression of dS/dt on groups of behaviour variables: how much each
                        group explains, and how much it adds beyond the others (unique R^2).
"""
from __future__ import annotations

import dataclasses
import os
import warnings

import numpy as np
import pandas as pd

from ..common.stats import folds, shift_idx
from ..kinematics import movement as MV, relate as R
from . import data as SD, model as MD

METRICS = ('p_all', 'p_move', 'p_speed', 'p_head', 'p_nose', 'p_headbend', 'nose_freq', 'head_freq', 'nose_amp',
           'head_amp', 'deep')
METRIC_LABELS = {'p_all': 'P(move_all)', 'p_move': 'P(move)', 'p_speed': 'P(speed)', 'p_head': 'P(move_head)',
                 'p_nose': 'P(move_nose)', 'p_headbend': 'P(bend_head)', 'nose_freq': 'nose bending freq. (Hz)',
                 'head_freq': 'head bending freq. (Hz)', 'nose_amp': 'nose bending amp. (deg)',
                 'head_amp': 'head bending amp. (deg)', 'deep': 'deep bend'}


def rcfg(d, baseline: bool = True):
    e = d.cfg.evoke
    return dataclasses.replace(d.cfg.relate, trig_pre_s=e.trig_pre_s, trig_post_s=e.trig_post_s,
                               baseline_s=e.baseline_s if baseline else 0.0, n_null=e.n_null, n_shift=e.n_shift,
                               min_shift_s=e.min_shift_s)


def occ_cols(d, m: str) -> list:
    return [f'{m}_p{k}' for k in range(d.extra['models'][m].k)]


def label(d, col: str) -> str:
    """'loco 2: forward' for a state column, the metric label otherwise."""
    for m, M in d.extra.get('models', {}).items():
        if col.startswith(f'{m}_p') and col[len(m) + 2:].isdigit():
            k = int(col[len(m) + 2:])
            return f'{m} {k}: {M.names[k]}'
    return METRIC_LABELS.get(col, col)


# ----------------------------------------------------------------------------- S by state
def by_state(d, m: str, cols=('S', 'dS'), seed: int = 0) -> pd.DataFrame:
    """Per state: fraction of time, bouts, and for each signal column the occupancy-weighted mean minus the overall
    mean, with a circular-shift p-value (two-sided)."""
    e = d.cfg.evoke
    M = d.extra['models'][m]
    O = d.D[occ_cols(d, m)].to_numpy(float)
    ok = np.isfinite(O).all(1)
    rng = np.random.default_rng(seed)
    shifts = shift_idx(len(O), d.dt, e.n_shift, rng, e.min_shift_s)
    st = d.extra['st'][f'{m}_state']
    w20 = SD.window20(d)
    b = MD.bouts(np.where(w20, st, -1), d.extra['st']['t'])
    rows = []
    for k in range(M.k):
        row = dict(model=m, state=k, name=M.names[k], frac_time=float(np.nanmean(O[:, k])),
                   n_bouts=int((b.state == k).sum()),
                   median_bout_s=float(b.dur_s[b.state == k].median()) if (b.state == k).any() else np.nan,
                   n_onsets=len(SD.rows_at(d, MD.onsets(st, d.extra['st']['t'], k, d.cfg.model))))
        for c in cols:
            y = d.D[c].to_numpy(float)
            g = np.isfinite(y)

            def stat(o):
                u = g & np.isfinite(o)                             # shifted labels carry their own gaps
                w = o[u]
                return (w * y[u]).sum() / w.sum() - y[u].mean() if w.sum() > 0 else np.nan

            s0 = stat(O[:, k])
            null = np.array([stat(np.roll(O[:, k], s)) for s in shifts])
            row[f'{c}_diff'] = s0
            row[f'{c}_p'] = float((1 + (np.abs(null) >= abs(s0)).sum()) / (1 + len(null))) if np.isfinite(s0) else np.nan
            row[f'{c}_null95'] = float(np.nanpercentile(np.abs(null), 95))
        rows.append(row)
    return pd.DataFrame(rows).set_index('state')


# ----------------------------------------------------------------------------- triggers
def state_onsets(d, m: str) -> dict:
    """{state: rows of d.D} of the onsets of each state (model.min_bout_s, model.min_pre_s; 20 Hz timing)."""
    st, t = d.extra['st'][f'{m}_state'], d.extra['st']['t']
    return {k: SD.rows_at(d, MD.onsets(st, t, k, d.cfg.model)) for k in range(d.extra['models'][m].k)}


def transition_onsets(d, m: str, a: int, b: int) -> np.ndarray:
    """Rows of the switches from state a to state b (bout of b >= model.min_bout_s, directly preceded by a)."""
    st, t = d.extra['st'][f'{m}_state'], d.extra['st']['t']
    B = MD.bouts(st, t, min_s=d.cfg.model.min_bout_s)
    return SD.rows_at(d, B.query('state == @b and prev == @a').t0.to_numpy(float))


def metric_onsets(d, col: str) -> np.ndarray:
    """Onsets of bouts of a 0-1 amount (P above move.p_thr for move.min_bout_s, as in notebook 16); for 'deep', the
    starts of the deep bends."""
    if col == 'deep':
        return SD.rows_at(d, d.extra['bends']['deep_bends'].t0.to_numpy(float))
    return MV.transitions(d.D[col].to_numpy(float), d.dt, d.cfg.move.p_thr, d.cfg.move.min_bout_s)['onset']


def triggered_signal(d, onsets: dict, col: str = 'S') -> dict:
    """{key: relate.triggered dict} of D[col] around each set of onset rows (baseline-subtracted)."""
    rc = rcfg(d)
    return {k: R.triggered(d.D, d.dt, ix, rc, col) for k, ix in onsets.items()}


def response(tr: dict, post_s=(0.0, 20.0)) -> dict:
    """Mean of a triggered average over post_s, the same for the null band, and whether it is outside the band."""
    w = (tr['t'] >= post_s[0]) & (tr['t'] <= post_s[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        m, lo, hi = np.nanmean(tr['mean'][w]), np.nanmean(tr['null_lo'][w]), np.nanmean(tr['null_hi'][w])
    return dict(resp=float(m), null_lo=float(lo), null_hi=float(hi), outside=bool(m < lo or m > hi), n=tr['n'])


def signal_events(d):
    """(detection, kept rise / fall table) of S from the global1d detector."""
    from ..global1d import excursions as X
    det, ev = X.run(d)
    return det, X.kept(ev, d.cfg.metrics)


def signal_triggered(d, ev: pd.DataFrame, cols: list, kind: str = 'rise') -> dict:
    """{col: relate.triggered dict} of each behaviour column around the START of every rise / fall of S (no
    baseline subtraction: the y axis is the probability / amount itself)."""
    rc = rcfg(d, baseline=False)
    ix = SD.rows_at(d, ev.loc[ev.kind == kind, 't0'].to_numpy(float))
    return {c: R.triggered(d.D, d.dt, ix, rc, c) for c in cols if c in d.D}


def lags(d, cols: list, x: str = 'S') -> tuple:
    """(summary table, {col: r(tau) table}); tau > 0 = the behaviour follows the signal."""
    rc = rcfg(d)
    tabs = {c: R.lagged(d.D, d.dt, rc, x=x, y=c) for c in cols
            if c in d.D and np.isfinite(d.D[c]).sum() > 50 and np.nanstd(d.D[c]) > 0}
    tabs = {c: T for c, T in tabs.items() if np.isfinite(T.r).any()}
    S = R.lag_summary(list(tabs.values()))
    if len(S):
        S['label'] = [label(d, c) for c in S.y]
    return S, tabs


# ----------------------------------------------------------------------------- regression
def default_groups(d) -> dict:
    g = {'velocity + speed': [c for c in ('vel_lp', 'speed_lp') if c in d.D],
         'movement amounts (P)': [c for c in ('p_move', 'p_speed', 'p_head') if c in d.D],
         'nose / head bending': [c for c in ('p_nose', 'nose_freq', 'nose_amp', 'head_freq', 'head_amp') if c in d.D]}
    for m in d.extra.get('models', {}):
        g[f'{m} states'] = occ_cols(d, m)[1:]                         # drop one: occupancies sum to 1
    return {k: v for k, v in g.items() if v}


def _ridge_r2(X, y, d, lam=1.0):
    pred = np.full(len(y), np.nan)
    for tr, te in folds(len(y), d.dt):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ym = y[tr].mean()
        w = np.linalg.solve(A.T @ A + lam * len(A) * 1e-3 * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        pred[te] = B @ w + ym
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def regress(d, groups: dict | None = None, target: str = 'dS', exclude=('joint states',)) -> pd.DataFrame:
    """Cross-validated R^2 (contiguous blocks) of ``target`` from: each group alone, all groups, and all but each
    group (unique = all - all-but). Rows with a missing value in any predictor are dropped."""
    groups = groups or default_groups(d)
    groups = {k: v for k, v in groups.items() if k not in exclude}
    allc = [c for v in groups.values() for c in v]
    Z = d.D[allc + [target]].to_numpy(float)
    ok = np.isfinite(Z).all(1)
    Z, y = Z[ok, :-1], Z[ok, -1]
    idx = {c: i for i, c in enumerate(allc)}
    full = _ridge_r2(Z, y, d)
    rows = []
    for g, cs in groups.items():
        own = [idx[c] for c in cs]
        rest = [i for i in range(len(allc)) if i not in own]
        rows.append(dict(group=g, n_predictors=len(cs), r2_alone=_ridge_r2(Z[:, own], y, d),
                         r2_unique=full - _ridge_r2(Z[:, rest], y, d) if rest else full))
    out = pd.DataFrame(rows).set_index('group')
    out.attrs.update(r2_all=full, target=target, n=int(ok.sum()))
    return out


# ----------------------------------------------------------------------------- per-worm summary (Slurm `summary`)
def summary(d) -> pd.DataFrame:
    """One row per state (every model) and per movement / bending metric: how it relates to S."""
    from ..common.registry import ALL
    e = d.cfg.evoke
    rows = []
    base = dict(worm=d.name, group=ALL[d.name].group)
    for m in d.extra['models']:
        T = by_state(d, m)
        tr = triggered_signal(d, state_onsets(d, m))
        for k, r in T.iterrows():
            rr = response(tr[k], e.post_s) if tr[k]['n'] >= e.min_events else dict(resp=np.nan, outside=False, n=tr[k]['n'])
            rows.append(dict(base, kind='state', model=m, key=f'{m}_p{k}', name=r['name'], frac_time=r.frac_time,
                             n_onsets=rr['n'], S_diff=r.S_diff, S_p=r.S_p, dS_diff=r.dS_diff, dS_p=r.dS_p,
                             resp=rr['resp'], resp_outside_null=rr['outside']))
    cols = [c for c in METRICS if c in d.D and np.nanstd(d.D[c]) > 0]
    L, _ = lags(d, cols)
    C = R.corr_table(d.D, d.dt, rcfg(d), cols=cols)
    for c in cols:
        l = L[L.y == c].iloc[0] if len(L) and (L.y == c).any() else None
        on = metric_onsets(d, c)
        rr = (response(R.triggered(d.D, d.dt, on, rcfg(d), 'S'), e.post_s) if len(on) >= e.min_events
              else dict(resp=np.nan, outside=False, n=len(on)))
        rows.append(dict(base, kind='metric', model='', key=c, name=METRIC_LABELS[c],
                         frac_time=float(np.nanmean(d.D[c])), n_onsets=rr['n'],
                         r_S=C.pearson.get(c, np.nan), r_S_p=C.p_shift.get(c, np.nan),
                         best_lag_s=l.best_lag_s if l is not None else np.nan,
                         r_best=l.r_best if l is not None else np.nan,
                         lag_significant=bool(l.significant) if l is not None else False,
                         resp=rr['resp'], resp_outside_null=rr['outside']))
    return pd.DataFrame(rows)


def summary_path(name: str) -> str:
    return os.path.join(MD.cdir('summary'), f'{name}.csv')


def save_summary(name: str, cfg) -> str:
    d = SD.load(cfg.with_(load=dict(worm=name)))
    T = summary(d)
    f = summary_path(name)
    T.to_csv(f, index=False)
    print(f'[states] {name}: {len(T)} summary rows -> {f}')
    return f


def load_summaries() -> pd.DataFrame:
    import glob
    fs = sorted(glob.glob(os.path.join(MD.cdir('summary'), '*.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
