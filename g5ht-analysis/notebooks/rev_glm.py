"""P(reverse) from the signal with a plain per-worm logistic GLM: level vs spatiotemporal kymograph
(used by ``reversal_glm_20261027.ipynb``).

Reversal labels: a frame is reversing when the per-volume velocity is below −V_NEG (anything negative beyond the
measurement noise), reversal frames closer than MERGE_S are stitched into one bout, and bouts shorter than MIN_DUR_S
are dropped. Forward is defined the same way on +v; everything else is pause.

Models per worm (logistic regression, L2, C chosen by blocked CV on held-out log-loss):
    level     the A-P mean m0 at the lags of the window
    kymo      every coarse bin at those lags (the spatiotemporal data, 23 × n_lags features)
Windows: 'causal' = the signal 0 … 60 s before the frame; 'around' = the signal 30 s before to 30 s after.
Reported per worm: AUC and McFadden pseudo-R² in-sample and cross-validated (5 contiguous blocks, 60 s gaps),
the CV predicted P(reverse) series, and reliability (calibration) curves.

Why a clear triggered average can go with weak predictability is quantified in ``drop_vs_reversal``: of the signal
drops, how many are followed by a reversal (precision) and of the reversals, how many are preceded by a drop (recall).
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import space_info as si  # noqa: E402
import spatiotemporal as st  # noqa: E402
from signal_behavior import _fill_short_gaps, _savgol  # noqa: E402

CACHE_DIR = os.path.join(HERE, 'rev_glm_cache')
V_NEG = 0.002          # mm/s: 'negative' beyond the frame-to-frame noise (≈ 0.0015 mm/s)
MERGE_S = 5.0          # reversal frames closer than this are one bout
MIN_DUR_S = 1.0        # bouts shorter than this are dropped
WINDOWS = {'causal': np.arange(0.0, 60.1, 4.0), 'around': np.arange(-28.0, 30.1, 4.0)}
CS = np.logspace(-4, 1, 6)
MODELS = ('level', 'kymo')                 # ('modes' = m0 + 3 deviation modes is available in designs() but not compared)


# ----------------------------------------------------------------------------- labels
def _runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def stitched_mask(cond: np.ndarray, dt: float, merge_s: float = MERGE_S, min_dur_s: float = MIN_DUR_S) -> np.ndarray:
    """Fill gaps shorter than ``merge_s`` between True runs, then drop runs shorter than ``min_dur_s``."""
    m = cond.copy()
    runs = _runs(m)
    for (a0, b0), (a1, b1) in zip(runs[:-1], runs[1:]):
        if (a1 - b0) * dt < merge_s:
            m[b0:a1] = True
    for a, b in _runs(m):
        if (b - a) * dt < min_dur_s:
            m[a:b] = False
    return m


def label_reverse(v: np.ndarray, dt: float, v_neg: float = V_NEG, merge_s: float = MERGE_S, min_dur_s: float = MIN_DUR_S) -> np.ndarray:
    """1 while reversing (stitched), 0 otherwise, NaN where the velocity is missing."""
    v = np.asarray(v, float)
    rev = stitched_mask(np.isfinite(v) & (v < -v_neg), dt, merge_s, min_dur_s)
    out = rev.astype(float)
    out[~np.isfinite(v)] = np.nan
    return out


def label_states3(v: np.ndarray, dt: float, v_neg: float = V_NEG, merge_s: float = MERGE_S, min_dur_s: float = MIN_DUR_S) -> np.ndarray:
    """−1 reverse (stitched), +1 forward (stitched on +v, where not reversing), 0 otherwise."""
    rev = label_reverse(v, dt, v_neg, merge_s, min_dur_s) == 1
    fwd = stitched_mask(np.isfinite(v) & (v > v_neg) & ~rev, dt, merge_s, min_dur_s) & ~rev
    s = np.where(rev, -1.0, np.where(fwd, 1.0, 0.0))
    s[~np.isfinite(v)] = np.nan
    return s


def bout_table(rev: np.ndarray, dt: float) -> pd.DataFrame:
    rows = [{'onset': a, 'offset': b, 't_on': a * dt, 'duration_s': (b - a) * dt} for a, b in _runs(rev == 1)]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- why weak: drops vs reversals
def drop_vs_reversal(m0: np.ndarray, rev: np.ndarray, dt: float, drop_thr: float = -0.05, horizon_s: float = 10.0) -> dict:
    """Signal 'drops' = onsets of runs where dm0/dt < drop_thr (pooled SD / s, 5 s Savitzky–Golay). Precision = the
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


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(y) & np.isfinite(p)
    return roc_auc_score(y[ok], p[ok]) if ok.sum() > 20 and len(np.unique(y[ok])) == 2 else np.nan


# ----------------------------------------------------------------------------- GLM
def designs(P: dict, sep: dict, window: str) -> dict:
    dt = P['dt']
    lags = WINDOWS[window]
    W = si.prep_worm(P, sep)
    c = si._nan_proj(W['R'], W['V0'])[:, :3]
    return {'level': si.lag_matrix(W['m0'], dt, lags),
            'kymo': si.lag_matrix(W['K'], dt, lags),
            'modes': np.column_stack([si.lag_matrix(W['m0'], dt, lags), si.lag_matrix(c, dt, lags)])}


def _fit(Xtr, ytr, C):
    from sklearn.linear_model import LogisticRegression
    m, s = Xtr.mean(0), Xtr.std(0)
    s[s == 0] = 1.0
    clf = LogisticRegression(C=C, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        clf.fit((Xtr - m) / s, ytr)
    return lambda X: clf.predict_proba((X - m) / s)[:, 1]


def _pseudo_r2(y, p, prior):
    ok = np.isfinite(y) & np.isfinite(p)
    p = np.clip(p[ok], 1e-6, 1 - 1e-6); y = y[ok]
    ll = np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll0 = prior * np.log(prior) + (1 - prior) * np.log(1 - prior)
    return 1 - ll / ll0


def fit_worm(P: dict, sep: dict, y: np.ndarray, window: str, models=MODELS, Cs=CS) -> tuple:
    """Per model: in-sample AUC / pseudo-R² at the CV-chosen C, cross-validated AUC / pseudo-R², the CV prediction."""
    dt, T = P['dt'], len(y)
    D = designs(P, sep, window)
    ok_all = np.isfinite(y)
    for X in D.values():
        ok_all &= np.isfinite(X).all(1)
    fl = si.folds(T, dt)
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


def save(out: dict, cache_dir: str = CACHE_DIR):
    os.makedirs(cache_dir, exist_ok=True)
    for n, d in out.items():
        st.save_npz(dict(d, rows=pd.DataFrame(d['rows'])), os.path.join(cache_dir, f'{n}.npz'))


def load(names, cache_dir: str = CACHE_DIR) -> dict:
    out = {}
    for n in names:
        f = os.path.join(cache_dir, f'{n}.npz')
        if os.path.exists(f):
            d = st.load_npz(f)
            d['rows'] = d['rows'].to_dict('records')
            out[n] = d
    return out


# ----------------------------------------------------------------------------- figures
def fig_labels(preps: dict, out: dict, names=('worm001', 'worm002', 'worm010'), figsize=(15, 8)):
    """Velocity with three labellings: the original frame-wise labels, the sustained-entry labels, and the new
    'anything negative, stitched' reversals (plus forward / pause from the same rule)."""
    import matplotlib.pyplot as plt
    SC = {1: '#2c7bb6', 0: '#bdbdbd', -1: '#d7191c'}
    names = [n for n in names if n in out]
    fig, ax = plt.subplots(len(names), 1, figsize=figsize, squeeze=False)
    for a, n in zip(ax[:, 0], names):
        P = preps[n]; T = P['T']; t = T['t'].to_numpy(); v = T['velocity'].to_numpy(float)
        vmax = np.nanpercentile(np.abs(v), 99)
        rows = ((T['state'].to_numpy(float), 1.35, 1.15, 'original (frame-wise, |v| ≤ 0.01 = pause)'),
                (T['state2'].to_numpy(float), 1.12, 0.92, 'sustained entry, persistent'),
                (out[n]['states3'], -0.92, -1.12, f'new: v < −{V_NEG:g} = reverse, gaps < {MERGE_S:g} s stitched'))
        for s_, y0, y1, lab in rows:
            for k, c in SC.items():
                for i0, i1 in _runs(np.where(np.isfinite(s_), s_, 99) == k):
                    a.fill_between([t[i0], t[min(i1, len(t) - 1)]], y0 * vmax, y1 * vmax, color=c, lw=0)
            a.text(t[0], 0.5 * (y0 + y1) * vmax, ' ' + lab, fontsize=7, va='center')
        a.plot(t, v, c='k', lw=0.6); a.axhline(0, c='k', lw=0.4); a.axhline(-V_NEG, c='r', lw=0.4, ls=':')
        a.set_ylim(-1.2 * vmax, 1.45 * vmax); a.set_xlim(t[0], t[-1]); a.set_ylabel('velocity (mm/s)', fontsize=8)
        a.set_title(n, fontsize=9, loc='left')
    ax[-1, 0].set_xlabel('time (s)')
    fig.suptitle('reversal labels: blue forward, grey pause, red reverse', fontsize=10)
    fig.tight_layout()
    return fig


def fig_label_sensitivity(preps: dict, thrs=(0.0, 0.001, 0.002, 0.005), merges=(0.0, 2.0, 5.0, 10.0), figsize=(13, 3.6)):
    """Number of reversal bouts and fraction of time reversing per worm as the threshold and the stitching gap vary."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for n in st.fit_names(preps):
        P = preps[n]; v = P['T']['velocity'].to_numpy(float); dt = P['dt']; c = si.GROUP_COLORS[P['group']]
        ax[0].plot(thrs, [len(bout_table(label_reverse(v, dt, v_neg=th), dt)) for th in thrs], 'o-', c=c, ms=3, lw=0.8, alpha=0.7)
        ax[1].plot(merges, [len(bout_table(label_reverse(v, dt, merge_s=mg), dt)) for mg in merges], 'o-', c=c, ms=3, lw=0.8, alpha=0.7)
        ax[2].plot(thrs, [np.nanmean(label_reverse(v, dt, v_neg=th)) for th in thrs], 'o-', c=c, ms=3, lw=0.8, alpha=0.7)
    ax[0].set_xlabel('negative-velocity threshold (mm/s)'); ax[0].set_ylabel('reversal bouts'); ax[0].axvline(V_NEG, c='k', lw=0.5, ls=':')
    ax[1].set_xlabel('stitching gap (s)'); ax[1].set_ylabel('reversal bouts'); ax[1].axvline(MERGE_S, c='k', lw=0.5, ls=':')
    ax[2].set_xlabel('negative-velocity threshold (mm/s)'); ax[2].set_ylabel('fraction of time reversing'); ax[2].axvline(V_NEG, c='k', lw=0.5, ls=':')
    fig.suptitle('how the labels depend on the two choices (green sensor, purple GFP; dotted = the values used)', fontsize=10)
    fig.tight_layout()
    return fig


def fig_why_weak(out: dict, figsize=(15, 4)):
    """Left: for each worm, the reversal-onset rate within 10 s as a function of dm0/dt (octiles) and the AUC of
    dm0/dt alone. Middle: precision and recall of 'a signal drop is followed by a reversal within 10 s'. Right: the
    AUC of the single feature dm0/dt and of m0 for the reversal state, per worm."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for n, d in out.items():
        g = 'g5ht' if n.startswith('worm') else 'gfp'; c = si.GROUP_COLORS[g]
        dm = d['drops']['dm0']; rev = d['rev']; dt = np.median(np.diff(d['t']))
        ons = np.array([a for a, b in _runs(rev == 1)]); h = int(round(10 / dt))
        y = np.zeros(len(rev)); 
        for o in ons:
            y[max(0, o - h):o] = 1
        y[rev == 1] = np.nan
        ok = np.isfinite(dm) & np.isfinite(y)
        if ok.sum() > 50:
            edges = np.nanpercentile(dm[ok], np.linspace(0, 100, 7)); cen = 0.5 * (edges[1:] + edges[:-1])
            ax[0].plot(cen, [y[ok][(dm[ok] >= edges[i]) & (dm[ok] < edges[i + 1])].mean() for i in range(6)], 'o-', c=c, ms=3, lw=0.8, alpha=0.7)
        ax[1].scatter(d['drops']['recall'], d['drops']['precision'], c=c, s=30, zorder=3)
        ax[1].text(d['drops']['recall'], d['drops']['precision'], n, fontsize=6)
        ax[1].scatter(d['drops']['recall'], d['drops']['chance'], marker='_', c=c, s=60)
        a_dm = auc(rev, -dm); a_m0 = auc(rev, -d['m0'])
        ax[2].scatter([0], [a_m0], c=c, s=20); ax[2].scatter([1], [a_dm], c=c, s=20); ax[2].plot([0, 1], [a_m0, a_dm], c=c, lw=0.6, alpha=0.6)
    ax[0].set_xlabel('dm0/dt (pooled SD / s), sextile bins'); ax[0].set_ylabel('P(reversal begins within 10 s)'); ax[0].set_title('onset rate vs the level\'s rate of change', fontsize=9)
    ax[1].set_xlabel('recall: reversals preceded by a drop (≤ 10 s)'); ax[1].set_ylabel('precision: drops followed by a reversal (≤ 10 s)')
    ax[1].set_title('a signal drop (dm0/dt < −0.05) as a reversal predictor\n(tick = chance precision)', fontsize=9); ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(['−m0 (low level)', '−dm0/dt (falling level)']); ax[2].axhline(0.5, c='k', lw=0.5)
    ax[2].set_ylabel('AUC for "reversing now"'); ax[2].set_title('one number from the signal as a reversal detector', fontsize=9)
    fig.tight_layout()
    return fig


def fig_predictions(out: dict, window='causal', figsize=None):
    """Per worm: the measured reversals (red) and the cross-validated P(reverse) from the level (grey) and from the
    kymograph (green), with their CV AUCs."""
    import matplotlib.pyplot as plt
    names = sorted(out, key=lambda n: (not n.startswith('worm'), n))
    figsize = figsize or (15, 1.6 * len(names) + 1)
    fig, ax = plt.subplots(len(names), 1, figsize=figsize, squeeze=False)
    for a, n in zip(ax[:, 0], names):
        d = out[n]; t = d['t']; rev = d['rev']
        for i0, i1 in _runs(rev == 1):
            a.axvspan(t[i0], t[min(i1, len(t) - 1)], color='#d7191c', alpha=0.25, lw=0)
        pr = d['preds'].get(window, {})
        h = {r['model']: r for r in d['rows'] if r['window'] == window}
        for m, c, lab in (('level', '0.3', 'level'), ('kymo', '#1b9e77', 'kymograph (all bins)'), ('modes', '#7570b3', 'level + 3 modes')):
            if m in pr:
                a.plot(t, pr[m]['cv'], c=c, lw=0.9, label=f"{lab}: CV AUC {h[m]['auc_cv']:.2f} (in-sample {h[m]['auc_in']:.2f})")
        a.set_ylim(0, 1); a.set_xlim(t[0], t[-1]); a.set_ylabel('P(reverse)', fontsize=8)
        a.set_title(n, fontsize=8, loc='left', color=si.GROUP_COLORS['g5ht' if n.startswith('worm') else 'gfp'])
        a.legend(fontsize=6, loc='upper right', ncol=3)
    ax[-1, 0].set_xlabel('time (s)')
    fig.suptitle(f'measured reversals (red) and cross-validated P(reverse) from the signal ({window} window)', fontsize=10)
    fig.tight_layout()
    return fig


def fig_summary(tab: pd.DataFrame, figsize=(14, 4)):
    """Per worm AUC (in-sample and CV) for the three models and two windows, and the pseudo-R²."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=figsize)
    panels = [('causal', 'auc_cv', 'CV AUC, causal'), ('around', 'auc_cv', 'CV AUC, around (−28 … +30 s)'), ('causal', 'auc_in', 'in-sample AUC, causal'), ('causal', 'r2_cv', 'CV pseudo-R², causal')]
    for a, (w, key, ttl) in zip(ax, panels):
        h = tab[tab.window == w]
        for gi, g in enumerate(('g5ht', 'gfp')):
            ns = sorted(h[h.group == g].worm.unique())
            base = gi * 4
            for n in ns:
                hh = h[h.worm == n].set_index('model')
                v = [hh.loc[m, key] if m in hh.index else np.nan for m in MODELS]
                a.plot(base + np.arange(3), v, 'o-', c=si.GROUP_COLORS[g], ms=3, lw=0.7, alpha=0.7)
            if ns:
                M = np.array([[h[(h.worm == n) & (h.model == m)][key].iloc[0] for m in MODELS] for n in ns], float)
                a.hlines(np.nanmean(M, 0), base + np.arange(3) - 0.3, base + np.arange(3) + 0.3, color='k', lw=1.8)
        a.set_xticks([0, 1, 2, 4, 5, 6]); a.set_xticklabels(['level', 'kymo', 'modes'] * 2, fontsize=7)
        a.axhline(0.5 if 'auc' in key else 0, c='k', lw=0.5); a.set_title(ttl, fontsize=9)
        a.text(1, 1.01, 'g5HT', transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=si.GROUP_COLORS['g5ht'])
        a.text(5, 1.01, 'GFP', transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7, color=si.GROUP_COLORS['gfp'])
    fig.tight_layout()
    return fig


def fig_calibration(out: dict, window='causal', model='kymo', figsize=(6, 4)):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    for n, d in out.items():
        pr = d['preds'].get(window, {}).get(model)
        if pr is None:
            continue
        p, y = pr['cv'], d['rev']; ok = np.isfinite(p) & np.isfinite(y)
        edges = np.linspace(0, 1, 9)
        obs = [y[ok][(p[ok] >= edges[i]) & (p[ok] < edges[i + 1])].mean() if ((p[ok] >= edges[i]) & (p[ok] < edges[i + 1])).sum() > 20 else np.nan for i in range(8)]
        ax.plot(0.5 * (edges[1:] + edges[:-1]), obs, 'o-', ms=3, lw=0.8, c=si.GROUP_COLORS['g5ht' if n.startswith('worm') else 'gfp'], alpha=0.7)
    ax.plot([0, 1], [0, 1], c='k', lw=0.5, ls='--'); ax.set_xlabel('predicted P(reverse) (CV)'); ax.set_ylabel('observed fraction reversing')
    ax.set_title(f'reliability of the {model} model ({window})', fontsize=9)
    fig.tight_layout()
    return fig
