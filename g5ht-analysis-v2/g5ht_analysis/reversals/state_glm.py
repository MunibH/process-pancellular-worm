"""Locomotion-state decoding from the kymograph with proper classifiers: a multinomial logistic GLM (softmax link)
for the three-state ethogram, a binomial logistic GLM for 'a reversal begins within 10 s', and an HMM decoder on top
of the GLM posteriors (used by ``notebooks/08_state_decoding.ipynb``; per-worm stage in ``run_state_glm``).

Features and models are those of ``spatial.space_info`` (the level's lagged history = 'mean'; the best fixed spatial
weighting = 'proj'; each plus the lagged deviation-mode time courses; 'mean+bands'), the same blocked CV (60 s gaps),
the same frames for every model and the same surrogate / plain nulls for the mode time courses.

GLM: sklearn LogisticRegression (L2, lbfgs, multinomial for 3 classes, class_weight='balanced' so the posterior is a
prior-free scaled likelihood p(x | s) / p(x)), the inverse penalty C chosen by held-out log-loss with the same rule for
every model. Reported per model, held out: per-state one-vs-rest AUC and their mean (macro AUC, the primary score),
accuracy, balanced accuracy, macro F1, log-loss per frame and McFadden pseudo-R2 = 1 - LL / LL_prior (prior = training
state frequencies) on the prior-corrected posteriors, Brier score for the binary target.

HMM: states = the three labels; transition matrix and initial distribution counted from the training frames;
emission likelihood of frame t under state s ~ (balanced GLM posterior)^gamma (hybrid HMM; the tempering gamma < 1
accounts for consecutive frames sharing most of their lagged features and is chosen by the held-out balanced accuracy
of the Viterbi ethogram, same rule for every model; a gamma chosen by log-loss collapses the path onto the most
persistent state); forward-backward gives smoothed posteriors, Viterbi the predicted ethogram. Metrics are reported
again after smoothing.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from ..common.io import load_npz, save_npz
from ..common.paths import cache_dir
from ..common.stats import auc as _auc, folds as _folds, shift_idx as _shift_idx
from ..spatial import space_info as si

CACHE_DIR = cache_dir('state_glm', create=False)
CS = np.logspace(-3, 1, 5)                 # inverse L2 penalty grid
GAMMAS = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0)   # HMM emission tempering: consecutive frames share most of their lagged features
STATES = (1, 0, -1)                        # forward, pause, reverse (class order everywhere)
STATE_NAMES = {1: 'forward', 0: 'pause', -1: 'reverse'}
TARGETS = ('state2', 'rev_onset10')
NULL_MODELS = ('mean+modes3', 'proj+modes3')
N_SHIFT = 100
WINDOWS = si.WINDOWS


# ----------------------------------------------------------------------------- GLM
def _fit_glm(Xtr, ytr, Xte, Cs=CS, classes=STATES):
    """(n_C, n_te, K) class probabilities (balanced class weights) of L2 logistic GLMs; columns follow ``classes``."""
    from sklearn.linear_model import LogisticRegression
    m, s = Xtr.mean(0), Xtr.std(0)
    s[s == 0] = 1.0
    A, B = (Xtr - m) / s, (Xte - m) / s
    out = np.full((len(Cs), len(Xte), len(classes)), np.nan)
    present = [c for c in classes if (ytr == c).any()]
    if len(present) < 2:
        return out
    for i, C in enumerate(Cs):
        clf = LogisticRegression(C=C, max_iter=1000, class_weight='balanced')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            clf.fit(A, ytr)
        p = clf.predict_proba(B)
        for j, c in enumerate(clf.classes_):
            out[i, :, classes.index(c)] = p[:, j]
        out[i] = np.nan_to_num(out[i], nan=0.0)
    return out


def _prior_correct(p: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Balanced posteriors -> posteriors under the training prior (renormalised)."""
    q = p * prior[None]
    s = q.sum(1, keepdims=True)
    return np.where(s > 0, q / np.where(s > 0, s, 1), p)


# ----------------------------------------------------------------------------- HMM on the GLM posteriors
def hmm_params(y: np.ndarray, classes=STATES, eps: float = 0.5) -> tuple:
    """Transition matrix (K, K) and initial distribution (K,) counted from a labelled sequence (NaN breaks the chain)."""
    K = len(classes)
    idx = {c: i for i, c in enumerate(classes)}
    A = np.full((K, K), eps)
    pi = np.full(K, eps)
    for a, b in zip(y[:-1], y[1:]):
        if np.isfinite(a) and np.isfinite(b):
            A[idx[a], idx[b]] += 1
    for v in y:
        if np.isfinite(v):
            pi[idx[v]] += 1
    return A / A.sum(1, keepdims=True), pi / pi.sum()


def hmm_smooth(E: np.ndarray, A: np.ndarray, pi: np.ndarray) -> tuple:
    """Forward-backward (scaled) and Viterbi on scaled emissions E (T, K) >= 0 (NaN rows = missing: uniform).
    Returns (posterior (T, K), viterbi path (T,) as class indices)."""
    T, K = E.shape
    E = np.where(np.isfinite(E), E, 1.0 / K) + 1e-12
    alpha = np.zeros((T, K)); c = np.zeros(T)
    alpha[0] = pi * E[0]; c[0] = alpha[0].sum(); alpha[0] /= c[0]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A) * E[t]
        c[t] = alpha[t].sum(); alpha[t] /= c[t]
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (E[t + 1] * beta[t + 1])) / c[t + 1]
    post = alpha * beta
    post /= post.sum(1, keepdims=True)
    # Viterbi in log space
    lA = np.log(A); lE = np.log(E)
    delta = np.log(pi) + lE[0]; back = np.zeros((T, K), int)
    for t in range(1, T):
        cand = delta[:, None] + lA
        back[t] = np.argmax(cand, 0)
        delta = cand[back[t], np.arange(K)] + lE[t]
    path = np.zeros(T, int); path[-1] = int(np.argmax(delta))
    for t in range(T - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return post, path


# ----------------------------------------------------------------------------- metrics
def metrics(P: np.ndarray, y: np.ndarray, classes=STATES, prior: np.ndarray = None, path: np.ndarray = None) -> dict:
    """Held-out metrics of class probabilities P (T, K) against labels y: per-class and macro AUC, accuracy, balanced
    accuracy, macro F1 (argmax or the given ``path``), log-loss per frame and McFadden pseudo-R2 vs the prior, Brier."""
    from sklearn.metrics import balanced_accuracy_score, f1_score
    ok = np.isfinite(y) & np.isfinite(P).all(1)
    out = {'n': int(ok.sum())}
    if ok.sum() < 20:
        return out
    yi = np.array([classes.index(v) for v in y[ok]])
    Pk = P[ok]
    aucs = {}
    for j, c in enumerate(classes):
        if (yi == j).any() and (yi != j).any():
            aucs[c] = _auc((yi == j).astype(float), Pk[:, j])
    out.update({f'auc_{STATE_NAMES.get(c, c)}': v for c, v in aucs.items()})
    out['auc_macro'] = float(np.nanmean(list(aucs.values()))) if aucs else np.nan
    pred = path[ok] if path is not None else np.argmax(Pk, 1)
    out['accuracy'] = float((pred == yi).mean())
    out['balanced_accuracy'] = float(balanced_accuracy_score(yi, pred))
    out['f1_macro'] = float(f1_score(yi, pred, average='macro'))
    Pc = np.clip(Pk, 1e-6, 1)
    ll = np.mean(np.log(Pc[np.arange(len(yi)), yi]))
    out['logloss'] = float(-ll)
    if prior is not None:
        pr = np.clip(prior, 1e-6, 1)
        ll0 = np.mean(np.log(pr[yi]))
        out['pseudo_r2'] = float(1 - ll / ll0)
    if len(classes) == 2:
        out['brier'] = float(np.mean((Pk[:, 1] - (yi == 1)) ** 2))
    return out


# ----------------------------------------------------------------------------- per target
def run_target(W: dict, y: np.ndarray, window: str, classes=STATES, n_shift: int = N_SHIFT, seed: int = 0,
               models=None, null_models=NULL_MODELS) -> dict:
    """GLM (+ HMM for the 3-state target) for every model on identical frames; nulls for ``null_models``.
    Returns rows (one per model x {glm, hmm}), the held-out posteriors and Viterbi paths of 'mean' and the mode
    models, and the frames used."""
    dt, T = W['dt'], len(y)
    lags_s = si.LAGS[window]
    models = models or si.MODELS
    K = len(classes)
    fl = _folds(T, dt)
    rng = np.random.default_rng(seed)
    shifts = _shift_idx(T, dt, n_shift, rng)
    prob = {m: np.full((len(CS), T, K), np.nan) for m in models}
    prob_null = {kind: {m: np.full((n_shift, len(CS), T, K), np.nan) for m in null_models if m in models} for kind in ('plain', 'surrogate')}
    bid = np.full(T, -1)
    prior_fold = np.full((len(fl), K), np.nan)
    A_fold, pi_fold = [], []
    for b, (train, blk) in enumerate(fl):
        yb = np.where(np.isfinite(y), y, np.nan)  # noqa: F841
        ff = si.fold_features(W, train, (y == classes[-1]).astype(float) if K > 2 else y, lags_s)
        d = {m: X for m, X in si.designs_from(W, ff, lags_s).items() if m in models}
        ok = si.common_rows(d, y)
        tr, te = train & ok, blk[ok[blk]]
        if te.size == 0 or tr.sum() < 60 or len(np.unique(y[tr])) < 2:
            continue
        prior_fold[b] = [(y[tr] == c).mean() for c in classes]
        A, pi = hmm_params(y[tr], classes)
        A_fold.append(A); pi_fold.append(pi)
        for m, X in d.items():
            prob[m][:, te] = _fit_glm(X[tr], y[tr], X[te], CS, classes)
        for kind in prob_null:
            for i, s in enumerate(shifts):
                dn = si.designs_from(W, ff, lags_s, c=si.shifted_modes(ff, int(s), dt, kind))
                for m in prob_null[kind]:
                    prob_null[kind][m][i][:, te] = _fit_glm(dn[m][tr], y[tr], dn[m][te], CS, classes)
        bid[te] = b
    used = bid >= 0
    prior = np.array([(y[used] == c).mean() for c in classes]) if used.any() else np.full(K, 1 / K)
    A_all = np.mean(A_fold, 0) if A_fold else np.full((K, K), 1 / K)
    pi_all = np.mean(pi_fold, 0) if pi_fold else np.full(K, 1 / K)

    def evaluate(Pc3):
        """choose C by held-out log-loss of the prior-corrected posteriors; return (metrics glm, metrics hmm, posterior, path)"""
        best = None
        for ic in range(Pc3.shape[0]):
            Pp = _prior_correct(Pc3[ic], prior)
            mg = metrics(Pp, np.where(used, y, np.nan), classes, prior)
            if 'logloss' in mg and (best is None or mg['logloss'] < best[0]):
                best = (mg['logloss'], ic, mg, Pp)
        if best is None:
            return {}, {}, np.full((T, K), np.nan), np.full(T, -1), -1
        _, ic, mg, Pp = best
        E0 = np.where(used[:, None], Pc3[ic], np.nan)
        mh, post, path = {}, np.full((T, K), np.nan), np.full(T, -1)
        if K > 2:
            bh = None
            for gma in GAMMAS:
                po, pa = hmm_smooth(E0 ** gma, A_all, pi_all)
                m_ = metrics(po, np.where(used, y, np.nan), classes, prior, path=pa)
                if 'balanced_accuracy' in m_:
                    key_ = (m_['balanced_accuracy'], -m_['logloss'])      # the ethogram criterion first, calibration second
                    if bh is None or key_ > bh[0]:
                        bh = (key_, gma, m_, po, pa)
            if bh is not None:
                _, gma, mh, post, path = bh
                mh = dict(mh, gamma=gma)
        return mg, mh, post, path, ic

    rows, store = [], {}
    res = {m: evaluate(prob[m]) for m in models}
    for m in models:
        mg, mh, post, path, ic = res[m]
        base_row = {'model': m, 'window': window, 'k': int(m[-1]) if 'modes' in m else 0, 'C_idx': ic}
        rows.append({**base_row, 'stage': 'glm', **mg})
        if mh:
            rows.append({**base_row, 'stage': 'hmm', **mh})
        if m in ('mean', 'proj', 'mean+modes3', 'proj+modes3'):
            store[m] = dict(post=post.astype(np.float32), path=path.astype(np.int8), ic=ic)
    # nulls on the primary score (macro AUC for 3 classes, AUC for binary), paired with the real difference to the baselines
    key = 'auc_macro'
    for m in prob_null['plain']:
        for kind in ('plain', 'surrogate'):
            nv = []
            for i in range(n_shift):
                mg, _, _, _, _ = evaluate(prob_null[kind][m][i])
                nv.append(mg.get(key, np.nan))
            nv = np.array(nv, float)
            for base in ('mean', 'proj'):
                real = res[m][0].get(key, np.nan) - res[base][0].get(key, np.nan)
                dn = nv - res[base][0].get(key, np.nan)
                for r in rows:
                    if r['model'] == m and r['stage'] == 'glm':
                        r[f'added_vs_{base}'] = real
                        r[f'null_{kind}_mean_vs_{base}'] = np.nanmean(dn)
                        r[f'null_{kind}95_vs_{base}'] = np.nanpercentile(dn, 95)
                        r[f'p_{kind}_vs_{base}'] = (1 + np.sum(dn >= real)) / (1 + np.isfinite(dn).sum())
    for r in rows:
        if r['stage'] == 'glm' and 'added_vs_mean' not in r and r['model'] not in ('mean',):
            for base in ('mean', 'proj'):
                r[f'added_vs_{base}'] = res[r['model']][0].get(key, np.nan) - res[base][0].get(key, np.nan)
    return dict(rows=rows, store=store, used=used, prior=prior, A=A_all, pi=pi_all)


def worm_run(P: dict, sep: dict, targets=TARGETS, windows=WINDOWS, n_shift: int = N_SHIFT, seed: int = 0, jobs: int = 1, log=print) -> dict:
    from joblib import Parallel, delayed
    W = si.prep_worm(P, sep)

    def job(t, window):
        y = P['T'][t].to_numpy(float)
        classes = STATES if t == 'state2' else (0.0, 1.0)
        r = run_target(W, y, window, classes=classes, n_shift=n_shift, seed=seed)
        for row in r['rows']:
            row.update(target=t)
        return (t, window), r

    out = Parallel(n_jobs=jobs)(delayed(job)(t, w) for t in targets for w in windows)
    rows, store, meta = [], {}, {}
    for (t, w), r in out:
        rows += r['rows']
        store[f'{t}|{w}'] = r['store']
        meta[f'{t}|{w}'] = dict(used=r['used'], prior=r['prior'], A=r['A'], pi=r['pi'])
    tab = pd.DataFrame(rows)
    tab.insert(0, 'group', P['group'])
    tab.insert(0, 'worm', P['name'])
    h = tab[(tab.target == 'state2') & (tab.window == 'causal') & (tab.stage == 'glm')].set_index('model') if len(tab) else pd.DataFrame()
    if 'auc_macro' in h and 'mean' in h.index and 'mean+modes3' in h.index:
        log(f"  [{P['name']}] state2 causal GLM macro AUC: mean {h.loc['mean', 'auc_macro']:.3f}  mean+modes3 {h.loc['mean+modes3', 'auc_macro']:.3f}  "
            f"pseudo-R² {h.loc['mean', 'pseudo_r2']:.3f} → {h.loc['mean+modes3', 'pseudo_r2']:.3f}")
    return dict(table=tab, store=store, meta=meta, state2=P['T']['state2'].to_numpy(float), t=P['T']['t'].to_numpy(float),
                velocity=P['T']['velocity'].to_numpy(float))


# ----------------------------------------------------------------------------- cache
def _p(name, cache_dir_=None):
    return os.path.join(cache_dir_ or cache_dir('state_glm'), f'worm_{name}.npz')


def save_worm(name, res, cache_dir_=None):
    save_npz(res, _p(name, cache_dir_))


def load_worms(names, cache_dir_=None) -> dict:
    return {n: load_npz(_p(n, cache_dir_)) for n in names if os.path.exists(_p(n, cache_dir_))}


def table(cached: dict) -> pd.DataFrame:
    return pd.concat([d['table'] for d in cached.values()], ignore_index=True) if cached else pd.DataFrame()


def pool(cached: dict, cache_dir_=None) -> pd.DataFrame:
    """The pooled stage (was missing: the old launcher submitted ``--stage pool`` but the driver had none): the
    concatenated per-worm table, written as ``pool.csv`` and ``pool.npz`` next to the worm caches."""
    cache_dir_ = cache_dir_ or cache_dir('state_glm')
    tab = table(cached)
    tab.to_csv(os.path.join(cache_dir_, 'pool.csv'), index=False)
    save_npz(dict(table=tab, worms=list(cached)), os.path.join(cache_dir_, 'pool.npz'))
    return tab


def load_pool(cache_dir_=None) -> pd.DataFrame:
    f = os.path.join(cache_dir_ or cache_dir('state_glm'), 'pool.npz')
    return load_npz(f)['table'] if os.path.exists(f) else pd.DataFrame()


def summary_table(tab: pd.DataFrame, window: str = 'causal') -> pd.DataFrame:
    """Mean held-out metrics per target / stage / group / model for the four main models (was an inline cell of
    the state-decoding notebook)."""
    cols = [c for c in ('auc_macro', 'auc_forward', 'auc_pause', 'auc_reverse', 'pseudo_r2', 'logloss', 'accuracy',
                        'balanced_accuracy', 'f1_macro', 'brier', 'gamma') if c in tab]
    return (tab[(tab.window == window) & tab.model.isin(['mean', 'proj', 'mean+modes3', 'proj+modes3'])]
            .groupby(['target', 'stage', 'group', 'model'])[cols].mean().round(3))


def added_table(tab: pd.DataFrame) -> pd.DataFrame:
    """What the three modes add over the level / the best fixed weighting, per target, window and group: mean added
    macro AUC and the number of worms above their surrogate null (was an inline cell of the state-decoding notebook)."""
    h = tab[(tab.stage == 'glm') & tab.model.isin(['mean+modes3', 'proj+modes3'])]
    return (h.groupby(['target', 'window', 'group', 'model'])
             .agg(added_vs_mean=('added_vs_mean', 'mean'), n_above_null_mean=('p_surrogate_vs_mean', lambda v: int((v < 0.05).sum())),
                  added_vs_proj=('added_vs_proj', 'mean'), n_above_null_proj=('p_surrogate_vs_proj', lambda v: int((v < 0.05).sum())),
                  n=('worm', 'nunique')).round(3))
