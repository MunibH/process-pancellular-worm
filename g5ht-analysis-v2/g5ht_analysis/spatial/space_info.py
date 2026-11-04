"""Does the spatiotemporal profile of the kymograph carry information about behaviour beyond the 1-D level?
(notebook ``notebooks/06_spatial_information.ipynb``; heavy stages in ``g5ht-analysis space-info`` under Slurm)

The kymograph is written as the level plus what the level cannot explain,  K(x, t) = β(x)·m0(t) + R(x, t)
(``spatiotemporal.separability``). R is decomposed into a few data-driven spatial deviation modes,
R ≈ Σ_k c_k(t)·v_k(x) (SVD of R on the training frames of each CV fold). The question is then: does knowing the
mode time courses c_k(t) improve the prediction of behaviour b(t) once the level m0(t) is known?

Models (ridge on lagged features, identical frames, identical CV, α chosen by the same rule):
    mean           lags of m0                                         the level (1-D baseline)
    proj           lags of p1(t) = ⟨w, K(·, t)⟩, w = the best single fixed spatial weighting for this target,
                   fitted in-fold by rank-1 ridge on bins × lags      the best 1-D projection (second baseline)
    mean+modes_k   lags of m0 and of c_1 … c_k                        the level plus the changing pattern
    proj+modes_k   lags of p1 and of c_1 … c_k
    mean+bands     lags of m0 and of the anterior / middle / posterior band means of R   (interpretable variant)
Added R² = R²(mean+modes_k) − R²(mean) (and over proj), paired per worm.

Nulls (same shifts for every model so differences are paired):
    plain          c_k circularly time-shifted ≥ 60 s
    surrogate      c_k = fitted(lagged m0 → c_k, in-fold ridge) + time-shifted residual: keeps the modes' relation
                   to the level and their autocorrelation, destroys only their relation to behaviour. This is the
                   null that answers the question.

Lag windows (positive lag = signal BEFORE the behaviour): 'causal' 0 … 60 s, 'full' −28 … +60 s, 4 s steps.
Blocked CV: 5 contiguous blocks (3 for recordings < 300 s), 60 s gaps on both sides of the test block (≥ the longest
lag). Scores: block-centred held-out R² (AUC for is_reverse), explained SD in behaviour units.

Also: the partial-correlation map (mode × lag partial r of b with c_k given the m0 lags, shift null, family-wise
contour), a gradient-boosting read-out of the same features (nonlinearity check), the two-stage illustration
(residual of the mean model predicted from the modes), and a power curve (mode-1 time course, orthogonalised to the
level, injected into the real behaviour).
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from . import kernel_decode as kd
from . import spatiotemporal as st
from ..behavior import normalization as nd  # noqa: F401
from ..common.paths import cache_dir as _cache_dir
from ..common.signals import fill_short_gaps as _fill_short_gaps
from ..common.stats import folds  # noqa: F401  (= the former space_info.folds)

CACHE_DIR = _cache_dir('space_info')   # cache/space_info (SI_CACHE_DIR overrides)
LAGS = {'causal': np.arange(0.0, 60.1, 4.0), 'full': np.arange(-28.0, 60.1, 4.0)}
WINDOWS = ('causal', 'full')
KS = (1, 2, 3, 4)
K_MAX = max(KS)
N_BANDS = 3
TARGETS = ('vel_lp', 'speed_lp', 'is_reverse', 'vel_fut')
GAP_S = kd.GAP_S
ALPHAS = kd.ALPHAS
MAX_GAP_S = st.MAX_GAP_S
N_SHIFT = 200
N_SHIFT_GBM = 30
PC_LAGS = np.arange(-30.0, 60.1, 2.0)      # partial-correlation map
INJECT_G = (0.1, 0.2, 0.3, 0.5, 1.0)
GROUPS, GROUP_COLORS = st.GROUPS, st.GROUP_COLORS


def model_names(ks=KS) -> list:
    return ['mean', 'proj'] + [f'mean+modes{k}' for k in ks] + [f'proj+modes{k}' for k in ks] + ['mean+bands']


MODELS = model_names()


# ----------------------------------------------------------------------------- lags
def lag_matrix(series: np.ndarray, dt: float, lags_s: np.ndarray, order: str = 'feature') -> np.ndarray:
    """(T, p·L) time-delay embedding: value of each feature ``lag`` seconds before t (positive lag = the past).
    Rows that reach outside the recording are NaN. ``order``: 'feature' → column = feature·L + lag;
    'lag' → column = lag·p + feature (the layout ``kd.fit_rank1`` expects)."""
    S = np.asarray(series, float)
    if S.ndim == 1:
        S = S[:, None]
    T, p = S.shape
    ks = np.round(np.asarray(lags_s) / dt).astype(int)
    cols = []
    for k in ks:
        sh = np.full_like(S, np.nan)
        if k > 0:
            sh[k:] = S[:-k]
        elif k < 0:
            sh[:k] = S[-k:]
        else:
            sh = S.copy()
        cols.append(sh)
    X = np.stack(cols, 0)                       # (L, T, p)
    if order == 'feature':
        return X.transpose(1, 2, 0).reshape(T, p * len(ks))
    return X.transpose(1, 0, 2).reshape(T, len(ks) * p)


# ----------------------------------------------------------------------------- decomposition
def _nan_proj(R: np.ndarray, V: np.ndarray) -> np.ndarray:
    return kd._proj_signed(R, V)


def modes_from(R: np.ndarray, train: np.ndarray, k: int = K_MAX, ref: np.ndarray = None) -> np.ndarray:
    """(B, k) spatial deviation modes: SVD of R on the ``train`` frames (NaN → 0 after centring). With ``ref``
    (the all-data modes) the fold's modes are matched to the reference by maximum |correlation| and sign-aligned,
    so mode 1 means the same shape in every fold."""
    Rt = R[train]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Rc = Rt - np.nanmean(Rt, 0, keepdims=True)
    Z = np.where(np.isfinite(Rc), Rc, 0.0)
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    V = Vt[:max(k, 2 * k)].T                                  # extra candidates for the matching
    if ref is None:
        V = V[:, :k]
        V *= np.sign(V[np.argmax(np.abs(V), 0), np.arange(k)] + 1e-12)   # largest-magnitude bin positive
        return V
    out = np.zeros((R.shape[1], k))
    used = set()
    for j in range(k):
        c = np.array([abs(np.corrcoef(ref[:, j], V[:, i])[0, 1]) if i not in used else -1 for i in range(V.shape[1])])
        i = int(np.argmax(c))
        used.add(i)
        out[:, j] = V[:, i] * np.sign(np.corrcoef(ref[:, j], V[:, i])[0, 1] + 1e-12)
    return out


def mode_variance(R: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Fraction of var(R) carried by each mode column (on the frames where R is complete)."""
    ok = np.isfinite(R).all(1)
    Rc = R[ok] - R[ok].mean(0)
    tot = np.sum(Rc ** 2)
    return np.array([np.sum((Rc @ V[:, j]) ** 2) / tot for j in range(V.shape[1])]) if tot > 0 else np.full(V.shape[1], np.nan)


def bands_of(R: np.ndarray, n: int = N_BANDS) -> np.ndarray:
    return st.bands(R, n)


def prep_worm(P: dict, sep: dict) -> dict:
    """Gap-filled K, R, m0 (T,), the all-data reference modes, their variance shares and the band means."""
    dt = P['dt']
    K = st._fill_gaps_cols(P['K_fluc'], dt)
    R = st._fill_gaps_cols(sep['R'], dt)
    m0 = _fill_short_gaps(sep['m0'], int(round(MAX_GAP_S / dt)))
    ok = np.isfinite(R).mean(1) >= 0.7
    V0 = modes_from(R, ok, K_MAX)
    c0 = _nan_proj(R, V0)
    Xm = lag_matrix(m0, dt, LAGS['full'])
    okx = np.isfinite(Xm).all(1) & np.isfinite(c0).all(1)
    level_r2 = np.full(K_MAX, np.nan)
    if okx.sum() > 60:                                       # how much of each mode the level's own history explains
        coef, b0 = kd.ridge_coef(Xm[okx], c0[okx], 1.0)
        pr = b0 + Xm[okx] @ coef
        level_r2 = 1 - np.sum((c0[okx] - pr) ** 2, 0) / np.sum((c0[okx] - c0[okx].mean(0)) ** 2, 0)
    return dict(K=K, R=R, m0=m0, V0=V0, var0=mode_variance(R, V0), level_r2=level_r2, bands=bands_of(R), dt=dt, x=P['x'])


# ----------------------------------------------------------------------------- CV machinery
def _fill0(c: np.ndarray, dt: float) -> np.ndarray:
    """Short gaps interpolated, remaining NaN → 0 (used only for the shifted copies)."""
    k = int(round(MAX_GAP_S / dt))
    out = np.column_stack([_fill_short_gaps(c[:, j], k) for j in range(c.shape[1])]) if c.ndim == 2 else _fill_short_gaps(c, k)
    return np.where(np.isfinite(out), out, 0.0)


def fold_features(W: dict, train: np.ndarray, y: np.ndarray, lags_s: np.ndarray, alpha_proj: float = 10.0) -> dict:
    """Everything one fold needs: modes V (matched to the reference), c (T, K_MAX), c_fit (the part of c the lagged
    level predicts, in-fold), p1 (T,) the best fixed spatial projection for ``y`` (rank-1 ridge in-fold), bands."""
    dt, K, R, m0 = W['dt'], W['K'], W['R'], W['m0']
    V = modes_from(R, train & (np.isfinite(R).mean(1) >= 0.7), K_MAX, ref=W['V0'])
    c = _nan_proj(R, V)
    Xm = lag_matrix(m0, dt, lags_s)
    ok = train & np.isfinite(Xm).all(1) & np.isfinite(c).all(1)
    c_fit = np.full_like(c, np.nan)
    if ok.sum() > 40:
        coef, b0 = kd.ridge_coef(Xm[ok], c[ok], 1.0)
        okx = np.isfinite(Xm).all(1)
        c_fit[okx] = b0 + Xm[okx] @ coef
    # best fixed spatial weighting for this target: rank-1 ridge on bins × lags (lag-major layout)
    XK = lag_matrix(K, dt, lags_s, order='lag')
    okk = train & np.isfinite(XK).all(1) & np.isfinite(y)
    if okk.sum() > 40:
        _, uv = kd.fit_rank1(XK[okk], y[okk], XK[okk][:2], (K.shape[1], len(lags_s)), [alpha_proj], n_iter=10)
        u = uv[0][0]
        u = u / (np.linalg.norm(u) + 1e-12)
    else:
        u = np.ones(K.shape[1]) / K.shape[1]
    p1 = _nan_proj(K, u[:, None])[:, 0]
    return dict(V=V, c=c, c_fit=c_fit, p1=p1, u=u, bands=W['bands'])


def designs_from(W: dict, ff: dict, lags_s: np.ndarray, c: np.ndarray = None) -> dict:
    """The lagged designs of every model (``c`` overrides the mode time courses, for the nulls)."""
    dt = W['dt']
    c = ff['c'] if c is None else c
    Xm, Xp = lag_matrix(W['m0'], dt, lags_s), lag_matrix(ff['p1'], dt, lags_s)
    Xc = {k: lag_matrix(c[:, :k], dt, lags_s) for k in KS}
    Xb = lag_matrix(ff['bands'], dt, lags_s)
    d = {'mean': Xm, 'proj': Xp, 'mean+bands': np.column_stack([Xm, Xb])}
    for k in KS:
        d[f'mean+modes{k}'] = np.column_stack([Xm, Xc[k]])
        d[f'proj+modes{k}'] = np.column_stack([Xp, Xc[k]])
    return d


def common_rows(d: dict, y: np.ndarray) -> np.ndarray:
    ok = np.isfinite(y)
    for X in d.values():
        ok &= np.isfinite(X).all(1)
    return ok


def _fit_predict(X, y, train, test, alphas=ALPHAS, gbm: bool = False, clf: bool = False):
    if not gbm:
        return kd.ridge_multi(X[train], y[train], X[test], alphas)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    kw = dict(max_depth=2, max_iter=80, learning_rate=0.05, min_samples_leaf=25, l2_regularization=1.0, early_stopping=False, random_state=0)
    m = HistGradientBoostingClassifier(**kw) if clf else HistGradientBoostingRegressor(**kw)
    m.fit(X[train], y[train])
    p = m.predict_proba(X[test])[:, 1] if clf else m.predict(X[test])
    return p[None]


# ----------------------------------------------------------------------------- per-worm run
def shifted_modes(ff: dict, s: int, dt: float, kind: str) -> np.ndarray:
    """A null copy of the mode time courses: 'plain' = all of c rolled by s; 'surrogate' = the level-predicted part
    kept, only the residual rolled."""
    c = ff['c']
    if kind == 'plain':
        return np.roll(_fill0(c, dt), s, axis=0)
    fit = np.where(np.isfinite(ff['c_fit']), ff['c_fit'], 0.0)
    return fit + np.roll(_fill0(c - fit, dt), s, axis=0)


def run_target(W: dict, y: np.ndarray, window: str, n_shift: int = N_SHIFT, seed: int = 0, clf: bool = False,
               gbm: bool = False, n_shift_gbm: int = N_SHIFT_GBM, models=None) -> dict:
    """All models for one (target, window): held-out predictions, scores, added R² over 'mean' and 'proj' with the
    plain and surrogate paired nulls (same shifts for every model). Returns dict(table rows, preds, folds info)."""
    dt, T = W['dt'], len(y)
    lags_s = LAGS[window]
    models = models or MODELS
    fl = folds(T, dt)
    rng = np.random.default_rng(seed)
    n_sh = n_shift if not gbm else n_shift_gbm
    shifts = st._shift_idx(T, dt, n_sh, rng)
    alphas = ALPHAS if not gbm else [1.0]
    pred = {m: np.full((len(alphas), T), np.nan) for m in models}
    pred_null = {kind: {m: np.full((n_sh, len(alphas), T), np.nan) for m in models if 'modes' in m} for kind in ('plain', 'surrogate')}
    bid = np.full(T, -1)
    rows_used = np.zeros(T, bool)
    fold_info = []
    for b, (train, blk) in enumerate(fl):
        ff = fold_features(W, train, y, lags_s)
        d = designs_from(W, ff, lags_s)
        d = {m: d[m] for m in models}
        ok = common_rows(d, y)
        tr, te = train & ok, blk[ok[blk]]
        if te.size == 0 or tr.sum() < 60:
            continue
        for m, X in d.items():
            pred[m][:, te] = _fit_predict(X, y, tr, te, alphas, gbm, clf)
        for kind in pred_null:
            for i, s in enumerate(shifts):
                dn = designs_from(W, ff, lags_s, c=shifted_modes(ff, int(s), dt, kind))
                for m in pred_null[kind]:
                    pred_null[kind][m][i][:, te] = _fit_predict(dn[m], y, tr, te, alphas, gbm, clf)
        bid[te] = b
        rows_used |= ok
        fold_info.append(dict(block=b, n_train=int(tr.sum()), n_test=int(te.size), V=ff['V'], u=ff['u']))
    key = 'auc' if clf else 'r2'
    sc = {m: kd.score(pred[m], bid, y, clf) for m in models}
    out_rows = []
    for m in models:
        row = {'model': m, 'window': window, 'gbm': gbm, 'k': int(m[-1]) if 'modes' in m else 0,
               'r2': sc[m]['r2'], 'r': sc[m]['r'], 'auc': sc[m]['auc'], 'sd_expl': sc[m]['sd_expl'], 'n': sc[m]['n'],
               'alpha_idx': sc[m]['alpha_idx'], 'score': key, 'value': sc[m][key]}
        for base in ('mean', 'proj'):
            if base in sc:
                row[f'added_vs_{base}'] = sc[m][key] - sc[base][key]
        if m in pred_null['plain']:
            for kind in ('plain', 'surrogate'):
                nv = np.array([kd.score(pred_null[kind][m][i], bid, y, clf)[key] for i in range(n_sh)], float)
                for base in ('mean', 'proj'):
                    if base in sc:
                        dn = nv - sc[base][key]
                        d_real = row[f'added_vs_{base}']
                        row[f'null_{kind}_mean_vs_{base}'] = np.nanmean(dn)
                        row[f'null_{kind}95_vs_{base}'] = np.nanpercentile(dn, 95)
                        row[f'p_{kind}_vs_{base}'] = (1 + np.sum(dn >= d_real)) / (1 + np.isfinite(dn).sum())
        out_rows.append(row)
    best = {m: pred[m][sc[m]['alpha_idx']] if sc[m]['alpha_idx'] >= 0 else np.full(T, np.nan) for m in models}
    return dict(rows=out_rows, pred=best, bid=bid, folds=fold_info, shifts=shifts)


CLF_TARGETS = ('is_reverse', 'is_forward2', 'is_pause2', 'is_reverse2', 'rev_onset10', 'fwd_onset10')


def is_clf(t: str) -> bool:
    return t in CLF_TARGETS


def two_stage(W: dict, y: np.ndarray, window: str, k: int = 3, clf: bool = False) -> dict:
    """Illustration: out-of-fold prediction from the level, its residual e = y − ŷ_mean, and the out-of-fold
    prediction of e from the modes alone with the same folds. Returns pred_mean, resid, pred_space, r2_mean,
    r2_space (fraction of the residual explained), added_r2 (= r2_space·(1 − r2_mean))."""
    dt, T = W['dt'], len(y)
    lags_s = LAGS[window]
    fl = folds(T, dt)
    pm = np.full((len(ALPHAS), T), np.nan)
    bid = np.full(T, -1)
    ffs = []
    for b, (train, blk) in enumerate(fl):
        ff = fold_features(W, train, y, lags_s)
        ffs.append(ff)
        X = lag_matrix(W['m0'], dt, lags_s)
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        tr, te = train & ok, blk[ok[blk]]
        if te.size and tr.sum() > 60:
            pm[:, te] = kd.ridge_multi(X[tr], y[tr], X[te], ALPHAS)
            bid[te] = b
    s1 = kd.score(pm, bid, y, clf)
    ym = pm[s1['alpha_idx']] if s1['alpha_idx'] >= 0 else np.full(T, np.nan)
    e = y - ym
    ps = np.full((len(ALPHAS), T), np.nan)
    for b, (train, blk) in enumerate(fl):
        X = lag_matrix(ffs[b]['c'][:, :k], dt, lags_s)
        ok = np.isfinite(X).all(1) & np.isfinite(e)
        tr, te = train & ok, blk[ok[blk]]
        if te.size and tr.sum() > 60:
            ps[:, te] = kd.ridge_multi(X[tr], e[tr], X[te], ALPHAS)
    s2 = kd.score(ps, bid, e, False)
    return dict(pred_mean=ym, resid=e, pred_space=ps[s2['alpha_idx']] if s2['alpha_idx'] >= 0 else np.full(T, np.nan),
                bid=bid, r2_mean=s1['r2'], r2_space=s2['r2'], added_r2=s2['r2'] * (1 - s1['r2']) if np.isfinite(s1['r2']) else np.nan)


def partial_corr_map(W: dict, y: np.ndarray, lags_s=PC_LAGS, n_shift: int = N_SHIFT, seed: int = 0) -> dict:
    """(K_MAX, L) partial correlation between b(t) and c_k(t − L) given the lagged level (both residualised on the
    'full'-window m0 lags by ridge), with the shift null of c (family-wise max |r| over the map → fwer95) and the
    per-cell 95 % of |r|. Descriptive: all-data modes, all frames."""
    dt = W['dt']
    c = _nan_proj(W['R'], W['V0'])
    Xm = lag_matrix(W['m0'], dt, LAGS['full'])
    ok0 = np.isfinite(Xm).all(1)
    def resid(v):
        ok = ok0 & np.isfinite(v)
        out = np.full(v.size, np.nan)
        if ok.sum() < 60:
            return out
        coef, b0 = kd.ridge_coef(Xm[ok], v[ok], 1.0)
        out[ok] = v[ok] - (b0 + Xm[ok] @ coef)
        return out
    ry = resid(y)
    def one_map(cc):
        M = np.full((cc.shape[1], len(lags_s)), np.nan)
        for j in range(cc.shape[1]):
            for i, L in enumerate(lags_s):
                lagged = lag_matrix(cc[:, j], dt, [L])[:, 0]
                rc = resid(lagged)
                m = np.isfinite(ry) & np.isfinite(rc)
                if m.sum() > 60 and rc[m].std() > 0 and ry[m].std() > 0:
                    M[j, i] = np.corrcoef(ry[m], rc[m])[0, 1]
        return M
    M = one_map(c)
    rng = np.random.default_rng(seed)
    null = np.array([one_map(np.roll(_fill0(c, dt), int(s), axis=0)) for s in st._shift_idx(len(y), dt, n_shift, rng)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return dict(lags_s=np.asarray(lags_s), M=M, cell95=np.nanpercentile(np.abs(null), 95, 0),
                    fwer95=np.nanpercentile(np.nanmax(np.abs(null), (1, 2)), 95))


def worm_run(P: dict, sep: dict, targets=TARGETS, windows=WINDOWS, n_shift: int = N_SHIFT, gbm: bool = True,
             seed: int = 0, jobs: int = 1, log=print) -> dict:
    """Everything for one worm: the nested-model table (ridge for every window; GBM for 'mean' and 'mean+modes3'),
    out-of-fold predictions of the causal 'mean' and 'mean+modes3' models, the two-stage illustration, the partial-
    correlation maps, the modes with their stability across folds."""
    from joblib import Parallel, delayed
    W = prep_worm(P, sep)
    T = len(P['T'])

    def job(t, window, use_gbm):
        y = P['T'][t].to_numpy(float)
        clf = is_clf(t)
        if use_gbm:
            r = run_target(W, y, window, seed=seed, clf=clf, gbm=True, models=['mean', 'mean+modes3'])
        else:
            r = run_target(W, y, window, n_shift=n_shift, seed=seed, clf=clf)
        for row in r['rows']:
            row.update(target=t)
        extra = {}
        if not use_gbm:
            extra['pred'] = {m: r['pred'][m] for m in ('mean', 'proj', 'mean+modes3', 'proj+modes3')}
            extra['bid'] = r['bid']
            extra['folds'] = r['folds']
            if window == 'causal':
                extra['two_stage'] = two_stage(W, y, window, 3, clf)
                extra['pcmap'] = partial_corr_map(W, y, n_shift=min(n_shift, 200), seed=seed)
        return (t, window, use_gbm), r['rows'], extra

    jobs_list = [(t, w, False) for t in targets for w in windows] + ([(t, w, True) for t in targets for w in windows] if gbm else [])
    out = Parallel(n_jobs=jobs)(delayed(job)(*j) for j in jobs_list)
    rows, extras = [], {}
    for key, rs, ex in out:
        rows += rs
        extras[key] = ex
    tab = pd.DataFrame(rows)
    tab.insert(0, 'group', P['group'])
    tab.insert(0, 'worm', P['name'])
    # mode stability: correlation of each fold's mode with the reference
    stab = {}
    for (t, w, g), ex in extras.items():
        if not g and 'folds' in ex and ex['folds']:
            stab[f'{t}|{w}'] = np.array([[abs(np.corrcoef(W['V0'][:, j], f['V'][:, j])[0, 1]) for j in range(K_MAX)] for f in ex['folds']])
    res = dict(table=tab, V0=W['V0'], var0=W['var0'], level_r2=W['level_r2'], x=W['x'], m0=W['m0'], c0=_nan_proj(W['R'], W['V0']), stability=stab,
               preds={f'{t}|{w}': ex['pred'] for (t, w, g), ex in extras.items() if not g},
               bids={f'{t}|{w}': ex['bid'] for (t, w, g), ex in extras.items() if not g},
               two_stage={t: ex['two_stage'] for (t, w, g), ex in extras.items() if not g and 'two_stage' in ex},
               pcmap={t: ex['pcmap'] for (t, w, g), ex in extras.items() if not g and 'pcmap' in ex},
               u={f'{t}|{w}': np.array([f['u'] for f in ex['folds']]) for (t, w, g), ex in extras.items() if not g and ex['folds']})
    h = tab[(tab.window == 'causal') & (~tab.gbm)]
    log(f"  [{P['name']}] causal added R² (mean+modes3 − mean): " +
        ', '.join(f"{t} {h[(h.target == t) & (h.model == 'mean+modes3')].added_vs_mean.iloc[0]:+.3f}" for t in targets if ((h.target == t) & (h.model == 'mean+modes3')).any()))
    return res


# ----------------------------------------------------------------------------- power
def inject_power(preps: dict, seps: dict, targets=('vel_lp', 'speed_lp'), gs=INJECT_G, window: str = 'causal',
                 n_shift: int = 50, seed: int = 0, jobs: int = 1, log=print) -> pd.DataFrame:
    """Add g·SD(b)·z(t) to the real behaviour, z = the mode-1 time course orthogonalised to the lagged level
    (pure 'space'), and test mean+modes3 vs mean with the surrogate null. Rows per (worm, target, g)."""
    from joblib import Parallel, delayed
    sens = [n for n in st.fit_names(preps) if preps[n]['group'] == 'g5ht']

    def one(n, t, g):
        P, sep = preps[n], seps[n]
        W = prep_worm(P, sep)
        dt = W['dt']
        c1 = _nan_proj(W['R'], W['V0'])[:, 0]
        Xm = lag_matrix(W['m0'], dt, LAGS[window])
        ok = np.isfinite(Xm).all(1) & np.isfinite(c1)
        coef, b0 = kd.ridge_coef(Xm[ok], c1[ok], 1.0)
        z = np.full(len(c1), np.nan)
        z[ok] = c1[ok] - (b0 + Xm[ok] @ coef)
        z = (z - np.nanmean(z)) / np.nanstd(z)
        y0 = P['T'][t].to_numpy(float)
        y = y0 + g * np.nanstd(y0) * np.where(np.isfinite(z), z, 0.0)
        r = run_target(W, y, window, n_shift=n_shift, seed=seed, models=['mean', 'proj', 'mean+modes1', 'mean+modes3'])
        out = {'worm': n, 'target': t, 'g': g, 'r2_mean': [x for x in r['rows'] if x['model'] == 'mean'][0]['r2'], 'sd_y': float(np.nanstd(y0))}
        for k in (1, 3):
            row = [x for x in r['rows'] if x['model'] == f'mean+modes{k}'][0]
            suf = '' if k == 3 else '_k1'
            out.update({f'r2_modes{suf}': row['r2'], f'added{suf}': row['added_vs_mean'], f'null_surr95{suf}': row['null_surrogate95_vs_mean'],
                        f'p_surr{suf}': row['p_surrogate_vs_mean']})
        return out
    rows = Parallel(n_jobs=jobs)(delayed(one)(n, t, g) for n in sens for t in targets for g in gs)
    log(f'  [power] {len(rows)} fits')
    return pd.DataFrame(rows)


def power_summary(pw: pd.DataFrame, min_frac: float = 5 / 7) -> pd.DataFrame:
    rows = []
    for (t, g), h in pw.groupby(['target', 'g']):
        h = h[np.isfinite(h.added)]                       # worms too short for the CV have no score
        rows.append({'target': t, 'g': g, 'var_frac': g ** 2 / (1 + g ** 2), 'n_worms': len(h),
                     'frac_pos': (h.added > 0).mean(), 'frac_above_null': (h.added > h.null_surr95).mean(),
                     'frac_sig': (h.p_surr < 0.05).mean(), 'mean_added': h.added.mean(), 'mean_null95': h.null_surr95.mean(),
                     'detected': bool((h.added > h.null_surr95).mean() >= min_frac),
                     'frac_above_null_k1': (h.added_k1 > h.null_surr95_k1).mean(), 'mean_added_k1': h.added_k1.mean(),
                     'detected_k1': bool((h.added_k1 > h.null_surr95_k1).mean() >= min_frac)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- cache
def _p(name, cache_dir=CACHE_DIR, tag: str = ''):
    return os.path.join(cache_dir, f'worm{"_" + tag if tag else ""}_{name}.npz')


def save_worm(name: str, res: dict, cache_dir: str = CACHE_DIR, tag: str = ''):
    st.save_npz(res, _p(name, cache_dir, tag))


def load_worms(names, cache_dir: str = CACHE_DIR, tag: str = '') -> dict:
    out = {}
    for n in names:
        if os.path.exists(_p(n, cache_dir, tag)):
            out[n] = st.load_npz(_p(n, cache_dir, tag))
    return out


def load_pooled(cache_dir: str = CACHE_DIR, tag: str = '') -> dict:
    f = os.path.join(cache_dir, f'pooled{"_" + tag if tag else ""}.npz')
    return st.load_npz(f) if os.path.exists(f) else {}


def table(cached: dict) -> pd.DataFrame:
    return pd.concat([d['table'] for d in cached.values()], ignore_index=True) if cached else pd.DataFrame()


# figures: ``from g5ht_analysis.spatial import space_info_figures as sif``


def summary_table(tab: pd.DataFrame, window: str = 'causal', models=('mean+modes3', 'proj+modes3')) -> pd.DataFrame:
    """Per (target, group, model): mean added R² over the level and over the best fixed weighting, with the number
    of worms above their surrogate null (was an inline cell of the spatial-information notebook)."""
    t = tab[(tab.window == window) & (~tab.gbm) & tab.model.isin(models)]
    return (t.groupby(['target', 'group', 'model'])
             .agg(added_mean=('added_vs_mean', 'mean'), n_above_null_mean=('p_surrogate_vs_mean', lambda v: int((v < 0.05).sum())),
                  added_proj=('added_vs_proj', 'mean'), n_above_null_proj=('p_surrogate_vs_proj', lambda v: int((v < 0.05).sum())),
                  n=('worm', 'nunique')).round(3))
