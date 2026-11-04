"""Normalising g5HT sensor and GFP control recordings for pooled analyses, and decoding locomotion across groups
(notebook 03; the fits run with ``g5ht-analysis normalization --stage fit`` under Slurm).

Question: after normalisation, how much of the global signal S(t) is related to locomotion in the sensor worms
compared with the GFP controls (where every fluctuation is motion/registration artifact)? Per-worm z-scoring blows
the small GFP fluctuations up to the sensor's variance, so they can look as behaviour-related as the sensor. Each
normalisation here is one (center, scale) per worm, applied to S, dS/dt and the A-P kymograph:

    raw            x − mean_i                                 (ΔR/R units)
    z_worm         (x − mean_i) / sd_i                        (the usual per-worm z-score)
    z_pooled       (x − mean_i) / sqrt(mean_j sd_j²)          (one SD pooled over every worm of both groups)
    robust_pooled  (x − median_i) / sqrt(mean_j mad_j²)       (median / MAD version of z_pooled)
    snr_noise      (x − mean_i) / noise_i                     (units of the worm's own frame-to-frame noise)
    null_ref       (x − mean_i) / sd(null region)_i           (not in METHODS: null region missing on most worms)
    group_pooled   (x − mean_i) / pooled sd of the worm's group   (negative control: equalises the groups)

Decoding: a time-delay embedding of the normalised S_s and dS (``DEC_LAGS_S``, positive lag = signal before
behaviour; the signal follows movement by tens of seconds, so lags reach 60 s the other way) predicts velocity with
ridge (R², r) on two timescales: ``vel_lp`` (low-passed instantaneous velocity, autocorrelation ~2–4 s) and ``vel_int`` (a causal
exponentially weighted mean of velocity over the past ``TAU_INT`` s, matched to the slow signal), plus a sweep over
the integration time (``TAU_SWEEP``). Schemes: g5ht→g5ht and
gfp→gfp leave-one-worm-out, g5ht→gfp and gfp→g5ht train on the whole group and test on each worm of the other.
Hyper-parameters are chosen by inner leave-one-worm-out. Features are standardised with the *training* set's
statistics, so a global constant (raw vs z_pooled) changes nothing, but per-worm rescaling does. Chance: the target
is circularly shifted (≥ 60 s) against the fixed predictions of each test worm.

    worms = load_all()                                  # cached per-worm tables (--stage cache; common.prepare)
    res = pd.read_csv(RESULTS_CSV)                      # --stage fit
    ndf.kymo_figure(worms, 'z_pooled'); ndf.score_figure(res); ndf.kernel_figure(load_kernels(), 'z_pooled', 'vel_lp')

The worm registry (``ALL``/``SENSOR``/``CONTROL``), the per-worm cache (``build_cache``/``load_worm``/``load_all``/
``add_behaviour_columns``) and ``lowpass``/``leaky_integral`` moved to ``g5ht_analysis.common`` and are re-exported
here under their old names; the figures are in ``normalization_figures``.

Behaviour variables (``add_behaviour_columns``, all on the volume clock, fs ≈ 1.9 Hz): ``vel_lp`` (velocity low-passed
with a zero-phase Butterworth), ``speed_lp`` = |vel_lp|, ``head_curv_lp`` and ``head_move`` = |d head_curv_lp/dt|
(low-passed again). Forward / pause / reverse states are recomputed from ``vel_lp``.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from ..common import registry as _registry
from ..common.paths import cache_dir
from ..common.prepare import (BEHAVIOUR_UNITS, BEHAVIOUR_VARS, CORE_BEHAVIOUR_VARS, D_COLS,  # noqa: F401
                              LP_CUTOFF_HZ, PREP, SWEEP_TARGETS, TAU_INT, TAU_SWEEP, add_behaviour_columns, build_cache, by_group, int_col, load_all, load_worm,
                              sweep_tau)
from ..common.signals import leaky_integral, lowpass  # noqa: F401
from ..common.stats import auc_rank as _auc
from ..common.style import GROUP_COLORS, GROUPS, SCHEME_COLORS, STATE_COLORS  # noqa: F401

CACHE_DIR = cache_dir('normalization')
RESULTS_CSV = os.path.join(CACHE_DIR, 'results.csv')
STATS_CSV = os.path.join(CACHE_DIR, 'worm_stats.csv')
PREDS_NPZ = os.path.join(CACHE_DIR, 'predictions.npz')
KERNELS_NPZ = os.path.join(CACHE_DIR, 'kernels.npz')
KSIM_CSV = os.path.join(CACHE_DIR, 'kernel_similarity.csv')

# the registry (worms.csv): {name: (nd2, group)} as the old norm_decode.ALL; SENSOR / CONTROL {name: nd2}
SENSOR = dict(_registry.SENSOR)
CONTROL = dict(_registry.CONTROL)
ALL = _registry.legacy_all()

# 'null_ref' (scale by the null-region SD) is defined in norm_table but left out: null_region_t is missing for every
# GFP control and 4 of the 9 sensor worms
METHODS = ('raw', 'z_worm', 'z_pooled', 'robust_pooled', 'snr_noise', 'group_pooled')
METHOD_LABELS = {'raw': 'raw ΔR/R (centred)', 'z_worm': 'per-worm z', 'z_pooled': 'own mean / pooled SD',
                 'robust_pooled': 'own median / pooled MAD', 'snr_noise': 'units of own noise',
                 'null_ref': 'units of own null region', 'group_pooled': 'group-pooled SD (neg. ctrl)'}
TARGETS = ('vel_lp', 'vel_int')
# low-pass cutoffs (Hz) on the volume clock (fs ≈ 1.9 Hz, Nyquist ≈ 0.95 Hz); justified by lowpass_figure:
# velocity / speed keep changes slower than ~5 s; head curvature keeps the ~0.3–0.5 Hz head swings; head movement is
# the smooth envelope of |d head curvature / dt|
DEC_VARS = tuple(CORE_BEHAVIOUR_VARS)       # pumping (only some worms) is not decoded


DEC_TARGETS = {v: (v, int_col(v)) for v in DEC_VARS}          # decoding targets per behaviour variable
# 'all' = leave-one-worm-out over every worm of both groups: one shared model in shared units, so a worm whose
# signal is small gets small predictions (a scale-sensitive decoding score)
SCHEMES = (('g5ht', 'g5ht'), ('g5ht', 'gfp'), ('gfp', 'gfp'), ('gfp', 'g5ht'), ('all', 'g5ht'), ('all', 'gfp'))
LAGS_S = np.arange(-30.0, 30.1, 2.0)
DEC_LAGS_S = np.arange(-60.0, 30.1, 2.0)      # decoding: the signal up to 60 s after, 30 s before the behaviour
FEATURES = ('S_s', 'dS')
ALPHAS = np.logspace(-2, 4, 7)          # ridge
CS = np.logspace(-4, 1, 6)              # logistic


# ----------------------------------------------------------------------------- normalisation
def _mad(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def worm_stats(worms: dict, signal: str = 'S') -> pd.DataFrame:
    """Per-worm location and spread of ``signal`` ('S' = global_zmip, 'K' = the kymograph's A-P mean): mean,
    median, SD, MAD, frame-to-frame noise (MAD of the first difference / √2) and the null-region SD."""
    rows = []
    for n, W in worms.items():
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            x = W['D']['S'].to_numpy(float) if signal == 'S' else np.nanmean(W['kymo'], 1)
        f = x[np.isfinite(x)]
        rows.append({'worm': n, 'group': W['group'], 'n': f.size, 'duration_s': f.size * W['dt'],
                     'mean': f.mean(), 'median': np.median(f), 'sd': f.std(), 'mad': _mad(f),
                     'noise': _mad(np.diff(x)) / np.sqrt(2), 'null_sd': np.nanstd(W['null_region'])})
    T = pd.DataFrame(rows).set_index('worm')
    T['sd_over_noise'] = T['sd'] / T['noise']
    T['sd_over_null'] = T['sd'] / T['null_sd']
    return T


def norm_table(stats: pd.DataFrame, method: str) -> pd.DataFrame:
    """(center kind, scale) per worm for one method, from ``worm_stats``."""
    pooled = lambda v: np.sqrt(np.mean(v ** 2))                                   # noqa: E731
    s = {'raw': pd.Series(1.0, index=stats.index),
         'z_worm': stats['sd'],
         'z_pooled': pd.Series(pooled(stats['sd']), index=stats.index),
         'robust_pooled': pd.Series(pooled(stats['mad']), index=stats.index),
         'snr_noise': stats['noise'],
         'null_ref': stats['null_sd'],
         'group_pooled': stats.groupby('group')['sd'].transform(pooled)}[method]
    return pd.DataFrame({'center': stats['median'] if method == 'robust_pooled' else stats['mean'], 'scale': s,
                         'group': stats['group']})


def normalise_worm(W: dict, row, kymo_row=None, robust: bool = False) -> dict:
    """Normalised copies: D (S, S_s centred and scaled, dS scaled) and the kymograph (each A-P column centred on
    its own mean/median, scaled with the kymograph's own (center, scale) row when given)."""
    D = W['D'].copy()
    D['S'] = (D['S'] - row.center) / row.scale
    D['S_s'] = (D['S_s'] - row.center) / row.scale
    D['dS'] = D['dS'] / row.scale
    out = dict(W, D=D)
    if kymo_row is not None:
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            k = W['kymo']
            c = np.nanmedian(k, 0, keepdims=True) if robust else np.nanmean(k, 0, keepdims=True)
            out['kymo'] = (k - c) / kymo_row.scale
    return out


def normalise_all(worms: dict, method: str) -> dict:
    tS = norm_table(worm_stats(worms, 'S'), method)
    tK = norm_table(worm_stats(worms, 'K'), method)
    return {n: normalise_worm(W, tS.loc[n], tK.loc[n], robust=method == 'robust_pooled') for n, W in worms.items()}


# ----------------------------------------------------------------------------- decoding
def lag_design(D: pd.DataFrame, dt: float, cols=FEATURES, lags_s=LAGS_S) -> np.ndarray:
    """(T, len(cols)·len(lags)) time-delay embedding; column j of feature c = c(t − lag_j) (positive lag = the
    signal before the behaviour). Rows reaching outside the recording or into a NaN are NaN."""
    k = np.round(np.asarray(lags_s) / dt).astype(int)
    return np.column_stack([D[c].shift(int(L)).to_numpy(float) for c in cols for L in k])


def _is_clf(target: str) -> bool:
    return target == 'is_reverse'


def metrics(target: str, y: np.ndarray, p: np.ndarray) -> dict:
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if ok.sum() < 20:
        return {'r2': np.nan, 'r': np.nan} if not _is_clf(target) else {'auc': np.nan, 'brier': np.nan}
    if not _is_clf(target):
        sst = np.sum((y - y.mean()) ** 2)
        return {'r2': 1 - np.sum((y - p) ** 2) / sst if sst > 0 else np.nan,
                'r': np.corrcoef(y, p)[0, 1] if p.std() > 0 and y.std() > 0 else np.nan}
    return {'auc': _auc(y, p), 'brier': np.mean((y - p) ** 2)}


class _Primary(dict):
    def __missing__(self, key):
        return ('r2', 'r')


PRIMARY = _Primary(is_reverse=('auc',))      # every velocity target: R² and r


def _make_model(target: str, hp: float):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = LogisticRegression(C=hp, max_iter=2000) if _is_clf(target) else Ridge(alpha=hp)
    return make_pipeline(StandardScaler(), m)


def _predict(model, target: str, X: np.ndarray) -> np.ndarray:
    p = np.full(X.shape[0], np.nan)
    ok = np.isfinite(X).all(1)
    if ok.any():
        p[ok] = model.predict_proba(X[ok])[:, 1] if _is_clf(target) else model.predict(X[ok])
    return p


def _stack(XY: dict, names, target):
    X = np.vstack([XY[n][0] for n in names])
    y = np.concatenate([XY[n][1][target] for n in names])
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    return X[ok], y[ok]


def _fit(XY, names, target, hp):
    X, y = _stack(XY, names, target)
    if y.size < 20 or (_is_clf(target) and np.unique(y).size < 2):
        return None
    return _make_model(target, hp).fit(X, y)


def choose_hp(XY: dict, names: list, target: str) -> float:
    """Inner leave-one-worm-out over ``names``: the hyper-parameter with the best mean held-out R² / AUC."""
    grid = CS if _is_clf(target) else ALPHAS
    if len(names) < 3:
        return float(grid[len(grid) // 2])
    key = 'auc' if _is_clf(target) else 'r2'
    score = []
    for hp in grid:
        s = []
        for held in names:
            m = _fit(XY, [n for n in names if n != held], target, hp)
            if m is not None:
                s.append(metrics(target, XY[held][1][target], _predict(m, target, XY[held][0]))[key])
        score.append(np.nanmean(s) if np.isfinite(s).any() else -np.inf)
    return float(grid[int(np.nanargmax(score))])


def shift_null(target, y, p, dt, n_shift=200, min_shift_s=60.0, rng=None) -> dict:
    """Metrics of fixed predictions against the target circularly shifted by ≥ ``min_shift_s``."""
    rng = rng or np.random.default_rng(0)
    n = y.size
    m = int(round(min_shift_s / dt))
    if n <= 2 * m:
        m = n // 4
    shifts = rng.integers(m, n - m, size=n_shift)
    rows = [metrics(target, np.roll(y, s), p) for s in shifts]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def _design(worms_n: dict, target: str) -> dict:
    return {n: (lag_design(W['D'], W['dt'], lags_s=DEC_LAGS_S), {target: W['D'][target].to_numpy(float)}, W['dt'])
            for n, W in worms_n.items()}


def _row(method, target, train, test, worm, hp, y, p, dt, n_shift, rng):
    r = {'method': method, 'target': target, 'scheme': f'{train}>{test}', 'train': train, 'test': test,
         'worm': worm, 'hp': hp, 'n': int((np.isfinite(y) & np.isfinite(p)).sum())}
    r.update(metrics(target, y, p))
    null = shift_null(target, y, p, dt, n_shift, rng=rng)
    for k in PRIMARY[target]:
        v = null[k][np.isfinite(null[k])]
        r[f'null_mean_{k}'] = v.mean() if v.size else np.nan
        r[f'null_95_{k}'] = np.percentile(v, 95) if v.size else np.nan
        r[f'p_{k}'] = (1 + np.sum(v >= r[k])) / (1 + v.size) if v.size and np.isfinite(r[k]) else np.nan
        r[f'excess_{k}'] = r[k] - r[f'null_95_{k}']           # > 0: above the 95th percentile of chance
    return r


def run_method(worms: dict, method: str, target: str, n_shift: int = 200, n_boot: int = 100, seed: int = 0):
    """Every scheme for one (method, target): rows of results, held-out predictions, and the whole-group kernels
    with their worm bootstraps."""
    rng = np.random.default_rng(seed)
    XY = _design(normalise_all(worms, method), target)
    rows, preds = [], {}
    for train, test in SCHEMES:
        tr_names = list(worms) if train == 'all' else by_group(worms, train)
        te_names = by_group(worms, test)
        if not tr_names or not te_names:
            continue
        if train == test or train == 'all':
            for held in te_names:
                others = [n for n in tr_names if n != held]
                if not others:
                    continue
                hp = choose_hp(XY, others, target)
                m = _fit(XY, others, target, hp)
                p = _predict(m, target, XY[held][0]) if m is not None else np.full(len(XY[held][0]), np.nan)
                preds[f'{method}|{target}|{train}>{test}|{held}'] = p
                rows.append(_row(method, target, train, test, held, hp, XY[held][1][target], p, XY[held][2], n_shift, rng))
        else:
            hp = choose_hp(XY, tr_names, target)
            m = _fit(XY, tr_names, target, hp)
            for held in te_names:
                p = _predict(m, target, XY[held][0]) if m is not None else np.full(len(XY[held][0]), np.nan)
                preds[f'{method}|{target}|{train}>{test}|{held}'] = p
                rows.append(_row(method, target, train, test, held, hp, XY[held][1][target], p, XY[held][2], n_shift, rng))
    kernels = {}
    nf, nl = len(FEATURES), len(DEC_LAGS_S)
    for g in GROUPS:
        names = by_group(worms, g)
        if not names:
            continue
        hp = choose_hp(XY, names, target)
        m = _fit(XY, names, target, hp)
        kernels[f'{method}|{target}|{g}'] = m[-1].coef_.reshape(nf, nl) if m is not None else np.full((nf, nl), np.nan)
        boot = np.full((n_boot, nf, nl), np.nan)
        for b in range(n_boot):
            mb = _fit(XY, list(rng.choice(names, len(names), replace=True)), target, hp)
            if mb is not None:
                boot[b] = mb[-1].coef_.reshape(nf, nl)
        kernels[f'{method}|{target}|{g}|boot'] = boot
    return rows, preds, kernels


def _cos(a, b):
    a, b = a.ravel(), b.ravel()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 and np.isfinite(d) else np.nan


def kernel_similarity(kernels: dict) -> pd.DataFrame:
    """Cosine similarity of the g5ht and gfp readout kernels: whole-group fits, bootstrap 95% interval of
    g5ht-vs-gfp, and the within-group reference (pairs of bootstrap kernels of the same group)."""
    rows = []
    for key in sorted(k for k in kernels if k.endswith('|g5ht')):
        method, target, _ = key.split('|')
        kg, kc = kernels.get(f'{method}|{target}|g5ht'), kernels.get(f'{method}|{target}|gfp')
        if kc is None:
            continue
        bg, bc = kernels[f'{method}|{target}|g5ht|boot'], kernels[f'{method}|{target}|gfp|boot']
        cross = np.array([_cos(a, b) for a, b in zip(bg, bc)])
        wg = np.array([_cos(a, b) for a, b in zip(bg[::2], bg[1::2])])
        wc = np.array([_cos(a, b) for a, b in zip(bc[::2], bc[1::2])])
        q = lambda v, p: np.nanpercentile(v, p) if np.isfinite(v).any() else np.nan   # noqa: E731
        rows.append({'method': method, 'target': target, 'cos_g5ht_gfp': _cos(kg, kc),
                     'cos_boot_lo': q(cross, 2.5), 'cos_boot_hi': q(cross, 97.5),
                     'within_g5ht': np.nanmedian(wg), 'within_gfp': np.nanmedian(wc)})
    return pd.DataFrame(rows)


def save_results(rows, preds, kernels, cache_dir: str = CACHE_DIR):
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(cache_dir, 'results.csv'), index=False)
    np.savez_compressed(os.path.join(cache_dir, 'predictions.npz'), **{k: v.astype(np.float32) for k, v in preds.items()})
    np.savez_compressed(os.path.join(cache_dir, 'kernels.npz'), **kernels)
    kernel_similarity(kernels).to_csv(os.path.join(cache_dir, 'kernel_similarity.csv'), index=False)
    return res


def load_kernels(path: str = KERNELS_NPZ) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def load_predictions(path: str = PREDS_NPZ) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def sanity_checks(res: pd.DataFrame) -> pd.DataFrame:
    """raw and z_pooled differ by a global constant, so every score must agree (the training-set standardisation
    absorbs it); and the circular-shift null should sit at R² ≤ 0, r ≈ 0, AUC ≈ 0.5."""
    key = ['target', 'scheme', 'worm']
    a = res[res.method == 'raw'].set_index(key)
    b = res[res.method == 'z_pooled'].set_index(key)
    rows = []
    for k in ('r2', 'r', 'auc'):
        if k in a and k in b:
            d = (a[k] - b[k]).abs()
            rows.append({'check': f'|raw − z_pooled| {k} (max)', 'value': d.max()})
    for k in ('r2', 'r', 'auc'):
        c = f'null_mean_{k}'
        if c in res:
            rows.append({'check': f'shift-null mean {k}', 'value': res[c].mean()})
    return pd.DataFrame(rows).set_index('check')


def summary_table(res: pd.DataFrame) -> pd.DataFrame:
    """Per method and metric: mean score of each scheme; the sensor-vs-control separation
    (g5ht>g5ht − gfp>gfp, Mann-Whitney p); the transfer drop on sensor test worms (g5ht>g5ht − gfp>g5ht, paired
    Wilcoxon p) and on control test worms (gfp>gfp − g5ht>gfp)."""
    from scipy.stats import mannwhitneyu, wilcoxon
    rows = []
    for (method, target), R in res.groupby(['method', 'target'], sort=False):
        for k in PRIMARY[target]:
            P = R.pivot_table(index='worm', columns='scheme', values=k)
            r = {'method': method, 'target': target, 'metric': k}
            for s in SCHEME_COLORS:
                r[s] = P[s].mean() if s in P else np.nan

            def _p(fn, x, y):
                x, y = np.asarray(x, float), np.asarray(y, float)
                try:
                    return fn(x, y).pvalue
                except ValueError:
                    return np.nan
            if {'g5ht>g5ht', 'gfp>gfp'} <= set(P):
                x, y = P['g5ht>g5ht'].dropna(), P['gfp>gfp'].dropna()
                r['separation'] = x.mean() - y.mean()
                r['p_separation'] = _p(lambda a, b: mannwhitneyu(a, b, alternative='greater'), x, y)
            if {'g5ht>g5ht', 'gfp>g5ht'} <= set(P):
                Q = P[['g5ht>g5ht', 'gfp>g5ht']].dropna()
                r['drop_on_g5ht'] = (Q['g5ht>g5ht'] - Q['gfp>g5ht']).mean()
                r['p_drop_on_g5ht'] = _p(lambda a, b: wilcoxon(a, b, alternative='greater'), Q['g5ht>g5ht'], Q['gfp>g5ht'])
            if {'gfp>gfp', 'g5ht>gfp'} <= set(P):
                Q = P[['gfp>gfp', 'g5ht>gfp']].dropna()
                r['drop_on_gfp'] = (Q['gfp>gfp'] - Q['g5ht>gfp']).mean()
            if {'all>g5ht', 'all>gfp'} <= set(P):                 # one shared model: amplitude-sensitive
                x, y = P['all>g5ht'].dropna(), P['all>gfp'].dropna()
                r['pooled_separation'] = x.mean() - y.mean()
                r['p_pooled_separation'] = _p(lambda a, b: mannwhitneyu(a, b, alternative='greater'), x, y)
            rows.append(r)
    return pd.DataFrame(rows).set_index(['target', 'metric', 'method'])


# ----------------------------------------------------------------------------- plot helpers (figures: normalization_figures)
def _t(W):
    return W['D']['t'].to_numpy(float)


SHADE = False          # forward / reverse shading behind time series; set nd.SHADE = True (or pass shade=True)


def tight_x(ax, t=None):
    """x-limits at the first and last *finite* data point of the lines drawn on ``ax`` (falls back to ``t``): no
    white space at either end of a time series, even when the trace starts or ends in NaN. Call after plotting."""
    lo, hi = np.inf, -np.inf
    for ln in ax.get_lines():
        x, y = (np.asarray(v, float) for v in ln.get_data())
        if x.size < 3:
            continue
        m = np.isfinite(x) & np.isfinite(y)
        if m.any():
            lo, hi = min(lo, x[m].min()), max(hi, x[m].max())
    if not np.isfinite(lo) and t is not None:
        t = np.asarray(t, float)
        t = t[np.isfinite(t)]
        lo, hi = (t[0], t[-1]) if t.size else (lo, hi)
    if np.isfinite(lo) and hi > lo:
        ax.set_xlim(lo, hi)



def _shade_states(ax, W, alpha=0.35, shade=None):
    """Blue = forward, red = reverse; drawn only when ``shade`` (default: the module flag SHADE) is true."""
    if not (SHADE if shade is None else shade):
        return
    t, st = _t(W), W['D']['state'].to_numpy(float)
    for k in (1, -1):
        ax.fill_between(t, 0, 1, where=st == k, color=STATE_COLORS[k], alpha=alpha, lw=0, step='mid',
                        transform=ax.get_xaxis_transform())


def load_check(worms: dict) -> pd.DataFrame:
    """One row per worm: volumes, duration, NaN fractions, reverse fraction, encounter, kymograph size."""
    rows = []
    for n, W in worms.items():
        D = W['D']
        rows.append({'worm': n, 'group': W['group'], 'file': os.path.basename(W['path']), 'volumes': len(D),
                     'duration_s': round(len(D) * W['dt'], 1), 'encounter_s': W['t_enc'],
                     'nan_S': np.mean(~np.isfinite(D.S)), 'nan_vel': np.mean(~np.isfinite(D.vel_lp)),
                     'nan_head': np.mean(~np.isfinite(D.head_curv)),
                     'bad_frames': np.mean(~W['frame_ok']), 'frac_forward': np.nanmean(D.is_forward),
                     'frac_reverse': np.nanmean(D.is_reverse), 'frac_pause': np.nanmean(D.is_pause),
                     'kymo_cols': W['kymo'].shape[1]})
    return pd.DataFrame(rows).set_index('worm')



TARGET_LABELS = {'is_reverse': 'reversal',
                 **{v: f'{BEHAVIOUR_VARS[v]} (instantaneous, low-passed)' for v in BEHAVIOUR_VARS},
                 **{int_col(v): f'{BEHAVIOUR_VARS[v]} integrated over {TAU_INT:g} s' for v in BEHAVIOUR_VARS}}


def honest_table(res: pd.DataFrame, method: str = 'z_pooled', metric: str = 'r') -> pd.DataFrame:
    """Per target and scheme: mean score, mean shift-null 95th percentile, mean excess over it and the fraction of
    test worms that beat their own null (p < 0.05)."""
    R = res[res.method == method]
    g = R.groupby(['target', 'scheme'], sort=False)
    return pd.DataFrame({metric: g[metric].mean(), 'null95': g[f'null_95_{metric}'].mean(),
                         'excess': g[f'excess_{metric}'].mean(),
                         'frac_sig': g[f'p_{metric}'].apply(lambda p: np.mean(p < 0.05)), 'n_worms': g.size()})

# ----------------------------------------------------------------------------- summaries that lived in the notebook
def acorr_time(x, dt: float) -> float:
    """1/e autocorrelation time (s) of a trace (notebook 03 section 5b: S changes over tens of seconds, velocity
    within seconds, so only the integrated velocity target can be matched by a readout of S)."""
    x = np.nan_to_num(np.asarray(x, float) - np.nanmean(x))
    c = np.correlate(x, x, 'full')[x.size - 1:]
    c = c / c[0]
    return float(np.argmax(c < 1 / np.e) * dt)


def acorr_table(worms: dict) -> pd.DataFrame:
    """Per worm: the 1/e autocorrelation time of S_s, vel_lp and vel_int (s)."""
    return pd.DataFrame({n: {'S (s)': acorr_time(W['D'].S_s.to_numpy(), W['dt']),
                             'velocity (s)': acorr_time(W['D'].vel_lp.to_numpy(), W['dt']),
                             'vel_int (s)': acorr_time(W['D'].vel_int.to_numpy(), W['dt'])}
                         for n, W in worms.items()}).T


def summary_enc_vars(enc_vars: pd.DataFrame) -> pd.DataFrame:
    """Per group and behaviour variable: mean CV R² of the one-integrator model, how many worms beat their null,
    and the median τ (notebook 03 section 4.1)."""
    ev = enc_vars.assign(sig=enc_vars.p_frac_beh < 0.05)
    return ev.groupby(['group', 'var']).agg(mean_cv_r2=('frac_beh', 'mean'), n_sig=('sig', 'sum'),
                                            n=('sig', 'size'), median_tau=('tau', 'median'))

