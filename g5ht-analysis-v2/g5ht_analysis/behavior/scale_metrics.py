"""Amplitude-carrying readouts of signal ↔ velocity coupling (section 5 of ``normalization_decoding_20261022.ipynb``;
the fits run in ``run_norm_decode.py --stage couple``).

Decoding scores (r, AUC, R² after training-set standardisation) do not change when one worm's signal is multiplied
by a constant, so a GFP worm with a tiny velocity-locked signal can score like a sensor worm. The readouts here
are measured in *signal* units and scale with the worm's amplitude. The only behavioural variable is velocity
(forward/reverse onsets for the triggered averages are velocity threshold crossings):

    A. encoding    velocity → S, cross-validated within worm (contiguous blocks, scored after removing each
                   block's mean). Two models, simplest first:
                     leaky   M1: S ≈ g · LI_τ(v) + c, LI = causal exponentially weighted mean of velocity (τ, g)
                     filter  M2: ridge on a basis of causal (τ = 2…80 s) and acausal (5, 20 s) exponential filters
                             of velocity, read out as an effective kernel h(lag)
                   sd_beh = sqrt(explained variance) = how much signal velocity accounts for; frac_beh = CV R²
    B. budget      per worm, var(S) split into velocity-explained (above the shift null), residual, noise and drift
    C. triggered   S around reverse / forward onsets; amplitude = mean(0…+20 s) − mean(−20…−5 s)
    D. gain        ΔS per SD of velocity at the best lag

Everything is computed once in ΔR/R (worm mean removed). Each readout is linear in S, so a normalisation method
just divides by its per-worm scale (``rescale``); the 'z_pooled' numbers are ΔR/R over one global constant.
Lags: velocity at t − L predicts S at t, so positive L = velocity before the signal.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from ..common.signals import fill_short_gaps as _fill_short_gaps
from ..common.stats import block_centre
from . import normalization as nd

ENC_CSV = os.path.join(nd.CACHE_DIR, 'encoding.csv')
ENC_NPZ = os.path.join(nd.CACHE_DIR, 'encoding_preds.npz')
ENC_NULL_NPZ = os.path.join(nd.CACHE_DIR, 'encoding_null.npz')
ENC_KERNEL_NPZ = os.path.join(nd.CACHE_DIR, 'encoding_kernels.npz')
ETA_CSV = os.path.join(nd.CACHE_DIR, 'eta.csv')
ETA_NPZ = os.path.join(nd.CACHE_DIR, 'eta_traces.npz')
GAIN_CSV = os.path.join(nd.CACHE_DIR, 'gain.csv')

MODELS = ('leaky', 'filter')                    # the encoding models of section 6
ENC_MODELS = MODELS + ('split',)               # also fitted: the direction split for the movement-dependence test (6f)
# 'setpoint' / 'setpoint_drive' (state set points) remain available through encode_worm but are not run by default
MODEL_LABELS = {'leaky': 'M1 leaky integrator (τ, g)', 'filter': 'M2 linear filter (8 exp. bases)',
                'split': 'M1-split: forward / reverse velocity integrated separately',
                'setpoint': 'M4a state set points (fwd / pause / rev, shared τ)',
                'setpoint_drive': 'M4b set points + forward / reverse velocity drive'}
MODEL_SHORT = {'leaky': 'M1', 'filter': 'M2', 'split': 'M1-split', 'setpoint': 'M4a', 'setpoint_drive': 'M4b'}
# per-model coefficient names (raw units: velocity terms per GAIN_UNIT, set points in signal units vs pause)
COEFS = {'leaky': ('gain',), 'split': ('g_fwd', 'g_rev'), 'setpoint': ('mu_fwd', 'mu_rev'),
         'setpoint_drive': ('mu_fwd', 'mu_rev', 'g_fwd', 'g_rev')}
LEAKY_TAUS = np.array([2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0])
BASIS_CAUSAL = (2.0, 5.0, 10.0, 20.0, 40.0, 80.0)
BASIS_ACAUSAL = (5.0, 20.0)
KERNEL_LAGS_S = np.arange(-60.0, 150.1, 1.0)
GAIN_UNIT = 0.01                # mm/s: the M1 gain is ΔS per 0.01 mm/s (10 µm/s) of recent mean velocity
ENC_ALPHAS = np.logspace(-1, 5, 7)
N_BLOCKS = 5
GAP_S = 30.0
MAX_GAP_S = 5.0
ETA_WIN_S = (-30.0, 30.0)
ETA_BASE_S = (-20.0, -5.0)
ETA_RESP_S = (0.0, 20.0)
EVENTS = {'reverse': -1, 'forward': 1}


# ----------------------------------------------------------------------------- inputs
def signal_table(W: dict) -> pd.DataFrame:
    """Per-volume table for the coupling readouts: y = S in ΔR/R (gaps ≤ MAX_GAP_S filled, worm mean removed),
    y_raw = the same without removing the mean, the low-passed behaviour variables (``nd.BEHAVIOUR_VARS``), the
    velocity-threshold state and its indicators."""
    D = W['D']
    y = _fill_short_gaps(D['S'].to_numpy(float), int(round(MAX_GAP_S / W['dt'])))
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        T = pd.DataFrame({'y': y - np.nanmean(y), 'y_raw': y, 'state': D['state'].to_numpy(float),
                          **{c: D[c].to_numpy(float) for c in nd.BEHAVIOUR_VARS},
                          **{c: D[c].to_numpy(float) for c in ('is_forward', 'is_pause', 'is_reverse')}})
    T.attrs['dt'] = W['dt']
    return T


def acausal_integral(v, dt, tau):
    """Exponentially weighted mean of *future* velocity (the signal leading behaviour)."""
    return nd.leaky_integral(np.asarray(v, float)[::-1], dt, tau)[::-1]


def vel_basis(v, dt) -> np.ndarray:
    """(T, 8) M2 design: causal leaky integrals of velocity at BASIS_CAUSAL and acausal ones at BASIS_ACAUSAL."""
    return np.column_stack([nd.leaky_integral(v, dt, t) for t in BASIS_CAUSAL] +
                           [acausal_integral(v, dt, t) for t in BASIS_ACAUSAL])


def basis_kernels(dt, lags_s=KERNEL_LAGS_S) -> np.ndarray:
    """(8, L) impulse responses of the basis filters (weight per second on velocity at lag L; positive L = the
    past), so a coefficient vector β gives the effective kernel h = β @ basis_kernels."""
    L = np.asarray(lags_s)
    rows = [np.where(L >= 0, np.exp(-L / t) / t, 0.0) for t in BASIS_CAUSAL]
    rows += [np.where(L <= 0, np.exp(L / t) / t, 0.0) for t in BASIS_ACAUSAL]
    return np.array(rows)


# ----------------------------------------------------------------------------- A. encoding
def _null_stats(v, obs) -> tuple:
    """(mean, 95th pct, one-sided p) of a null sample; NaN when it is empty (e.g. a recording too short to fit)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan, np.nan
    return v.mean(), np.percentile(v, 95), ((1 + np.sum(v >= obs)) / (1 + v.size) if np.isfinite(obs) else np.nan)


def _ridge_path(Xtr, ytr, Xte, alphas):
    """Held-out predictions of standardised-feature ridge for every alpha (one SVD)."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    Uy = U.T @ (ytr - ym)
    BV = B @ Vt.T
    return np.stack([ym + BV @ (s / (s ** 2 + a) * Uy) for a in alphas])


def _blocked_cv(X, y, dt, alphas=ENC_ALPHAS, n_blocks=N_BLOCKS, gap_s=GAP_S):
    """CV predictions (n_alpha, T) from contiguous blocks, training excluding ``gap_s`` around the test block, and
    the test-block id of every frame (−1 = not tested)."""
    T = y.size
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    gap = int(round(gap_s / dt))
    pred = np.full((len(alphas), T), np.nan)
    bid = np.full(T, -1)
    idx = np.arange(T)
    for b, blk in enumerate(np.array_split(idx, n_blocks)):
        te = blk[ok[blk]]
        tr = ok & ((idx < blk[0] - gap) | (idx > blk[-1] + gap))
        if te.size == 0 or tr.sum() < max(30, X.shape[1] // 2):
            continue
        pred[:, te] = _ridge_path(X[tr], y[tr], X[te], alphas)
        bid[te] = b
    return pred, bid


def _block_centre(v, bid):          # = common.stats.block_centre (kept as the local name)
    return block_centre(v, bid)


def _score(cv, y):
    """Best alpha by within-block CV R² (S and prediction each centred on the test block's own mean: the slow
    drift between ~100 s blocks is not predictable from behaviour and would otherwise swamp the score).
    Returns (R², explained SD = sqrt(max(SST − SSE, 0) / n), alpha index, prediction shifted to the block means
    of S for display)."""
    pred, bid = cv
    yc = _block_centre(y, bid)
    best = (-np.inf, np.nan, -1)
    for i, p in enumerate(pred):
        pc = _block_centre(p, bid)
        m = np.isfinite(pc) & np.isfinite(yc)
        if m.sum() < 30:
            continue
        sst, sse = np.sum(yc[m] ** 2), np.sum((yc[m] - pc[m]) ** 2)
        r2 = 1 - sse / sst
        if r2 > best[0]:
            best = (r2, np.sqrt(max(sst - sse, 0.0) / m.sum()), i)
    i = best[2]
    disp = np.full(y.size, np.nan) if i < 0 else _block_centre(pred[i], bid) + (y - yc)
    return best[0], best[1], i, disp


_trapz = getattr(np, 'trapezoid', None) or np.trapz


def _ridge_fit(X, y, alpha):
    """Full-data ridge on standardised features; coefficients returned in the raw feature units."""
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    A = (X - mu) / sd
    beta = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y - y.mean())) / sd
    return beta, y.mean() - mu @ beta


def _candidates(T: pd.DataFrame, model: str, var: str = 'vel_lp'):
    """(designs, labels, alphas). One design per τ (OLS) for the integrator models, the basis with the ridge grid
    for M2. ``var`` is the input of M1 ('leaky'); the other models always use velocity:
      split           LI_τ(v⁺), LI_τ(v⁻)              v⁺ = max(v, 0), v⁻ = max(−v, 0) (reverse speed)
      setpoint        LI_τ(1[fwd]), LI_τ(1[rev])      S relaxes with time constant τ toward a set point per state;
                                                      pause is the reference (the three indicators sum to 1)
      setpoint_drive  both of the above"""
    dt = T.attrs['dt']
    x = T[var].to_numpy(float)
    if model == 'filter':
        return [vel_basis(x, dt)], [None], ENC_ALPHAS
    v = T['vel_lp'].to_numpy(float)
    vp, vm = np.where(np.isfinite(v), np.maximum(v, 0), np.nan), np.where(np.isfinite(v), np.maximum(-v, 0), np.nan)
    fwd, rev = T['is_forward'].to_numpy(float), T['is_reverse'].to_numpy(float)
    LI = lambda a, t: nd.leaky_integral(a, dt, t)                              # noqa: E731
    cols = {'leaky': lambda t: [LI(x, t)],
            'split': lambda t: [LI(vp, t), LI(vm, t)],
            'setpoint': lambda t: [LI(fwd, t), LI(rev, t)],
            'setpoint_drive': lambda t: [LI(fwd, t), LI(rev, t), LI(vp, t), LI(vm, t)]}[model]
    return [np.column_stack(cols(t)) for t in LEAKY_TAUS], list(LEAKY_TAUS), (1e-8,)


def _coef_row(model, beta):
    """Named coefficients: velocity terms per GAIN_UNIT (ΔS per 0.01 mm/s sustained), set points as is."""
    names = COEFS.get(model, ())
    scale = {'gain': GAIN_UNIT, 'g_fwd': GAIN_UNIT, 'g_rev': GAIN_UNIT, 'mu_fwd': 1.0, 'mu_rev': 1.0}
    return {k: b * scale[k] for k, b in zip(names, beta)}


def pkey(worm: str, model: str, var: str = 'vel_lp') -> str:
    """Key of a held-out prediction / null / kernel in the saved npz files."""
    return f'{worm}|{model}' if var == 'vel_lp' else f'{worm}|{model}|{var}'


def _sel(enc: pd.DataFrame, model: str, var: str = 'vel_lp') -> pd.DataFrame:
    """Rows of one (model, input variable); tables without a 'var' column are velocity-only."""
    m = enc.model == model
    return enc[m & (enc['var'] == var)] if 'var' in enc else enc[m]


def _cv_predictions(designs, y, dt, alphas):
    """Stacked blocked-CV predictions over every (design, alpha) candidate, and the block ids."""
    preds, bid = [], None
    for X in designs:
        p, b = _blocked_cv(X, y, dt, alphas=alphas)
        preds.append(p)
        bid = b if bid is None else bid
    return np.vstack(preds), bid


def encode_worm(T: pd.DataFrame, model: str = 'leaky', n_shift: int = 200, min_shift_s: float = 60.0,
                seed: int = 0, var: str = 'vel_lp') -> tuple:
    """Within-worm encoding of S from velocity. sd_beh = the SD of S that the held-out prediction explains (0 when
    it explains nothing), frac_beh = within-block CV R², sd_within = SD of S after removing the block means. The
    candidate (τ for M1, alpha for M2) is picked by the same CV R² in the real fit and in every null fit, so the
    null carries the selection bias too. Null: S circularly shifted ≥ ``min_shift_s`` against velocity, full CV
    refit. Returns (row, held-out prediction, null sd_beh sample, full-data kernel h on KERNEL_LAGS_S)."""
    dt = T.attrs['dt']
    y = T['y'].to_numpy(float)
    designs, labels, alphas = _candidates(T, model, var)
    cv = _cv_predictions(designs, y, dt, alphas)
    r2, sd, ic, p = _score(cv, y)
    m = np.isfinite(p) & np.isfinite(y)
    yc = _block_centre(y, cv[1])
    rng = np.random.default_rng(seed)
    n = y.size
    k = int(round(min_shift_s / dt))
    k = k if n > 2 * k else n // 4
    null_sd, null_r2 = [], []
    for s in rng.integers(k, n - k, size=n_shift):
        ys = np.roll(y, s)
        r, d, _, _ = _score(_cv_predictions(designs, ys, dt, alphas), ys)
        null_sd.append(d)
        null_r2.append(r)
    r2 = r2 if np.isfinite(r2) else np.nan                                # -inf: too few rows to fit
    null_sd, null_r2 = np.array(null_sd, float), np.where(np.isfinite(null_r2), null_r2, np.nan)
    row = {'model': model, 'var': var, 'n': int(m.sum()),
           'sd_total': np.std(y[m]) if m.any() else np.nan,
           'sd_within': np.sqrt(np.nanmean(yc[m] ** 2)) if m.any() else np.nan, 'sd_beh': sd, 'frac_beh': r2}
    row['sd_beh_null_mean'], row['sd_beh_null95'], row['p_sd_beh'] = _null_stats(null_sd, sd)
    row['frac_beh_null_mean'], row['frac_beh_null95'], row['p_frac_beh'] = _null_stats(null_r2, r2)
    row['sd_beh_excess'] = sd - row['sd_beh_null_mean']
    # velocity-explained variance above chance (what a time-shifted velocity trace also explains)
    nv = null_sd[np.isfinite(null_sd)]
    row['var_beh_excess'] = max(sd ** 2 - np.mean(nv ** 2), 0.0) if nv.size and np.isfinite(sd) else np.nan
    kern = np.full(KERNEL_LAGS_S.size, np.nan)
    if ic >= 0:
        na = len(alphas)
        X = designs[ic // na]
        beta, c = _ridge_fit(X, y, alphas[ic % na])
        if model == 'filter':
            row.update(tau=np.nan, alpha=alphas[ic % na])
            kern = beta @ basis_kernels(dt)
        else:
            tau = labels[ic // na]
            row.update(tau=tau, alpha=np.nan, **_coef_row(model, beta))
            if model == 'leaky':
                L = KERNEL_LAGS_S
                kern = np.where(L >= 0, beta[0] * np.exp(-L / tau) / tau, 0.0)
        # total gain of the kernel: ΔS for a sustained velocity of GAIN_UNIT
        row['kernel_dc'] = _trapz(kern, KERNEL_LAGS_S) * GAIN_UNIT if np.isfinite(kern).all() else np.nan
    return row, p, null_sd, kern


def run_encoding_one(name: str, W: dict, model: str, n_shift: int, seed: int, var: str = 'vel_lp'):
    row, p, null, kern = encode_worm(signal_table(W), model, n_shift=n_shift, seed=seed, var=var)
    row.update(worm=name, group=W['group'])
    return row, p, null, kern


# ----------------------------------------------------------------------------- A'. encoding by group scheme
SCHEMES = (('g5ht', 'g5ht'), ('gfp', 'gfp'), ('g5ht', 'gfp'), ('gfp', 'g5ht'), ('all', 'g5ht'), ('all', 'gfp'))
SCHEME_MODELS = ('leaky', 'split', 'setpoint', 'setpoint_drive', 'filter')


def _pooled_fit(designs: dict, ys: dict, names, alphas):
    """Fit one model over ``names`` (per-worm intercepts: X and y centred per worm), picking the candidate design
    / alpha by pooled in-sample R². Returns (candidate index, alpha, beta)."""
    best = (-np.inf, None, None, None)
    ncand = len(next(iter(designs.values())))
    for c in range(ncand):
        Xs, Ys = [], []
        for n in names:
            X, y = designs[n][c], ys[n]
            ok = np.isfinite(X).all(1) & np.isfinite(y)
            if ok.sum() < 30:
                continue
            Xs.append(X[ok] - X[ok].mean(0))
            Ys.append(y[ok] - y[ok].mean())
        if not Xs:
            continue
        X, y = np.vstack(Xs), np.concatenate(Ys)
        sd = X.std(0)
        sd[sd == 0] = 1.0
        A = X / sd
        for a in alphas:
            beta = np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ y) / sd
            r2 = 1 - np.sum((y - X @ beta) ** 2) / np.sum(y ** 2)
            if r2 > best[0]:
                best = (r2, c, a, beta)
    return best[1], best[2], best[3]


def _score_fixed(p, y, dt, n_shift, rng, min_shift_s=60.0):
    """A fixed prediction on one worm: amplitude (block-centred R², sd_beh) and shape (r) with shift nulls."""
    bid = np.full(y.size, -1)
    ok = np.isfinite(y) & np.isfinite(p)
    for b, blk in enumerate(np.array_split(np.arange(y.size), N_BLOCKS)):
        bid[blk[ok[blk]]] = b

    def one(yy):
        r2, sd, _, _ = _score((p[None], bid), yy)
        m = np.isfinite(yy) & np.isfinite(p)
        r = np.corrcoef(yy[m], p[m])[0, 1] if m.sum() > 30 and np.std(p[m]) > 0 else np.nan
        return (r2 if np.isfinite(r2) else np.nan), sd, r
    r2, sd, r = one(y)
    n = y.size
    k = int(round(min_shift_s / dt))
    k = k if n > 2 * k else n // 4
    null = np.array([one(np.roll(y, s)) for s in rng.integers(k, n - k, size=n_shift)], float)
    out = {'r2': r2, 'sd_beh': sd, 'r': r}
    for j, key in enumerate(('r2', 'sd_beh', 'r')):
        out[f'null95_{key}'], out[f'p_{key}'] = _null_stats(null[:, j], out[key])[1:]
    return out


def run_encoding_schemes(worms: dict, method: str = 'z_pooled', models=SCHEME_MODELS, n_shift: int = 200,
                         seed: int = 0, var: str = 'vel_lp') -> pd.DataFrame:
    """Encoding the way decoding is evaluated: fit one model (shared τ and coefficients, per-worm intercepts) on a
    training group, then score each worm of a test group (leave-one-worm-out when the worm is in the training
    group). S is in ``method`` units, so a training group's gain is applied to the test worm as is: the amplitude
    scores (block-centred R², sd_beh) are scale-sensitive, the shape score r is not."""
    rng = np.random.default_rng(seed)
    sc = scales(worms, method)
    tabs = {n: signal_table(W) for n, W in worms.items()}
    ys = {n: tabs[n]['y'].to_numpy(float) / sc[n] for n in worms}
    rows = []
    for model in models:
        des = {n: _candidates(tabs[n], model, var)[0] for n in worms}
        alphas = _candidates(tabs[next(iter(worms))], model, var)[2]
        labels = _candidates(tabs[next(iter(worms))], model, var)[1]
        for tr, te in SCHEMES:
            tr_names = list(worms) if tr == 'all' else nd.by_group(worms, tr)
            fit_all = None
            for n in nd.by_group(worms, te):
                train = [m for m in tr_names if m != n]
                if not train:
                    continue
                if n not in tr_names and fit_all is not None:
                    c, a, beta = fit_all
                else:
                    c, a, beta = _pooled_fit(des, ys, train, alphas)
                    if n not in tr_names:
                        fit_all = (c, a, beta)
                if c is None:
                    continue
                X = des[n][c]
                p = X @ beta
                r = {'model': model, 'var': var, 'scheme': f'{tr}>{te}', 'worm': n, 'group': worms[n]['group'],
                     'tau': labels[c] if labels[c] is not None else np.nan, 'alpha': a,
                     **(_coef_row(model, beta) if model != 'filter' else {}),
                     **_score_fixed(p, ys[n], worms[n]['dt'], n_shift, rng)}
                rows.append(r)
    return pd.DataFrame(rows)


def model_comparison(enc: pd.DataFrame, base: str = 'leaky', col: str = 'frac_beh') -> pd.DataFrame:
    """Within-worm CV R² of every model against ``base``, paired over worms per group (one-sided Wilcoxon:
    model > base)."""
    from scipy.stats import wilcoxon
    rows = []
    P = enc[enc['var'] == 'vel_lp'].pivot_table(index=['group', 'worm'], columns='model', values=col)
    for g, Q in P.groupby(level='group'):
        for m in Q.columns:
            d = (Q[m] - Q[base]).dropna()
            try:
                p = wilcoxon(d, alternative='greater').pvalue if m != base and (d != 0).any() else np.nan
            except ValueError:
                p = np.nan
            rows.append({'group': g, 'model': m, f'mean_{col}': Q[m].mean(), f'median_{col}': Q[m].median(),
                         f'mean_minus_{base}': d.mean(), 'n_better': int((d > 0).sum()), 'n': len(d), 'p_better': p})
    return pd.DataFrame(rows).set_index(['group', 'model'])


# ----------------------------------------------------------------------------- C. triggered averages
def onsets(state: np.ndarray, k: int, dt: float, min_dur_s: float = 1.0, min_sep_s: float = 10.0) -> np.ndarray:
    """Frames where ``state`` enters ``k`` and stays ≥ ``min_dur_s``; onsets closer than ``min_sep_s`` dropped."""
    s = (state == k).astype(int)
    starts = np.flatnonzero(np.diff(np.r_[0, s]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[s, 0]) == -1)
    keep = starts[(ends - starts + 1) >= max(1, int(round(min_dur_s / dt)))]
    out, last = [], -np.inf
    for i in keep:
        if i - last >= min_sep_s / dt:
            out.append(i)
            last = i
    return np.array(out, int)


def _eta_amp(y, ons, dt, rel):
    """(n_ok, L) baseline-subtracted windows and the per-event amplitude."""
    lo, hi = int(round(ETA_WIN_S[0] / dt)), int(round(ETA_WIN_S[1] / dt))
    ix = np.asarray(ons)[:, None] + np.arange(lo, hi + 1)[None]
    ok = (ix >= 0).all(1) & (ix < y.size).all(1)
    if not ok.any():
        return np.empty((0, hi - lo + 1)), np.empty(0)
    w = y[ix[ok]]
    b = np.nanmean(w[:, (rel >= ETA_BASE_S[0]) & (rel <= ETA_BASE_S[1])], 1, keepdims=True)
    w = w - b
    good = np.mean(np.isfinite(w), 1) > 0.8
    w = w[good]
    amp = np.nanmean(w[:, (rel >= ETA_RESP_S[0]) & (rel <= ETA_RESP_S[1])], 1)
    return w, amp


def eta_worm(T: pd.DataFrame, event: str, n_shift: int = 500, min_shift_s: float = 60.0, seed: int = 0):
    """Onset-triggered S for one worm: (row, mean trace, lag axis). Null: the onset train circularly shifted."""
    dt = T.attrs['dt']
    y = T['y'].to_numpy(float)
    rel = np.arange(int(round(ETA_WIN_S[0] / dt)), int(round(ETA_WIN_S[1] / dt)) + 1) * dt
    ons = onsets(T['state'].to_numpy(float), EVENTS[event], dt)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        w, amp = _eta_amp(y, ons, dt, rel) if ons.size else (np.empty((0, rel.size)), np.empty(0))
        a = np.nanmean(amp) if amp.size else np.nan
        rng = np.random.default_rng(seed)
        n = y.size
        k = int(round(min_shift_s / dt))
        k = k if n > 2 * k else n // 4
        null = np.array([np.nanmean(_eta_amp(y, (ons + s) % n, dt, rel)[1]) if ons.size else np.nan
                         for s in rng.integers(k, n - k, size=n_shift)])
        nf = null[np.isfinite(null)]
        trace = np.nanmean(w, 0) if len(w) else np.full(rel.size, np.nan)
    row = {'event': event, 'n_events': int(len(amp)), 'amp': a,
           'null_mean': nf.mean() if nf.size else np.nan,
           'null_lo': np.percentile(nf, 2.5) if nf.size else np.nan,
           'null_hi': np.percentile(nf, 97.5) if nf.size else np.nan,
           'p': (1 + np.sum(np.abs(nf - nf.mean()) >= abs(a - nf.mean()))) / (1 + nf.size)
           if nf.size and np.isfinite(a) else np.nan}
    return row, trace, rel


# ----------------------------------------------------------------------------- D. gain
def _lagged_slope(y, x, L):
    """Slope of y(t) on x(t − L)."""
    xs = pd.Series(x).shift(L).to_numpy()
    m = np.isfinite(y) & np.isfinite(xs)
    if m.sum() < 30 or np.var(xs[m]) == 0:
        return np.nan
    xc = xs[m] - xs[m].mean()
    return float(np.sum(xc * (y[m] - y[m].mean())) / np.sum(xc ** 2))


def gain_worm(T: pd.DataFrame, n_shift: int = 200, min_shift_s: float = 60.0, seed: int = 0) -> list:
    """ΔS per SD of velocity at the lag (±30 s) with the largest |slope|; the null takes the same max over lags,
    so lag selection is accounted for."""
    dt = T.attrs['dt']
    y = T['y'].to_numpy(float)
    lags = np.round(nd.LAGS_S / dt).astype(int)
    v = T['vel_lp'].to_numpy(float)
    x = v / np.nanstd(v)
    rng = np.random.default_rng(seed)
    n = y.size
    k = int(round(min_shift_s / dt))
    k = k if n > 2 * k else n // 4
    sl = np.array([_lagged_slope(y, x, L) for L in lags])
    if not np.isfinite(sl).any():
        return [{'behaviour': 'velocity (per SD)', 'gain': np.nan}]
    i = int(np.nanargmax(np.abs(sl)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        null = np.array([np.nanmax(np.abs([_lagged_slope(np.roll(y, s), x, L) for L in lags]))
                         for s in rng.integers(k, n - k, size=n_shift)])
    nm, n95, p = _null_stats(null, abs(sl[i]))
    return [{'behaviour': 'velocity (per SD)', 'gain': sl[i], 'lag_s': nd.LAGS_S[i], 'abs_gain': abs(sl[i]),
             'null95': n95, 'null_mean': nm, 'p': p}]


def slope_vs_lag(T: pd.DataFrame, var: str = 'vel_lp') -> tuple:
    """(lags_s, ΔS per SD of the behaviour variable at each lag) for the single-worm view."""
    dt = T.attrs['dt']
    v = T[var].to_numpy(float)
    x = v / np.nanstd(v)
    return nd.LAGS_S, np.array([_lagged_slope(T['y'].to_numpy(float), x, int(round(L / dt))) for L in nd.LAGS_S])


# ----------------------------------------------------------------------------- running everything
def run_coupling(worms: dict, n_shift_enc: int = 200, n_shift_eta: int = 500, n_shift_gain: int = 200,
                 jobs: int = 1, log=print):
    """A, C, D for every worm. Every velocity model (MODELS) plus M1 on each other behaviour variable. Returns
    (velocity encoding table, predictions, null samples, kernels, eta table, eta traces, gain table, per-variable
    M1 table), all in ΔR/R. Prediction / null keys: 'worm|model' for velocity, 'worm|leaky|var' otherwise."""
    from joblib import Parallel, delayed
    tasks = [(n, m, 'vel_lp') for n in worms for m in ENC_MODELS] + \
            [(n, 'leaky', v) for n in worms for v in nd.CORE_BEHAVIOUR_VARS if v != 'vel_lp']
    out = Parallel(n_jobs=jobs, verbose=5)(
        delayed(run_encoding_one)(n, worms[n], m, n_shift_enc, i, v) for i, (n, m, v) in enumerate(tasks))
    key = lambda n, m, v: f'{n}|{m}' if v == 'vel_lp' else f'{n}|{m}|{v}'             # noqa: E731
    allrows = pd.DataFrame([o[0] for o in out])
    enc, enc_vars = allrows[allrows['var'] == 'vel_lp'].reset_index(drop=True), allrows[allrows.model == 'leaky']
    preds = {key(*t): o[1].astype(np.float32) for t, o in zip(tasks, out)}
    nulls = {key(*t): o[2] for t, o in zip(tasks, out)}
    kernels = {key(*t): o[3] for t, o in zip(tasks, out)}
    kernels['lags_s'] = KERNEL_LAGS_S
    log('[couple] encoding done')
    eta_rows, traces, grow = [], {}, []
    for i, (n, W) in enumerate(worms.items()):
        T = signal_table(W)
        for ev in EVENTS:
            r, tr, rel = eta_worm(T, ev, n_shift_eta, seed=i)
            r.update(worm=n, group=W['group'])
            eta_rows.append(r)
            traces[f'{n}|{ev}'] = tr
            traces[f'{n}|{ev}|rel'] = rel
        for r in gain_worm(T, n_shift_gain, seed=i):
            r.update(worm=n, group=W['group'])
            grow.append(r)
    log('[couple] triggered averages and gains done')
    return enc, preds, nulls, kernels, pd.DataFrame(eta_rows), traces, pd.DataFrame(grow), enc_vars.reset_index(drop=True)


def save_coupling(enc, preds, nulls, kernels, eta, traces, gain, enc_vars=None, cache_dir: str = nd.CACHE_DIR):
    enc.to_csv(os.path.join(cache_dir, 'encoding.csv'), index=False)
    if enc_vars is not None:
        enc_vars.to_csv(os.path.join(cache_dir, 'encoding_vars.csv'), index=False)
    np.savez_compressed(os.path.join(cache_dir, 'encoding_preds.npz'), **preds)
    np.savez_compressed(os.path.join(cache_dir, 'encoding_null.npz'), **nulls)
    np.savez_compressed(os.path.join(cache_dir, 'encoding_kernels.npz'), **kernels)
    eta.to_csv(os.path.join(cache_dir, 'eta.csv'), index=False)
    np.savez_compressed(os.path.join(cache_dir, 'eta_traces.npz'), **traces)
    gain.to_csv(os.path.join(cache_dir, 'gain.csv'), index=False)


def _npz(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def load_coupling(cache_dir: str = nd.CACHE_DIR) -> dict:
    """Everything ``run_coupling`` saved, as a dict (enc, preds, nulls, kernels, eta, traces, gain)."""
    j = lambda f: os.path.join(cache_dir, f)                                  # noqa: E731
    extra = {}
    for k, f in (('enc_vars', 'encoding_vars.csv'), ('schemes', 'encoding_schemes.csv')):
        if os.path.exists(j(f)):
            extra[k] = pd.read_csv(j(f))
    enc = pd.read_csv(j('encoding.csv'))
    if 'enc_vars' in extra:                                  # every (model, input variable) in one table
        extra['enc_all'] = pd.concat([enc, extra['enc_vars'][extra['enc_vars']['var'] != 'vel_lp']], ignore_index=True)
    for k, f in (('state_acc', 'state_accuracy.csv'),):
        if os.path.exists(j(f)):
            extra[k] = pd.read_csv(j(f))
    return dict(**extra, enc=enc, preds=_npz(j('encoding_preds.npz')),
                nulls=_npz(j('encoding_null.npz')), kernels=_npz(j('encoding_kernels.npz')),
                eta=pd.read_csv(j('eta.csv')), traces=_npz(j('eta_traces.npz')), gain=pd.read_csv(j('gain.csv')))


# ----------------------------------------------------------------------------- units and statistics
SIGNAL_COLS = ('sd_total', 'sd_within', 'sd_beh', 'sd_beh_null_mean', 'sd_beh_null95', 'sd_beh_excess', 'amp',
               'gain', 'g_fwd', 'g_rev', 'mu_fwd', 'mu_rev',
               'null_mean', 'null_lo', 'null_hi', 'abs_gain', 'null95', 'sd_noise', 'sd_resid', 'kernel_dc',
               'cov', 'cov_null_lo', 'cov_null_hi')
VAR_COLS = ('var_beh_excess',)


def scales(worms: dict, method: str) -> pd.Series:
    return nd.norm_table(nd.worm_stats(worms, 'S'), method)['scale']


def rescale(tab: pd.DataFrame, worms: dict, method: str) -> pd.DataFrame:
    """Signal-unit columns divided by the worm's scale under ``method`` (variances by its square)."""
    s = tab['worm'].map(scales(worms, method))
    out = tab.copy()
    for c in SIGNAL_COLS:
        if c in out:
            out[c] = out[c] / s
    for c in VAR_COLS:
        if c in out:
            out[c] = out[c] / s ** 2
    out['method'] = method
    return out


def group_compare(x_g5ht, x_gfp, n_boot: int = 2000, seed: int = 0) -> dict:
    """Group medians and means, the gfp/g5ht ratio of means (the artifact bound; means rather than medians because
    several worms have exactly 0 explained signal, which makes bootstrap medians divide by zero) with a
    worm-bootstrap 95% CI, and a one-sided Mann-Whitney p (g5ht > gfp)."""
    from scipy.stats import mannwhitneyu
    a, b = np.asarray(x_g5ht, float), np.asarray(x_gfp, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return {}
    rng = np.random.default_rng(seed)
    with np.errstate(divide='ignore', invalid='ignore'):
        boot = np.array([np.mean(rng.choice(b, b.size)) / np.mean(rng.choice(a, a.size)) for _ in range(n_boot)])
    boot = boot[np.isfinite(boot)]
    try:
        p = mannwhitneyu(a, b, alternative='greater').pvalue
    except ValueError:
        p = np.nan
    return {'median_g5ht': np.median(a), 'median_gfp': np.median(b), 'mean_g5ht': a.mean(), 'mean_gfp': b.mean(),
            'ratio_gfp_over_g5ht': b.mean() / a.mean() if a.mean() != 0 else np.nan,
            'ratio_lo': np.percentile(boot, 2.5) if boot.size else np.nan,
            'ratio_hi': np.percentile(boot, 97.5) if boot.size else np.nan,
            'p_g5ht_gt_gfp': p, 'n_g5ht': a.size, 'n_gfp': b.size}


def artifact_bound_table(enc, eta, gain, worms: dict, method: str = 'z_pooled') -> pd.DataFrame:
    """Every readout in ``method`` units: sensor and control medians, the control/sensor ratio (the artifact bound:
    how large the behaviour-locked GFP signal is relative to g5HT) and its bootstrap CI. frac_beh is
    scale-invariant and listed for contrast."""
    rows = []
    E = rescale(enc, worms, method)
    for f in MODELS:
        e = E[E.model == f]
        cols = ('sd_total', 'sd_within', 'sd_beh', 'sd_beh_excess', 'frac_beh') + (('gain',) if f == 'leaky' else ())
        for c in cols:
            g = lambda grp: e.loc[e.group == grp, c]               # noqa: E731
            x = (lambda v: v.abs()) if c == 'gain' else (lambda v: v)   # noqa: E731
            rows.append({'readout': f"{'|gain| per 0.01 mm/s' if c == 'gain' else c} [{f}]",
                         **group_compare(x(g('g5ht')), x(g('gfp')))})
    A = rescale(eta, worms, method)
    for ev in EVENTS:
        a = A[A.event == ev]
        rows.append({'readout': f'|{ev}-onset amplitude|',
                     **group_compare(a.loc[a.group == 'g5ht', 'amp'].abs(), a.loc[a.group == 'gfp', 'amp'].abs())})
    G = rescale(gain, worms, method)
    for b in G.behaviour.unique():
        x = G[G.behaviour == b]
        rows.append({'readout': f'|gain| {b}',
                     **group_compare(x.loc[x.group == 'g5ht', 'abs_gain'], x.loc[x.group == 'gfp', 'abs_gain'])})
    return pd.DataFrame(rows).set_index('readout')


def bound_across_methods(enc, worms: dict, model: str = 'leaky', col: str = 'sd_beh') -> pd.DataFrame:
    """The gfp/g5ht ratio of ``col`` under every normalisation method: per-worm z erases the amplitude gap."""
    rows = []
    for m in nd.METHODS:
        e = rescale(enc[enc.model == model], worms, m)
        rows.append({'method': m, **group_compare(e.loc[e.group == 'g5ht', col], e.loc[e.group == 'gfp', col])})
    return pd.DataFrame(rows).set_index('method')


def budget_table(enc, worms: dict, method: str = 'z_pooled', model: str = 'leaky', var: str = 'vel_lp') -> pd.DataFrame:
    """Per worm, var(S) = behaviour-explained (above the shift null) + residual fluctuation + frame noise + slow
    drift (the variance of the ~100 s block means, which the within-block encoding does not try to explain),
    in ``method``²."""
    st = nd.worm_stats(worms, 'S')
    e = _sel(enc, model, var).copy()
    e['sd_noise'] = e['worm'].map(st['noise'])
    e = rescale(e, worms, method)
    b = pd.DataFrame({'worm': e.worm, 'group': e.group, 'behaviour': e.var_beh_excess,
                      'noise': np.minimum(e.sd_noise ** 2, e.sd_total ** 2)})
    b['residual'] = np.clip(e.sd_within ** 2 - b.behaviour - b.noise, 0, None)
    b['slow_drift'] = np.clip(e.sd_total ** 2 - e.sd_within ** 2, 0, None)
    b['total'] = e.sd_total ** 2
    b['frac_behaviour'] = b.behaviour / b.total
    return b.set_index('worm')


def rescale_check(worms: dict, name: str = None, factor: float = 10.0, n_shift: int = 20) -> pd.DataFrame:
    """Multiply one worm's S by ``factor``: sd_beh, the M1 gain, the onset amplitude and the velocity gain must
    scale by ``factor``; frac_beh and τ must not change."""
    name = name or nd.by_group(worms, 'g5ht')[0]
    W = worms[name]
    D2 = W['D'].copy()
    D2['S'] = D2['S'] * factor
    W2 = dict(W, D=D2)
    out = []
    for lab, w in (('x1', W), (f'x{factor:g}', W2)):
        T = signal_table(w)
        r = encode_worm(T, 'leaky', n_shift=n_shift)[0]
        e, _, _ = eta_worm(T, 'reverse', n_shift=n_shift)
        g = gain_worm(T, n_shift=n_shift)[0]
        out.append({'scale': lab, 'sd_beh': r['sd_beh'], 'frac_beh': r['frac_beh'], 'tau': r['tau'],
                    'gain_M1': r['gain'], 'eta_amp': e['amp'], 'gain_vel': g['gain']})
    R = pd.DataFrame(out).set_index('scale')
    R.loc['ratio'] = R.iloc[1] / R.iloc[0]
    return R


def null_check(worms: dict, n_shift: int = 50) -> pd.DataFrame:
    """Each worm's S replaced by itself rolled by half the recording (behaviour coupling destroyed, autocorrelation
    kept): sd_beh should sit inside its null (p roughly uniform, excess ≈ 0)."""
    rows = []
    for i, (n, W) in enumerate(worms.items()):
        T = signal_table(W)
        T['y'] = np.roll(T['y'].to_numpy(), len(T) // 2)
        r = encode_worm(T, 'leaky', n_shift=n_shift, seed=100 + i)[0]
        rows.append({'worm': n, 'p_sd_beh': r['p_sd_beh'], 'sd_beh_excess': r['sd_beh_excess'], 'sd_beh': r['sd_beh']})
    return pd.DataFrame(rows).set_index('worm')


# ----------------------------------------------------------------------------- plots
def _strip(ax, tab, col, x0, null_col=None, w=0.12):
    for i, g in enumerate(nd.GROUPS):
        t = tab[tab.group == g]
        x = x0 + (i - 0.5) * 0.36 + np.linspace(-w / 2, w / 2, len(t)) if len(t) else []
        ax.scatter(x, t[col], c=nd.GROUP_COLORS[g], s=18, zorder=3, label=g)
        if null_col is not None and len(t):
            ax.scatter(x, t[null_col], marker='_', c='0.45', s=60, zorder=2)
        if len(t):
            ax.hlines(np.nanmedian(t[col]), x0 + (i - 0.5) * 0.36 - 0.12, x0 + (i - 0.5) * 0.36 + 0.12, color='k', lw=1.5)


def variance_budget_figure(enc, worms: dict, method: str = 'z_pooled', model: str = 'leaky', var: str = 'vel_lp',
                           figsize=(14, 4.5)):
    """Stacked var(S) per worm: behaviour-explained above chance / residual / noise / slow drift, one y-axis."""
    import matplotlib.pyplot as plt
    b = budget_table(enc, worms, method, model, var)
    b = pd.concat([b[b.group == g].sort_values('total', ascending=False) for g in nd.GROUPS])
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(b))
    bottom = np.zeros(len(b))
    for col, c in (('behaviour', '#d95f02'), ('residual', '#bdbdbd'), ('noise', '#636363'), ('slow_drift', '#deebf7')):
        ax.bar(x, b[col], bottom=bottom, color=c, label=col.replace('_', ' '), width=0.8)
        bottom += b[col].to_numpy()
    for i, (n, r) in enumerate(b.iterrows()):
        ax.text(i, r.total, f'{100 * r.frac_behaviour:.0f}%', ha='center', va='bottom', fontsize=10)
    ax.set_xticks(x, b.index, rotation=60, fontsize=8)
    for t, n in zip(ax.get_xticklabels(), b.index):
        t.set_color(nd.GROUP_COLORS[b.loc[n, 'group']])
    ax.set_ylabel(f'var(S)  [{nd.METHOD_LABELS[method]}]²')
    ax.legend(fontsize=8)
    ax.set_title(f'signal variance budget ({MODEL_LABELS[model]}, input: {nd.BEHAVIOUR_VARS[var]}); % = share of '
                 f'the total explained by {nd.BEHAVIOUR_VARS[var]}', fontsize=10)
    fig.tight_layout()
    return fig


def encoding_figure(enc, worms: dict, methods=('z_pooled',), var: str = 'vel_lp', figsize=(10, 4)):
    """sd_beh per worm (dots; grey tick = shift-null 95th pct) for each model fitted on ``var``, one panel per
    method, and frac_beh (scale-invariant) in the last panel for contrast."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(methods) + 1, figsize=figsize)
    fsets = list(MODELS) if var == 'vel_lp' else ['leaky']
    enc = enc[enc['var'] == var] if 'var' in enc else enc
    for ax, m in zip(axes, methods):
        E = rescale(enc, worms, m)
        for j, f in enumerate(fsets):
            _strip(ax, E[E.model == f], 'sd_beh', j, 'sd_beh_null95')
        ax.set_xticks(range(len(fsets)), fsets)
        ax.set_title(f'sd_beh, {nd.METHOD_LABELS[m]}', fontsize=9)
        ax.set_yscale('symlog', linthresh=1e-2)            # symlog: worms with sd_beh = 0 stay visible
    for j, f in enumerate(fsets):
        _strip(axes[-1], enc[enc.model == f], 'frac_beh', j, 'frac_beh_null95')
    axes[-1].axhline(0, c='k', lw=0.5)
    axes[-1].set_xticks(range(len(fsets)), fsets)
    axes[-1].set_title('frac_beh = CV R² (scale-invariant)', fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    axes[0].legend(h[:2], l[:2], fontsize=8)
    fig.suptitle(f'{nd.BEHAVIOUR_VARS[var]}-explained signal: sqrt of the held-out explained variance (grey tick = '
                 f'shift-null 95th pct)', fontsize=10)
    fig.tight_layout()
    return fig


def encoding_trace_figure(worms: dict, preds: dict, method: str = 'z_pooled', model: str = 'leaky',
                          names=None, enc=None, var: str = 'vel_lp', figsize=None):
    """S (grey) and its held-out prediction from velocity (colour) on one shared y-axis; with ``enc`` each
    panel shows that worm's CV R², p and (M1) τ."""
    import matplotlib.pyplot as plt
    names = list(names or worms)
    sc = scales(worms, method)
    fig, axes = plt.subplots(len(names), 1, figsize=figsize or (15, 1.5 * len(names) + 0.5), sharey=True,
                             squeeze=False)
    for ax, n in zip(axes[:, 0], names):
        W = worms[n]
        T = signal_table(W)
        t = nd._t(W)
        nd._shade_states(ax, W, alpha=0.25)
        ax.plot(t, T['y'] / sc[n], c='0.5', lw=0.6)
        ax.plot(t, preds[pkey(n, model, var)] / sc[n], c=nd.GROUP_COLORS[W['group']], lw=1.3)
        nd.tight_x(ax, t)
        if enc is not None:
            r = _sel(enc, model, var)
            r = r[r.worm == n]
            if len(r):
                r = r.iloc[0]
                tau = f", τ = {r['tau']:g} s" if model == 'leaky' and np.isfinite(r['tau']) else ''
                ax.text(0.005, 0.95, f"CV R² = {r['frac_beh']:.2f} (p = {r['p_frac_beh']:.3f}){tau}",
                        transform=ax.transAxes, fontsize=7, va='top', bbox=dict(fc='w', ec='none', alpha=0.7))
        ax.set_ylabel(n, fontsize=8, rotation=0, ha='right', va='center', color=nd.GROUP_COLORS[W['group']])
        ax.tick_params(labelsize=7)
    axes[-1, 0].set_xlabel('time from encounter (s)')
    fig.suptitle(f'S (grey) and its held-out prediction from {nd.BEHAVIOUR_VARS[var]} ({MODEL_LABELS[model]}), {nd.METHOD_LABELS[method]}, '
                 f'shared y', fontsize=10)
    fig.tight_layout(h_pad=0.2)
    return fig


def eta_figure(eta, traces, worms: dict, method: str = 'z_pooled', plot_individuals=True, figsize=(15, 4.2)):
    """Per event type: triggered S of every worm (thin) and the group mean ± SEM over worms (thick), both groups
    on one y-axis; last panels: per-worm amplitude with the shift-null 95% interval."""
    import matplotlib.pyplot as plt
    sc = scales(worms, method)
    A = rescale(eta, worms, method)
    fig, axes = plt.subplots(1, 2 * len(EVENTS), figsize=figsize,
                             gridspec_kw={'width_ratios': [2.2, 1] * len(EVENTS)})
    lims = []
    for k, ev in enumerate(EVENTS):
        ax = axes[2 * k]
        for g in nd.GROUPS:
            tr = [traces[f'{n}|{ev}'] / sc[n] for n in nd.by_group(worms, g) if f'{n}|{ev}' in traces]
            if not tr:
                continue
            rel = traces[f'{nd.by_group(worms, g)[0]}|{ev}|rel']
            L = min(len(x) for x in tr + [rel])
            M = np.array([x[:L] for x in tr])
            if plot_individuals:
                for x in M:
                    ax.plot(rel[:L], x, c=nd.GROUP_COLORS[g], lw=0.5, alpha=0.4)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                mu = np.nanmean(M, 0)
                se = np.nanstd(M, 0) / np.sqrt(np.sum(np.isfinite(M), 0).clip(1))
            ax.fill_between(rel[:L], mu - se, mu + se, color=nd.GROUP_COLORS[g], alpha=0.25, lw=0)
            ax.plot(rel[:L], mu, c=nd.GROUP_COLORS[g], lw=2, label=f'{g} (n={len(M)})')
        ax.axvline(0, c='k', lw=0.5)
        ax.axhline(0, c='k', lw=0.5)
        # ax.axvspan(*ETA_RESP_S, color='0.9', zorder=0)
        ax.set_xlabel(f'time from {ev} onset (s)')
        ax.set_title(f'{ev}-onset triggered S', fontsize=9)
        ax.legend(fontsize=7)
        lims.append(ax.get_ylim())
        ax2 = axes[2 * k + 1]
        a = A[A.event == ev]
        for i, g in enumerate(nd.GROUPS):
            t = a[a.group == g]
            x = i + np.linspace(-0.15, 0.15, len(t)) if len(t) else []
            ax2.vlines(x, t.null_lo, t.null_hi, color='0.7', lw=3)
            ax2.scatter(x, t.amp, c=nd.GROUP_COLORS[g], s=18, zorder=3)
        ax2.axhline(0, c='k', lw=0.5)
        ax2.set_xticks(range(len(nd.GROUPS)), nd.GROUPS)
        ax2.set_title('amplitude (grey = null 95%)', fontsize=9)
    lo, hi = min(l[0] for l in lims), max(l[1] for l in lims)
    for k in range(len(EVENTS)):
        axes[2 * k].set_ylim(lo, hi)
        axes[2 * k + 1].set_ylim(lo, hi)
    axes[0].set_ylabel(f'ΔS [{nd.METHOD_LABELS[method]}]')
    fig.suptitle('behaviour-triggered signal (baseline −20…−5 s; amplitude = mean over the grey 0…+20 s window)',
                 fontsize=10)
    fig.tight_layout()
    return fig


def gain_figure(gain, worms: dict, method: str = 'z_pooled', figsize=(10, 4)):
    """|gain| per worm (grey tick = null 95th pct of the max-over-lags slope) for each behaviour."""
    import matplotlib.pyplot as plt
    G = rescale(gain, worms, method)
    beh = list(G.behaviour.unique())
    fig, axes = plt.subplots(1, len(beh), figsize=figsize)
    for ax, b in zip(np.atleast_1d(axes), beh):
        _strip(ax, G[G.behaviour == b], 'abs_gain', 0, 'null95')
        ax.set_xticks([])
        ax.set_title(f'|ΔS| per {b}', fontsize=9)
        ax.set_ylabel(f'[{nd.METHOD_LABELS[method]}]')
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    np.atleast_1d(axes)[0].legend(h[:2], l[:2], fontsize=8)
    fig.suptitle('gain: signal change per unit behaviour at the best lag (grey tick = shift-null 95th pct)', fontsize=10)
    fig.tight_layout()
    return fig


def encoding_scheme_figure(sch: pd.DataFrame, models=SCHEME_MODELS, var: str = 'vel_lp', figsize=None):
    """Encoding scored like decoding 4b: one panel per score (shape r, amplitude R², amplitude sd_beh), models on x,
    the schemes side by side. Bar = mean over test worms, grey tick = mean shift-null 95th percentile, filled dot =
    the worm beats its own null (p < 0.05)."""
    import matplotlib.pyplot as plt
    if 'var' in sch:
        sch = sch[sch['var'] == var]
    models = [m for m in models if m in set(sch.model)]
    schemes = [f'{a}>{b}' for a, b in SCHEMES]
    cols = {'g5ht>g5ht': '#1b7837', 'gfp>gfp': '#762a83', 'g5ht>gfp': '#a6dba0', 'gfp>g5ht': '#c2a5cf',
            'all>g5ht': '#e08214', 'all>gfp': '#fdb863'}
    panels = (('r', 'shape: r(prediction, S)'), ('r2', 'amplitude: block-centred R²'),
              ('sd_beh', 'amplitude: sd_beh (pooled units)'))
    fig, axes = plt.subplots(len(panels), 1, figsize=figsize or (max(6, 3.2 * len(models)), 3.3 * len(panels)),
                             squeeze=False)
    w = 0.84 / len(schemes)
    for ax, (k, lab) in zip(axes[:, 0], panels):
        for j, m in enumerate(models):
            for i, sname in enumerate(schemes):
                v = sch[(sch.model == m) & (sch.scheme == sname)]
                if v.empty:
                    continue
                x0 = j + (i - (len(schemes) - 1) / 2) * w
                ax.bar(x0, v[k].mean(), width=0.9 * w, color=cols[sname], alpha=0.6, label=sname if j == 0 else None)
                ax.hlines(v[f'null95_{k}'].mean(), x0 - w / 2, x0 + w / 2, color='0.4', lw=2, zorder=4)
                sig = (v[f'p_{k}'] < 0.05).to_numpy()
                ax.scatter(np.full(sig.sum(), x0), v[k][sig], s=10, c='k', zorder=3)
                ax.scatter(np.full((~sig).sum(), x0), v[k][~sig], s=10, facecolors='w', edgecolors='k', lw=0.6,
                           zorder=3)
        ax.axhline(0, c='k', lw=0.6)
        if k == 'r2':
            lo = np.nanpercentile(sch[k], 5)
            ax.set_ylim(max(lo, -2.0), None)
        ax.set_xticks(range(len(models)), [MODEL_SHORT[m] for m in models])
        ax.set_xlim(-0.5, len(models) - 0.5)
        ax.set_ylabel(lab, fontsize=8)
        ax.legend(fontsize=7, ncol=len(schemes), loc='upper right', title='train>test', title_fontsize=7)
    fig.suptitle(f'encoding S from {nd.BEHAVIOUR_VARS[var]}, trained on one group and tested on each (grey tick = '
                 f'null 95th pct, filled = worm beats its null)', fontsize=10)
    fig.tight_layout()
    return fig


def coef_figure(enc: pd.DataFrame, worms: dict, method: str = 'z_pooled', models=('split', 'setpoint', 'setpoint_drive'),
                figsize=(15, 4)):
    """Per-worm coefficients of the direction-split and state models (pooled units; velocity terms per 0.01 mm/s,
    set points relative to pause), with group means ± SEM. Only worms whose model beats its null (p_frac_beh <
    0.05) are filled."""
    import matplotlib.pyplot as plt
    E = rescale(enc, worms, method)
    fig, axes = plt.subplots(1, len(models), figsize=figsize)
    for ax, m in zip(np.atleast_1d(axes), models):
        e = E[E.model == m]
        names = COEFS[m]
        for j, c in enumerate(names):
            for i, g in enumerate(nd.GROUPS):
                t = e[e.group == g]
                x = j + (i - 0.5) * 0.36 + np.linspace(-0.06, 0.06, len(t))
                sig = (t.p_frac_beh < 0.05).to_numpy()
                ax.scatter(x[sig], t[c][sig], c=nd.GROUP_COLORS[g], s=20, zorder=3)
                ax.scatter(x[~sig], t[c][~sig], facecolors='w', edgecolors=nd.GROUP_COLORS[g], s=20, zorder=3)
                ax.errorbar(j + (i - 0.5) * 0.36 + 0.12, t[c].mean(), t[c].sem(), fmt='s', c=nd.GROUP_COLORS[g],
                            capsize=3, label=g if j == 0 else None)
        ax.axhline(0, c='k', lw=0.6)
        ax.set_xticks(range(len(names)), names)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_title(MODEL_LABELS[m], fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel(f'coefficient [{nd.METHOD_LABELS[method]}]')
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle('what moves the signal: g = ΔS per 0.01 mm/s sustained forward (g_fwd) or reverse (g_rev) speed; '
                 'μ = set point vs pause (filled = model beats null)', fontsize=10)
    fig.tight_layout()
    return fig


def model_comparison_figure(enc: pd.DataFrame, models=MODELS, figsize=(12, 4)):
    """Within-worm CV R² for every velocity model: one line per worm across models, per group."""
    import matplotlib.pyplot as plt
    P = enc.pivot_table(index=['group', 'worm'], columns='model', values='frac_beh')[list(models)]
    fig, axes = plt.subplots(1, len(nd.GROUPS), figsize=figsize, sharey=True)
    for ax, g in zip(axes, nd.GROUPS):
        Q = P.loc[g]
        for _, r in Q.iterrows():
            ax.plot(range(len(models)), r.to_numpy(), c=nd.GROUP_COLORS[g], lw=0.8, alpha=0.5, marker='o', ms=3)
        ax.errorbar(range(len(models)), Q.mean(), Q.sem(), c='k', lw=2, marker='s', capsize=3, label='mean ± SEM')
        ax.axhline(0, c='k', lw=0.5)
        ax.set_xticks(range(len(models)), [MODEL_SHORT[m] for m in models])
        ax.set_xlim(-0.3, len(models) - 0.7)
        ax.set_title(f'{g}: within-worm CV R²', fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- is encoding movement / state dependent?
STATE_NAMES = {1: 'forward', 0: 'pause', -1: 'reverse'}


def per_state_accuracy(worms: dict, preds: dict, model: str = 'leaky', var: str = 'vel_lp', n_shift: int = 200,
                       min_shift_s: float = 60.0, seed: int = 0) -> pd.DataFrame:
    """How well the held-out prediction tracks S *within* each state (forward / pause / reverse from vel_lp).
    S and the prediction are centred per CV block (as in the CV score); within a state, R² = 1 − SSE / SS of S
    around its mean in that state, and r = their correlation over the state's frames. Null: the state labels
    circularly shifted (≥ ``min_shift_s``) against S, so each state keeps its duration and bout structure."""
    rng = np.random.default_rng(seed)
    rows = []
    for n, W in worms.items():
        T = signal_table(W)
        y, st, dt = T['y'].to_numpy(float), T['state'].to_numpy(float), W['dt']
        p = preds.get(pkey(n, model, var))
        if p is None:
            continue
        p = np.asarray(p, float)
        bid = np.full(y.size, -1)
        ok = np.isfinite(y) & np.isfinite(p)
        for b, blk in enumerate(np.array_split(np.arange(y.size), N_BLOCKS)):
            bid[blk[ok[blk]]] = b
        yc, pc = _block_centre(y, bid), _block_centre(p, bid)

        def score(states):
            out = {}
            for k, name in STATE_NAMES.items():
                m = (states == k) & np.isfinite(yc) & np.isfinite(pc)
                if m.sum() < 20:
                    out[name] = (np.nan, np.nan)
                    continue
                a, q = yc[m], pc[m]
                ss = np.sum((a - a.mean()) ** 2)
                out[name] = (1 - np.sum((a - q) ** 2) / ss if ss > 0 else np.nan,
                             np.corrcoef(a, q)[0, 1] if np.std(q) > 0 else np.nan)
            return out
        obs = score(st)
        k_ = int(round(min_shift_s / dt))
        k_ = k_ if y.size > 2 * k_ else y.size // 4
        nulls = [score(np.roll(st, s)) for s in rng.integers(k_, y.size - k_, size=n_shift)]
        for name in STATE_NAMES.values():
            r2, r = obs[name]
            nr = np.array([d[name][1] for d in nulls], float)
            nr = nr[np.isfinite(nr)]
            rows.append({'worm': n, 'group': W['group'], 'model': model, 'var': var, 'state': name,
                         'n': int(np.sum((st == {v: k for k, v in STATE_NAMES.items()}[name]) & np.isfinite(yc))),
                         'r2': r2, 'r': r, 'null95_r': np.percentile(nr, 95) if nr.size else np.nan,
                         'p_r': (1 + np.sum(nr >= r)) / (1 + nr.size) if nr.size and np.isfinite(r) else np.nan})
    return pd.DataFrame(rows)


def state_accuracy_figure(acc: pd.DataFrame, figsize=(12, 4)):
    """Per state: how well the held-out M1 prediction tracks S (r and R² within that state's frames), group bars
    ± SEM with worms as dots (filled = beats the state-label-shift null)."""
    import matplotlib.pyplot as plt
    states = list(STATE_NAMES.values())
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, col, lab in ((axes[0], 'r', 'r(prediction, S) within the state'),
                         (axes[1], 'r2', 'R² within the state')):
        for j, st in enumerate(states):
            for i, g in enumerate(nd.GROUPS):
                v = acc[(acc.state == st) & (acc.group == g)].dropna(subset=[col])
                x0 = j + (i - 0.5) * 0.38
                ax.bar(x0, v[col].mean(), 0.34, yerr=v[col].sem(), color=nd.GROUP_COLORS[g], alpha=0.5, capsize=3,
                       label=g if j == 0 else None)
                sig = (v.p_r < 0.05).to_numpy()
                xs = np.full(len(v), x0) + np.linspace(-0.08, 0.08, len(v))
                ax.scatter(xs[sig], v[col][sig], c='k', s=10, zorder=3)
                ax.scatter(xs[~sig], v[col][~sig], facecolors='w', edgecolors='k', s=10, lw=0.6, zorder=3)
        ax.axhline(0, c='k', lw=0.6)
        ax.set_xticks(range(len(states)), states)
        ax.set_xlim(-0.6, len(states) - 0.4)
        ax.set_ylabel(lab, fontsize=8)
        ax.legend(fontsize=7)
    axes[1].set_ylim(max(axes[1].get_ylim()[0], -1.5), None)
    fig.suptitle('where does the M1 prediction (S from integrated velocity) work? (filled = beats the null)',
                 fontsize=10)
    fig.tight_layout()
    return fig


def split_vs_m1_figure(enc: pd.DataFrame, worms: dict, method: str = 'z_pooled', figsize=(13, 4.5)):
    """Does the velocity coupling differ between forward and reverse movement? Left: within-worm CV R² of M1
    (signed velocity) and the direction split (forward and reverse speed with free gains), one line per worm,
    with a paired Wilcoxon p per group. Right: (g_fwd, g_rev) per worm in pooled units; M1 is the line
    g_rev = −g_fwd, so worms off that line couple differently to forward and reverse movement."""
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    fig, ax = plt.subplots(1, 2, figsize=figsize, gridspec_kw={'width_ratios': [1, 1.1]})
    P = enc[enc['var'] == 'vel_lp'].pivot_table(index=['group', 'worm'], columns='model', values='frac_beh')
    for i, g in enumerate(nd.GROUPS):
        Q = P.loc[g][['leaky', 'split']].dropna()
        for _, r in Q.iterrows():
            ax[0].plot([i - 0.15, i + 0.15], r.to_numpy(), c=nd.GROUP_COLORS[g], lw=0.9, alpha=0.6, marker='o', ms=3)
        d = Q['split'] - Q['leaky']
        try:
            p = wilcoxon(d).pvalue if (d != 0).any() else np.nan
        except ValueError:
            p = np.nan
        ax[0].text((i + 0.5) / 2, 0.98, f'{g}: split better in {int((d > 0).sum())}/{len(d)}, Wilcoxon p = {p:.2f}',
                   transform=ax[0].transAxes, ha='center', va='top', fontsize=8, color=nd.GROUP_COLORS[g])
    ax[0].axhline(0, c='k', lw=0.5)
    ax[0].set_xticks([-0.15, 0.15, 0.85, 1.15], ['M1', 'split', 'M1', 'split'])
    ax[0].set_xlim(-0.5, 1.5)
    lo, hi = ax[0].get_ylim()
    ax[0].set_ylim(lo, hi + 0.15 * (hi - lo))                     # room for the stats line
    ax[0].set_ylabel('within-worm CV R²')
    ax[0].set_title('signed velocity (M1) vs forward / reverse separately', fontsize=9)
    E = rescale(enc[enc.model == 'split'], worms, method)
    for g in nd.GROUPS:
        e = E[E.group == g]
        sig = (e.p_frac_beh < 0.05).to_numpy()
        ax[1].scatter(e.g_fwd[sig], e.g_rev[sig], c=nd.GROUP_COLORS[g], s=26, label=g)
        ax[1].scatter(e.g_fwd[~sig], e.g_rev[~sig], facecolors='w', edgecolors=nd.GROUP_COLORS[g], s=26)
    m = 1.1 * np.nanmax(np.abs(E[['g_fwd', 'g_rev']].to_numpy())) if len(E) else 1.0
    ax[1].plot([-m, m], [m, -m], c='k', ls='--', lw=1, label='M1: g_rev = −g_fwd')
    ax[1].axhline(0, c='0.6', lw=0.5)
    ax[1].axvline(0, c='0.6', lw=0.5)
    ax[1].set_xlim(-m, m)
    ax[1].set_ylim(-m, m)
    ax[1].set_xlabel('g_fwd: ΔS per 0.01 mm/s forward')
    ax[1].set_ylabel('g_rev: ΔS per 0.01 mm/s reverse')
    ax[1].legend(fontsize=7, loc='upper right')
    ax[1].set_title('direction-dependent gains (filled = split model beats its null)', fontsize=9)
    fig.tight_layout()
    return fig
