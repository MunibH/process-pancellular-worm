"""Reduced-rank ridge regression (RRR) of movement out of a multi-output signal.

Ported from ``g5ht-pipeline/gfp_control.ipynb`` (cells 36-62), where it cleaned the body-grid and the 1-D A-P
profile of a GFP/RFP control worm. Here it takes any (T, B) signal matrix (the spatiotemporal kymograph
``P['K_fluc']``, a voxel matrix, ROI traces) and a lagged movement design built from speed, posture modes
(eigenworms) and the tangent-angle kymograph.

Why reduced rank (the notebook's rationale, kept):
    Independent per-output ridge fails on low-SNR outputs: with hundreds of design columns and a few hundred
    frames each output's coefficients are noise and the cross-validated R² is ~0 even when a real movement
    artifact is present. All outputs share the *same movement*, so the movement-predicted matrix Y_hat = X B
    is low-rank: a few temporal modes (estimated with high SNR from every output at once) with output-specific
    gains and signs. RRR solves  min_B ||Y - X B||² + alpha ||B||²  s.t. rank(B) <= r  in closed form:
    full ridge B_ridge, SVD of the training fit X_tr B_ridge = U S V^T, B_rrr = B_ridge V_r V_r^T. alpha and r are
    chosen by K-fold CV on the median per-output R²; every reported R² and residual is out-of-fold.

    from g5ht_analysis.artifacts import rrr
    X = rrr.movement_design(P['T']['speed_lp'].to_numpy(), P['angles'], dt=P['dt'])
    fit = rrr.fit(X, P['K_fluc'])                          # alpha, rank, out-of-fold prediction, per-bin CV R²
    rrr.fig_before_after(P['T']['t'].to_numpy(), P['K_fluc'], fit)
    rrr.fig_residual_coupling(P['K_fluc'], fit, speed, angles)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.linalg import solve, svd

LAGS = (-3, -2, -1, 0, 1, 2, 3)            # volumes (+- ~1.6 s at 0.53 s/vol)
ALPHA_GRID = np.logspace(0, 4, 9)
RANK_GRID = (1, 2, 3, 4, 6, 8, 12)


# ----------------------------------------------------------------------------- design
def interp_nan(a: np.ndarray) -> np.ndarray:
    """Linear interpolation of NaN samples along time ((T,) or (T, k))."""
    a = np.array(a, float)
    if a.ndim == 1:
        idx = np.arange(len(a)); m = np.isnan(a)
        if m.any() and (~m).sum() >= 2:
            a[m] = np.interp(idx[m], idx[~m], a[~m])
        return a
    return np.column_stack([interp_nan(a[:, j]) for j in range(a.shape[1])])


def shift(a: np.ndarray, L: int) -> np.ndarray:
    """Shift rows by L (edge-padded)."""
    out = np.empty_like(a)
    if L > 0:
        out[:L] = a[0]; out[L:] = a[:-L]
    elif L < 0:
        out[L:] = a[-1]; out[:L] = a[-L:]
    else:
        out[:] = a
    return out


def eigenworms(angles: np.ndarray, n_pcs: int = 4) -> np.ndarray:
    """(T, n_pcs) posture-mode scores: PCA of the NaN-interpolated, mean-removed body-angle kymograph."""
    A = interp_nan(angles)
    A = A - np.nanmean(A, 0, keepdims=True)
    U, s, Vt = svd(A, full_matrices=False)
    return (U[:, :n_pcs] * s[:n_pcs])


def movement_design(speed: np.ndarray, angles: np.ndarray, dt: float = None, lags=LAGS, n_pcs: int = 4,
                    n_angles: int = None) -> np.ndarray:
    """(T, p) lagged, mildly non-linear movement design: speed, speed², eigenworm scores and their squares, body
    angles (every ``n_angles``-th segment), each at every lag in ``lags`` (edge-padded)."""
    sp = interp_nan(speed)
    ew = eigenworms(angles, n_pcs)
    ang = interp_nan(angles)
    if n_angles:
        ang = ang[:, :: max(1, ang.shape[1] // n_angles)]
    base = np.column_stack([sp, sp ** 2, ew, ew ** 2, ang])
    return np.concatenate([shift(base, L) for L in lags], axis=1)


# ----------------------------------------------------------------------------- fit
def rrr_oof(X: np.ndarray, Y: np.ndarray, alpha: float, rank: int, folds: list) -> np.ndarray:
    """Out-of-fold reduced-rank ridge predictions (shared low-rank B). ``folds``: [(train_idx, test_idx)]."""
    P = np.zeros_like(Y)
    I = np.eye(X.shape[1])
    for tr, te in folds:
        mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-8
        my = Y[tr].mean(0)
        Xtr, Xte = (X[tr] - mx) / sx, (X[te] - mx) / sx
        B = solve(Xtr.T @ Xtr + alpha * I, Xtr.T @ (Y[tr] - my))     # full-rank ridge
        _, _, Vt = svd(Xtr @ B, full_matrices=False)                  # rank-reduce on the training fit
        Vr = Vt[:rank].T
        P[te] = Xte @ (B @ Vr @ Vr.T) + my
    return P


def r2_cols(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Per-output R² of predictions ``P`` for ``Y``."""
    sr = ((Y - P) ** 2).sum(0); st = ((Y - Y.mean(0)) ** 2).sum(0)
    return 1 - sr / np.where(st == 0, np.nan, st)


def kfold(n: int, n_splits: int = 5, seed: int = 0, shuffle: bool = True) -> list:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n) if shuffle else np.arange(n)
    out = []
    for te in np.array_split(idx, n_splits):
        tr = np.setdiff1d(idx, te)
        out.append((np.sort(tr), np.sort(te)))
    return out


def fit(X: np.ndarray, Y: np.ndarray, rows: np.ndarray = None, alphas=ALPHA_GRID, ranks=RANK_GRID, n_splits: int = 5,
        seed: int = 0) -> dict:
    """Cross-validated RRR of ``Y`` (T, B) on ``X`` (T, p) over ``rows`` (default: rows where everything is finite).

    Returns dict(alpha, rank, rows, cols, P (out-of-fold prediction, rows x cols), R (residual), r2 (per column),
    var_removed (fraction of total variance removed), scores (every (alpha, rank) median R²))."""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    if rows is None:
        rows = np.isfinite(X).all(1)
    rows = np.asarray(rows, bool) & np.isfinite(X).all(1)
    cols = np.isfinite(Y[rows]).all(0) & (np.nanstd(Y[rows], 0) > 0)
    Xf, Yf = X[rows], Y[rows][:, cols]
    folds = kfold(len(Xf), n_splits, seed)
    best, scores = None, []
    for al in alphas:
        for rk in [r for r in ranks if r <= Xf.shape[1]]:
            P = rrr_oof(Xf, Yf, al, rk, folds)
            s = float(np.nanmedian(r2_cols(Yf, P)))
            scores.append({'alpha': al, 'rank': rk, 'median_r2': s})
            if best is None or s > best['median_r2']:
                best = dict(alpha=al, rank=rk, median_r2=s, P=P)
    r2 = r2_cols(Yf, best['P'])
    vb = np.nanvar(Yf, 0).sum(); va = np.nanvar(Yf - best['P'], 0).sum()
    R = np.full(Y.shape, np.nan); Pf = np.full(Y.shape, np.nan)
    R[np.ix_(np.flatnonzero(rows), np.flatnonzero(cols))] = Yf - best['P']
    Pf[np.ix_(np.flatnonzero(rows), np.flatnonzero(cols))] = best['P']
    return dict(alpha=best['alpha'], rank=best['rank'], rows=rows, cols=cols, P=Pf, R=R, r2=r2,
                var_removed=float(1 - va / vb) if vb > 0 else np.nan, scores=pd.DataFrame(scores))


def independent_ridge_r2(X: np.ndarray, Y: np.ndarray, rows: np.ndarray, alphas=ALPHA_GRID, n_splits: int = 5,
                         seed: int = 0) -> np.ndarray:
    """Per-output CV R² of an independent ridge per output (the baseline RRR improves on)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xf = np.asarray(X, float)[rows]
    out = np.full(Y.shape[1], np.nan)
    folds = kfold(len(Xf), n_splits, seed)
    for j in range(Y.shape[1]):
        y = np.asarray(Y, float)[rows, j]
        if not np.isfinite(y).all() or y.std() == 0:
            continue
        p = np.zeros_like(y)
        for tr, te in folds:
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(Xf[tr], y[tr])
            p[te] = m.predict(Xf[te])
        out[j] = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return out


# ----------------------------------------------------------------------------- validation
def _absr(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = a.std() * b.std()
    return np.nan if d == 0 else abs((a * b).mean() / d)


def coupling_table(Y: np.ndarray, fitres: dict, speed: np.ndarray, angles: np.ndarray, n_pcs: int = 4) -> dict:
    """|Pearson r| of the output-mean signal with speed, the most coupled eigenworm and body-bend energy, before vs
    after removal; plus per-angle-segment coupling curves and per-output coupling maps."""
    rows, cols = fitres['rows'], fitres['cols']
    Yf = np.asarray(Y, float)[rows][:, cols]; Rf = Yf - fitres['P'][rows][:, cols]
    spd = interp_nan(speed)[rows]; ew = eigenworms(angles, n_pcs)[rows]; ang = interp_nan(angles)[rows]
    g_obs, g_res = np.nanmean(Yf, 1), np.nanmean(Rf, 1)
    pick = int(np.argmax([_absr(g_obs, ew[:, k]) for k in range(ew.shape[1])]))
    bend = np.sqrt(np.nanmean(ang ** 2, 1))
    glob = {'speed (|signal|)': (_absr(np.abs(g_obs), spd), _absr(np.abs(g_res), spd)),
            f'eigenworm {pick + 1}': (_absr(g_obs, ew[:, pick]), _absr(g_res, ew[:, pick])),
            'body-bend energy': (_absr(np.abs(g_obs), bend), _absr(np.abs(g_res), bend))}
    ang_b = np.array([_absr(g_obs, ang[:, k]) for k in range(ang.shape[1])])
    ang_a = np.array([_absr(g_res, ang[:, k]) for k in range(ang.shape[1])])

    def per_output(M, feat, use_abs):
        return np.array([_absr(np.abs(M[:, j]) if use_abs else M[:, j], feat) for j in range(M.shape[1])])
    maps = {'speed': (per_output(Yf, spd, True), per_output(Rf, spd, True)),
            f'eigenworm {pick + 1}': (per_output(Yf, ew[:, pick], False), per_output(Rf, ew[:, pick], False)),
            'body-bend energy': (per_output(Yf, bend, True), per_output(Rf, bend, True))}
    return dict(global_=glob, angle_before=ang_b, angle_after=ang_a, per_output=maps, eigenworm=pick,
                g_obs=g_obs, g_res=g_res, ew_trace=ew[:, pick], speed=spd)


# ----------------------------------------------------------------------------- figures
def fig_before_after(t: np.ndarray, Y: np.ndarray, fitres: dict, r2_independent: np.ndarray = None, cmap='BrBG',
                     ylabel='output (sorted)'):
    """Before / after heatmaps of the outputs (sorted by mean), the per-output CV R² curve and, when given, the
    histogram against the independent-ridge R² (the notebook's two figures combined)."""
    import matplotlib.pyplot as plt
    rows, cols = fitres['rows'], fitres['cols']
    Yf = np.asarray(Y, float)[rows][:, cols]; Rf = Yf - fitres['P'][rows][:, cols]
    tt = np.asarray(t)[rows]
    order = np.argsort(np.nanmean(Yf, 0))
    vmax = np.nanpercentile(np.abs(Yf), 98)
    ext = [tt[0], tt[-1], 0, Yf.shape[1]]
    fig, ax = plt.subplots(2, 2, figsize=(14, 7), gridspec_kw={'width_ratios': [3, 1.1]})
    ax[0, 0].imshow(Yf[:, order].T, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax, extent=ext)
    ax[0, 0].set_ylabel(ylabel); ax[0, 0].set_title('before (observed)')
    ax[1, 0].imshow(Rf[:, order].T, aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax, extent=ext)
    ax[1, 0].set_ylabel(ylabel); ax[1, 0].set_xlabel('time (s)')
    ax[1, 0].set_title(f"after reduced-rank movement removal (rank {fitres['rank']}, alpha {fitres['alpha']:.3g}; "
                       f"{100 * fitres['var_removed']:.1f}% of variance removed)")
    ax[0, 1].plot(np.flatnonzero(cols), fitres['r2'], color='slateblue')
    ax[0, 1].fill_between(np.flatnonzero(cols), 0, fitres['r2'], color='slateblue', alpha=0.3)
    ax[0, 1].axhline(0, color='k', lw=0.5, ls='--'); ax[0, 1].set_xlabel('output'); ax[0, 1].set_ylabel('CV R²')
    ax[0, 1].set_title('movement-explained variance per output')
    ax[1, 1].hist(fitres['r2'], bins=25, alpha=0.6, color='seagreen', label='reduced-rank')
    if r2_independent is not None:
        ax[1, 1].hist(r2_independent[np.isfinite(r2_independent)], bins=25, alpha=0.6, color='0.6', label='independent ridge')
    ax[1, 1].axvline(0, color='k', ls='--', lw=0.5); ax[1, 1].set_xlabel('per-output CV R²'); ax[1, 1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def fig_residual_coupling(t: np.ndarray, Y: np.ndarray, fitres: dict, speed: np.ndarray, angles: np.ndarray):
    """Global coupling bars (speed / eigenworm / bend energy, before vs after), per-angle-segment coupling, the
    global trace before/after with the eigenworm, and the per-output coupling histograms."""
    import matplotlib.pyplot as plt
    c = coupling_table(Y, fitres, speed, angles)
    tt = np.asarray(t)[fitres['rows']]
    fig = plt.figure(figsize=(16, 7.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.1, 2])
    a = fig.add_subplot(gs[0, 0]); labels = list(c['global_']); xb = np.arange(len(labels))
    a.bar(xb - 0.2, [c['global_'][k][0] for k in labels], 0.4, color='0.6', label='before')
    a.bar(xb + 0.2, [c['global_'][k][1] for k in labels], 0.4, color='seagreen', label='after')
    a.set_xticks(xb); a.set_xticklabels(labels, rotation=25, ha='right', fontsize=8); a.set_ylabel('|Pearson r| with mean signal')
    a.legend(frameon=False, fontsize=8); a.set_title('global coupling')
    a = fig.add_subplot(gs[0, 1]); bp = np.arange(len(c['angle_before']))
    a.plot(bp, c['angle_before'], color='0.6', label='before'); a.plot(bp, c['angle_after'], color='seagreen', label='after')
    a.set_xlabel('body position (head -> tail)'); a.set_ylabel('|r| with mean signal'); a.legend(frameon=False, fontsize=8)
    a.set_title('body-angle coupling')
    a = fig.add_subplot(gs[0, 2])
    a.plot(tt, c['g_obs'], color='0.5', lw=0.8, label='observed'); a.plot(tt, c['g_res'], color='seagreen', lw=1.0, label='corrected (residual)')
    a.set_xlabel('time (s)'); a.set_ylabel('mean signal'); a.legend(frameon=False, fontsize=8, loc='upper left')
    ax2 = a.twinx(); ax2.plot(tt, c['ew_trace'], color='firebrick', lw=0.8, alpha=0.6); ax2.set_ylabel(f"eigenworm {c['eigenworm'] + 1}", color='firebrick')
    a.set_title('corrected vs posture')
    for j, (name, (mb, ma)) in enumerate(c['per_output'].items()):
        a = fig.add_subplot(gs[1, j])
        a.hist(mb[np.isfinite(mb)], bins=25, alpha=0.6, color='0.6', label='before')
        a.hist(ma[np.isfinite(ma)], bins=25, alpha=0.6, color='seagreen', label='after')
        a.set_xlabel('|Pearson r|'); a.set_ylabel('# outputs'); a.legend(frameon=False, fontsize=8)
        a.set_title(f'{name}: median |r| {np.nanmedian(mb):.2f} -> {np.nanmedian(ma):.2f}', fontsize=10)
    return fig


def run_prep(P: dict, speed_col: str = 'speed_lp', n_fit: int = None, **fit_kw) -> dict:
    """RRR on a spatiotemporal ``preps`` entry: ``P['K_fluc']`` (T, B) on a design from ``P['T'][speed_col]`` and
    ``P['angles']``; ``n_fit`` restricts to the first frames (the notebook used 210)."""
    X = movement_design(P['T'][speed_col].to_numpy(float), P['angles'], dt=P['dt'])
    rows = np.isfinite(X).all(1)
    if n_fit:
        rows[n_fit:] = False
    out = fit(X, P['K_fluc'], rows=rows, **fit_kw)
    out['X'] = X
    return out
