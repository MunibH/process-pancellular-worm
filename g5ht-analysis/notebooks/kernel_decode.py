"""Spatiotemporal-kernel decoding and encoding of locomotion from the g5HT kymograph
(used by ``kernel_decoding_20261027.ipynb``; heavy stages in ``run_kernel_decode.py`` under Slurm).

Question: is the spatiotemporal profile of the release, K_fluc(x, t), more informative for behaviour than its
temporal profile alone, the level β(x)·m0(t) (``spatiotemporal.level_recon``)? Previous tests (nested band decoders,
every-bin ridge) were cross-worm and scale-free. Here the decoder has an explicit, drawable spatiotemporal weight map

    y(t) = Σ_x Σ_τ W(x, τ) · K(x, t − τ) + c,      W = Bx · C · Bτᵀ

with a small spatial basis Bx (NX Gaussian bumps along A-P) and temporal basis Bτ (8 exponential lag filters, 4 on each
side of zero: τ < 0 = the signal AFTER the behaviour, where the response lives; τ > 0 = before), so C has NX × NT
coefficients that ridge regression can learn. Nested models on identical frames / CV / α grid:

    L   level      input β(x)·m0(t) → a 1-D temporal kernel on m0 (the temporal profile alone)
    S   separable  K_fluc, rank-1 C = u vᵀ (a learned spatial weighting, one temporal kernel)
    F   full       K_fluc, free C (lag-dependent weighting: patterns that move or differ in timing along the axis)
    PC1 / PC3      lagged scores of the per-worm SVD modes 1 / 1–3 (modes from the training blocks); PC3s = modes
                   2–3 time-shifted (dimension control)
    L+move         L plus explicit 'signal movement' features (A-P flow of the kymograph, centre-of-mass velocity,
                   d/dt of the A-P gradient); L+move_s = the same with the movement features time-shifted
    controls       F with bin identities shuffled (space_shuffle), F with the lag axis reversed (lag_reverse)

Scoring: within-worm blocked CV (GAP_S = 60 s ≥ the longest lag, so test inputs never overlap training inputs),
block-centred R², r, explained SD in behaviour units (sd_expl), AUC for is_reverse; shift nulls (behaviour shifted
≥ 60 s, full refit, the SAME shifts for every model so differences have a paired null). Cross-worm: leave-one-worm-out
r within sensors and a fixed-weight transfer in shared pooled-SD units (sd_expl and cov(ŷ, y), scale-sensitive).

Encoding (behaviour → kymograph): K_fluc(x, t) ≈ Σ_τ H_b(x, τ) b(t − τ), multi-output ridge to every bin, one
behaviour b at a time; rank-1 (H_b = a_b(x) h_b(τ): one temporal response scaled along the axis) vs full (different
timing at different places); metric = held-out explained variance summed over bins in pooled SD² (scale-sensitive
by construction).

Power: y_syn = y + g·SD(y)·z(t) with z a standardised spatial feature of the REAL residual R; the smallest g at which
F − L is detected says whether a negative result is informative.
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

import norm_decode as nd  # noqa: E402
import spatiotemporal as st  # noqa: E402
from signal_behavior import _fill_short_gaps, _savgol  # noqa: E402

CACHE_DIR = os.environ.get('KD_CACHE_DIR', os.path.join(HERE, 'kernel_cache'))
NX = 5                                    # spatial bumps
BUMP_CENTRES_UM = (10.0, 40.0, 70.0, 100.0, 130.0)
BUMP_SIGMA_UM = 20.0
TAU_C_S = (2.0, 5.0, 15.0, 40.0)          # exponential lag filters, each side of zero (2 s: the fastest per-bin τ seen in section 4)
AFTER_S = 60.0                            # signal after the behaviour (τ < 0) kept up to 60 s
BEFORE_S = 30.0                           # signal before the behaviour (τ > 0) kept up to 30 s
GAP_S = 60.0                              # CV gap ≥ the longest lag
N_BLOCKS = 5
MIN_BLOCK_S = 60.0
ALPHAS = np.logspace(-2, 4, 7)
MAX_GAP_S = st.MAX_GAP_S
MIN_SHIFT_S = 60.0
LAG_GRID_S = np.arange(-AFTER_S, BEFORE_S + 0.5, 1.0)      # for drawing W(x, τ)
TARGETS = ('vel_lp', 'speed_lp', 'vel_int', 'head_curv_lp', 'head_move', 'is_reverse')
ENC_INPUTS = ('vel_lp', 'speed_lp', 'head_curv_lp', 'is_reverse')
MODELS = ('L', 'S', 'F', 'PC1', 'PC3', 'PC3s', 'L+move', 'L+move_s', 'F_shuffle', 'F_lagrev')
N_SHUFFLE = 5
INJECT_G = (0.1, 0.2, 0.3, 0.5, 1.0)
INJECT_FEATURES = ('band3', 'grad')
GROUPS, GROUP_COLORS = st.GROUPS, st.GROUP_COLORS


# ----------------------------------------------------------------------------- bases
def spatial_basis(x: np.ndarray, centres=BUMP_CENTRES_UM, sigma: float = BUMP_SIGMA_UM) -> np.ndarray:
    """(B, NX) Gaussian bumps along the A-P axis, each column normalised to sum 1 (a projection is a weighted mean)."""
    Bx = np.exp(-0.5 * ((x[:, None] - np.asarray(centres)[None]) / sigma) ** 2)
    return Bx / Bx.sum(0, keepdims=True)


def temporal_filters(dt: float, after_s: float = AFTER_S, before_s: float = BEFORE_S, taus=TAU_C_S) -> list:
    """Impulse responses on the lag grid τ (s) for the two sides: list of (lag_s array, weights) with
    τ < 0 = signal after the behaviour (anticausal filter of the signal), τ > 0 = before (causal). Each kernel is
    normalised to unit sum inside its window."""
    out = []
    for side, span in (('after', after_s), ('before', before_s)):
        n = int(round(span / dt))
        lag = np.arange(1, n + 1) * dt
        for tc in taus:
            w = np.exp(-lag / tc)
            w /= w.sum()
            out.append((-lag if side == 'after' else lag, w))
    return out


def filter_bank(Y: np.ndarray, dt: float, filters=None, missing_max: float = 0.1) -> np.ndarray:
    """(T, p·NT) lagged features: every column of ``Y`` (T, p) passed through every temporal filter. A value is NaN
    when more than ``missing_max`` of the kernel mass falls on NaN samples or outside the recording."""
    filters = filters or temporal_filters(dt)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    T, p = Y.shape
    fin = np.isfinite(Y)
    Z = np.where(fin, Y, 0.0)
    cols = []
    for lag_s, w in filters:
        k = np.round(lag_s / dt).astype(int)          # output(t) = Σ_i w_i · Y(t − k_i)
        acc = np.zeros((T, p))
        miss = np.zeros((T, p))
        for ki, wi in zip(k, w):
            sh = np.roll(Z, ki, axis=0)
            fm = np.roll(fin, ki, axis=0).astype(float)
            if ki > 0:
                sh[:ki] = 0.0; fm[:ki] = 0.0
            elif ki < 0:
                sh[ki:] = 0.0; fm[ki:] = 0.0
            acc += wi * sh
            miss += wi * (1.0 - fm)
        acc[miss > missing_max] = np.nan
        cols.append(acc)
    return np.concatenate(cols, 1)


ENC_LAG_GRID_S = np.arange(-BEFORE_S, AFTER_S + 0.5, 1.0)   # encoding: τ > 0 = behaviour before the signal


def kernel_on_grid(C: np.ndarray, Bx: np.ndarray, dt: float, lag_grid=LAG_GRID_S, filters=None) -> np.ndarray:
    """W(x, τ) on the lag grid from coefficients C (NX, NT): Σ_i Σ_j C_ij bump_i(x) filter_j(τ) (weight per second)."""
    filters = filters or temporal_filters(dt)
    Bt = np.zeros((len(filters), lag_grid.size))
    for j, (lag_s, w) in enumerate(filters):
        idx = np.round(lag_s - lag_grid[0]).astype(int)
        ok = (idx >= 0) & (idx < lag_grid.size)
        np.add.at(Bt[j], idx[ok], w[ok] / dt)        # weight per second
    return Bx @ C @ Bt


# ----------------------------------------------------------------------------- designs
def _proj(K: np.ndarray, Bx: np.ndarray) -> np.ndarray:
    """(T, NX) nan-aware weighted means of the bins (a bump's projection is NaN when < 70 % of its mass is finite)."""
    fin = np.isfinite(K)
    Z = np.where(fin, K, 0.0)
    num = Z @ Bx
    den = fin.astype(float) @ Bx
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / den
    out[den < 0.7] = np.nan
    return out


def kymo_filled(P: dict) -> np.ndarray:
    return st._fill_gaps_cols(P['K_fluc'], P['dt'])


def design_full(P: dict, K: np.ndarray = None, Bx: np.ndarray = None, lag_reverse: bool = False) -> np.ndarray:
    """(T, NX·NT) features of the full model: bump projections of K_fluc through the temporal filters."""
    K = kymo_filled(P) if K is None else K
    Bx = spatial_basis(P['x']) if Bx is None else Bx
    filters = temporal_filters(P['dt'])
    if lag_reverse:
        filters = [(-lag, w) for lag, w in filters]
    return filter_bank(_proj(K, Bx), P['dt'], filters)


def design_level(P: dict, sep: dict) -> np.ndarray:
    """(T, NT) features of the level model: m0 through the temporal filters (β(x)·m0 projected on any bump is a
    scaled copy of m0, so one copy is the honest L)."""
    m0 = _fill_short_gaps(sep['m0'], int(round(MAX_GAP_S / P['dt'])))
    return filter_bank(m0, P['dt'])


def pc_modes(K: np.ndarray, train: np.ndarray, k: int) -> np.ndarray:
    """(B, k) spatial modes from the SVD of the training frames (NaN → 0 after centring)."""
    Kt = K[train]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Kc = Kt - np.nanmean(Kt, 0, keepdims=True)
    Z = np.where(np.isfinite(Kc), Kc, 0.0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    V = Vt[:k].T
    V *= np.sign(V.sum(0, keepdims=True) + 1e-12)
    return V


def _proj_signed(K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """(T, k) nan-aware K @ V: the finite bins' contribution rescaled by the missing |V| mass; NaN when < 70 % of
    the mass is finite."""
    fin = np.isfinite(K)
    Z = np.where(fin, K, 0.0)
    mass = fin.astype(float) @ np.abs(V)
    tot = np.abs(V).sum(0)[None]
    with np.errstate(invalid='ignore', divide='ignore'):
        out = (Z @ V) * tot / mass
    out[mass < 0.7 * tot] = np.nan
    return out


def design_pc(P: dict, K: np.ndarray, train: np.ndarray, k: int, shift_modes=None, rng=None) -> np.ndarray:
    """(T, k·NT) lagged scores of modes 1..k fitted on ``train``; ``shift_modes`` (list of mode indices) are
    circularly shifted in time by ≥ MIN_SHIFT_S (dimension control)."""
    V = pc_modes(K, train, k)
    S = _proj_signed(K, V)
    if shift_modes:
        rng = rng or np.random.default_rng(0)
        s = int(st._shift_idx(K.shape[0], P['dt'], 1, rng)[0])
        for m in shift_modes:
            S[:, m] = np.roll(S[:, m], s)
    return filter_bank(S, P['dt'])


def movement_features(P: dict, F: pd.DataFrame = None) -> np.ndarray:
    """(T, 3) explicit 'signal movement' series from the smoothed kymograph: the A-P flow
    u(t) = −Σ_x K_t K_x / Σ_x (K_x² + ε) (µm/s; > 0 = the pattern moves posterior), the centre-of-mass velocity of
    the level above THETA0 (µm/s) and d/dt of the A-P gradient (pooled SD per 100 µm per s)."""
    dt, x = P['dt'], P['x']
    Ks = P['Ks_fluc']
    dx = float(np.median(np.diff(x)))
    Kx = np.gradient(np.where(np.isfinite(Ks), Ks, np.nan), dx, axis=1)
    Kt = np.column_stack([_savgol(Ks[:, b], int(round(st.DERIV_WIN_S / dt)), dt, deriv=1) for b in range(len(x))])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        eps = 0.1 * np.nanmedian(Kx ** 2)
        ok = np.isfinite(Kx) & np.isfinite(Kt)
        num = np.nansum(np.where(ok, -Kt * Kx, 0.0), 1)
        den = np.nansum(np.where(ok, Kx ** 2 + eps, 0.0), 1)
        u = np.where(ok.mean(1) >= 0.7, num / np.where(den > 0, den, np.nan), np.nan)
        Wt = np.clip(P['Ks_abs'] - st.THETA0, 0, None)
        Wt = np.where(np.isfinite(Wt), Wt, 0.0)
        sw = Wt.sum(1)
        xcm = np.where(sw > 0, (Wt * x[None]).sum(1) / np.where(sw > 0, sw, 1), np.nan)
        v_cm = _savgol(xcm, int(round(st.DERIV_WIN_S / dt)), dt, deriv=1)
        xc = x - x.mean()
        Kc = Ks - np.nanmean(Ks, 1, keepdims=True)
        wx = np.where(np.isfinite(Kc), xc[None], np.nan)
        grad = np.nansum(np.nan_to_num(Kc) * np.nan_to_num(wx), 1) / np.nansum(wx ** 2, 1) * 100.0
        grad[np.isfinite(Ks).mean(1) < 0.7] = np.nan
        dgrad = _savgol(grad, int(round(st.DERIV_WIN_S / dt)), dt, deriv=1)
    return np.column_stack([u, v_cm, dgrad])


def design_move(P: dict, sep: dict, shift: bool = False, rng=None) -> np.ndarray:
    """L features plus the movement features through the filters (``shift``: movement series time-shifted)."""
    M = movement_features(P)
    k = int(round(MAX_GAP_S / P['dt']))
    M = np.column_stack([_fill_short_gaps(M[:, i], k) for i in range(M.shape[1])])
    if shift:
        rng = rng or np.random.default_rng(0)
        M = np.roll(M, int(st._shift_idx(len(M), P['dt'], 1, rng)[0]), axis=0)
    return np.column_stack([design_level(P, sep), filter_bank(M, P['dt'])])


# ----------------------------------------------------------------------------- fitting
def _standardise(Xtr, Xte):
    m, s = Xtr.mean(0), Xtr.std(0)
    s[s == 0] = 1.0
    return (Xtr - m) / s, (Xte - m) / s


def ridge_multi(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, alphas=ALPHAS) -> np.ndarray:
    """(n_alpha, n_te, n_out) ridge predictions for every α from one SVD (features standardised on the training set,
    Y centred on its training mean); Y may be (n,) or (n, n_out)."""
    y1 = Ytr.ndim == 1
    Y = Ytr[:, None] if y1 else Ytr
    A, B = _standardise(Xtr, Xte)
    ym = Y.mean(0, keepdims=True)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    UY = U.T @ (Y - ym)
    BV = B @ Vt.T
    out = np.stack([ym + BV @ ((s / (s ** 2 + a))[:, None] * UY) for a in alphas])
    return out[:, :, 0] if y1 else out


def ridge_coef(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple:
    """(coef (p, n_out) in the ORIGINAL feature units, intercept) of a standardised ridge fit."""
    y1 = Y.ndim == 1
    Yc = Y[:, None] if y1 else Y
    m, s = X.mean(0), X.std(0)
    s[s == 0] = 1.0
    A = (X - m) / s
    ym = Yc.mean(0)
    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    coef_std = Vt.T @ ((sv / (sv ** 2 + alpha))[:, None] * (U.T @ (Yc - ym)))
    coef = coef_std / s[:, None]
    b0 = ym - m @ coef
    return (coef[:, 0], b0[0]) if y1 else (coef, b0)


def fit_rank1(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, shape: tuple, alphas=ALPHAS, n_iter: int = 12) -> tuple:
    """Rank-1 bilinear ridge C = u vᵀ on features laid out as (NX, NT) blocks (column index = j·NX + i, as
    ``filter_bank`` of a (T, NX) projection produces): alternating ridge on u given v and v given u, initialised
    from the leading singular pair of the full ridge solution. Returns (preds (n_alpha, n_te), (u, v) per α)."""
    nx, nt = shape
    xm = Xtr.mean(0, keepdims=True)
    Xtr, Xte = Xtr - xm, Xte - xm
    preds, uv = [], []
    for a in alphas:
        c, _ = ridge_coef(Xtr, ytr, a)
        C = c.reshape(nt, nx).T                                   # (NX, NT)
        U, s, Vt = np.linalg.svd(C)
        u, v = U[:, 0] * np.sqrt(s[0]), Vt[0] * np.sqrt(s[0])
        Xtr3, Xte3 = Xtr.reshape(len(Xtr), nt, nx), Xte.reshape(len(Xte), nt, nx)
        for _ in range(n_iter):
            Zu = np.einsum('tji,j->ti', Xtr3, v)                  # given v: features for u (n, NX)
            u, _ = ridge_coef(Zu, ytr, a)
            Zv = np.einsum('tji,i->tj', Xtr3, u)                  # given u: features for v (n, NT)
            v, _ = ridge_coef(Zv, ytr, a)
        Zv_tr = np.einsum('tji,i->tj', Xtr3, u)
        vv, b0 = ridge_coef(Zv_tr, ytr, a)
        v = vv
        preds.append(np.einsum('tji,i->tj', Xte3, u) @ v + b0)
        uv.append((u, v))
    return np.array(preds), uv


def n_blocks_for(T: int, dt: float) -> int:
    return int(max(2, min(N_BLOCKS, np.floor(T * dt / MIN_BLOCK_S))))


def blocked_cv(X, y: np.ndarray, dt: float, n_blocks: int = None, gap_s: float = GAP_S, alphas=ALPHAS,
               rank1_shape: tuple = None, rng=None) -> tuple:
    """Held-out predictions (n_alpha, T) from contiguous blocks with ``gap_s`` excluded around the test block on
    both sides, and the block id per frame (−1 = never tested). ``X`` is a (T, p) design or a callable
    ``X(train_mask) -> (T, p)`` for designs that must be built from the training frames (PC modes). ``y`` may be
    (T,) or (T, n_out); NaN rows are dropped from training and testing. ``rank1_shape`` fits the rank-1 model."""
    T = y.shape[0]
    n_blocks = n_blocks or n_blocks_for(T, dt)
    gap = int(round(gap_s / dt))
    idx = np.arange(T)
    pred = np.full((len(alphas),) + y.shape, np.nan)
    bid = np.full(T, -1)
    yok = np.isfinite(y).all(1) if y.ndim == 2 else np.isfinite(y)
    for b, blk in enumerate(np.array_split(idx, n_blocks)):
        train = (idx < blk[0] - gap) | (idx > blk[-1] + gap)
        Xb = X(train) if callable(X) else X
        xok = np.isfinite(Xb).all(1)
        tr = train & xok & yok
        te = blk[xok[blk] & yok[blk]]
        if te.size == 0 or tr.sum() < max(30, Xb.shape[1] + 5):
            continue
        if rank1_shape is not None:
            p, _ = fit_rank1(Xb[tr], y[tr], Xb[te], rank1_shape, alphas)
        else:
            p = ridge_multi(Xb[tr], y[tr], Xb[te], alphas)
        pred[:, te] = p
        bid[te] = b
    return pred, bid


def _block_centre(v: np.ndarray, bid: np.ndarray) -> np.ndarray:
    out = np.full(v.shape, np.nan)
    for b in np.unique(bid[bid >= 0]):
        m = bid == b
        out[m] = v[m] - np.nanmean(v[m], 0)
    return out


def score(pred: np.ndarray, bid: np.ndarray, y: np.ndarray, clf: bool = False) -> dict:
    """Held-out scores at the best α (chosen by the block-centred R², or AUC for a classifier): r2, r, sd_expl
    (behaviour units), auc, alpha index, and the chosen prediction. Prediction and target are centred within each
    test block (the slow drift between blocks is not predictable from the signal and would swamp R²)."""
    ok = bid >= 0
    yc = _block_centre(y, bid)
    best = None
    for ia in range(pred.shape[0]):
        pc = _block_centre(pred[ia], bid)
        m = ok & np.isfinite(pc) & np.isfinite(yc)
        if m.sum() < 20:
            continue
        sst = np.sum(yc[m] ** 2)
        sse = np.sum((yc[m] - pc[m]) ** 2)
        r2 = 1 - sse / sst if sst > 0 else np.nan
        r = np.corrcoef(yc[m], pc[m])[0, 1] if pc[m].std() > 0 else np.nan
        auc = nd._auc(y[m], pred[ia][m]) if clf else np.nan
        key = auc if clf else r2
        if np.isfinite(key) and (best is None or key > best['key']):
            best = dict(key=key, r2=r2, r=r, auc=auc, sd_expl=np.sqrt(max(sst - sse, 0.0) / m.sum()), alpha_idx=ia,
                        n=int(m.sum()), pred=pred[ia])
    if best is None:
        return dict(r2=np.nan, r=np.nan, auc=np.nan, sd_expl=np.nan, alpha_idx=-1, n=0, pred=np.full(y.shape[0], np.nan))
    best.pop('key')
    return best


def score_multi(pred: np.ndarray, bid: np.ndarray, Y: np.ndarray) -> dict:
    """Encoding score: at the best α (summed held-out R² over outputs), the explained variance per output
    (max(SST − SSE, 0) / n, pooled SD²) and its sum, plus the fraction of the block-centred variance explained."""
    ok = bid >= 0
    Yc = _block_centre(Y, bid)
    best = None
    for ia in range(pred.shape[0]):
        Pc = _block_centre(pred[ia], bid)
        m = ok & np.isfinite(Pc).all(1) & np.isfinite(Yc).all(1)
        if m.sum() < 20:
            continue
        sst = np.sum(Yc[m] ** 2, 0)
        sse = np.sum((Yc[m] - Pc[m]) ** 2, 0)
        ev = np.maximum(sst - sse, 0.0) / m.sum()
        tot = (np.sum(sst) - np.sum(sse)) / np.sum(sst) if np.sum(sst) > 0 else np.nan
        if np.isfinite(tot) and (best is None or tot > best['frac']):
            best = dict(frac=tot, ev_bins=ev, ev_total=float(ev.sum()), alpha_idx=ia, n=int(m.sum()))
    return best or dict(frac=np.nan, ev_bins=np.full(Y.shape[1], np.nan), ev_total=np.nan, alpha_idx=-1, n=0)


# ----------------------------------------------------------------------------- per-worm decoding
def worm_designs(P: dict, sep: dict, seed: int = 0) -> dict:
    """Every design of one worm (fixed arrays, or callables of the training mask for the PC models)."""
    rng = np.random.default_rng(seed)
    K = kymo_filled(P)
    Bx = spatial_basis(P['x'])
    d = {'L': design_level(P, sep), 'F': design_full(P, K, Bx), 'F_lagrev': design_full(P, K, Bx, lag_reverse=True),
         'L+move': design_move(P, sep), 'L+move_s': design_move(P, sep, shift=True, rng=rng),
         'PC1': lambda train: design_pc(P, K, train, 1), 'PC3': lambda train: design_pc(P, K, train, 3),
         'PC3s': lambda train: design_pc(P, K, train, 3, shift_modes=[1, 2], rng=np.random.default_rng(seed + 1))}
    d['S'] = d['F']
    for i in range(N_SHUFFLE):
        perm = np.random.default_rng(seed + 100 + i).permutation(len(P['x']))
        d[f'F_shuffle{i}'] = design_full(P, K[:, perm], Bx)
    return d


def _fit_model(name: str, designs: dict, y: np.ndarray, dt: float, clf: bool) -> dict:
    X = designs[name]
    pred, bid = blocked_cv(X, y, dt, rank1_shape=(NX, len(temporal_filters(dt))) if name == 'S' else None)
    return score(pred, bid, y, clf)


def worm_decode(P: dict, sep: dict, targets=TARGETS, n_shift: int = 100, seed: int = 0, jobs: int = 1,
                models=MODELS, log=print) -> tuple:
    """Every (target, model) of one worm with the shift null (the same shifts for every model). Returns the table
    (rows: target, model, r2, r, sd_expl, auc, n, null_mean/null95/p of the primary score, and for every model the
    paired null of model − L) and the fitted kernels at the chosen α on all frames ({target: W (B, lags)} for F,
    (u, v) for S)."""
    from joblib import Parallel, delayed
    dt = P['dt']
    designs = worm_designs(P, sep, seed)
    names = [m for m in models if m != 'F_shuffle'] + [f'F_shuffle{i}' for i in range(N_SHUFFLE)] if 'F_shuffle' in models else list(models)
    rng = np.random.default_rng(seed)
    T = len(P['T'])
    shifts = st._shift_idx(T, dt, n_shift, rng)

    def one_target(t):
        y = P['T'][t].to_numpy(float)
        clf = t == 'is_reverse'
        key = 'auc' if clf else 'r2'
        real = {m: _fit_model(m, designs, y, dt, clf) for m in names}
        null = {m: [] for m in names}
        for s in shifts:
            ys = np.roll(y, s)
            for m in names:
                null[m].append(_fit_model(m, designs, ys, dt, clf)[key])
        rows = []
        for m in names:
            nv = np.array(null[m], float)
            nL = np.array(null['L'], float)
            d_real = real[m][key] - real['L'][key]
            d_null = nv - nL
            rows.append({'target': t, 'model': m, 'r2': real[m]['r2'], 'r': real[m]['r'], 'sd_expl': real[m]['sd_expl'],
                         'auc': real[m]['auc'], 'n': real[m]['n'], 'score': key, 'value': real[m][key],
                         'null_mean': np.nanmean(nv), 'null95': np.nanpercentile(nv, 95),
                         'p': (1 + np.sum(nv >= real[m][key])) / (1 + np.isfinite(nv).sum()),
                         'delta_vs_L': d_real, 'delta_null_mean': np.nanmean(d_null),
                         'delta_null95': np.nanpercentile(d_null, 95),
                         'p_delta': (1 + np.sum(d_null >= d_real)) / (1 + np.isfinite(d_null).sum())})
        # kernels on all frames at the chosen α
        kern = {}
        Xf, Xl = designs['F'], designs['L']
        ok = np.isfinite(Xf).all(1) & np.isfinite(y)
        if 'F' in real and ok.sum() > 40 and real['F']['alpha_idx'] >= 0:
            c, _ = ridge_coef(Xf[ok], y[ok], ALPHAS[real['F']['alpha_idx']])
            nt = len(temporal_filters(dt))
            kern['W_F'] = kernel_on_grid(c.reshape(nt, NX).T, spatial_basis(P['x']), dt)
        okl = np.isfinite(Xl).all(1) & np.isfinite(y)
        if 'L' in real and okl.sum() > 40 and real['L']['alpha_idx'] >= 0:
            c, _ = ridge_coef(Xl[okl], y[okl], ALPHAS[real['L']['alpha_idx']])
            kern['h_L'] = kernel_on_grid(c[None, :], np.ones((1, 1)), dt)[0]
        if 'S' in real and ok.sum() > 40 and real['S']['alpha_idx'] >= 0:
            _, uv = fit_rank1(Xf[ok], y[ok], Xf[ok][:2], (NX, len(temporal_filters(dt))), [ALPHAS[real['S']['alpha_idx']]])
            u, v = uv[0]
            kern['a_S'] = spatial_basis(P['x']) @ u
            kern['b_S'] = kernel_on_grid(v[None, :], np.ones((1, 1)), dt)[0]
        return rows, kern

    out = Parallel(n_jobs=jobs)(delayed(one_target)(t) for t in targets)
    rows = [r for rs, _ in out for r in rs]
    kern = {t: k for t, (_, k) in zip(targets, out)}
    tab = pd.DataFrame(rows)
    tab.insert(0, 'group', P['group'])
    tab.insert(0, 'worm', P['name'])
    log(f"  [{P['name']}] decode: " + ', '.join(f"{t}: F−L {tab[(tab.target == t) & (tab.model == 'F')].delta_vs_L.iloc[0]:+.3f}" for t in targets))
    return tab, kern


# ----------------------------------------------------------------------------- per-worm encoding
def encoding_inputs(P: dict, inputs=ENC_INPUTS) -> np.ndarray:
    """(T, nb·NT) behaviour features: every input through the temporal filters with the sides swapped (the signal
    follows the behaviour: the 'after' side of the decoder is the behaviour's past here)."""
    dt = P['dt']
    k = int(round(MAX_GAP_S / dt))
    B = np.column_stack([_fill_short_gaps(P['T'][c].to_numpy(float), k) for c in inputs])
    filters = [(-lag, w) for lag, w in temporal_filters(dt)]      # behaviour before the signal = positive shift of b
    return filter_bank(B, dt, filters)


def fit_encoding_rank1(Xtr, Ytr, Xte, nb: int, nt: int, alphas=ALPHAS, n_iter: int = 12) -> np.ndarray:
    """Rank-1 per behaviour: Y(t, x) ≈ Σ_b a_b(x) Σ_j h_bj X_bj(t). Columns of X are ordered j·nb + b. ALS on
    h (given a) and a (given h), initialised from the full ridge solution. Returns (n_alpha, n_te, n_out)."""
    n, B = len(Xtr), Ytr.shape[1]
    xm = Xtr.mean(0, keepdims=True)                              # centred inputs: the stacked h-step then needs no
    Xtr, Xte = Xtr - xm, Xte - xm                                # per-output intercept (its design has zero column means)
    Xtr3, Xte3 = Xtr.reshape(n, nt, nb), Xte.reshape(len(Xte), nt, nb)
    out = []
    for a in alphas:
        C, _ = ridge_coef(Xtr, Ytr, a)                           # (nt·nb, B)
        H = np.zeros((nb, nt)); A = np.zeros((nb, B))
        for b in range(nb):
            Cb = C[b::nb, :]                                     # (nt, B)
            U, s, Vt = np.linalg.svd(Cb, full_matrices=False)
            H[b], A[b] = U[:, 0] * np.sqrt(s[0]), Vt[0] * np.sqrt(s[0])
        for _ in range(n_iter):
            Z = np.einsum('tjb,bj->tb', Xtr3, H)                 # given h: (n, nb) → a via multi-output ridge
            A, b0 = ridge_coef(Z, Ytr, a)
            # given a: h_bj from the stacked regression over (t, x) rows: design D[(t,x),(b,j)] = a_b(x) X_bj(t)
            D = np.einsum('tjb,bx->txbj', Xtr3, A).reshape(n * B, nb * nt)
            h, _ = ridge_coef(D, (Ytr - Ytr.mean(0)).reshape(-1), a)
            H = h.reshape(nb, nt)
        Z = np.einsum('tjb,bj->tb', Xtr3, H)
        A, b0 = ridge_coef(Z, Ytr, a)
        out.append(np.einsum('tjb,bj->tb', Xte3, H) @ A + b0)
    return np.array(out)


def worm_encode(P: dict, sep: dict, n_shift: int = 100, seed: int = 0, inputs=ENC_INPUTS, log=print) -> tuple:
    """Behaviour → kymograph, one behaviour at a time (collinear behaviours would otherwise let a sum of
    separable kernels mimic a non-separable one): full vs rank-1 kernels on K_fluc, and the full kernel on the level
    kymograph β(x)·m0(t) (5b-style). Rows: input, output, model, ev_total (pooled SD²), frac, n, null_mean, null95,
    p, delta_vs_rank1 with its paired null; kernels H_b(x, τ) at the chosen α."""
    dt = P['dt']
    nt = len(temporal_filters(dt))
    Y = kymo_filled(P)
    Yl = st._fill_gaps_cols(st.level_recon(P, sep), dt)
    rng = np.random.default_rng(seed)
    shifts = st._shift_idx(len(Y), dt, n_shift, rng)
    filters = [(-lag, w) for lag, w in temporal_filters(dt)]

    def fit(Xd, Yd, model):
        if model == 'rank1':
            pred, bid = _cv_rank1(Xd, Yd, dt, 1, nt)
        else:
            pred, bid = blocked_cv(Xd, Yd, dt)
        return score_multi(pred, bid, Yd)

    cases = {('kymo', 'full'): (Y, 'full'), ('kymo', 'rank1'): (Y, 'rank1'), ('level', 'full'): (Yl, 'full')}
    rows, ev_bins, kern = [], {}, {}
    for inp in inputs:
        X = encoding_inputs(P, (inp,))
        real = {k: fit(X, Yd, m) for k, (Yd, m) in cases.items()}
        null = {k: [] for k in cases}
        for s in shifts:
            Xs = np.roll(X, s, axis=0)
            for k, (Yd, m) in cases.items():
                null[k].append(fit(Xs, Yd, m)['ev_total'])
        for (outp, model), (Yd, m) in cases.items():
            nv = np.array(null[(outp, model)], float)
            base = real[('kymo', 'rank1')]['ev_total']
            d = real[(outp, model)]['ev_total'] - base
            dn = nv - np.array(null[('kymo', 'rank1')], float)
            rows.append({'worm': P['name'], 'group': P['group'], 'input': inp, 'output': outp, 'model': model,
                         'ev_total': real[(outp, model)]['ev_total'], 'frac': real[(outp, model)]['frac'], 'n': real[(outp, model)]['n'],
                         'null_mean': np.nanmean(nv), 'null95': np.nanpercentile(nv, 95),
                         'p': (1 + np.sum(nv >= real[(outp, model)]['ev_total'])) / (1 + np.isfinite(nv).sum()),
                         'delta_vs_rank1': d, 'delta_null95': np.nanpercentile(dn, 95),
                         'p_delta': (1 + np.sum(dn >= d)) / (1 + np.isfinite(dn).sum())})
            ev_bins[f'{inp}|{outp}|{model}'] = real[(outp, model)]['ev_bins']
        ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
        ia = real[('kymo', 'full')]['alpha_idx']
        if ok.sum() > 40 and ia >= 0:
            C, _ = ridge_coef(X[ok], Y[ok], ALPHAS[ia])          # (nt, B)
            kern[f'H_{inp}'] = kernel_on_grid(C.T, np.eye(Y.shape[1]), dt, ENC_LAG_GRID_S, filters)   # (B, lags): τ > 0 = behaviour before
        log(f"  [{P['name']}] encode {inp}: EV kymo full {real[('kymo', 'full')]['ev_total']:.3f} rank-1 "
            f"{real[('kymo', 'rank1')]['ev_total']:.3f} level {real[('level', 'full')]['ev_total']:.3f} (pooled SD²)")
    return pd.DataFrame(rows), dict(ev_bins=ev_bins, kernels=kern)


def _cv_rank1(X, Y, dt, nb, nt, alphas=ALPHAS):
    T = len(Y)
    n_blocks = n_blocks_for(T, dt)
    gap = int(round(GAP_S / dt))
    idx = np.arange(T)
    pred = np.full((len(alphas),) + Y.shape, np.nan)
    bid = np.full(T, -1)
    ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
    for b, blk in enumerate(np.array_split(idx, n_blocks)):
        tr = ok & ((idx < blk[0] - gap) | (idx > blk[-1] + gap))
        te = blk[ok[blk]]
        if te.size == 0 or tr.sum() < max(30, X.shape[1] + 5):
            continue
        pred[:, te] = fit_encoding_rank1(X[tr], Y[tr], X[te], nb, nt, alphas)
        bid[te] = b
    return pred, bid


# ----------------------------------------------------------------------------- pooled: LOWO, transfer, power
def lowo_transfer(preps: dict, seps: dict, targets=TARGETS, models=('L', 'F'), log=print) -> pd.DataFrame:
    """Cross-worm scores for L and F in shared pooled-SD units. Sensors: leave-one-worm-out within the sensor
    group; GFP controls: the model fitted on ALL sensor worms applied unchanged. α per (model, target) = the one
    with the best mean LOWO r. Rows: worm, group, target, model, r, sd_expl, cov (behaviour units × pooled SD...
    cov(ŷ, y) in behaviour units²: linear in the input amplitude), n."""
    names = st.fit_names(preps)
    sens = [n for n in names if preps[n]['group'] == 'g5ht']
    D = {n: {'L': design_level(preps[n], seps[n]), 'F': design_full(preps[n])} for n in names}
    rows = []
    for t in targets:
        clf = t == 'is_reverse'
        ys = {n: preps[n]['T'][t].to_numpy(float) for n in names}
        for m in models:
            def stack(ns):
                X = np.vstack([D[n][m] for n in ns]); y = np.concatenate([ys[n] for n in ns])
                ok = np.isfinite(X).all(1) & np.isfinite(y)
                return X[ok], y[ok]
            # α by mean LOWO r (sensors)
            best = None
            for ia, a in enumerate(ALPHAS):
                rs = []
                for held in sens:
                    Xtr, ytr = stack([n for n in sens if n != held])
                    Xte, yte = D[held][m], ys[held]
                    ok = np.isfinite(Xte).all(1) & np.isfinite(yte)
                    p = ridge_multi(Xtr, ytr, Xte[ok], [a])[0]
                    rs.append(np.corrcoef(yte[ok], p)[0, 1] if p.std() > 0 else np.nan)
                v = np.nanmean(rs)
                if best is None or v > best[0]:
                    best = (v, ia)
            a = ALPHAS[best[1]]
            for held in names:
                train = [n for n in sens if n != held]
                Xtr, ytr = stack(train)
                Xte, yte = D[held][m], ys[held]
                ok = np.isfinite(Xte).all(1) & np.isfinite(yte)
                p = ridge_multi(Xtr, ytr, Xte[ok], [a])[0]
                y_ = yte[ok]
                sst = np.sum((y_ - y_.mean()) ** 2); sse = np.sum((y_ - p) ** 2)
                rows.append({'worm': held, 'group': preps[held]['group'], 'target': t, 'model': m, 'alpha': a,
                             'scheme': 'lowo' if held in sens else 'all_sensors>gfp',
                             'r': np.corrcoef(y_, p)[0, 1] if p.std() > 0 else np.nan,
                             'auc': nd._auc(y_, p) if clf else np.nan,
                             'sd_expl': np.sqrt(max(sst - sse, 0.0) / ok.sum()),
                             'cov': np.mean((y_ - y_.mean()) * (p - p.mean())), 'sd_pred': p.std(), 'n': int(ok.sum())})
        log(f'  [pool] {t} done')
    return pd.DataFrame(rows)


def inject_power(preps: dict, seps: dict, targets=('vel_lp', 'speed_lp'), gs=INJECT_G, features=INJECT_FEATURES,
                 n_shift: int = 50, seed: int = 0, jobs: int = 1, log=print) -> pd.DataFrame:
    """Add g·SD(y)·z(t) to the real behaviour, z = a standardised spatial feature of the real residual R (posterior
    band mean or the A-P gradient), and ask whether F − L detects it within worm. Rows per (worm, target, feature,
    g): F and L scores, delta, the paired shift-null 95 % of the delta."""
    from joblib import Parallel, delayed
    sens = [n for n in st.fit_names(preps) if preps[n]['group'] == 'g5ht']

    def one(n, t, feat, g):
        P, sep = preps[n], seps[n]
        dt = P['dt']
        R = st._fill_gaps_cols(sep['R'], dt)
        if feat == 'band3':
            z = st.bands(R)[:, -1]
        else:
            x = P['x']; xc = x - x.mean()
            wx = np.where(np.isfinite(R), xc[None], np.nan)
            z = np.nansum(np.nan_to_num(R) * np.nan_to_num(wx), 1) / np.nansum(wx ** 2, 1)
            z[np.isfinite(R).mean(1) < 0.7] = np.nan
        z = (z - np.nanmean(z)) / np.nanstd(z)
        y0 = P['T'][t].to_numpy(float)
        y = y0 + g * np.nanstd(y0) * z
        designs = {'L': design_level(P, sep), 'F': design_full(P)}
        real = {m: _fit_model(m, designs, y, dt, False)['r2'] for m in ('L', 'F')}
        rng = np.random.default_rng(seed)
        dn = []
        for s in st._shift_idx(len(y), dt, n_shift, rng):
            ys = np.roll(y, s)
            dn.append(_fit_model('F', designs, ys, dt, False)['r2'] - _fit_model('L', designs, ys, dt, False)['r2'])
        dn = np.array(dn)
        d = real['F'] - real['L']
        return {'worm': n, 'target': t, 'feature': feat, 'g': g, 'r2_L': real['L'], 'r2_F': real['F'], 'delta': d,
                'delta_null95': np.nanpercentile(dn, 95), 'p_delta': (1 + np.sum(dn >= d)) / (1 + np.isfinite(dn).sum()),
                'sd_y': float(np.nanstd(y0))}
    jobs_list = [(n, t, f, g) for n in sens for t in targets for f in features for g in gs]
    rows = Parallel(n_jobs=jobs)(delayed(one)(*j) for j in jobs_list)
    log(f'  [power] {len(rows)} fits')
    return pd.DataFrame(rows)


def power_summary(pw: pd.DataFrame, min_frac: float = 7 / 9) -> pd.DataFrame:
    """Per (target, feature, g): fraction of worms with F − L > 0, fraction with p_delta < 0.05, mean delta, and
    whether the injection is 'detected' (≥ min_frac of worms positive and the mean delta above the mean null 95 %)."""
    rows = []
    for (t, f, g), h in pw.groupby(['target', 'feature', 'g']):
        rows.append({'target': t, 'feature': f, 'g': g, 'n_worms': len(h), 'frac_pos': (h.delta > 0).mean(),
                     'frac_sig': (h.p_delta < 0.05).mean(), 'mean_delta': h.delta.mean(),
                     'mean_null95': h.delta_null95.mean(), 'g_mm_s': (g * h.sd_y).mean(),
                     'detected': bool(((h.delta > 0).mean() >= min_frac) and (h.delta.mean() > h.delta_null95.mean()))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- cache
def _p(name, stage, cache_dir=CACHE_DIR, ext='npz'):
    return os.path.join(cache_dir, f'{stage}_{name}.{ext}')


def save_worm(name: str, dec: tuple, enc: tuple, cache_dir: str = CACHE_DIR):
    tab, kern = dec
    etab, extra = enc
    st.save_npz(dict(decode=tab, kernels=kern, encode=etab, ev_bins=extra['ev_bins'], enc_kernels=extra['kernels']),
                _p(name, 'worm', cache_dir))


def load_worms(names, cache_dir: str = CACHE_DIR) -> dict:
    out = {}
    for n in names:
        f = _p(n, 'worm', cache_dir)
        if os.path.exists(f):
            out[n] = st.load_npz(f)
    return out


def load_pooled(cache_dir: str = CACHE_DIR) -> dict:
    f = os.path.join(cache_dir, 'pooled.npz')
    return st.load_npz(f) if os.path.exists(f) else {}


def decode_table(cached: dict) -> pd.DataFrame:
    return pd.concat([d['decode'] for d in cached.values()], ignore_index=True) if cached else pd.DataFrame()


def encode_table(cached: dict) -> pd.DataFrame:
    return pd.concat([d['encode'] for d in cached.values()], ignore_index=True) if cached else pd.DataFrame()


from kernel_decode_figures import *  # noqa: E402,F401,F403
