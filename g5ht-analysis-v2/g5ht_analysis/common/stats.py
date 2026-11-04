"""Statistics helpers shared by the studies: circular-shift nulls, blocked cross-validation, ridge regression,
logistic fits, AUC / pseudo-R2, FDR. Bodies are the former kernel_decode / space_info / rev_glm / norm_decode /
signal_behavior / spatiotemporal copies, kept byte-for-byte where they differed (see each docstring)."""
from __future__ import annotations

import warnings

import numpy as np

ALPHAS = np.logspace(-2, 4, 7)        # ridge grid used by kernel_decode / norm_decode
N_BLOCKS = 5
MIN_BLOCK_S = 60.0
GAP_S = 60.0
MIN_SHIFT_S = 60.0


# ----------------------------------------------------------------------------- circular-shift nulls
def circ_shifts(n: int, dt: float, n_shuffle: int, min_shift_s: float, rng) -> np.ndarray:
    """Shift amounts >= ``min_shift_s`` (signal_behavior._circ_shifts: m -> n // 4 when the trace is short)."""
    m = int(round(min_shift_s / dt))
    if n <= 2 * m:
        m = n // 4
    return rng.integers(m, n - m, size=n_shuffle)


def shift_idx(n: int, dt: float, n_shift: int, rng, min_shift_s: float = MIN_SHIFT_S) -> np.ndarray:
    """spatiotemporal._shift_idx (the variant used by spatiotemporal / rev_glm / space_info): k -> max(1, n // 4)."""
    k = int(round(min_shift_s / dt))
    k = k if n > 2 * k else max(1, n // 4)
    return rng.integers(k, n - k, size=n_shift)


# ----------------------------------------------------------------------------- blocked CV
def n_blocks_for(T: int, dt: float, n_blocks: int = N_BLOCKS, min_block_s: float = MIN_BLOCK_S) -> int:
    """= kernel_decode.n_blocks_for = spatiotemporal.n_blocks_for (sm.N_BLOCKS = 5, 60 s)."""
    return int(max(2, min(n_blocks, np.floor(T * dt / min_block_s))))


def folds(T: int, dt: float, n_blocks: int = None, gap_s: float = GAP_S) -> list:
    """[(train_mask (T,), test_idx)] contiguous blocks with ``gap_s`` excluded around the test block (space_info.folds)."""
    n_blocks = n_blocks or n_blocks_for(T, dt)
    gap = int(round(gap_s / dt))
    idx = np.arange(T)
    out = []
    for blk in np.array_split(idx, n_blocks):
        out.append(((idx < blk[0] - gap) | (idx > blk[-1] + gap), blk))
    return out


def block_centre(v: np.ndarray, bid: np.ndarray) -> np.ndarray:
    """Centre ``v`` within each test block (kernel_decode._block_centre = scale_metrics._block_centre)."""
    out = np.full(v.shape, np.nan)
    for b in np.unique(bid[bid >= 0]):
        m = bid == b
        out[m] = v[m] - np.nanmean(v[m], 0)
    return out


# ----------------------------------------------------------------------------- ridge (closed form, kernel_decode)
def standardise(Xtr, Xte):
    m, s = Xtr.mean(0), Xtr.std(0)
    s[s == 0] = 1.0
    return (Xtr - m) / s, (Xte - m) / s


def ridge_multi(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, alphas=ALPHAS) -> np.ndarray:
    """(n_alpha, n_te, n_out) ridge predictions for every alpha from one SVD (features standardised on the training
    set, Y centred on its training mean); Y may be (n,) or (n, n_out)."""
    y1 = Ytr.ndim == 1
    Y = Ytr[:, None] if y1 else Ytr
    A, B = standardise(Xtr, Xte)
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
    """Rank-1 bilinear ridge C = u v^T on features laid out as (NX, NT) blocks (column index = j*NX + i): alternating
    ridge on u given v and v given u, initialised from the leading singular pair of the full ridge solution.
    Returns (preds (n_alpha, n_te), (u, v) per alpha)."""
    nx, nt = shape
    xm = Xtr.mean(0, keepdims=True)
    Xtr, Xte = Xtr - xm, Xte - xm
    preds, uv = [], []
    for a in alphas:
        c, _ = ridge_coef(Xtr, ytr, a)
        C = c.reshape(nt, nx).T
        U, s, Vt = np.linalg.svd(C)
        u, v = U[:, 0] * np.sqrt(s[0]), Vt[0] * np.sqrt(s[0])
        Xtr3, Xte3 = Xtr.reshape(len(Xtr), nt, nx), Xte.reshape(len(Xte), nt, nx)
        for _ in range(n_iter):
            Zu = np.einsum("tji,j->ti", Xtr3, v)
            u, _ = ridge_coef(Zu, ytr, a)
            Zv = np.einsum("tji,i->tj", Xtr3, u)
            v, _ = ridge_coef(Zv, ytr, a)
        Zv_tr = np.einsum("tji,i->tj", Xtr3, u)
        vv, b0 = ridge_coef(Zv_tr, ytr, a)
        v = vv
        preds.append(np.einsum("tji,i->tj", Xte3, u) @ v + b0)
        uv.append((u, v))
    return np.array(preds), uv


def blocked_cv(X, y: np.ndarray, dt: float, n_blocks: int = None, gap_s: float = GAP_S, alphas=ALPHAS,
               rank1_shape: tuple = None, rng=None) -> tuple:
    """Held-out ridge predictions (n_alpha, T) from contiguous blocks with ``gap_s`` excluded around the test block,
    and the block id per frame (-1 = never tested). ``X`` is a (T, p) design or a callable ``X(train_mask)``;
    ``y`` (T,) or (T, n_out); NaN rows are dropped. ``rank1_shape`` fits the rank-1 model (kernel_decode.blocked_cv)."""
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


# ----------------------------------------------------------------------------- classification helpers
def auc_rank(y, p):
    """Mann-Whitney AUC via ranks (= norm_decode._auc); NaN when one class is empty."""
    from scipy.stats import rankdata

    pos = y > 0.5
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(p)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(y, p):
    """sklearn ROC AUC over finite pairs, NaN below 20 samples or with one class (= rev_glm.auc = state_glm._auc)."""
    from sklearn.metrics import roc_auc_score

    ok = np.isfinite(y) & np.isfinite(p)
    return roc_auc_score(y[ok], p[ok]) if ok.sum() > 20 and len(np.unique(y[ok])) == 2 else np.nan


def pseudo_r2(y, p, prior):
    """McFadden pseudo-R2 of binary predictions against a constant-prior model (= rev_glm._pseudo_r2)."""
    ok = np.isfinite(y) & np.isfinite(p)
    p = np.clip(p[ok], 1e-6, 1 - 1e-6)
    y = y[ok]
    ll = np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll0 = prior * np.log(prior) + (1 - prior) * np.log(1 - prior)
    return 1 - ll / ll0


def logistic_fit(Xtr, ytr, C):
    """Standardised logistic regression; returns ``predict(X) -> P(y=1)`` (= rev_glm._fit)."""
    from sklearn.linear_model import LogisticRegression

    m, s = Xtr.mean(0), Xtr.std(0)
    s[s == 0] = 1.0
    clf = LogisticRegression(C=C, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit((Xtr - m) / s, ytr)
    return lambda X: clf.predict_proba((X - m) / s)[:, 1]


def bh_fdr(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg: boolean mask of discoveries at FDR ``q`` (NaN p-values never discovered)."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.zeros(p.shape, bool)
    if not ok.any():
        return out
    pv = p[ok]
    n = pv.size
    order = np.argsort(pv)
    thr = q * (np.arange(1, n + 1) / n)
    passed = pv[order] <= thr
    k = np.flatnonzero(passed)
    if k.size:
        sel = np.zeros(n, bool)
        sel[order[: k.max() + 1]] = True
        out[ok] = sel
    return out
