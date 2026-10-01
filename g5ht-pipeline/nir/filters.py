import numpy as np
from scipy.linalg import solve_banded


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  3.  GROUP SPARSE TOTAL VARIATION (GSTV) DENOISING                     ║
# ╚══════════════════════════════════════════════════════════════════════╝

def _fill_nans(y):
    """Linearly interpolate non-finite values; hold endpoints."""
    y = np.asarray(y, dtype=float).copy()
    m = np.isfinite(y)
    if m.all():
        return y
    if not m.any():                       # all-NaN column → return zeros
        return np.zeros_like(y)
    idx = np.arange(len(y))
    y[~m] = np.interp(idx[~m], idx[m], y[m])
    return y


def gstv(y, k, lam, n_outer=15, eps=1e-10, tol=1e-6):
    r"""
    Group-Sparse Total-Variation denoising (Selesnick & Chen 2013), 1-D.

    Solves   argmin_x  ½‖y − x‖²  +  λ Σ_i ‖(Dx)_{i:i+k}‖₂
    via Majorization–Minimization.  Each MM step majorizes the group
    √-norm by a quadratic, giving a banded (tridiagonal) linear solve
    (I + λ Dᵀ diag(w) D) x = y — no inner ADMM loop required.

    Parameters
    ----------
    y : 1-D array. Input signal (NaN/Inf are interpolated away first).
    k : int. Group size for the overlapping TV groups (clamped to [1, n-1]).
    lam : float. Regularization strength.
    n_outer : int. Max MM iterations.
    eps : float. Ridge inside the group-norm sqrt (prevents /0).
    tol : float. Relative-change stopping tolerance.

    Returns
    -------
    x : 1-D array, same length as y. Denoised signal.

    Notes
    -----
    Non-causal (batch optimisation over the whole signal); intended as a
    pre-processing step only.
    """
    y = _fill_nans(y)
    n = len(y)
    if n < 3:
        return y.copy()

    nd = n - 1
    k  = int(max(1, min(k, nd)))          # clamp group size
    x  = y.copy()
    n_groups = max(1, nd - k + 1)

    for _ in range(n_outer):
        x_prev = x.copy()
        dx2 = np.diff(x) ** 2

        # ---- group norms via cumulative sum -------------------------------
        if k >= nd:
            gnorms = np.array([np.sqrt(dx2.sum() + eps)])
        else:
            cs = np.empty(nd + 1)
            cs[0] = 0.0
            np.cumsum(dx2, out=cs[1:])
            gnorms = np.sqrt(cs[k:k + n_groups] - cs[:n_groups] + eps)

        # ---- per-difference MM weights ------------------------------------
        # weight_m = Σ over groups containing diff m of (1 / gnorm)
        inv_g   = 1.0 / gnorms
        weights = np.convolve(inv_g, np.ones(k), mode='full')[:nd]
        W = lam * weights                                     # (nd,)

        # ---- banded (I + λ Dᵀ diag(W) D) ----------------------------------
        d_main = np.ones(n)
        d_main[1:-1] += W[:-1] + W[1:]
        d_main[0]    += W[0]
        d_main[-1]   += W[-1]
        ab = np.array([np.r_[0.0, -W],     # super-diagonal
                       d_main,             # main diagonal
                       np.r_[-W, 0.0]])    # sub-diagonal
        x = solve_banded((1, 1), ab, y)

        # ---- outer convergence --------------------------------------------
        if np.linalg.norm(x - x_prev) / (1.0 + np.linalg.norm(x_prev)) < tol:
            break

    return x


def gstv_nd(pos, k, lam, **kw):
    """
    Apply GSTV independently to each column (e.g. x and y of metacorpus).

    Parameters
    ----------
    pos : array (n_frames,) or (n_frames, d). Positions to denoise.
    k, lam, **kw : passed through to `gstv`.

    Returns
    -------
    Denoised array, same shape as `pos`.
    """
    pos = np.asarray(pos, dtype=float)
    if pos.ndim == 1:
        return gstv(pos, k, lam, **kw)
    return np.column_stack([gstv(pos[:, c], k, lam, **kw)
                            for c in range(pos.shape[1])])