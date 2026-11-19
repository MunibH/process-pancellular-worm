"""Turning pairwise measurements into a per-plane correction trajectory.

Two strategies:

* :func:`chain` -- what the pipeline does: start at an anchor plane and accumulate neighbour-to-
  neighbour transforms outward. One bad pair corrupts every plane beyond it, and small biases
  integrate into drift.
* :func:`solve_trajectory` -- global robust least squares over pairs at several plane offsets
  (z, z+1), (z, z+2), ... with a smoothness prior on the trajectory. Planes are acquired 13 ms
  apart and the worm's motion is continuous, so the true correction is a smooth function of z
  (= time). Long-offset pairs pin down drift; Huber IRLS down-weights pairs that latched onto
  anatomy instead of motion.

Pair measurements use the additive small-angle model ``p_j - p_i ~ m_ij`` (exact for translation).
"""
from __future__ import annotations

import numpy as np

HUBER_SCALE = np.array([np.radians(1.0), 1.0, 1.0])   # (theta, sy, sx) residual scale: 1 deg, 1 px


def chain(nz, anchor, pair_fn):
    """Accumulate ``pair_fn(i, j) -> (m_ij, w)`` outward from ``anchor`` (``p_anchor = 0``).

    Returns ``(params (nz, 3), weights (nz,))``; weight[z] is the confidence of the pair that
    linked plane z to the chain.
    """
    p = np.zeros((nz, 3))
    w = np.ones(nz)
    for i in range(anchor - 1, -1, -1):
        m, w[i] = pair_fn(i + 1, i)
        p[i] = p[i + 1] + m
    for i in range(anchor + 1, nz):
        m, w[i] = pair_fn(i - 1, i)
        p[i] = p[i - 1] + m
    return p, w


def second_difference(n):
    D = np.zeros((max(n - 2, 0), n))
    for k in range(n - 2):
        D[k, k:k + 3] = (1, -2, 1)
    return D


def solve_trajectory(nz, pairs, smooth=1.0, huber=1.5, n_iter=6, gauge="mean", anchor=None,
                     dims=(0, 1, 2), unary=None, ridge=(0.0, 0.0, 0.0)):
    """Robust smooth least-squares trajectory.

    Args:
        nz: number of planes.
        pairs: iterable of ``(i, j, m_ij (3,), w_ij)`` relative measurements ``p_j - p_i ~ m_ij``.
        smooth: weight of the second-difference penalty (per unit of HUBER_SCALE).
        huber: Huber threshold in units of HUBER_SCALE (None = plain least squares).
        gauge: ``"mean"`` (mean correction = 0, least total resampling) or ``"anchor"``.
        dims: which of (theta, sy, sx) to solve; others are returned as 0.
        unary: optional ``(target (nz, 3), w (nz,))`` absolute measurements ``p_z ~ target_z``.
        ridge: per-dim weight pulling ``p`` toward 0 (in units of HUBER_SCALE). Needed for rotation:
            per-pair rotation errors are small but correlated, and a rotation *ramp* has zero
            second difference, so without a ridge it drifts freely.

    Returns:
        ``(params (nz, 3), info)`` where info holds final pair weights and residuals.
    """
    pairs = list(pairs)
    I = np.array([p[0] for p in pairs], int)
    J = np.array([p[1] for p in pairs], int)
    M = np.array([p[2] for p in pairs], float).reshape(-1, 3)
    W0 = np.array([p[3] for p in pairs], float)
    npair = len(pairs)
    A = np.zeros((npair, nz))
    A[np.arange(npair), J] += 1
    A[np.arange(npair), I] -= 1
    D = second_difference(nz)
    G = np.ones((1, nz)) / nz if gauge == "mean" else np.eye(nz)[[anchor if anchor is not None else nz // 2]]
    if unary is not None:
        U_t, U_w = np.asarray(unary[0], float), np.asarray(unary[1], float)

    out = np.zeros((nz, 3))
    final_w = np.zeros((npair, 3))
    resid = np.zeros((npair, 3))
    for d in dims:
        sc = HUBER_SCALE[d]
        w = W0.copy()
        for _ in range(n_iter if huber else 1):
            rows = [np.sqrt(w)[:, None] * A, np.sqrt(smooth) * D, 1e3 * G, np.sqrt(ridge[d]) * np.eye(nz)]
            rhs = [np.sqrt(w) * M[:, d] / sc, np.zeros(len(D)), np.zeros(1), np.zeros(nz)]
            if unary is not None:
                rows.append(np.sqrt(U_w)[:, None] * np.eye(nz))
                rhs.append(np.sqrt(U_w) * U_t[:, d] / sc)
                rows[2] = 0 * G   # unary terms fix the gauge themselves
            x, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
            r = A @ x - M[:, d] / sc
            if huber:
                w = W0 * np.minimum(1.0, huber / np.maximum(np.abs(r), 1e-9))
        out[:, d] = x * sc
        final_w[:, d] = w
        resid[:, d] = r * sc
    return out, {"pair_i": I, "pair_j": J, "pair_w0": W0, "pair_w": final_w, "pair_resid": resid}


def smooth_absolute(target, w, smooth=1.0, huber=1.5, dims=(0, 1, 2)):
    """Smooth noisy absolute per-plane estimates ``target`` (nz, 3) with weights ``w`` (nz,)."""
    nz = len(target)
    out, _ = solve_trajectory(nz, [(0, 0, np.zeros(3), 0.0)], smooth=smooth, huber=None, dims=dims,
                              unary=(target, np.maximum(w, 1e-3)))
    if huber:   # one robust reweighting pass on the unary residuals
        r = np.abs(target - out) / HUBER_SCALE
        rw = np.minimum(1.0, huber / np.maximum(r.max(1), 1e-9))
        out, _ = solve_trajectory(nz, [(0, 0, np.zeros(3), 0.0)], smooth=smooth, huber=None, dims=dims,
                                  unary=(target, np.maximum(w * rw, 1e-3)))
    return out - out.mean(0)
