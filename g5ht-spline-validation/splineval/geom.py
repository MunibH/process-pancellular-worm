"""Geometry primitives ported from the user's single-worm tracker (``swt_ynet_flv/swt_core``, read-only).

Verbatim ports: :func:`tip_tangent`, :func:`limit_curvature`, :func:`center_on_ridge`,
:func:`order_skeleton`, :func:`runmean2`, :func:`interp_arc`, :func:`bs_basis`, :func:`fit_matrix`.
Adapted: :func:`march_to_tip` (from ``ap_cap_to_tip``: it stops when the march leaves the image
instead of sliding along the clipped border, and reports whether it hit the border).

All points are (row, col) = (y, x) float arrays of shape (N, 2).
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy import interpolate, ndimage
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------------------------
# tips
# ---------------------------------------------------------------------------------------------
def tip_tangent(P, end, k=7):
    """Outward unit tangent at one end of a polyline (total-least-squares fit over the last ``k`` points).

    An SVD line fit, instead of a 2-point finite difference, keeps a traced extension collinear with
    the curve: a 2-point tangent inherits pixel-quantisation jitter and seeds a kink. ``end`` is 0
    (start) or -1 (end). Returns a zero vector if undefined.
    """
    P = np.asarray(P, float)
    if len(P) < 2:
        return np.zeros(2)
    k = int(min(max(3, k), len(P)))
    seg = P[:k] if end == 0 else P[-k:]
    c = seg.mean(axis=0)
    try:
        _, _, vt = np.linalg.svd(seg - c, full_matrices=False)
        d = vt[0]
    except np.linalg.LinAlgError:
        d = (P[0] - P[k - 1]) if end == 0 else (P[-1] - P[-k])
    out = (P[0] - P[k - 1]) if end == 0 else (P[-1] - P[-k])
    if float(d @ out) < 0:                     # orient the fit outward
        d = -d
    nrm = float(np.hypot(*d))
    return d / nrm if nrm > 1e-9 else np.zeros(2)


def march_to_tip(path, mask, edt, step=1.0, max_turn_deg=12.0, n_dirs=13, max_len=None, w_edt=0.35,
                 tangent_k=7):
    """March from ``path[-1]`` along its tangent, inside a narrow cone, until the mask ends.

    Each step picks, among ``n_dirs`` directions within ``±max_turn_deg`` of the current heading, the
    in-mask candidate maximising ``forward progress + w_edt * EDT`` (stay interior). Stops when the
    straight-ahead step leaves the mask or the image (adaptation, see the loop comment), or after
    ``max_len`` px (default ``4 * half-width + 3``).

    Returns ``(appended points excluding path[-1] or None, border_hit)``.
    """
    P = np.asarray(path, float)
    if len(P) < 2:
        return None, False
    H, W = mask.shape
    p = P[-1].copy()
    t = tip_tangent(P, -1, k=tangent_k)
    if not np.any(t):
        return None, False
    hw = max(float(ndimage.map_coordinates(edt, [[p[0]], [p[1]]], order=1, mode="nearest")[0]), 1.0)
    if max_len is None:
        max_len = 4.0 * hw + 3.0
    ang = np.deg2rad(np.linspace(-max_turn_deg, max_turn_deg, int(n_dirs)))
    ca, sa = np.cos(ang), np.sin(ang)
    out, traced, border_hit = [], 0.0, False
    mid = int(n_dirs) // 2
    while traced < max_len:
        dirs = np.column_stack([ca * t[0] - sa * t[1], sa * t[0] + ca * t[1]])
        q = p[None, :] + step * dirs
        rr = np.round(q[:, 0]).astype(int)
        cc = np.round(q[:, 1]).astype(int)
        inside = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        ok = np.zeros(len(q), bool)
        ok[inside] = mask[rr[inside], cc[inside]]
        # Stop when the straight-ahead step leaves the mask or the image: the cone only chooses
        # among interior directions, it must never steer along a boundary (the original clipped
        # to the image and could crawl along the border, or circle an EDT maximum).
        if not ok[mid] or not np.any(ok):
            border_hit = bool(not inside[mid])
            break
        ev = ndimage.map_coordinates(edt, [q[:, 0], q[:, 1]], order=1, mode="nearest")
        score = (q - p[None, :]) @ t + w_edt * ev        # forward progress + interior
        score[~ok] = -np.inf
        i = int(np.argmax(score))
        traced += float(np.hypot(*(q[i] - p)))
        t = dirs[i] / max(float(np.hypot(*dirs[i])), 1e-9)
        p = q[i]
        out.append(p.copy())
    if out:
        e = out[-1]
        border_hit = border_hit or e[0] < 1.5 or e[1] < 1.5 or e[0] > H - 2.5 or e[1] > W - 2.5
    return (np.asarray(out, float) if out else None), border_hit


# ---------------------------------------------------------------------------------------------
# conditioning before a fit
# ---------------------------------------------------------------------------------------------
def limit_curvature(P, max_turn_deg=22.0, body_mask=None, iters=80, lam=0.5, fix_ends=1):
    """Relax turning angles above ``max_turn_deg`` toward the local chord midpoint.

    Iterative, keeps every sample inside ``body_mask`` and the tips fixed. Applied *before* the
    spline fit, so the spline never has to choose between reproducing a kink and cutting a corner.
    """
    P = np.asarray(P, float).copy()
    n = len(P)
    if n < 5:
        return P
    lim = float(np.cos(np.deg2rad(max_turn_deg)))
    for _ in range(int(iters)):
        d = np.diff(P, axis=0)
        s = np.hypot(d[:, 0], d[:, 1])
        u = d / np.maximum(s, 1e-9)[:, None]
        dot = (u[:-1] * u[1:]).sum(axis=1)
        bad = dot < lim
        if not bad.any():
            break
        wgt = np.where(bad, np.clip((lim - dot) / (lim + 1.0), 0.0, 1.0), 0.0)
        if fix_ends:
            wgt[:max(0, fix_ends - 1)] = 0.0
            wgt[len(wgt) - max(0, fix_ends - 1):] = 0.0
        Q = P.copy()
        mid = 0.5 * (P[:-2] + P[2:])
        Q[1:-1] = P[1:-1] + (lam * wgt)[:, None] * (mid - P[1:-1])
        if body_mask is not None:
            rr = np.clip(np.round(Q[:, 0]).astype(int), 0, body_mask.shape[0] - 1)
            cc = np.clip(np.round(Q[:, 1]).astype(int), 0, body_mask.shape[1] - 1)
            out = ~body_mask[rr, cc]
            Q[out] = P[out]
        P = Q
    return P


def n_sharp_turns(P, max_turn_deg=22.0) -> int:
    """Number of interior vertices turning by more than ``max_turn_deg`` (what limit_curvature relaxes)."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return 0
    d = np.diff(P, axis=0)
    u = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    dot = (u[:-1] * u[1:]).sum(axis=1)
    return int(np.sum(dot < np.cos(np.deg2rad(max_turn_deg))))


def center_on_ridge(path, dfield, half=10, end_taper=6):
    """Snap each sample perpendicular to the local tangent onto the ridge peak of ``dfield`` (the EDT).

    ``end_taper`` (one value or a ``(start, end)`` pair, in samples) is the length over which the
    displacement is faded to zero at each end.

    Searches ±``half`` px along the normal (capped at 0.8 x the local half-width), moves the point to
    the EDT maximum, caps the displacement at the local half-width, and tapers it to zero over the
    last ``end_taper`` samples so the tips are never dragged sideways.
    """
    P = np.asarray(path, float)
    out = P.copy()
    nP = len(P)
    if nP < 2:
        return out
    hws = ndimage.map_coordinates(dfield, [P[:, 0], P[:, 1]], order=1, mode="nearest")
    hws = np.maximum(hws, 1.0)
    idx_a = np.maximum(0, np.arange(nP) - 3)
    idx_b = np.minimum(nP - 1, np.arange(nP) + 3)
    t = P[idx_b] - P[idx_a]
    nrm = np.hypot(t[:, 0], t[:, 1])
    valid = nrm >= 1e-6
    t[valid] /= nrm[valid, None]
    n = np.zeros_like(P)
    n[:, 0] = -t[:, 1]
    n[:, 1] = t[:, 0]
    local_halfs = np.minimum(half, 0.8 * hws)

    all_r, all_c, group_indices, s_values_list = [], [], [], []
    for i in range(nP):
        if not valid[i] or local_halfs[i] < 0.5:
            continue
        s_vals = np.arange(-local_halfs[i], local_halfs[i] + 0.25, 0.5)
        pts = P[i] + s_vals[:, None] * n[i]
        all_r.extend(pts[:, 0])
        all_c.extend(pts[:, 1])
        group_indices.extend([i] * len(s_vals))
        s_values_list.extend(s_vals)
    if not all_r:
        return out
    vals = ndimage.map_coordinates(dfield, [all_r, all_c], order=1, mode="nearest")
    best_val = np.full(nP, -1.0)
    best_s = np.zeros(nP)
    for g, v, s in zip(group_indices, vals, s_values_list):
        if v > best_val[g]:
            best_val[g] = v
            best_s[g] = s
    for i in range(nP):
        if not valid[i] or local_halfs[i] < 0.5:
            continue
        best_pt = P[i] + best_s[i] * n[i]
        disp = best_pt - P[i]
        dnorm = np.hypot(*disp)
        if dnorm > hws[i]:
            best_pt = P[i] + disp * (hws[i] / dnorm)
        t0, t1 = (end_taper, end_taper) if np.isscalar(end_taper) else end_taper
        w = min(1.0, i / t0 if t0 > 0 else 1.0, (nP - 1 - i) / t1 if t1 > 0 else 1.0)
        out[i] = (1.0 - w) * P[i] + w * best_pt
    return out


# ---------------------------------------------------------------------------------------------
# skeleton ordering
# ---------------------------------------------------------------------------------------------
def order_skeleton(skel):
    """Unordered 2-D skeleton pixels -> tip-to-tip ordered path (graph diameter by double BFS).

    Builds an 8-connected pixel graph, BFS from an arbitrary pixel to one extremity, BFS from there
    to the opposite extremity, and walks the parent chain back. Side branches are dropped. Returns
    ``(n, 2)`` int coordinates, or None if empty.
    """
    coords = np.argwhere(skel)
    if len(coords) == 0:
        return None
    tree = cKDTree(coords)
    pairs = tree.query_pairs(1.5)
    nbrs = [[] for _ in range(len(coords))]
    for u, v in pairs:
        nbrs[u].append(v)
        nbrs[v].append(u)

    def bfs(src):
        dist = {src: 0}
        parent = {src: -1}
        q = deque([src])
        far = src
        while q:
            u = q.popleft()
            for v in nbrs[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    parent[v] = u
                    q.append(v)
                    if dist[v] > dist[far]:
                        far = v
        return far, parent

    a, _ = bfs(0)
    b, parent = bfs(a)
    path = []
    cur = b
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    return coords[path[::-1]]


# ---------------------------------------------------------------------------------------------
# smoothing / resampling (classical SWT path)
# ---------------------------------------------------------------------------------------------
def runmean2(x, k):
    """Centred running mean with the R ``runmean2`` end rule (windows shrink symmetrically at the ends)."""
    x = np.asarray(x, dtype=np.float64)
    squeeze = False
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    n = x.shape[0]
    out = np.zeros_like(x)
    k = max(int(k), 1)
    half_k = int(np.ceil(k / 2))
    for col in range(x.shape[1]):
        out[:, col] = ndimage.uniform_filter1d(x[:, col], size=k, mode="nearest")
        for i in range(min(half_k, n)):
            out[i, col] = np.mean(x[:max(1, 2 * i + 1), col])
            out[n - 1 - i, col] = np.mean(x[n - 1 - 2 * i:, col])
    return out[:, 0] if squeeze else out


def interp_arc(xy, n_out):
    """Resample a path to ``n_out`` equally arc-spaced points (first and last points kept exactly)."""
    xy = np.asarray(xy, dtype=np.float64)
    n_out = int(n_out)
    if len(xy) == 0:
        return np.zeros((0, 2))
    if len(xy) == 1 or n_out < 2:
        return np.repeat(xy[:1], max(n_out, 1), axis=0)
    diffs = np.diff(xy, axis=0)
    seg_lengths = np.sqrt((diffs ** 2).sum(axis=1))
    cum_dist = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    max_dist = cum_dist[-1]
    if max_dist <= 0:
        return np.repeat(xy[:1], n_out, axis=0)
    out = np.zeros((n_out, 2))
    out[0] = xy[0]
    out[-1] = xy[-1]
    i = 0
    j = 1
    target = max_dist / (n_out - 1) * j
    while i < len(xy) - 1 and j < n_out - 1:
        if cum_dist[i] <= target < cum_dist[i + 1]:
            frac = (target - cum_dist[i]) / (cum_dist[i + 1] - cum_dist[i])
            out[j] = (1 - frac) * xy[i] + frac * xy[i + 1]
            j += 1
            target = max_dist / (n_out - 1) * j
        else:
            i += 1
    return out


# ---------------------------------------------------------------------------------------------
# angle-space B-spline basis (R splines::bs() convention)
# ---------------------------------------------------------------------------------------------
def bs_basis(x, knots, degree=2, intercept=False):
    """B-spline design matrix matching R's ``splines::bs()`` (right boundary closed)."""
    x = np.asarray(x, dtype=float)
    boundary = (float(x.min()), float(x.max()))
    ord_ = degree + 1
    aknots = np.sort(np.concatenate([
        np.repeat(boundary[0], ord_),
        np.repeat(boundary[1], ord_),
        np.asarray(knots, dtype=float),
    ]))
    n_basis = len(aknots) - degree - 1
    basis = np.zeros((len(x), n_basis))
    for i in range(n_basis):
        coeffs = np.zeros(n_basis)
        coeffs[i] = 1.0
        basis[:, i] = interpolate.splev(x, (aknots, coeffs, degree), ext=0)
    hi_mask = x == boundary[1]
    if np.any(hi_mask):
        eps = max(np.finfo(float).eps * max(1.0, abs(boundary[1])) * 8, 1e-12)
        x_left = np.full(int(hi_mask.sum()), boundary[1] - eps)
        for i in range(n_basis):
            coeffs = np.zeros(n_basis)
            coeffs[i] = 1.0
            basis[hi_mask, i] = interpolate.splev(x_left, (aknots, coeffs, degree), ext=0)
    if not intercept:
        basis = basis[:, 1:]
    return basis


def fit_matrix(basis):
    """``solve(t(B) B) t(B)``: the least-squares projection operator."""
    return np.linalg.solve(basis.T @ basis, basis.T)


_ANGLE_BASES: dict = {}
DEFAULT_ANGLE_KNOTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)   # SWT bb_knots


def angle_basis(n, knots=DEFAULT_ANGLE_KNOTS):
    """Cached ``(basis, fit)`` for ``n`` angle samples (the SWT backbone basis: 14 quadratic columns)."""
    key = (int(n), tuple(knots))
    if key not in _ANGLE_BASES:
        x = np.linspace(0.0, 1.0, int(n))
        # The SWT knots *include* 0 and 1: with boundary multiplicity 4 the first and last columns
        # are degenerate (always zero) and those are the ones dropped (-> 14 columns).
        B = bs_basis(x, knots, degree=2)[:, :-1]
        _ANGLE_BASES[key] = (B, fit_matrix(B))
    return _ANGLE_BASES[key]
