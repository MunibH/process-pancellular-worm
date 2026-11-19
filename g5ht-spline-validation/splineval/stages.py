"""Composable mask -> centerline stages. Every stage is pure numpy/scipy/skimage on one frame.

``mask`` is an (H, W) bool frame. Points are (N, 2) float (y, x), ordered tip to tip (direction
arbitrary: step 8 orients). The pipeline's own pieces (``get_dilated_seg``, ``get_ske``,
``make_graph``, ``get_largest``, ``follow_nodes``) are imported from ``g5ht-processing`` for the
baseline and :func:`path_junction`.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.interpolate import splev, splprep
from skimage import measure, morphology
from skimage.graph import MCP_Geometric, route_through_array

from . import curves
from .geom import (DEFAULT_ANGLE_KNOTS, angle_basis, center_on_ridge, interp_arc, limit_curvature, march_to_tip,
                   n_sharp_turns, order_skeleton, runmean2, tip_tangent)
from .io import import_pipeline

R_CLOSE = 8          # pipeline's spline_r_dilation
R_ERODE = 40         # pipeline's spline_r_dilation + spline_r_erosion
_PIPE = None


def pipeline():
    global _PIPE
    if _PIPE is None:
        _PIPE = import_pipeline()
    return _PIPE


# ---------------------------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------------------------
def largest_component(mask) -> np.ndarray:
    mask = np.asarray(mask, bool)
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros(mask.shape, bool)
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def prep_mask(mask, r_close=R_CLOSE, local_width_win=61, tip_mask="closed") -> dict:
    """Largest component, the pipeline's dilated ``body``, the ``tipmask`` whose boundary defines the
    tips, its EDT and the local half-width (max EDT in a ``local_width_win`` box).

    ``tip_mask``: ``"closed"`` (erode(dilate(cc, r), r): fills DeepLab gaps without inflating the
    outline), ``"dilated"`` (the body step 7 skeletonises) or ``"raw"``. ``edt`` treats the image
    edge as foreground (a worm cut by the border keeps a large EDT there, so the core and the ridge
    run up to the cut; its ridge is the body axis, used for routing and centring); ``edt_b`` treats
    it as background (a cut looks like a tapered tip; kept for QC plots).
    """
    cc = largest_component(mask)
    if not cc.any():
        z = np.zeros(cc.shape, bool)
        return dict(cc=z, body=z, tipmask=z, edt=np.zeros(cc.shape), edt_b=np.zeros(cc.shape),
                    local_hw=np.zeros(cc.shape))
    body = morphology.isotropic_dilation(cc, r_close)
    if tip_mask == "closed":
        tipmask = morphology.isotropic_erosion(body, r_close)
    elif tip_mask == "dilated":
        tipmask = body
    elif tip_mask == "raw":
        tipmask = cc
    else:
        raise ValueError(tip_mask)
    edt = ndimage.distance_transform_edt(tipmask)
    edt_b = ndimage.distance_transform_edt(np.pad(tipmask, 1))[1:-1, 1:-1]     # image border = background (QC only)
    local_hw = ndimage.maximum_filter(edt, size=int(local_width_win))
    return dict(cc=cc, body=body, tipmask=tipmask, edt=edt, edt_b=edt_b, local_hw=local_hw)


def core_fixed(body, r=R_ERODE) -> np.ndarray:
    """The pipeline's core: isotropic erosion by a fixed radius."""
    return morphology.isotropic_erosion(np.asarray(body, bool), r)


def core_collar(tipmask, edt, local_hw, collar_frac=0.45, min_px=15) -> np.ndarray:
    """Core relative to the local half-width: drop the collar where ``edt < collar_frac * local_hw``."""
    core = tipmask & (edt >= collar_frac * np.maximum(local_hw, 1e-6))
    core = largest_component(core)
    return core if core.sum() >= min_px else np.zeros(core.shape, bool)


def skeletonize(core) -> np.ndarray:
    return morphology.skeletonize(np.asarray(core, bool))


_NB_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])


def skel_stats(skel) -> dict:
    """Pixel-graph statistics of a skeleton: endpoints, junctions, components, independent cycles."""
    skel = np.asarray(skel, bool)
    n_px = int(skel.sum())
    if n_px == 0:
        return dict(n_skel_px=0, n_endpoints=0, n_junctions=0, n_components=0, n_cycles=0)
    nb = ndimage.convolve(skel.astype(np.uint8), _NB_KERNEL, mode="constant")[skel]
    n_edges = int(nb.sum()) // 2
    n_comp = int(measure.label(skel, connectivity=2).max())
    return dict(n_skel_px=n_px, n_endpoints=int((nb == 1).sum()), n_junctions=int((nb >= 3).sum()),
                n_components=n_comp, n_cycles=int(n_edges - n_px + n_comp))


# ---------------------------------------------------------------------------------------------
# skeleton -> ordered path
# ---------------------------------------------------------------------------------------------
def path_junction(skel) -> np.ndarray:
    """The pipeline's ordering: delete junction pixels, keep the largest component, walk from an end."""
    sp = pipeline().spline
    largest = sp.get_largest(sp.make_graph(np.asarray(skel, bool)))
    nodes = []
    if len(largest):
        try:
            nodes = sp.follow_nodes(largest)
        except Exception:
            nodes = []
    return np.asarray(nodes, float).reshape(-1, 2)


def path_diameter(skel) -> np.ndarray:
    """Graph-diameter ordering (double BFS); side branches dropped, junctions kept."""
    p = order_skeleton(np.asarray(skel, bool))
    return np.zeros((0, 2)) if p is None else np.asarray(p, float)


# ---------------------------------------------------------------------------------------------
# ends
# ---------------------------------------------------------------------------------------------
def _edt_at(edt, p) -> float:
    return float(ndimage.map_coordinates(edt, [[p[0]], [p[1]]], order=1, mode="nearest")[0])


def _spur_remaining(P, spur_deg=25.0, k=10, ref=40) -> bool:
    """True if the last ``k`` px of the path still point > ``spur_deg`` away from the ``ref`` px before
    them (a fork spur is a direction change at the end, however the corner is rounded)."""
    R = curves.resample(P, 1.0)
    if len(R) < k + ref + 1:
        return False
    return bool(curves.end_kink(R, k, ref) > spur_deg)


def trim_ends(pts, edt, frac=1.0, min_keep=10, spur_deg=25.0, local_hw=None, step=5.0):
    """Cut back each end: ``frac * EDT(endpoint)`` of arc length (the fork/spur region of a blunt
    eroded end is about one half-width long), then keep cutting ``step`` px at a time while the last
    10 px still point > ``spur_deg`` away from the 40 px before them (the spur; body curvature stays
    well below), up to ``3 * local_hw`` (``local_hw``: EDT max map, optional).
    Returns ``(pts, (trim0, trim1))``."""
    P = np.asarray(pts, float)
    if len(P) < 3 or (frac <= 0 and spur_deg <= 0):
        return P, (0.0, 0.0)
    cum = curves.arc_lengths(P)
    L = cum[-1]
    cut = []
    for end in (0, 1):
        e = P[0] if end == 0 else P[-1]
        tau = frac * _edt_at(edt, e)
        cap = 3.0 * _edt_at(local_hw, e) if local_hw is not None else 3.0 * max(_edt_at(edt, e), 20.0)
        if spur_deg > 0:
            while tau < cap:
                keep = (cum >= tau) if end == 0 else (cum <= L - tau)
                Q = P[keep]
                if len(Q) < 30 or not _spur_remaining(Q[::-1] if end == 0 else Q, spur_deg=spur_deg):
                    break
                tau += step
        cut.append(tau)
    e0, e1 = cut
    if e0 + e1 > L - min_keep:
        scale = max(L - min_keep, 0.0) / max(e0 + e1, 1e-9)
        e0, e1 = e0 * scale, e1 * scale
    sel = (cum >= e0) & (cum <= L - e1)
    if sel.sum() < 2:
        return P, (0.0, 0.0)
    idx = np.where(sel)[0]
    return P[idx[0]:idx[-1] + 1], (float(cum[idx[0]]), float(L - cum[idx[-1]]))


def extend_tips(pts, tipmask, edt, step=1.0, max_turn_deg=12.0, n_dirs=13, w_edt=0.35, max_len=None,
                tangent_k=7):
    """March both ends to the mask boundary (:func:`geom.march_to_tip`). Returns ``(pts, info)`` with
    ``ext_len_0/1`` (px added at each end) and ``border_hit_0/1``."""
    P = np.asarray(pts, float)
    info = dict(ext_len_0=0.0, ext_len_1=0.0, border_hit_0=False, border_hit_1=False)
    if len(P) < 2:
        return P, info
    kw = dict(step=step, max_turn_deg=max_turn_deg, n_dirs=n_dirs, w_edt=w_edt, max_len=max_len,
              tangent_k=tangent_k)
    e1, b1 = march_to_tip(P, tipmask, edt, **kw)
    if e1 is not None:
        info["ext_len_1"] = curves.total_length(np.vstack([P[-1:], e1]))
        P = np.vstack([P, e1])
    info["border_hit_1"] = bool(b1)
    e0, b0 = march_to_tip(P[::-1], tipmask, edt, **kw)
    if e0 is not None:
        info["ext_len_0"] = curves.total_length(np.vstack([P[:1], e0]))
        P = np.vstack([e0[::-1], P])
    info["border_hit_0"] = bool(b0)
    return P, info


def center_and_relax(pts, tipmask, edt, half=10, end_taper=6, max_turn_deg=22.0, iters=80):
    """Ridge-centre every sample (tapered at the ends; ``end_taper`` one value or a per-end pair in
    samples), then relax turns above ``max_turn_deg``."""
    P = np.asarray(pts, float)
    if len(P) < 5:
        return P, dict(max_center_disp=0.0, n_relaxed=0)
    n_relaxed = n_sharp_turns(P, max_turn_deg)
    Q = center_on_ridge(P, edt, half=half, end_taper=end_taper) if half > 0 else P.copy()
    disp = float(np.max(np.linalg.norm(Q - P, axis=1)))
    Q = limit_curvature(Q, max_turn_deg=max_turn_deg, body_mask=tipmask, iters=iters)
    return Q, dict(max_center_disp=disp, n_relaxed=n_relaxed)


# ---------------------------------------------------------------------------------------------
# geodesic tip extension (global alternative to the greedy march)
# ---------------------------------------------------------------------------------------------
_BLOCK = 1e6


def forward_component(tipmask, e, t, half_span, slab_half=1.5):
    """``tipmask`` cut by a slab perpendicular to ``t`` through ``e`` (``±half_span`` px wide, i.e. it
    must span the body: pass ~3x the local half-width); the connected component ahead of the cut
    (seeded at ``e + 3 t``), or ``(None, None)`` if there is none."""
    H, W = tipmask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    d_along = (yy - e[0]) * t[0] + (xx - e[1]) * t[1]
    d_perp = -(yy - e[0]) * t[1] + (xx - e[1]) * t[0]
    slab = (np.abs(d_along) < slab_half) & (np.abs(d_perp) < half_span)
    dom = tipmask & ~slab
    seed = None
    for k in (3, 2, 4, 5, 6, 8):
        q = np.round(e + k * t).astype(int)
        if 0 <= q[0] < H and 0 <= q[1] < W and dom[q[0], q[1]]:
            seed = (int(q[0]), int(q[1]))
            break
    if seed is None:
        return None, None
    lab, _ = ndimage.label(dom, structure=np.ones((3, 3)))
    return lab == lab[seed], seed


def _bbox(mask, pad=2):
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    H, W = mask.shape
    return (slice(max(rows[0] - pad, 0), min(rows[-1] + pad + 1, H)),
            slice(max(cols[0] - pad, 0), min(cols[-1] + pad + 1, W)))


def find_far(comp, seed, local_hw, r_open=6, border_zone=8):
    """Far end of the region ``comp`` ahead of a cut: the farthest pixel from ``seed`` by in-mask
    geodesic distance, measured on ``comp`` opened by ``r_open`` px so boundary bumps do not attract
    it. Returns ``(far (y, x) int, border_hit, near, far_region)``: ``near`` is the (full-size) set of
    border-zone pixels of the far region (empty unless the worm is cut by the frame there; the zone
    is ``border_zone`` px wide because DeepLab masks often stop a few px short of the frame) and
    ``far_region`` the arc of pixels within ``r_open`` px of the maximum distance."""
    bb = _bbox(comp)
    c = comp[bb]
    s_ = (seed[0] - bb[0].start, seed[1] - bb[1].start)
    if r_open > 0:
        co = morphology.isotropic_opening(c, r_open)
        co = largest_component(co) if co.any() else co
        if co.sum() >= 0.25 * c.sum() and co[s_]:
            c = co
    if not c[s_]:
        _, (ir, ic) = ndimage.distance_transform_edt(~c, return_indices=True)
        s_ = (int(ir[s_]), int(ic[s_]))
    dist, _ = MCP_Geometric(np.where(c, 1.0, _BLOCK)).find_costs([s_])
    dist = np.where(c, dist, -1.0)
    far = np.unravel_index(int(np.argmax(dist)), dist.shape)
    zone = np.zeros(comp.shape, bool)
    zone[:border_zone, :] = zone[-border_zone:, :] = zone[:, :border_zone] = zone[:, -border_zone:] = True
    near_c = zone[bb] & c & (dist >= dist[far] - 2.0 * local_hw[bb][far] - 2.0)
    near = np.zeros(comp.shape, bool)
    near[bb] = near_c
    far_region = np.zeros(comp.shape, bool)
    far_region[bb] = c & (dist >= dist[far] - max(r_open, 2))
    return (int(far[0]) + bb[0].start, int(far[1]) + bb[1].start), bool(near_c.any()), near, far_region


def end_curvature(P, n_fit=60, r_min=150.0):
    """Signed curvature (1/px) of the last ``n_fit`` px of ``P`` (1-px resampled, end = last point)
    from an algebraic circle fit; positive = turning toward the left normal of the outward tangent.
    0 if nearly straight; |kappa| capped at ``1/r_min``."""
    R = curves.resample(P, 1.0)
    seg = R[-int(n_fit):] if len(R) > n_fit else R
    if len(seg) < 10:
        return 0.0
    y, x = seg[:, 0] - seg[:, 0].mean(), seg[:, 1] - seg[:, 1].mean()
    A = np.column_stack([y, x, np.ones_like(y)])
    try:
        (cy, cx, c0), *_ = np.linalg.lstsq(A, -(y ** 2 + x ** 2), rcond=None)
    except np.linalg.LinAlgError:
        return 0.0
    cy, cx = -cy / 2, -cx / 2
    r = np.sqrt(max(cy ** 2 + cx ** 2 - c0, 1e-12))
    if r > 5000:
        return 0.0
    t = tip_tangent(seg, -1, k=15)
    v = np.array([cy, cx]) - (seg[-1] - [seg[:, 0].mean(), seg[:, 1].mean()])   # end -> centre
    sign = np.sign(t[0] * v[1] - t[1] * v[0])
    return float(sign * min(1.0 / r, 1.0 / r_min))


def arc_to_edge(e, t, kappa, tipmask, step=1.0, max_len=400.0):
    """1-px samples from ``e`` (excluded) continuing tangent ``t`` with constant curvature ``kappa``
    while inside ``tipmask`` and the image. Returns ``(pts, border_hit)``; ``border_hit`` is True when
    the image edge stopped the march."""
    H, W = tipmask.shape
    out, hit = [], False
    p, d = np.asarray(e, float).copy(), np.asarray(t, float).copy()
    ca, sa = np.cos(kappa * step), np.sin(kappa * step)
    for _ in range(int(max_len / step)):
        q = p + step * d
        r, c = int(round(q[0])), int(round(q[1]))
        if r < 0 or r >= H or c < 0 or c >= W:
            hit = True
            break
        if not tipmask[r, c]:
            break
        out.append(q)
        p = q
        d = np.array([ca * d[0] - sa * d[1], sa * d[0] + ca * d[1]])   # rotate toward the left normal
    return (np.asarray(out, float) if out else np.zeros((0, 2))), hit


def ridge_route(dom, edt_b, start, targets_or_tip, power=2.0, bbox=None):
    """Minimum-cost path on ``(1 / (edt_b + 1)) ** power`` from ``start`` to a tip. ``targets_or_tip``
    is either one (y, x) or a bool mask of candidate tips, in which case the cheapest one is taken
    (where the ridge naturally reaches the border). Returns ``(path (N, 2) float, tip)``."""
    if bbox is None:
        bbox = _bbox(dom, 2)
    r0, c0 = bbox[0].start, bbox[1].start
    m, d = dom[bbox], edt_b[bbox]
    cost = np.where(m, (1.0 / (d + 1.0)) ** float(power), _BLOCK)
    a = _snap_inside(dom, start)
    a = (a[0] - r0, a[1] - c0)
    mcp = MCP_Geometric(cost)
    cum, _ = mcp.find_costs([a])
    if isinstance(targets_or_tip, np.ndarray) and targets_or_tip.dtype == bool:
        cand = np.where(targets_or_tip[bbox] & m, cum, np.inf)
        if not np.isfinite(cand).any():
            return np.zeros((0, 2)), None
        tip = np.unravel_index(int(np.argmin(cand)), cand.shape)
    else:
        t = _snap_inside(dom, targets_or_tip)
        tip = (t[0] - r0, t[1] - c0)
    path = np.asarray(mcp.traceback(tip), float) + np.array([r0, c0], float)
    return path, (int(tip[0]) + r0, int(tip[1]) + c0)


def _edge_fraction(pts, shape, zone=3):
    """Fraction of points within ``zone`` px of the image edge."""
    H, W = shape
    return float(np.mean((pts[:, 0] < zone) | (pts[:, 1] < zone) | (pts[:, 0] > H - 1 - zone) | (pts[:, 1] > W - 1 - zone)))


def extend_tips_geodesic(pts, tipmask, edt, edt_b, local_hw, power=2.0, tangent_k=15, max_path_frac=0.1,
                         retrim=10.0, max_retries=6):
    """Extend both ends to the mask tip. The region ahead of a cut across the body at the end is
    examined (:func:`find_far`): at a true tip the end is routed along the border-ignoring EDT ridge
    (the body axis, cost ``(1/(EDT+1))**power``) to its farthest point; at a frame cut the trusted
    path is continued with its own end tangent and curvature (circle fit over the last 60 px) until
    the mask or the frame ends (``edt_b`` is unused, kept for API symmetry). A cut is rejected when
    more than ``max_path_frac`` of the existing path lies in its "forward" region (the end tangent
    was still a spur and the cut ran along the body); the end is then trimmed by ``retrim`` px and
    the cut retried.
    Returns ``(pts, info)`` with ``ext_len_0/1``, ``border_hit_0/1``, ``retrim_0/1``."""
    P = np.asarray(pts, float)
    info = dict(ext_len_0=0.0, ext_len_1=0.0, border_hit_0=False, border_hit_1=False, retrim_0=0.0, retrim_1=0.0)
    if len(P) < 5:
        return P, info
    H, W = tipmask.shape
    # centre the trusted (trimmed) path on the ridge first: its ends are interior points, so no
    # taper; tangents and curvatures at the ends are then estimated from ridge samples
    P = center_on_ridge(P, edt, half=10, end_taper=0)
    for end in (1, 0):
        Q = P if end == 1 else P[::-1]
        for attempt in range(max_retries):
            if len(Q) < 20:
                break
            e = Q[-1]
            t = tip_tangent(Q, -1, k=tangent_k)
            if not t.any():
                break
            hw = max(_edt_at(local_hw, e), _edt_at(edt, e), 1.0)
            comp, seed = forward_component(tipmask, e, t, 3.0 * hw + 3.0)
            if comp is not None:
                rr = np.clip(np.round(Q[:, 0]).astype(int), 0, H - 1)
                cc = np.clip(np.round(Q[:, 1]).astype(int), 0, W - 1)
                if np.mean(comp[rr, cc]) <= max_path_frac:
                    far, hit, near, far_region = find_far(comp, seed, local_hw)
                    dom = comp.copy()
                    bb = _bbox(comp, 4)
                    dom[bb] |= tipmask[bb]
                    if hit:
                        # frame cut: nothing is known beyond the frame and the mask edge next to it is
                        # unreliable (the body's side may be cut too), so continue the trusted path
                        # with its own end tangent and curvature until the mask or the image ends
                        ext, hit = arc_to_edge(e, t, end_curvature(Q), tipmask)
                        hit = hit or bool(_edge_fraction(ext[-1:], tipmask.shape, zone=8)) if len(ext) else hit
                    else:
                        # true tip: route on the border-ignoring EDT ridge (the body axis) to the
                        # farthest point of the (opened) region ahead
                        path, _ = ridge_route(dom, edt, e, far, power=power)
                        ext = path[1:] if len(path) >= 2 else np.zeros((0, 2))
                    if len(ext):
                        info[f"ext_len_{end}"] = curves.total_length(np.vstack([e[None, :], ext]))
                        info[f"border_hit_{end}"] = bool(hit)
                        Q = np.vstack([Q, ext])
                    break
            cum = curves.arc_lengths(Q)                 # wrong cut: cut the end back and retry
            Q = Q[cum <= cum[-1] - retrim]
            info[f"retrim_{end}"] += retrim
        P = Q if end == 1 else Q[::-1]
    return P, info


# ---------------------------------------------------------------------------------------------
# smoothing
# ---------------------------------------------------------------------------------------------
def resample(pts, spacing=1.2) -> np.ndarray:
    return curves.resample(pts, spacing)


def smooth_splprep(pts, s_per_pt=2.0, tip_w=3.0, spacing=1.2, k=3) -> np.ndarray:
    """Weighted cubic parametric B-spline (``s = s_per_pt * N``, mild tip weights) + arc-length resample."""
    P = curves.dedupe(pts)
    if len(P) < k + 3:
        return P
    w = np.ones(len(P))
    w[:3] = w[-3:] = float(tip_w)
    try:
        tck, _ = splprep([P[:, 0], P[:, 1]], w=w, s=len(P) * float(s_per_pt), k=k)
    except Exception:
        return P
    n = max(2, int(round(curves.total_length(P) / spacing)) + 1)
    ys, xs = splev(np.linspace(0, 1, max(4 * n, 100)), tck)
    return interp_arc(np.column_stack([ys, xs]), n)


def smooth_anglespace(pts, filt_k=15, knots=DEFAULT_ANGLE_KNOTS, spacing=1.2, closure="linear") -> np.ndarray:
    """SWT-style angle-space fit: running mean, arc-length resample, least-squares fit of the tangent
    angle θ(s) on a quadratic B-spline basis (knots every 5 % of arc length), rebuilt by integrating
    cos/sin with fixed dL from the first point. ``closure="linear"`` spreads the end-point closure
    error linearly along the curve so both ends sit on the input tips; ``"none"`` is the original."""
    P = curves.dedupe(pts)
    if len(P) < 10:
        return P
    if filt_k and filt_k > 1:
        P = runmean2(P, filt_k)
    L = curves.total_length(P)
    n = max(20, int(round(L / spacing)) + 1)
    R = interp_arc(P, n)
    d = np.diff(R, axis=0)
    ang = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))        # angle of (dy, dx): sin -> y, cos -> x
    mean_angle = float(np.mean(ang))
    B, F = angle_basis(n - 1, knots)
    pred = B @ (F @ (ang - mean_angle)) + mean_angle
    dL = L / (n - 1)
    Q = np.column_stack([R[0, 0] + np.concatenate([[0.0], dL * np.cumsum(np.sin(pred))]),
                         R[0, 1] + np.concatenate([[0.0], dL * np.cumsum(np.cos(pred))])])
    if closure == "linear":
        Q = Q + np.linspace(0.0, 1.0, n)[:, None] * (R[-1] - Q[-1])[None, :]
    return Q


# ---------------------------------------------------------------------------------------------
# independent estimator
# ---------------------------------------------------------------------------------------------
def _snap_inside(tipmask, p):
    """Nearest tipmask pixel to ``p`` (int (y, x))."""
    H, W = tipmask.shape
    r, c = int(np.clip(round(p[0]), 0, H - 1)), int(np.clip(round(p[1]), 0, W - 1))
    if tipmask[r, c]:
        return r, c
    _, (ir, ic) = ndimage.distance_transform_edt(~tipmask, return_indices=True)
    return int(ir[r, c]), int(ic[r, c])


def geodesic_path(tipmask, edt, a, b, power=2.0, bbox=None) -> np.ndarray:
    """Minimum-cost 8-connected path between two tips on cost ``(1 / (EDT + 1)) ** power`` (ridge
    following; pass ``edt_b`` so border cuts behave like tips), optionally restricted to ``bbox``."""
    if not tipmask.any():
        return np.zeros((0, 2))
    a, b = _snap_inside(tipmask, a), _snap_inside(tipmask, b)
    if bbox is None:
        bbox = (slice(0, tipmask.shape[0]), slice(0, tipmask.shape[1]))
    r0, c0 = bbox[0].start, bbox[1].start
    m, d = tipmask[bbox], edt[bbox]
    cost = np.where(m, (1.0 / (d + 1.0)) ** float(power), _BLOCK)
    aa = (min(max(a[0] - r0, 0), m.shape[0] - 1), min(max(a[1] - c0, 0), m.shape[1] - 1))
    bb = (min(max(b[0] - r0, 0), m.shape[0] - 1), min(max(b[1] - c0, 0), m.shape[1] - 1))
    path, _ = route_through_array(cost, aa, bb, fully_connected=True, geometric=True)
    return np.asarray(path, float) + np.array([r0, c0], float)
