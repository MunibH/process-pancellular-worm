"""No-ground-truth metrics on real masks, targeting the two step-7 defects (end kinks, head endpoint
short of the nose), plus temporal stability and a replica of the step-9 head extrapolation.

All curve metrics run on the 1-px arc-length resampled polyline ``P`` and on ``M`` = largest
component of the *raw* label mask (not the dilated one). Each end is evaluated separately and
reported as ``<name>_0`` / ``<name>_1`` (ends of the input order) plus ``<name>_max``; when the head
end is known (``head_end`` 0/1, or inferred from a nose click) the head values are also copied to
``<name>_head``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage import morphology
from skimage.graph import MCP_Geometric

from . import curves
from .stages import largest_component

END_METRICS = ("end_kink_5", "end_kink_10", "end_kink_15", "end_turn_max", "end_kink_excess", "end_straightness",
               "tip_shortfall", "tip_reach", "end_censored", "end_outside", "edt_mean_end", "medial_err_end",
               "extrap_angle", "extrap_in_mask", "extrap_tip_dist")
GLOBAL_METRICS = ("n_points", "arc_len", "mid_turn_p95", "mid_curv_deg_per_px", "medial_err_mid", "off_mask_frac",
                  "coverage", "mask_len", "nose_end_dist", "nose_end", "nose_tip_proxy_dist", "head_end")
KINK_DEG = 30.0        # end_kink_10 above this counts as a kink
SHORTFALL_PX = 10.0    # uncensored tip_shortfall above this counts as falling short


def _nan_row(status):
    row = {"status": status}
    for m in END_METRICS:
        for sfx in ("_0", "_1", "_max", "_head"):
            row[m + sfx] = float("nan")
    for m in GLOBAL_METRICS:
        row[m] = float("nan")
    return row


def mask_geodesic_length(M) -> float:
    """Geodesic diameter (px) of a mask: two MCP passes (arbitrary pixel -> farthest -> farthest)."""
    M = np.asarray(M, bool)
    if not M.any():
        return float("nan")
    cost = np.where(M, 1.0, 1e6)
    r, c = np.argwhere(M)[0]
    d, _ = MCP_Geometric(cost).find_costs([(int(r), int(c))])
    d = np.where(M, d, -1)
    a = np.unravel_index(int(np.argmax(d)), d.shape)
    d2, _ = MCP_Geometric(cost).find_costs([(int(a[0]), int(a[1]))])
    return float(np.max(np.where(M, d2, -1)))


def _inside(M, pts):
    H, W = M.shape
    r = np.round(pts[:, 0]).astype(int)
    c = np.round(pts[:, 1]).astype(int)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    out = np.zeros(len(pts), bool)
    out[ok] = M[r[ok], c[ok]]
    return out


def _march_shortfall(M, e, t, max_steps=400):
    """Steps from ``e`` along ``t`` until leaving ``M`` or the image -> (steps, hit_border)."""
    H, W = M.shape
    for k in range(1, max_steps + 1):
        q = e + k * t
        r, c = int(round(q[0])), int(round(q[1]))
        if r < 0 or r >= H or c < 0 or c >= W:
            return k - 1, True
        if not M[r, c]:
            return k - 1, False
    return max_steps, False


def _tip_reach(mask_pts, e, t, cone_deg=30.0):
    """Farthest mask pixel within a cone around ``t`` from ``e`` -> (reach px, pixel (y, x))."""
    v = mask_pts - e[None, :]
    proj = v @ t
    norm = np.linalg.norm(v, axis=1)
    ok = (proj > 0) & (proj >= norm * np.cos(np.deg2rad(cone_deg)))
    if not ok.any():
        return 0.0, e.copy()
    i = int(np.argmax(np.where(ok, proj, -np.inf)))
    return float(proj[i]), mask_pts[i].astype(float)


def _ridge_gap(P, edt, half=10, step=0.5):
    """Per sample: max EDT along the normal within ±half px minus EDT at the sample (0 = on ridge)."""
    n = len(P)
    if n < 7:
        return np.zeros(n)
    ia = np.maximum(0, np.arange(n) - 3)
    ib = np.minimum(n - 1, np.arange(n) + 3)
    t = P[ib] - P[ia]
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    s = np.arange(-half, half + step / 2, step)
    q = P[:, None, :] + s[None, :, None] * nrm[:, None, :]
    v = ndimage.map_coordinates(edt, [q[..., 0].ravel(), q[..., 1].ravel()], order=1, mode="nearest").reshape(n, -1)
    at = ndimage.map_coordinates(edt, [P[:, 0], P[:, 1]], order=1, mode="nearest")
    return v.max(axis=1) - at


def evaluate_frame(pts, label, head_end=None, nose=None, mask_len=None, nose_len=100, min_len=60) -> dict:
    """All per-frame metrics for one centerline on one raw label mask (see module doc)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    M = largest_component(label)
    if not M.any():
        return _nan_row("empty_mask")
    if len(pts) < 2:
        return _nan_row("empty")
    P = curves.resample(pts, 1.0)
    L = len(P) - 1
    if L < min_len:
        row = _nan_row("short")
        row.update(n_points=len(pts), arc_len=float(L))
        return row
    row = _nan_row("ok")
    H, W = M.shape
    edt = ndimage.distance_transform_edt(M)
    Mdil = morphology.isotropic_dilation(M, 8)
    mask_pts = np.argwhere(M).astype(float)
    if nose is not None:
        nose = np.asarray(nose, float)
        d0, d1 = np.linalg.norm(P[0] - nose), np.linalg.norm(P[-1] - nose)
        row["nose_end_dist"] = float(min(d0, d1))
        row["nose_end"] = 0 if d0 <= d1 else 1
        if head_end is None:
            head_end = row["nose_end"]
    row["head_end"] = head_end if head_end is not None else float("nan")

    ta = curves.turning_angles(P, 5)                      # defined for samples 5..L-5
    mid = ta[int(0.2 * len(ta)):int(0.8 * len(ta))]
    row["mid_turn_p95"] = float(np.percentile(mid, 95)) if len(mid) else float("nan")
    row["mid_curv_deg_per_px"] = curves.mean_curvature_deg_per_px(P, 10, 0.25, 0.75)
    gap = _ridge_gap(P, edt)
    row["medial_err_mid"] = float(np.mean(gap[int(0.2 * L):int(0.8 * L)]))
    row["off_mask_frac"] = float(np.mean(~_inside(M, P)))
    row["mask_len"] = float(mask_len) if mask_len is not None else mask_geodesic_length(M)
    row["coverage"] = float(L / row["mask_len"]) if row["mask_len"] > 0 else float("nan")
    row["n_points"], row["arc_len"] = len(pts), float(L)

    tip_proxies = {}
    for end in (0, 1):
        Pe = P[::-1] if end == 0 else P
        e = Pe[-1]
        t20 = curves.end_direction(Pe, 20)
        v = {}
        for k in (5, 10, 15):
            v[f"end_kink_{k}"] = curves.end_kink(Pe, k, 40)
        v["end_turn_max"] = float(np.max(ta[-30:])) if len(ta) else float("nan")
        v["end_kink_excess"] = v["end_turn_max"] - row["mid_turn_p95"]
        v["end_straightness"] = curves.angle_deg(curves.chord_dir(Pe, L - 10, L), curves.chord_dir(Pe, L - 40, L))
        v["end_outside"] = float(not _inside(M, e[None, :])[0])
        near_border = e[0] < 3 or e[1] < 3 or e[0] > H - 4 or e[1] > W - 4
        steps, hit = _march_shortfall(M, e, t20)
        v["end_censored"] = float(near_border or hit)
        v["tip_shortfall"] = float("nan") if v["end_censored"] else float(steps)
        reach, proxy = _tip_reach(mask_pts, e, t20)
        v["tip_reach"] = float("nan") if v["end_censored"] else reach
        tip_proxies[end] = proxy
        last = slice(max(0, L - 50), L + 1)
        v["edt_mean_end"] = float(np.mean(ndimage.map_coordinates(edt, [Pe[last, 0], Pe[last, 1]], order=1,
                                                                   mode="nearest")))
        v["medial_err_end"] = float(np.mean(gap[::-1][last] if end == 0 else gap[last]))
        ext = None if v["end_censored"] else curves.extrapolate_head(Pe[::-1], nose_len=nose_len)
        if ext is not None:
            v["extrap_angle"] = curves.angle_deg(ext[0] - e, curves.chord_dir(Pe, L - 40, L))
            v["extrap_in_mask"] = float(np.mean(_inside(Mdil, ext)))
            v["extrap_tip_dist"] = float(np.linalg.norm(ext[0] - proxy))
        for name, val in v.items():
            row[f"{name}_{end}"] = val
    for m in END_METRICS:
        a, b = row[f"{m}_0"], row[f"{m}_1"]
        row[f"{m}_max"] = float(np.nanmax([a, b])) if not (np.isnan(a) and np.isnan(b)) else float("nan")
        if head_end is not None:
            row[f"{m}_head"] = row[f"{m}_{int(head_end)}"]
    if nose is not None:
        row["nose_tip_proxy_dist"] = float(np.linalg.norm(nose - tip_proxies[row["nose_end"]]))
    return row


def evaluate_temporal(curve_list, n=64) -> pd.DataFrame:
    """Frame-to-frame RMS distance (orientation-aligned, ``n``-point resampled) and endpoint jump for
    consecutive non-empty curves. Index ``k`` refers to the pair (k-1, k)."""
    rows = []
    prev, prev_k = None, None
    for k, c in enumerate(curve_list):
        c = np.asarray(c, float).reshape(-1, 2)
        if len(c) < 2:
            continue
        if prev is not None and prev_k == k - 1:
            Pn, Qn, flipped = curves.align_orientation(prev, c, n)
            rows.append(dict(frame=k, temporal_rms=curves.rms_distance(Pn, Qn),
                             endpoint_jump=float(max(np.linalg.norm(Pn[0] - Qn[0]), np.linalg.norm(Pn[-1] - Qn[-1]))),
                             flipped=flipped))
        prev, prev_k = c, k
    return pd.DataFrame(rows, columns=["frame", "temporal_rms", "endpoint_jump", "flipped"])


AGG_COLS = ("end_kink_10_max", "end_kink_excess_max", "tip_shortfall_max", "tip_reach_max", "medial_err_mid",
            "medial_err_end_max", "off_mask_frac", "coverage", "mid_curv_deg_per_px", "extrap_angle_max",
            "extrap_in_mask_max", "nose_end_dist", "runtime_s")


def aggregate(df: pd.DataFrame, by=("dataset", "method"), cols=AGG_COLS) -> pd.DataFrame:
    """Median and p90 per group plus rates: ``kink_rate`` (end_kink_10_max > 30 deg), ``shortfall_rate``
    (uncensored tip_shortfall_max > 10 px), ``offmask_rate`` (> 1 % of samples off the mask),
    ``fail_rate`` (status != ok) and ``censored_frac``."""
    by = [b for b in by if b in df.columns]
    cols = [c for c in cols if c in df.columns]
    g = df.groupby(by, sort=False)
    out = g[cols].median().add_suffix("_med")
    out = out.join(g[cols].quantile(0.9).add_suffix("_p90"))
    ok = df["status"].eq("ok") if "status" in df.columns else pd.Series(True, index=df.index)
    extra = pd.DataFrame({
        "n": g.size(),
        "fail_rate": (~ok).groupby([df[b] for b in by], sort=False).mean(),
        "kink_rate": (df["end_kink_10_max"] > KINK_DEG).groupby([df[b] for b in by], sort=False).mean(),
        "shortfall_rate": (df["tip_shortfall_max"] > SHORTFALL_PX).groupby([df[b] for b in by], sort=False).mean(),
        "offmask_rate": (df["off_mask_frac"] > 0.01).groupby([df[b] for b in by], sort=False).mean(),
    })
    if "end_censored_0" in df.columns:
        cens = (df["end_censored_0"].fillna(0) + df["end_censored_1"].fillna(0)) / 2
        extra["censored_frac"] = cens.groupby([df[b] for b in by], sort=False).mean()
    return out.join(extra)
