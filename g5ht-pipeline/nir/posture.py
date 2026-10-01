# posture.py  (NEW)
"""Posture / curvature behavioural metrics for the NIR pipeline.

Metrics (Atanas, Kim et al. 2023, Cell; https://doi.org/10.1016/j.cell.2023.07.035):

    head curvature    : angle between the segments θ_{1,5} and θ_{5,8},
                        i.e. between spline arc-length positions
                        0 → 35.4 μm and 35.4 → 61.9 μm.
    body curvature    : standard deviation of the body angles θ_{i,i+1}
                        (i = 1..N) over the first ~265 μm of the spline,
                        with 2π (un)wrapping so the angles are continuous in i.
    angular velocity  : smoothed d θ_{1,2} / dt via a *linear* Savitzky-Golay
                        filter of width ~15 s (300 NIR frames), deriv=1.

All metrics are computed at the NIR frame rate (20 Hz). Use
``aggregate.aggregate_to_confocal`` to transform them into the confocal
timeframe.

Implementation notes
---------------------
The paper defines curvature using spline points at *fixed physical spacing*
(8.85 μm). The segmentation pipeline instead resamples every worm to a fixed
*number* of points (``n_spline_points``), so the physical spacing varies with
worm length. To stay faithful to the paper we therefore re-interpolate each
spline at the required arc-length positions (in μm → px via ``um_per_px``)
rather than using raw point indices. Frames whose spline is too short to reach
the required arc length (e.g. cropped by the FOV) yield NaN.

Angles are measured in *image* coordinates: x = column, y = row (row increases
downward). Global sign/handedness of head curvature and angular velocity is a
convention (the head/tail orientation is already fixed upstream by ``orient``);
body curvature (a standard deviation) is invariant to it.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from nir.params import Params


# ---------------------------------------------------------------------------
# low-level helpers
# ---------------------------------------------------------------------------

def _wrap(a):
    """Wrap angle(s) to (-π, π]."""
    return np.arctan2(np.sin(a), np.cos(a))


def _seg_angle(p_from, p_to):
    """Angle (rad) of the vector p_from → p_to w.r.t. the x-axis.

    Points are (row, col) = (y_image, x). Uses image coordinates (y down).
    """
    dy = p_to[0] - p_from[0]   # Δrow
    dx = p_to[1] - p_from[1]   # Δcol
    return np.arctan2(dy, dx)


def _resample_at_arclength(spline, targets_px):
    """Interpolate a spline at given cumulative arc-length positions.

    Parameters
    ----------
    spline : (n, 2) array in (row, col), assumed ordered head→tail.
    targets_px : (m,) arc-length positions (pixels) measured from spline[0].

    Returns
    -------
    pts : (m, 2) interpolated (row, col) points.
    reachable : (m,) bool, False where a target exceeds the spline length.
    total : float, total spline arc length (px).
    """
    seg = np.sqrt(np.sum(np.diff(spline, axis=0) ** 2, axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    pts = np.empty((len(targets_px), 2))
    pts[:, 0] = np.interp(targets_px, cum, spline[:, 0])
    pts[:, 1] = np.interp(targets_px, cum, spline[:, 1])
    reachable = np.asarray(targets_px) <= total + 1e-9
    return pts, reachable, total


def _valid_savgol_window(window, n, polyorder):
    """Coerce ``window`` to a valid Savitzky-Golay length: odd, > polyorder,
    and no longer than the signal."""
    w = int(window)
    if w % 2 == 0:
        w += 1
    if w > n:
        w = n if n % 2 == 1 else n - 1
    if w <= polyorder:
        w = polyorder + 1 + (polyorder % 2 == 0)   # smallest odd > polyorder
    return max(w, 3)


# ---------------------------------------------------------------------------
# per-frame metrics
# ---------------------------------------------------------------------------

def _head_curvature(spline, dists_um, um_per_px):
    """Angle between θ_{1,5} and θ_{5,8} using arc-length positions (μm)."""
    targets_px = np.asarray(dists_um, float) / um_per_px
    pts, reachable, _ = _resample_at_arclength(spline, targets_px)
    if not reachable.all():
        return np.nan
    a_15 = _seg_angle(pts[0], pts[1])
    a_58 = _seg_angle(pts[1], pts[2])
    return _wrap(a_58 - a_15)


def _body_curvature(spline, spacing_um, n_angles, um_per_px):
    """Std of body angles θ_{i,i+1} over the first ``n_angles`` segments,
    sampled at ``spacing_um`` along the spline, unwrapped for continuity."""
    targets_px = (spacing_um / um_per_px) * np.arange(n_angles + 1)
    pts, reachable, _ = _resample_at_arclength(spline, targets_px)
    if not reachable.all():
        return np.nan
    dy = np.diff(pts[:, 0])
    dx = np.diff(pts[:, 1])
    ang = np.unwrap(np.arctan2(dy, dx))     # continuous in i (±2π as needed)
    return float(np.std(ang))


def _first_body_angle(spline, spacing_um, um_per_px):
    """θ_{1,2}: angle of the first spline segment (0 → spacing_um)."""
    targets_px = (spacing_um / um_per_px) * np.arange(2)
    pts, reachable, _ = _resample_at_arclength(spline, targets_px)
    if not reachable.all():
        return np.nan
    return _seg_angle(pts[0], pts[1])


# ---------------------------------------------------------------------------
# time-series metric
# ---------------------------------------------------------------------------

def _angular_velocity(theta12, dt, window, polyorder):
    """Smoothed d θ_{1,2}/dt via a linear Savitzky-Golay derivative.

    NaN gaps (invalid frames) are linearly interpolated purely to allow a
    continuous unwrap + filter, then re-masked to NaN in the output.
    """
    theta12 = np.asarray(theta12, float)
    n = len(theta12)
    out = np.full(n, np.nan)
    valid = np.isfinite(theta12)
    if valid.sum() < polyorder + 2:
        return out

    idx = np.arange(n)
    th = theta12.copy()
    th[~valid] = np.interp(idx[~valid], idx[valid], theta12[valid])
    th = np.unwrap(th)                       # continuous in time

    win = _valid_savgol_window(window, n, polyorder)
    dth = savgol_filter(th, window_length=win, polyorder=polyorder,
                        deriv=1, delta=dt, mode='interp')      # rad/s
    out[valid] = dth[valid]
    return out


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------

def compute_posture_metrics(rez: dict, p: Params, verbose: bool = True) -> dict:
    """Compute head curvature, body curvature, and angular velocity per frame.

    Parameters
    ----------
    rez : dict from `process_frames` (+ orientation). Uses 'splines'
          (list of (n_spline_points, 2) arrays in (row, col), head→tail).
    p : Params. Uses `um_per_px`, `save_nir_fps`, `head_curv_dists_um`,
        `spline_spacing_um`, `body_curv_n_angles`, `angular_vel_window_s`,
        `angular_vel_polyorder`.
    verbose : print a spacing diagnostic and NaN counts.

    Returns
    -------
    dict of per-frame arrays (length = n_frames):
        'head_curvature'      : (n,) rad, angle between θ_{1,5} and θ_{5,8}
        'body_curvature'      : (n,) rad, std of body angles over ~first 265 μm
        'angular_velocity'    : (n,) rad/s, smoothed d θ_{1,2}/dt
        'body_angle_theta12'  : (n,) rad, first body angle time series
    """
    splines = rez['splines']
    n = len(splines)
    um_per_px = p.um_per_px

    head_curv = np.full(n, np.nan)
    body_curv = np.full(n, np.nan)
    theta12 = np.full(n, np.nan)

    for k, s in enumerate(splines):
        if s is None or len(s) < 3:
            continue
        head_curv[k] = _head_curvature(s, p.head_curv_dists_um, um_per_px)
        body_curv[k] = _body_curvature(s, p.spline_spacing_um,
                                       p.body_curv_n_angles, um_per_px)
        theta12[k] = _first_body_angle(s, p.spline_spacing_um, um_per_px)

    dt = 1.0 / p.save_nir_fps
    window = int(round(p.angular_vel_window_s * p.save_nir_fps))
    ang_vel = _angular_velocity(theta12, dt, window, p.angular_vel_polyorder)

    if verbose:
        # spacing diagnostic: the paper assumes ~8.85 μm point spacing
        spac = [np.median(np.sqrt(np.sum(np.diff(s, axis=0) ** 2, axis=1)))
                for s in splines if s is not None and len(s) > 1]
        if spac:
            med_um = float(np.median(spac)) * um_per_px
            print(f"[posture] median resampled spline spacing ≈ {med_um:.2f} μm "
                  f"(paper: {p.spline_spacing_um:.2f} μm). Metrics use "
                  f"arc-length sampling, so spacing is handled internally.")
        for name, arr in (('head_curvature', head_curv),
                          ('body_curvature', body_curv),
                          ('angular_velocity', ang_vel)):
            n_nan = int(np.isnan(arr).sum())
            if n_nan:
                print(f"[posture] {name}: {n_nan}/{n} NaN "
                      f"({100 * n_nan / n:.1f}%; short/missing spline).")

    return {
        'head_curvature':     head_curv,
        'body_curvature':     body_curv,
        'angular_velocity':   ang_vel,
        'body_angle_theta12': theta12,
    }