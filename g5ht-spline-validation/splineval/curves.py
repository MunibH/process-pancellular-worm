"""Pure geometry on (N, 2) (y, x) polylines: resampling, chord directions, turning angles, and a
replica of the step-9 head extrapolation (``g5ht_processing.confocal.warp.initialize_tform``)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import splev, splprep

from .geom import interp_arc


def arc_lengths(P) -> np.ndarray:
    P = np.asarray(P, float)
    if len(P) < 2:
        return np.zeros(len(P))
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def total_length(P) -> float:
    return float(arc_lengths(P)[-1]) if len(P) > 1 else 0.0


def resample(P, spacing=1.0) -> np.ndarray:
    """Arc-length resample at ~``spacing`` px (endpoints kept exactly)."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return P.copy()
    n = max(2, int(round(total_length(P) / spacing)) + 1)
    return interp_arc(P, n)


def resample_n(P, n) -> np.ndarray:
    return interp_arc(np.asarray(P, float), n)


def dedupe(P, tol=1e-6) -> np.ndarray:
    """Drop consecutive (near-)duplicate points (``splprep`` rejects zero-length segments)."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return P
    keep = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > tol])
    return P[keep]


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.hypot(*v))
    return v / n if n > 1e-12 else np.zeros(2)


def angle_deg(u, v) -> float:
    u, v = unit(u), unit(v)
    if not u.any() or not v.any():
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(float(u @ v), -1.0, 1.0))))


def chord_dir(P, a, b) -> np.ndarray:
    """Unit direction from P[a] to P[b]."""
    return unit(np.asarray(P[b], float) - np.asarray(P[a], float))


def end_direction(P, n=20, end=-1) -> np.ndarray:
    """Outward chord direction over the last ``n`` px of a 1-px-resampled polyline."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return np.zeros(2)
    n = min(n, len(P) - 1)
    return chord_dir(P, n, 0) if end == 0 else chord_dir(P, len(P) - 1 - n, len(P) - 1)


def turning_angles(P, window=5) -> np.ndarray:
    """Chord turning angle (deg) at each interior sample: dir(s-w, s) vs dir(s, s+w)."""
    P = np.asarray(P, float)
    n = len(P)
    if n < 2 * window + 1:
        return np.zeros(0)
    a = P[window:n - window] - P[:n - 2 * window]
    b = P[2 * window:] - P[window:n - window]
    a /= np.maximum(np.linalg.norm(a, axis=1), 1e-12)[:, None]
    b /= np.maximum(np.linalg.norm(b, axis=1), 1e-12)[:, None]
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1.0, 1.0)))


def end_kink(P, k=10, ref=40, end=-1) -> float:
    """Angle (deg) between the direction of the last ``k`` px and the ``ref`` px before them.

    ``P`` must be resampled at 1 px. NaN if the curve is shorter than ``k + ref``.
    """
    P = np.asarray(P, float)
    if end == 0:
        P = P[::-1]
    L = len(P) - 1
    if L < k + ref:
        return float("nan")
    return angle_deg(chord_dir(P, L - k, L), chord_dir(P, L - k - ref, L - k))


def mean_curvature_deg_per_px(P, window=10, lo=0.25, hi=0.75) -> float:
    """Mean chord turning angle per px over the middle [lo, hi] fraction of a 1-px-resampled curve."""
    t = turning_angles(P, window)
    if len(t) == 0:
        return float("nan")
    a, b = int(lo * len(t)), max(int(hi * len(t)), int(lo * len(t)) + 1)
    return float(np.mean(t[a:b]) / window)


def extrapolate_head(pts_head_first, nose_len=100, n_pts=11, max_pts=350):
    """Replica of ``warp.initialize_tform``'s anterior extension: fit ``splprep`` (default smoothing)
    to the first ``max_pts`` oriented points and evaluate ``u`` from ``-nose_len/length`` to 0.

    Returns ``(n_pts, 2)`` (y, x) points from the extrapolated nose (first row) to the head endpoint
    (last row), or None if the fit fails.
    """
    P = dedupe(np.asarray(pts_head_first, float)[:max_pts])
    if len(P) < 5:
        return None
    try:
        tck, _ = splprep(P.T)
    except Exception:
        return None
    x, y = splev(np.linspace(0, 1, 100), tck)
    length = float(np.sum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)))
    if length <= 0:
        return None
    u = np.linspace(-nose_len / length, 0.0, n_pts)
    yy, xx = splev(u, tck)
    return np.column_stack([yy, xx])


def align_orientation(P, Q, n=64):
    """Resample both to ``n`` points and flip ``Q`` if that lowers the RMS distance to ``P``.

    Returns ``(P_n, Q_n, flipped)``.
    """
    Pn, Qn = resample_n(P, n), resample_n(Q, n)
    d_same = float(np.sqrt(np.mean(np.sum((Pn - Qn) ** 2, axis=1))))
    d_flip = float(np.sqrt(np.mean(np.sum((Pn - Qn[::-1]) ** 2, axis=1))))
    return (Pn, Qn[::-1], True) if d_flip < d_same else (Pn, Qn, False)


def rms_distance(P, Q) -> float:
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    return float(np.sqrt(np.mean(np.sum((P - Q) ** 2, axis=1))))
