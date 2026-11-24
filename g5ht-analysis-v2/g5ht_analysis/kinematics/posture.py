"""Eigenworm amplitudes, posture velocity and curvature at the NIR frame rate (20 Hz), and their volume averages.

Plain words
    The NIR camera sees the worm's centreline 20 times a second as 100 tangent angles theta(s) from nose to tail
    (radians, the mean angle of each frame removed so that turning the whole worm does not count). A few fixed
    body shapes ("eigenworms", ``basis``) describe almost every frame: theta(s) ~ sum_i alpha_i(t) e_i(s).
    alpha_i is how much of shape i the worm has right now (radians). The posture velocity
        v_posture(t) = sqrt( sum_{i <= n_modes} (d alpha_i / dt)^2 )        [rad/s]
    is how fast the shape changes: ~0 when the worm holds still (even if bent), high during undulation.
    The curvature magnitude |kappa| = mean over the body of |d theta / ds| [rad/mm] is how bent it is.

Gaps: frames without a valid centreline are NaN. Gaps <= ``max_gap_s`` are bridged linearly before the derivative
(so one dropped frame does not delete a window of derivative); longer gaps split the trace, and the derivative is
only taken inside runs at least one window long. Bridged frames are set back to NaN afterwards.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import savgol_filter


def project(angles: np.ndarray, components: np.ndarray, mean: np.ndarray, n: int | None = None) -> np.ndarray:
    """(N, n) eigenworm amplitudes alpha of (N, 100) angles (rad). NaN rows stay NaN."""
    C = np.asarray(components, float)[: (n or len(components))]
    A = np.asarray(angles, float) - np.asarray(mean, float)[None]
    out = np.nan_to_num(A) @ C.T
    out[~np.isfinite(A).all(1)] = np.nan
    return out


IMG_H, IMG_W = 732, 968            # NIR camera frame (px)


def resample_arc(angles: np.ndarray, length_um: np.ndarray, arc_um: float, n_out: int = 100) -> np.ndarray:
    """(N, n_out) tangent angles at fixed distances from the nose, (k + 0.5) * arc_um / n_out µm, mean removed.

    The NIR pipeline samples 100 angles at equal FRACTIONS of the visible centreline. When the tail leaves the image,
    or the segmentation adds or loses a piece, the visible length jumps and every sample slides along the body:
    the eigenworm amplitudes then jump with no movement (worm005: alpha1 -3 -> +8 rad in one frame when the length
    went 684 -> 857 µm). Sampling at fixed µm from the nose removes that. Frames shorter than arc_um are NaN."""
    A = np.asarray(angles, float)
    L = np.asarray(length_um, float)
    n_in = A.shape[1]
    g = (np.arange(n_out) + 0.5) * arc_um / n_out
    with np.errstate(all='ignore'):
        u = np.clip(g[None, :] * n_in / L[:, None] - 0.5, 0, n_in - 1)
    u = np.nan_to_num(u)
    j0 = np.floor(u).astype(int)
    j1 = np.minimum(j0 + 1, n_in - 1)
    w = u - j0
    r = np.arange(len(A))[:, None]
    out = A[r, j0] * (1 - w) + A[r, j1] * w
    out[~(L >= arc_um)] = np.nan
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        out -= np.nanmean(out, axis=1, keepdims=True)
    return out


def edge_ok(splines: np.ndarray, length_um: np.ndarray, arc_um: float, edge_px: float = 3.0) -> np.ndarray:
    """(N,) True when no centreline point within arc_um of the nose lies within edge_px of the image border."""
    S = np.asarray(splines, float)
    n = S.shape[1]
    pos = np.arange(n)[None, :] * np.asarray(length_um, float)[:, None] / (n - 1)
    e = np.minimum.reduce([S[..., 0], S[..., 1], IMG_H - 1 - S[..., 0], IMG_W - 1 - S[..., 1]])
    with np.errstate(invalid='ignore'):
        bad = (pos <= arc_um) & ~(e >= edge_px)
    return ~bad.any(1)


def reconstruction_r2(angles: np.ndarray, components: np.ndarray, mean: np.ndarray, n: int) -> np.ndarray:
    """(N,) fraction of each frame's angle variance (about the basis mean) explained by the first n modes."""
    A = np.asarray(angles, float) - mean[None]
    al = project(angles, components, mean, n)
    R = A - al @ np.asarray(components, float)[:n]
    with np.errstate(all='ignore'):
        return 1 - (R ** 2).sum(1) / (A ** 2).sum(1)


def runs(mask: np.ndarray) -> list:
    """[(start, stop)] of the True runs of a boolean array (stop exclusive)."""
    m = np.r_[False, np.asarray(mask, bool), False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def bridge(x: np.ndarray, valid: np.ndarray, max_gap: int) -> tuple:
    """Linearly fill invalid stretches of <= ``max_gap`` frames that have valid frames on both sides.
    Returns (filled (N, ...) copy, usable (N,) bool: valid or bridged)."""
    x = np.array(x, float)
    use = np.asarray(valid, bool).copy()
    for a, b in runs(~use):
        if b - a <= max_gap and a > 0 and b < len(use):
            w = (np.arange(a, b) - (a - 1)) / (b - (a - 1))
            x[a:b] = x[a - 1] + w[:, None] * (x[b] - x[a - 1]) if x.ndim == 2 else x[a - 1] + w * (x[b] - x[a - 1])
            use[a:b] = True
    return x, use


def despike(x: np.ndarray, valid: np.ndarray, size: int, max_gap: int = 5) -> np.ndarray:
    """Running median over ``size`` frames (per column) inside runs of valid frames: removes single-frame
    centreline glitches (2-10 % of NIR frames jump > 0.5 rad in some mode for one frame and back) before
    differentiating. size <= 1: unchanged. Invalid frames stay NaN."""
    from scipy.ndimage import median_filter
    x = np.asarray(x, float)
    if size <= 1:
        return x.copy()
    xf, use = bridge(x, valid & np.isfinite(x).reshape(len(x), -1).all(1), max_gap)
    out = np.full(x.shape, np.nan)
    for a, b in runs(use):
        out[a:b] = median_filter(xf[a:b], size=(size,) + (1,) * (x.ndim - 1), mode='nearest')
    out[~np.asarray(valid, bool)] = np.nan
    return out


def window_frames(window_s: float, fs: float, order: int) -> int:
    w = int(round(window_s * fs))
    w += 1 - w % 2                                   # odd
    return max(w, order + 2 + (order + 2 + 1) % 2)   # > order, odd


def derivative(x: np.ndarray, valid: np.ndarray, fs: float, method: str = 'savgol', window_s: float = 0.5,
               order: int = 2, max_gap_s: float = 0.25) -> np.ndarray:
    """d x / dt (units of x per s) of (N,) or (N, k) samples at ``fs`` Hz, inside runs of valid (or bridged) frames.
    NaN on invalid frames and in runs shorter than the window."""
    x = np.asarray(x, float)
    xf, use = bridge(x, valid & np.isfinite(x).reshape(len(x), -1).all(1), int(round(max_gap_s * fs)))
    out = np.full(x.shape, np.nan)
    w = window_frames(window_s, fs, order)
    for a, b in runs(use):
        seg = xf[a:b]
        if method == 'savgol':
            if b - a < w:
                continue
            out[a:b] = savgol_filter(seg, w, order, deriv=1, delta=1.0 / fs, axis=0)
        elif method == 'gradient':
            if b - a < 3:
                continue
            out[a:b] = np.gradient(seg, 1.0 / fs, axis=0)
        else:
            raise ValueError(f'deriv {method!r}: savgol | gradient')
    out[~(np.asarray(valid, bool))] = np.nan
    return out


def sg_gain(fs: float = 20.0, windows=(0.25, 0.5, 1.0, 2.0), orders=(2, 3), freqs=(0.1, 0.25, 0.5, 1.0, 2.0)):
    """Amplitude of the Savitzky-Golay derivative of a sinusoid relative to the true derivative (1 = unbiased),
    per (order, window) row and frequency (Hz) column. Undulation is ~0.2-1 Hz; frame jitter is near fs / 2."""
    import pandas as pd
    t = np.arange(0, 60, 1 / fs)
    rows = []
    for o in orders:
        for w in windows:
            row = {'order': o, 'window_s': w}
            for f in freqs:
                om = 2 * np.pi * f
                d = derivative(np.sin(om * t)[:, None], np.ones(t.size, bool), fs, 'savgol', w, o)[:, 0]
                core = slice(int(2 * w * fs) + 1, -int(2 * w * fs) - 1)
                row[f'{f:g} Hz'] = np.sqrt(2) * np.nanstd(d[core]) / om
            rows.append(row)
    return pd.DataFrame(rows).set_index(['order', 'window_s']).round(3)


def v_posture(dalpha: np.ndarray, n_modes: int) -> np.ndarray:
    """(N,) sqrt(sum_{i < n_modes} (d alpha_i/dt)^2), rad/s."""
    return np.sqrt(np.sum(np.asarray(dalpha, float)[:, :n_modes] ** 2, axis=1))


def curvature_magnitude(kappa: np.ndarray, region=(0.1, 0.9)) -> np.ndarray:
    """(N,) mean |kappa| (same units as kappa) over the body fraction ``region`` (0 = nose, 1 = tail)."""
    n = kappa.shape[1]
    a, b = int(round(region[0] * n)), max(int(round(region[1] * n)), int(round(region[0] * n)) + 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.abs(kappa[:, a:b]), axis=1)


def kappa_from_angles(angles: np.ndarray, length_um: np.ndarray) -> np.ndarray:
    """(N, 99) signed curvature d theta / ds in rad/mm from (N, 100) tangent angles and each frame's centreline
    length (µm): 100 segments of length L/100."""
    ds_mm = np.asarray(length_um, float)[:, None] / angles.shape[1] / 1000.0
    with np.errstate(all='ignore'):
        return np.diff(angles, axis=1) / ds_mm


def to_volumes(x: np.ndarray, vol: np.ndarray, T: int, ok: np.ndarray | None = None, agg: str = 'mean',
               min_frac: float = 0.0) -> tuple:
    """Average 20 Hz samples over the frames of each confocal volume.

    Args:
        x: (N,) or (N, k). vol: (N,) volume index of each frame (-1 = none). ok: (N,) frames that count.
    Returns:
        ((T,) or (T, k) average, (T,) fraction of the volume's frames that were ok). Volumes with a fraction
        below ``min_frac`` are NaN.
    """
    x = np.asarray(x, float)
    ok = np.isfinite(x).reshape(len(x), -1).all(1) if ok is None else (np.asarray(ok, bool)
                                                                       & np.isfinite(x).reshape(len(x), -1).all(1))
    vol = np.asarray(vol, int)
    inside = (vol >= 0) & (vol < T)
    n_all = np.bincount(vol[inside], minlength=T)[:T].astype(float)
    n_ok = np.bincount(vol[inside & ok], minlength=T)[:T].astype(float)
    with np.errstate(all='ignore'):
        frac = np.where(n_all > 0, n_ok / n_all, 0.0)
    shape = (T,) + x.shape[1:]
    out = np.full(shape, np.nan)
    sel = inside & ok
    if agg == 'mean':
        xs = x[sel].reshape(int(sel.sum()), int(np.prod(x.shape[1:], dtype=int)))   # (0, k) when nothing is valid
        s = np.zeros((T, xs.shape[1]))
        np.add.at(s, vol[sel], xs)
        with np.errstate(all='ignore'):
            m = s / n_ok[:, None]
        out = m.reshape(shape)
    elif agg == 'median':
        vs, xs = vol[sel], x[sel]
        order = np.argsort(vs, kind='stable')
        vs, xs = vs[order], xs[order]
        cuts = np.flatnonzero(np.diff(vs)) + 1
        for grp_v, grp_x in zip(np.split(vs, cuts), np.split(xs, cuts)):
            if grp_v.size:
                out[grp_v[0]] = np.median(grp_x, axis=0)
    else:
        raise ValueError(f'agg {agg!r}: mean | median')
    out[(frac < max(min_frac, 1e-12)) | (n_ok == 0)] = np.nan
    return out, frac


def noise_floor(v: np.ndarray, still: np.ndarray) -> float:
    """Median v_posture on frames labelled still: what the derivative reports when nothing moves (jitter)."""
    v = np.asarray(v, float)[np.asarray(still, bool)]
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else np.nan
