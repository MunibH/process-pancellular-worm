"""Pharyngeal pumping from the NIR video (moved out of nir_v2.ipynb cells 59-65).

Pipeline
--------
1. ``extract_head_strips``: resample each spline by arc length from the head (a column always
   means "N px behind the nose"), sample the image along/across it -> straightened head strip
   (s, n) per frame. One pass over the h5; cached in ``nir/pump/head_strips.npz``.
2. ``register_strips``: remove residual spline jitter by cross-correlating with a median strip.
3. ``roi_signal`` + ``detect_pumps``: per-frame ROI signal (PC1 of the high-passed ROI pixels) and
   pump events (robust-z peaks). ``pumping_explorer`` is the interactive GUI version.

``run(ds)`` is the non-interactive path: automatic ROI (band-power map), detection, and
``nir/pumps_detected.csv`` (same layout as hand labels ``nir/pumps.csv``, which take precedence
in ``aggregate.load_behavior``), plus ``nir/pump/pumping_signals.csv``.
"""
from __future__ import annotations

import os
import json
import warnings
from collections import OrderedDict

import numpy as np
import h5py
import matplotlib.pyplot as plt
from matplotlib.backend_bases import TimerBase
from matplotlib.patches import Rectangle
from matplotlib.widgets import Slider, Button, TextBox, RadioButtons, CheckButtons
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d, uniform_filter1d
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, spectrogram, find_peaks, hilbert


# ============================================================================
# Geometry: arc-length head coordinates and straightening
# ============================================================================
def head_geometry(spl, s_grid, smooth_px=5.0):
    """Resample a spline (row, col; index 0 = head) at arc lengths `s_grid`.

    Negative s extrapolates past the nose along the initial tangent; s beyond
    the spline length extrapolates along the last tangent and is flagged
    invalid. Returns (points, unit normals, valid) or None.
    """
    spl = np.asarray(spl, dtype=float)
    if spl.ndim != 2 or len(spl) < 2 or not np.all(np.isfinite(spl)):
        return None
    step = np.hypot(*np.diff(spl, axis=0).T)
    spl = spl[np.r_[True, step > 1e-6]]
    if len(spl) < 2:
        return None
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(spl, axis=0).T))]
    length = d[-1]

    def at(s):
        return np.c_[np.interp(s, d, spl[:, 0]), np.interp(s, d, spl[:, 1])]

    def unit(v):
        n = np.linalg.norm(v)
        return v / n if n > 0 else np.array([0.0, 1.0])

    pts = at(np.clip(s_grid, 0, length))
    lo, hi = s_grid < 0, s_grid > length
    if lo.any():
        t0 = unit(at([min(10.0, length)])[0] - at([0.0])[0])
        pts[lo] = at([0.0])[0] + s_grid[lo, None] * t0
    if hi.any():
        t1 = unit(at([length])[0] - at([max(0.0, length - 10.0)])[0])
        pts[hi] = at([length])[0] + (s_grid[hi] - length)[:, None] * t1

    ds = s_grid[1] - s_grid[0] if len(s_grid) > 1 else 1.0
    if smooth_px > 0:
        pts = gaussian_filter1d(pts, smooth_px / ds, axis=0, mode='nearest')
    tan = np.gradient(pts, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    normals = np.c_[tan[:, 1], -tan[:, 0]]
    return pts, normals, s_grid <= length


def sample_strip(img, pts, normals, n_grid, valid=None):
    """Straightened strip (len(pts), len(n_grid)); NaN outside the image."""
    coords = pts[:, None, :] + n_grid[None, :, None] * normals[:, None, :]
    out = map_coordinates(np.asarray(img, dtype=np.float32),
                          [coords[..., 0].ravel(), coords[..., 1].ravel()],
                          order=1, mode='constant', cval=np.nan)
    out = out.reshape(len(pts), len(n_grid))
    if valid is not None:
        out[~valid] = np.nan
    return out


def extract_head_strips(h5_path, splines, head_length=200, head_extend=20,
                        halfwidth=25, ds=1.0, smooth_px=5.0, frames=None,
                        key='img_nir', chunk=256, cache_path=None, verbose=True):
    """Straighten the head region of every frame (one pass over the file).

    Parameters
    ----------
    head_length : px of body behind the nose to keep (should cover the
        pharynx and terminal bulb with some margin).
    head_extend : px in front of the nose to keep (extrapolated).
    halfwidth : px on each side of the midline.
    ds : sampling step in px (along and across).
    smooth_px : Gaussian smoothing of the resampled midline (stabilises the
        normals against spline jitter).
    frames : (start, stop) range to process; default all.
    cache_path : .npz path; reused when the parameters match.

    Returns
    -------
    dict with strips (T, Ls, Wn) float32, centers / normals (T, Ls, 2),
    s_grid, n_grid, start, stop.
    """
    n_total = len(splines)
    start, stop = (0, n_total) if frames is None else (int(frames[0]), int(min(frames[1], n_total)))
    params = json.loads(json.dumps(dict(
        head_length=head_length, head_extend=head_extend, halfwidth=halfwidth,
        ds=ds, smooth_px=smooth_px, start=start, stop=stop, key=key)))

    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        if json.loads(str(z['params'])) == params:
            if verbose:
                print(f'Loaded head strips from {cache_path}')
            head = {k: z[k] for k in ('strips', 'centers', 'normals', 's_grid', 'n_grid')}
            head.update(start=start, stop=stop, params=params)
            return head
        if verbose:
            print('Cache parameters differ; recomputing.')

    s_grid = np.arange(-head_extend, head_length + ds / 2, ds, dtype=float)
    n_grid = np.arange(-halfwidth, halfwidth + ds / 2, ds, dtype=float)
    T, Ls, Wn = stop - start, len(s_grid), len(n_grid)
    if verbose:
        print(f'Extracting head strips: {T} frames, strip {Ls}x{Wn} px '
              f'(~{T * Ls * Wn * 4 / 1e6:.0f} MB)')
    strips = np.full((T, Ls, Wn), np.nan, dtype=np.float32)
    centers = np.full((T, Ls, 2), np.nan, dtype=np.float32)
    normals = np.full((T, Ls, 2), np.nan, dtype=np.float32)

    next_report = 0.1
    with h5py.File(h5_path, 'r') as f:
        dset = f[key]
        for a in range(start, stop, chunk):
            b = min(stop, a + chunk)
            block = dset[a:b]
            for j in range(b - a):
                k = a + j
                if splines[k] is None:
                    continue
                g = head_geometry(splines[k], s_grid, smooth_px)
                if g is None:
                    continue
                pts, nrm, valid = g
                i = k - start
                centers[i], normals[i] = pts, nrm
                strips[i] = sample_strip(block[j], pts, nrm, n_grid, valid)
            if verbose and (b - start) / T >= next_report:
                print(f'  {100 * (b - start) / T:5.1f}%')
                next_report += 0.1

    head = dict(strips=strips, centers=centers, normals=normals,
                s_grid=s_grid, n_grid=n_grid, start=start, stop=stop, params=params)
    if cache_path:
        np.savez(cache_path, strips=strips, centers=centers, normals=normals,
                 s_grid=s_grid, n_grid=n_grid, params=json.dumps(params))
        if verbose:
            print(f'Saved head strips to {cache_path}')
    return head


# ============================================================================
# Registration
# ============================================================================
def _shift_nan(X, a, b):
    """out[y, x] = X[y - a, x - b] for integer shifts; NaN where undefined."""
    out = np.full_like(X, np.nan)
    L, W = X.shape
    out[max(a, 0):L + min(a, 0), max(b, 0):W + min(b, 0)] = \
        X[max(-a, 0):L + min(-a, 0), max(-b, 0):W + min(-b, 0)]
    return out


def register_strips(strips, max_shift=8, n_ref=400, chunk=512, anchor_frac=0.35):
    """Align strips to a median reference by FFT cross-correlation.

    Only the front `anchor_frac` of the strip (nose and anterior head) is
    used for the alignment. Using the whole strip would let a moving grinder
    drive the registration, which then cancels the very motion we want.

    Returns (registered strips, shifts (T, 2) in grid units). A registered
    pixel (a, b) corresponds to raw strip pixel (a + shift_s, b + shift_n).
    """
    T, L, W = strips.shape
    sel = np.unique(np.linspace(0, T - 1, min(T, n_ref)).astype(int))
    n_anchor = max(8, int(round(anchor_frac * L)))
    taper = max(2, n_anchor // 8)  # flat-top window: keep the nose at full weight
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, taper))
    win_s = np.zeros(L, np.float32)
    win_s[:n_anchor] = 1.0
    win_s[:taper] = ramp
    win_s[n_anchor - taper:n_anchor] = ramp[::-1]
    win = np.outer(win_s, np.hanning(W)).astype(np.float32)

    def prep(X):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            m = np.nanmean(X, axis=(-2, -1), keepdims=True)
        return np.nan_to_num(X - m, nan=0.0) * win

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ref = np.nanmedian(strips[sel], axis=0)
    Fr = np.conj(np.fft.rfft2(prep(ref[None]))[0])
    m0, m1 = min(max_shift, L // 2 - 1), min(max_shift, W // 2 - 1)

    shifts = np.zeros((T, 2), dtype=int)
    for a in range(0, T, chunk):
        X = strips[a:a + chunk]
        cc = np.fft.irfft2(np.fft.rfft2(prep(X)) * Fr, s=(L, W))
        cc = np.roll(cc, (m0, m1), axis=(1, 2))[:, :2 * m0 + 1, :2 * m1 + 1]
        d0, d1 = np.unravel_index(cc.reshape(len(X), -1).argmax(1),
                                  (2 * m0 + 1, 2 * m1 + 1))
        shifts[a:a + len(X)] = np.c_[d0 - m0, d1 - m1]
    shifts[~np.isfinite(strips).any(axis=(1, 2))] = 0

    reg = np.empty_like(strips)
    for t in range(T):
        reg[t] = _shift_nan(strips[t], -shifts[t, 0], -shifts[t, 1])
    return reg, shifts


# ============================================================================
# Signals
# ============================================================================
def _nanquiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(*a, **kw)


def _fill_nan(x):
    x = np.asarray(x, dtype=float).copy()
    m = np.isfinite(x)
    if m.sum() < 2:
        return np.zeros_like(x), m
    x[~m] = np.interp(np.flatnonzero(~m), np.flatnonzero(m), x[m])
    return x, m


def roi_signal(S, sl, metric, fps):
    """Per-frame signal from ROI pixels of strips S.

    metric: 'pc1'      -> first principal component of the (1 s high-passed)
                          ROI pixel time courses: the dominant fast mode
            'mean'     -> mean ROI intensity
            'centroid' -> darkness-weighted centroid along s within the ROI
                          (px behind the nose): tracks a dark grinder moving
                          back and forth
    """
    X = S[:, sl[0], sl[1]].reshape(len(S), -1)
    if metric == 'mean':
        return _nanquiet(np.nanmean, X, axis=1)
    if metric == 'centroid':
        prof = _nanquiet(np.nanmean, S[:, sl[0], sl[1]], axis=2)       # (T, ls)
        w = np.nan_to_num(_nanquiet(np.nanmax, prof, axis=1, keepdims=True) - prof)
        w = np.clip(w, 0, None) ** 2
        tot = w.sum(1)
        pos = (w * np.arange(prof.shape[1])).sum(1) / np.where(tot > 0, tot, np.nan)
        return pos + sl[0].start  # strip index; x ds + s_grid[0] for px
    good = np.isfinite(X).all(axis=1)
    out = np.full(len(X), np.nan)
    if good.sum() < 10:
        return out
    Xg = X[good].astype(np.float64)
    Xg -= uniform_filter1d(Xg, size=max(3, int(round(fps))), axis=0, mode='nearest')
    w, V = np.linalg.eigh(Xg.T @ Xg)
    v = V[:, -1] * (1 if V[:, -1].sum() >= 0 else -1)
    out[good] = Xg @ v
    return out


def analyze_signal(sig, fps, band, seg_s=2.0):
    """High-pass, band-pass, spectrogram and band-power pumping index."""
    x, m = _fill_nan(sig)
    nyq = fps / 2
    hi = min(band[1], 0.95 * nyq)
    lo = max(0.05, min(band[0], 0.9 * hi))
    hp = x - uniform_filter1d(x, size=max(3, int(round(fps))), mode='nearest')
    if len(x) > 30:
        bp = sosfiltfilt(butter(3, [lo, hi], btype='band', fs=fps, output='sos'), x)
    else:
        bp = np.zeros_like(x)
    nper = max(8, int(round(seg_s * fps)))
    nper = min(nper, len(x))
    step = max(1, nper // 4)
    f, t, Sxx = spectrogram(hp, fs=fps, nperseg=nper, noverlap=nper - step,
                            window='hann', detrend='constant')
    inb, tot = (f >= lo) & (f <= hi), f >= 0.5
    index = Sxx[inb].sum(0) / (Sxx[tot].sum(0) + 1e-12)
    fpeak = f[inb][np.argmax(Sxx[inb], axis=0)] if inb.any() else np.zeros_like(t)
    hp[~m], bp[~m] = np.nan, np.nan
    chance = inb.sum() / max(tot.sum(), 1)  # index expected for white noise
    return dict(hp=hp, bp=bp, f=f, t=t, Sxx=Sxx, index=index, fpeak=fpeak,
                band=(lo, hi), chance=chance)


def band_power_map(X, fps, band):
    """Per-pixel (band power / power above 0.5 Hz) over the frames in X."""
    T = len(X)
    if T < 8:
        return np.zeros(X.shape[1:], np.float32), np.zeros(X.shape[1:], np.float32)
    Y = np.nan_to_num(X - _nanquiet(np.nanmean, X, axis=0), nan=0.0)
    P = np.abs(np.fft.rfft(Y * np.hanning(T)[:, None, None], axis=0)) ** 2
    f = np.fft.rfftfreq(T, 1 / fps)
    inb, tot = (f >= band[0]) & (f <= band[1]), f >= 0.5
    bpow = P[inb].sum(0)
    return (bpow / (P[tot].sum(0) + 1e-12)).astype(np.float32), bpow.astype(np.float32)


# ============================================================================
# Pump events: detection, labels, evaluation
# ============================================================================
DETECTORS = ('peaks', 'phase', 'template')
DEFAULT_DET_THR = {'peaks': 2.0, 'phase': 1.0, 'template': 2.0}


def robust_z(x, fps, win_s=10.0):
    """x scaled by a rolling robust SD (1.4826 x median absolute deviation)."""
    xf, m = _fill_nan(x)
    n = max(5, int(round(win_s * fps)) | 1)
    med = median_filter(xf, size=n, mode='nearest')
    mad = 1.4826 * median_filter(np.abs(xf - med), size=n, mode='nearest')
    floor = 0.1 * np.median(mad[m]) if m.any() else 0.0
    z = (xf - med) / np.maximum(mad, floor + 1e-12)
    z[~m] = np.nan
    return z


def detect_pumps(sig, fps, method='peaks', thr=3.0, min_ipi_s=0.15,
                 polarity=1, band=(0.5, 8.0)):
    """Detect individual pumps in an ROI signal.

    The signal is high-passed (1 s running mean removed) and scaled to a
    rolling robust z-score, so `thr` is in robust SDs for every method:

    peaks    : local maxima of the z-scored signal above thr, at least
               min_ipi_s apart.
    phase    : one event per cycle of the band-passed signal (its peaks),
               kept where the Hilbert envelope is above thr. Weak cycles
               inside a strong train survive; band sets which rhythms count.
    template : average shape of the clearest peaks (bootstrapped from the
               data, not from labels), then matched filtering; events are
               peaks of the filter output above thr.

    Returns dict(events (indices), score (thresholded trace), aux (context
    trace), z).
    """
    x, m = _fill_nan(sig)
    hp = x - uniform_filter1d(x, size=max(3, int(round(fps))), mode='nearest')
    hp[~m] = np.nan
    z = polarity * robust_z(hp, fps)
    zf = np.nan_to_num(z)
    dist = max(1, int(round(min_ipi_s * fps)))
    aux = np.full_like(z, np.nan)

    if method == 'phase':
        nyq = fps / 2
        hi = min(band[1], 0.95 * nyq)
        lo = max(0.05, min(band[0], 0.9 * hi))
        bp = sosfiltfilt(butter(2, [lo, hi], btype='band', fs=fps, output='sos'), zf)
        env = np.abs(hilbert(bp))
        pk, _ = find_peaks(bp, distance=dist)
        events = pk[(env[pk] > thr) & (bp[pk] > 0)]
        score, aux = env, bp
    elif method == 'template':
        cand, props = find_peaks(zf, height=max(thr, 3.0), distance=dist)
        w = max(2, int(round(0.3 * fps)))
        if len(cand) >= 10:
            top = cand[np.argsort(props['peak_heights'])[::-1][:max(10, len(cand) // 2)]]
            top = top[(top >= w) & (top < len(zf) - w)]
            tmpl = np.mean([zf[c - w:c + w + 1] for c in top], axis=0)
            tmpl -= tmpl.mean()
            tmpl /= np.linalg.norm(tmpl) or 1.0
            mf = np.correlate(zf, tmpl, mode='same')
            mf[~m] = np.nan
            score = robust_z(mf, fps)
        else:  # too few clear pumps to build a template
            score = z
        events, _ = find_peaks(np.nan_to_num(score), height=thr, distance=dist)
        aux = z
    else:
        score = z
        events, _ = find_peaks(zf, height=thr, distance=dist)
    events = events[m[events]]
    return dict(events=events, score=score, aux=aux, z=z)


def match_events(det, lab, tol):
    """Greedy one-to-one matching (closest pairs first) within +-tol.

    det, lab : sorted integer arrays. Returns (det matched mask, lab matched
    mask, lags det - lab of matched pairs).
    """
    det, lab = np.asarray(det), np.asarray(lab)
    md, ml, lags = np.zeros(len(det), bool), np.zeros(len(lab), bool), []
    if len(det) and len(lab):
        lo = np.searchsorted(det, lab - tol, 'left')
        hi = np.searchsorted(det, lab + tol, 'right')
        pairs = sorted((abs(int(det[d]) - int(lab[l])), l, d)
                       for l in range(len(lab)) for d in range(lo[l], hi[l]))
        for _, l, d in pairs:
            if not ml[l] and not md[d]:
                ml[l] = md[d] = True
                lags.append(int(det[d]) - int(lab[l]))
    return md, ml, np.array(lags)


def evaluate_pumps(det, lab, tol, span):
    """Precision / recall / F1 of detections against labels inside `span`.

    Detections outside the labelled span are not counted. Returns a dict with
    counts, scores, median lag, and per-event masks (det_status: 1 hit,
    0 false alarm, -1 outside span; lab_hit: bool).
    """
    det, lab = np.asarray(det, int), np.asarray(lab, int)
    inside = (det >= span[0] - tol) & (det <= span[1] + tol)
    md, ml, lags = match_events(det[inside], lab, tol)
    status = np.full(len(det), -1)
    status[np.flatnonzero(inside)] = md.astype(int)
    tp, fp, fn = int(ml.sum()), int((~md).sum()), int((~ml).sum())
    P = tp / (tp + fp) if tp + fp else np.nan
    R = tp / (tp + fn) if tp + fn else np.nan
    F1 = 2 * P * R / (P + R) if (P + R) > 0 else np.nan
    return dict(tp=tp, fp=fp, fn=fn, P=P, R=R, F1=F1,
                lag=float(np.median(lags)) if len(lags) else np.nan,
                det_status=status, lab_hit=ml)


def best_label_shift(det, lab, tol, span, max_shift):
    """Shift (frames) of the labels that maximises F1, and that F1."""
    best = (0, -1.0)
    for sh in range(-max_shift, max_shift + 1):
        f1 = evaluate_pumps(det, lab + sh, tol, (span[0] + sh, span[1] + sh))['F1']
        if np.isfinite(f1) and f1 > best[1] + 1e-9:
            best = (sh, f1)
    return best


def fit_threshold(sig, fps, lab, tol, span, method, polarity, min_ipi_s, band,
                  grid=np.arange(0.25, 6.01, 0.25)):
    """Threshold that maximises F1 against labels. Returns (thr, F1)."""
    best = (None, -1.0)
    for thr in grid:
        d = detect_pumps(sig, fps, method, thr, min_ipi_s, polarity, band)
        f1 = evaluate_pumps(d['events'], lab, tol, span)['F1']
        if np.isfinite(f1) and f1 > best[1]:
            best = (float(thr), f1)
    return best


def load_pump_labels(path):
    """Pump onset times in seconds from a CSV with an '...onset' column in ms
    (e.g. a Datavyu export: pumps.ordinal,pumps.onset,pumps.offset,...)."""
    import csv
    with open(path, newline='') as fh:
        rows = [r for r in csv.reader(fh) if r]
    header = [h.strip().lower() for h in rows[0]]
    col = next(i for i, h in enumerate(header) if h.endswith('onset'))
    ms = []
    for r in rows[1:]:
        try:
            ms.append(float(r[col]))
        except (ValueError, IndexError):
            pass
    return np.sort(np.array(ms)) / 1000.0


def save_pump_labels(path, times_s):
    """Write onset times (s) in the same CSV layout as the input labels."""
    with open(path, 'w') as fh:
        fh.write('pumps.ordinal,pumps.onset,pumps.offset,pumps.code01,\n')
        for i, t in enumerate(np.sort(times_s)):
            fh.write(f'{i},{int(round(t * 1000))},0,"",\n')


# ============================================================================
# GUI
# ============================================================================
_CMAPS = {}


def _cmap(name):
    """Colormap with an opaque NaN colour (keeps blitted images clean)."""
    if name not in _CMAPS:
        c = plt.get_cmap(name).copy()
        c.set_bad('0.8')
        _CMAPS[name] = c
    return _CMAPS[name]


FRAME_MODES = OrderedDict([('raw frame', 'raw'),
                           ('\u2212 median(k\u00b1i)', 'median'),
                           ('(k+i) \u2212 (k\u2212i)', 'diff')])
STRIP_MODES = OrderedDict([('strip', 'raw'),
                           ('\u2212 median(k\u00b1i)', 'median'),
                           ('band power (window)', 'power')])
METRICS = OrderedDict([('ROI PC1', 'pc1'),
                       ('ROI mean', 'mean'),
                       ('grinder centroid (s)', 'centroid')])


def pumping_explorer(h5_path, rez, output_dir, head=None, fps=None,
                     start_frame=None, key='img_nir', window_s=10.0,
                     band=(2.5, 6.0), index_thr=0.6, roi=None, metric='pc1',
                     diff_i=3, spec_seg_s=2.0, register=True, dpi=80,
                     cache_frames=64, throttle_ms=40,
                     labels_path=None, label_offset_s=0.0, label_span=None,
                     detector='peaks', det_thr=None, min_ipi_ms=150, tol_ms=100,
                     polarity='auto', **strip_kwargs):
    """Interactive pumping explorer.

    Parameters
    ----------
    h5_path, rez, output_dir : as before.
    head : output of `extract_head_strips`; computed (and cached in
        output_dir) if None, using **strip_kwargs.
    fps : frame rate; defaults to p.save_nir_fps.
    window_s : seconds shown in the signal and kymograph panels.
    band : (lo, hi) pumping band in Hz.
    index_thr : threshold on the band-power index for calling pumping.
    roi : (s0, s1, n0, n1) in px of the straightened head; default guess.
    metric : 'pc1' | 'mean' | 'centroid' (see `roi_signal`).
    diff_i : i for the "- median(k+-i)" and "(k+i)-(k-i)" display modes.
    spec_seg_s : spectrogram segment length in seconds.
    register : start with registered strips.
    dpi : figure dpi (lower = faster in notebooks).
    throttle_ms : max slider redraw rate while dragging; 0 disables.
    labels_path : CSV of hand-labelled pump onsets in ms (see
        `load_pump_labels`). Labels can also be added/removed in the GUI.
    label_offset_s : added to label times to put them on the video's clock
        (video time = frame / fps). The GUI reports the best shift.
    label_span : (t0, t1) s of video time that was labelled; detections
        outside it are not scored. Default: first to last label +- 0.5 s.
    detector : 'peaks' | 'phase' | 'template' (see `detect_pumps`).
    det_thr : detection threshold (robust z); default per detector.
    min_ipi_ms : minimum interval between detected pumps.
    tol_ms : a detection within +-tol_ms of a label counts as a hit.
    polarity : 'auto' | +1 | -1, sign of a pump in the signal ('auto' picks
        the better-scoring sign when labels exist, else the skew of the data).
    """
    os.makedirs(output_dir, exist_ok=True)
    splines = rez['splines']
    if fps is None:
        raise ValueError('pass fps=... (Params.save_nir_fps)')
    fps = float(fps)
    if head is None:
        head = extract_head_strips(h5_path, splines, key=key,
                                   cache_path=os.path.join(output_dir, 'head_strips.npz'),
                                   **strip_kwargs)

    start, stop = int(head['start']), int(head['stop'])
    s_grid, n_grid = head['s_grid'], head['n_grid']
    ds = float(s_grid[1] - s_grid[0])
    T, Ls, Wn = head['strips'].shape
    centers, normals = head['centers'], head['normals']
    if 'registered' not in head:
        print('Registering strips...')
        head['registered'], head['shifts'] = register_strips(head['strips'])
    s_ext = (s_grid[0] - ds / 2, s_grid[-1] + ds / 2)
    n_ext = (n_grid[0] - ds / 2, n_grid[-1] + ds / 2)
    t_all = np.arange(start, stop) / fps

    if roi is None:
        L = s_grid[-1]
        roi = (0.45 * L, 0.65 * L, -8.0, 8.0)

    state = dict(
        k=int(np.clip(start if start_frame is None else start_frame, start, stop - 1)),
        roi=tuple(float(v) for v in roi), metric=metric, frame_mode='raw',
        strip_mode='raw', i=max(1, int(diff_i)), window_s=float(window_s),
        band=tuple(float(b) for b in band), thr=float(index_thr),
        show={'spline': True, 'strip outline': True, 'ROI outline': True,
              'follow ROI': False, 'register strips': bool(register),
              'kymo high-pass': True},
    )
    an = {}       # current analysis results
    drag = {}     # current mouse drag

    # pump labels: absolute frame indices on the video clock
    state.update(det_method=detector, det_thr=dict(DEFAULT_DET_THR),
                 min_ipi_ms=float(min_ipi_ms), tol_ms=float(tol_ms),
                 polarity=polarity, label_offset_s=float(label_offset_s),
                 labels=np.zeros(0, int), label_span=None,
                 fixed_span=label_span is not None)
    if det_thr is not None:
        state['det_thr'][detector] = float(det_thr)
    if labels_path is not None:
        t_lab = load_pump_labels(labels_path) + state['label_offset_s']
        fr = np.unique(np.round(t_lab * fps).astype(int))
        keep = (fr >= start) & (fr < stop)
        if (~keep).any():
            print(f'{(~keep).sum()} labels fall outside frames {start}-{stop - 1}; ignored')
        state['labels'] = fr[keep]
        print(f'Loaded {keep.sum()} pump labels from {labels_path}')
        if start_frame is None and keep.any():
            state['k'] = int(state['labels'][0])
    if label_span is not None:
        state['label_span'] = (int(round(label_span[0] * fps)), int(round(label_span[1] * fps)))

    # ---------------------------------------------------------------- frames
    h5f = h5py.File(h5_path, 'r')
    dset = h5f[key]
    img_cache = OrderedDict()

    def get_imgs(ks):
        ks = sorted({int(k) for k in ks})
        missing = [k for k in ks if k not in img_cache]
        if missing:  # one contiguous read covers all missing frames
            block = dset[missing[0]:missing[-1] + 1]
            for k in missing:
                img_cache[k] = block[k - missing[0]]
        out = []
        for k in ks:
            img_cache.move_to_end(k)
            out.append(img_cache[k])
        while len(img_cache) > max(cache_frames, 2 * state['i'] + 3):
            img_cache.popitem(last=False)
        return out

    def get_img(k):
        return get_imgs([k])[0]

    def frame_image(k):
        mode, i = state['frame_mode'], state['i']
        if mode == 'raw':
            return get_img(k)
        if mode == 'median':
            ks = range(max(0, k - i), min(len(splines) - 1, k + i) + 1)
            med = np.median(np.stack(get_imgs(ks)), axis=0)
            return get_img(k).astype(np.float32) - med
        a, b = min(len(splines) - 1, k + i), max(0, k - i)
        return get_img(a).astype(np.float32) - get_img(b).astype(np.float32)

    # ----------------------------------------------------------- analysis
    def S():
        return head['registered'] if state['show']['register strips'] else head['strips']

    def roi_slices():
        s0, s1, n0, n1 = state['roi']
        a = int(np.clip(np.floor((min(s0, s1) - s_grid[0]) / ds), 0, Ls - 1))
        b = int(np.clip(np.ceil((max(s0, s1) - s_grid[0]) / ds) + 1, a + 1, Ls))
        c = int(np.clip(np.floor((min(n0, n1) - n_grid[0]) / ds), 0, Wn - 1))
        d = int(np.clip(np.ceil((max(n0, n1) - n_grid[0]) / ds) + 1, c + 1, Wn))
        return slice(a, b), slice(c, d)

    def recompute():
        """Everything that depends on ROI / metric / registration / band."""
        sl = roi_slices()
        sig = roi_signal(S(), sl, state['metric'], fps)
        an.update(analyze_signal(sig, fps, state['band'], spec_seg_s))
        an['sig'] = sig
        an['t_spec'] = start / fps + an['t']
        kymo = _nanquiet(np.nanmean, S()[:, :, sl[1]], axis=2)
        if state['show']['kymo high-pass']:
            kf = np.where(np.isfinite(kymo), kymo, _nanquiet(np.nanmean, kymo, axis=0))
            kymo = kymo - uniform_filter1d(np.nan_to_num(kf), size=max(3, int(fps)),
                                           axis=0, mode='nearest')
        an['kymo'] = kymo
        idx_f = np.interp(t_all, an['t_spec'], an['index'])
        an['index_frame'] = idx_f
        an['fpeak_frame'] = np.interp(t_all, an['t_spec'], an['fpeak'])
        an['power_key'] = None
        an['ver'] = an.get('ver', 0) + 1
        draw_analysis()
        run_detection()

    # ---------------------------------------------------------------- layout
    fig = plt.figure(figsize=(17, 9.5), dpi=dpi, facecolor='white')
    fig.patch.set_alpha(1.0)
    gs = fig.add_gridspec(1, 3, left=0.165, right=0.955, top=0.955, bottom=0.2,
                          width_ratios=[1.0, 0.95, 1.15], wspace=0.24)
    col1 = gs[0, 1].subgridspec(2, 1, height_ratios=[0.55, 1.45], hspace=0.32)
    col2 = gs[0, 2].subgridspec(3, 1, height_ratios=[1, 1.1, 0.7], hspace=0.5)
    ax_img = fig.add_subplot(gs[0, 0])
    ax_strip = fig.add_subplot(col1[0])
    ax_kymo = fig.add_subplot(col1[1])
    ax_sig = fig.add_subplot(col2[0])
    ax_spec = fig.add_subplot(col2[1])
    ax_idx = fig.add_subplot(col2[2])  # x synced by hand: sharex is slow to draw
    for ax in fig.axes:
        ax.set_facecolor('white')

    def cbar_axis(ax, dummy=False):
        cax = make_axes_locatable(ax).append_axes('right', size='3%', pad=0.06)
        if dummy:
            cax.set_axis_off()
        return cax

    cax_strip, cax_kymo, cax_spec = cbar_axis(ax_strip), cbar_axis(ax_kymo), cbar_axis(ax_spec)
    cbar_axis(ax_sig, True)
    cbar_axis(ax_idx, True)

    # raw frame
    img0 = get_img(state['k'])
    H, W = np.shape(img0)[:2]
    full_view = ((-0.5, W - 0.5), (H - 0.5, -0.5))
    im_frame = ax_img.imshow(img0, cmap=_cmap('gray'), interpolation='nearest')
    spline_line, = ax_img.plot([], [], '-', color='lime', lw=1.0, alpha=0.8)
    head_pt, = ax_img.plot([], [], 'o', color='dodgerblue', mec='k', ms=5)
    outline_line, = ax_img.plot([], [], '-', color='cyan', lw=0.8, alpha=0.8)
    roi_line, = ax_img.plot([], [], '-', color='yellow', lw=1.4)
    zoom_box = Rectangle((0, 0), 0, 0, fill=False, ec='yellow', ls='--', lw=1, visible=False)
    ax_img.add_patch(zoom_box)
    ax_img.set_xlim(*full_view[0])
    ax_img.set_ylim(*full_view[1])
    ax_img.set_autoscale_on(False)
    ax_img.set_xticks([])
    ax_img.set_yticks([])

    # straightened strip
    im_strip = ax_strip.imshow(np.zeros((Wn, Ls)), cmap=_cmap('gray'), interpolation='nearest',
                               extent=(s_ext[0], s_ext[1], n_ext[1], n_ext[0]), aspect='equal')
    roi_patch = Rectangle((0, 0), 0, 0, fill=False, ec='yellow', lw=1.5)
    roi_drag = Rectangle((0, 0), 0, 0, fill=False, ec='yellow', ls='--', lw=1, visible=False)
    ax_strip.add_patch(roi_patch)
    ax_strip.add_patch(roi_drag)
    ax_strip.set_xlabel('s: px behind nose', fontsize=9)
    ax_strip.set_ylabel('n (px)', fontsize=9)
    fig.colorbar(im_strip, cax=cax_strip)

    # kymograph (whole recording; only the y-limits move per frame)
    im_kymo = ax_kymo.imshow(np.zeros((2, 2)), aspect='auto', interpolation='nearest',
                             extent=(s_ext[0], s_ext[1], t_all[-1], t_all[0]))
    kymo_roi_a = ax_kymo.axvline(0, color='yellow', lw=1)
    kymo_roi_b = ax_kymo.axvline(0, color='yellow', lw=1)
    kymo_cur = ax_kymo.axhline(t_all[0], color='cyan', lw=1, ls='--')
    ax_kymo.set_xlabel('s: px behind nose', fontsize=9)
    ax_kymo.set_ylabel('time (s)', fontsize=9)
    fig.colorbar(im_kymo, cax=cax_kymo)

    # signal (whole recording; only the x-limits move per frame)
    sig_aux, = ax_sig.plot(t_all, np.full(T, np.nan), '-', color='0.7', lw=0.8)
    sig_score, = ax_sig.plot(t_all, np.zeros(T), '-', color='k', lw=1.1)
    sig_thr = ax_sig.axhline(0, color='r', lw=0.8, ls='--')
    sig_cur = ax_sig.axvline(t_all[0], color='cyan', lw=1, ls='--')
    xt_sig = ax_sig.get_xaxis_transform()

    def event_marks(ax, y, marker, color, label=None, **kw):
        line, = ax.plot([], [], ls='none', marker=marker, color=color, ms=kw.pop('ms', 7),
                        transform=ax.get_xaxis_transform(), clip_on=True, label=label, **kw)
        return line

    m_lab_hit = event_marks(ax_sig, 0.94, 'v', 'tab:green', 'label: hit')
    m_lab_miss = event_marks(ax_sig, 0.94, 'v', 'red', 'label: missed')
    m_det_hit = event_marks(ax_sig, 0.85, 'v', 'tab:orange', 'detected')
    m_det_fp = event_marks(ax_sig, 0.85, 'x', 'k', 'false alarm', mew=1.5)
    ax_sig.set_xlabel('time (s)', fontsize=9)
    ax_sig.set_ylabel('robust z', fontsize=9)
    ax_sig.legend(handles=[m_lab_hit, m_lab_miss, m_det_hit, m_det_fp], loc='lower left',
                  fontsize=7, frameon=True, framealpha=0.8, ncol=4, handletextpad=0.2,
                  columnspacing=0.8, borderpad=0.3)
    ax_sig.grid(alpha=0.3)

    # spectrogram + index (whole recording)
    im_spec = ax_spec.imshow(np.zeros((2, 2)), aspect='auto', origin='lower',
                             interpolation='nearest', cmap=_cmap('viridis'))
    band_lo = ax_spec.axhline(0, color='w', lw=0.8, ls='--')
    band_hi = ax_spec.axhline(0, color='w', lw=0.8, ls='--')
    spec_cur = ax_spec.axvline(t_all[0], color='r', lw=1)
    ax_spec.set_ylabel('freq (Hz)', fontsize=9)
    fig.colorbar(im_spec, cax=cax_spec, label='log power')
    plt.setp(ax_spec.get_xticklabels(), visible=False)

    idx_line, = ax_idx.plot([], [], '-', color='k', lw=1)
    thr_line = ax_idx.axhline(state['thr'], color='r', lw=1, ls='--')
    chance_line = ax_idx.axhline(0, color='0.5', lw=0.8, ls=':')
    idx_cur = ax_idx.axvline(t_all[0], color='r', lw=1)
    idx_fill = [None]
    ax_idx.set_ylim(0, 1)
    ax_idx.set_xlabel('time (s)', fontsize=9)
    ax_idx.set_ylabel('index', fontsize=9)
    r_lab_hit = event_marks(ax_idx, 0.08, '|', 'tab:green', ms=6)
    r_lab_miss = event_marks(ax_idx, 0.08, '|', 'red', ms=6)
    r_det_hit = event_marks(ax_idx, 0.17, '|', 'tab:orange', ms=6)
    r_det_fp = event_marks(ax_idx, 0.17, '|', 'k', ms=6)
    span_patch = [None]

    def kymo_marks(x, marker, color):
        line, = ax_kymo.plot([], [], ls='none', marker=marker, color=color, ms=6,
                             transform=ax_kymo.get_yaxis_transform(), clip_on=True)
        return line, x

    k_lab_hit = kymo_marks(0.015, '>', 'tab:green')
    k_lab_miss = kymo_marks(0.015, '>', 'red')
    k_det_hit = kymo_marks(0.985, '<', 'tab:orange')
    k_det_fp = kymo_marks(0.985, '<', 'k')

    # ----------------------------------------------------------- drawing
    def set_time_range(a, b):
        ax_spec.set_xlim(a, b)
        ax_idx.set_xlim(a, b)

    def draw_analysis():
        """Redraw artists that change only when the analysis changes."""
        k = an['kymo']
        im_kymo.set_data(k)
        if state['show']['kymo high-pass']:
            v = float(_nanquiet(np.nanpercentile, np.abs(k[::max(1, T // 2000)]), 99)) or 1.0
            im_kymo.set_cmap(_cmap('RdBu_r'))
            im_kymo.set_clim(-v, v)
        else:
            lo, hi = _nanquiet(np.nanpercentile, k[::max(1, T // 2000)], [1, 99.5])
            im_kymo.set_cmap(_cmap('gray'))
            im_kymo.set_clim(lo, hi if hi > lo else lo + 1)
        sl = roi_slices()
        kymo_roi_a.set_xdata([s_grid[sl[0].start]] * 2)
        kymo_roi_b.set_xdata([s_grid[sl[0].stop - 1]] * 2)

        logS = np.log10(an['Sxx'] + 1e-12)
        dt = an['t'][1] - an['t'][0] if len(an['t']) > 1 else 1 / fps
        df = an['f'][1] - an['f'][0]
        im_spec.set_data(logS)
        im_spec.set_extent((an['t_spec'][0] - dt / 2, an['t_spec'][-1] + dt / 2,
                            an['f'][0] - df / 2, an['f'][-1] + df / 2))
        lo, hi = np.percentile(logS, [5, 99.5])
        im_spec.set_clim(lo, hi)
        ax_spec.set_ylim(an['f'][0], an['f'][-1])
        band_lo.set_ydata([an['band'][0]] * 2)
        band_hi.set_ydata([an['band'][1]] * 2)

        idx_line.set_data(an['t_spec'], an['index'])
        thr_line.set_ydata([state['thr']] * 2)
        chance_line.set_ydata([an['chance']] * 2)
        if idx_fill[0] is not None:
            idx_fill[0].remove()
        idx_fill[0] = ax_idx.fill_between(an['t_spec'], 0, 1, where=an['index'] > state['thr'],
                                          transform=ax_idx.get_xaxis_transform(),
                                          color='tab:orange', alpha=0.3, lw=0)
        pump = an['index_frame'] > state['thr']
        frac = 100 * pump.mean()
        fmed = np.median(an['fpeak_frame'][pump]) if pump.any() else np.nan
        ax_idx.set_title(f'pumping index  |  {frac:.0f}% of time above thr  |  '
                         f'median {fmed:.1f} Hz', fontsize=10)
        if not drag.get('time_zoomed'):
            set_time_range(t_all[0], t_all[-1])

    def current_span():
        lab = state['labels']
        if state['label_span'] is not None:
            return state['label_span']
        if len(lab) == 0:
            return None
        pad = int(round(0.5 * fps))
        return (int(lab[0]) - pad, int(lab[-1]) + pad)

    def run_detection():
        """Detect pumps in the current ROI signal and score them."""
        method, thr = state['det_method'], state['det_thr'][state['det_method']]
        kw = dict(method=method, thr=thr, min_ipi_s=state['min_ipi_ms'] / 1000,
                  band=an['band'])
        lab, span = state['labels'], current_span()
        tol = max(0, int(round(state['tol_ms'] / 1000 * fps)))
        pol = state['polarity']
        if pol == 'auto':
            if len(lab) and span is not None:
                res = {sgn: detect_pumps(an['sig'], fps, polarity=sgn, **kw) for sgn in (1, -1)}
                f1 = {sgn: evaluate_pumps(r['events'] + start, lab, tol, span)['F1']
                      for sgn, r in res.items()}
                sgn = max((1, -1), key=lambda v: np.nan_to_num(f1[v], nan=-1))
                det = res[sgn]
            else:
                z = robust_z(an['sig'], fps)
                sgn = 1 if _nanquiet(np.nanmean, z ** 3) >= 0 else -1
                det = detect_pumps(an['sig'], fps, polarity=sgn, **kw)
        else:
            sgn = int(pol)
            det = detect_pumps(an['sig'], fps, polarity=sgn, **kw)
        det['events_abs'] = det['events'] + start
        det['polarity'] = sgn
        det['eval'] = None
        if len(lab) and span is not None:
            det['eval'] = evaluate_pumps(det['events_abs'], lab, tol, span)
            det['best'] = best_label_shift(det['events_abs'], lab, tol, span,
                                           int(round(1.0 * fps)))
        an['det'] = det
        an['det_set'] = set(det['events_abs'].tolist())
        an['lab_set'] = set(int(v) for v in lab)
        an['ver'] = an.get('ver', 0) + 1
        draw_events()

    def draw_events():
        det, lab = an['det'], state['labels']
        ev = det['eval']
        sig_score.set_ydata(det['score'])
        sig_aux.set_ydata(det['aux'])
        sig_thr.set_ydata([state['det_thr'][state['det_method']]] * 2)

        t_det, t_lab = det['events_abs'] / fps, lab / fps
        if ev is not None:
            hit_d, fp_d = ev['det_status'] != 0, ev['det_status'] == 0
            hit_l, miss_l = ev['lab_hit'], ~ev['lab_hit']
        else:
            hit_d, fp_d = np.ones(len(t_det), bool), np.zeros(len(t_det), bool)
            hit_l, miss_l = np.ones(len(t_lab), bool), np.zeros(len(t_lab), bool)
        groups = (((m_lab_hit, r_lab_hit, k_lab_hit), t_lab, hit_l, 0.94, 0.08),
                  ((m_lab_miss, r_lab_miss, k_lab_miss), t_lab, miss_l, 0.94, 0.08),
                  ((m_det_hit, r_det_hit, k_det_hit), t_det, hit_d, 0.85, 0.17),
                  ((m_det_fp, r_det_fp, k_det_fp), t_det, fp_d, 0.85, 0.17))
        for (m_, r_, (k_, kx)), tt, sel, y_sig, y_idx in groups:
            x = tt[sel]
            m_.set_data(x, np.full(len(x), y_sig))
            r_.set_data(x, np.full(len(x), y_idx))
            k_.set_data(np.full(len(x), kx), x)

        if span_patch[0] is not None:
            span_patch[0].remove()
            span_patch[0] = None
        span = current_span()
        if span is not None:
            span_patch[0] = ax_idx.axvspan(span[0] / fps, span[1] / fps, ymin=0, ymax=0.25,
                                           color='tab:green', alpha=0.12, lw=0)

        pol = '+' if det['polarity'] > 0 else '\u2212'
        auto = ' (auto)' if state['polarity'] == 'auto' else ''
        metric = [l for l, m in METRICS.items() if m == state['metric']][0]
        line1 = (f'{state["det_method"]} on {metric}  |  thr {state["det_thr"][state["det_method"]]:g}'
                 f'  |  polarity {pol}{auto}')
        n_det = len(t_det)
        if ev is None:
            dur = (stop - start) / fps
            line2 = f'{n_det} pumps detected ({60 * n_det / dur:.0f}/min)  |  no labels yet: P marks a pump'
        else:
            sh, f1b = det['best']
            line2 = (f'{len(lab)} labels  |  P {ev["P"]:.2f}  R {ev["R"]:.2f}  F1 {ev["F1"]:.2f}'
                     f' (\u00b1{state["tol_ms"]:.0f} ms)  |  lag {1000 * ev["lag"] / fps:+.0f} ms'
                     f'  |  best label shift {1000 * sh / fps:+.0f} ms \u2192 F1 {f1b:.2f}')
        ax_sig.set_title(line1 + '\n' + line2, fontsize=8.5)

    def roi_polygon_xy(i):
        """ROI outline in image (x, y), mapped through registration."""
        s0, s1, n0, n1 = state['roi']
        d_s, d_n = (head['shifts'][i] * ds if state['show']['register strips'] else (0, 0))
        ss = np.linspace(min(s0, s1), max(s0, s1), 20) + d_s
        idx = np.clip(np.round((ss - s_grid[0]) / ds).astype(int), 0, Ls - 1)
        c, nr = centers[i, idx], normals[i, idx]
        lo_n, hi_n = min(n0, n1) + d_n, max(n0, n1) + d_n
        poly = np.r_[c + lo_n * nr, (c + hi_n * nr)[::-1], (c + lo_n * nr)[:1]]
        mid = centers[i, idx[len(idx) // 2]] + 0.5 * (lo_n + hi_n) * normals[i, idx[len(idx) // 2]]
        return poly, mid

    def update_frame_panel(k, i):
        img = frame_image(k)
        sub = np.asarray(img)[::4, ::4]
        im_frame.set_data(img)
        if state['frame_mode'] == 'raw':
            lo, hi = np.percentile(sub, [0.5, 99.8])
            im_frame.set_cmap(_cmap('gray'))
            im_frame.set_clim(lo, hi if hi > lo else lo + 1)
        else:
            v = float(np.percentile(np.abs(sub), 99.5)) or 1.0
            im_frame.set_cmap(_cmap('RdBu_r'))
            im_frame.set_clim(-v, v)
        label = {'raw': 'raw', 'median': f'frame \u2212 median(k\u00b1{state["i"]})',
                 'diff': f'(k+{state["i"]}) \u2212 (k\u2212{state["i"]})'}[state['frame_mode']]
        tags = ''
        if k in an.get('lab_set', ()):
            tags += '   \u25bc LABEL'
        if k in an.get('det_set', ()):
            tags += '   \u25bc DETECTED'
        ax_img.set_title(f'frame {k}  |  {k / fps:.2f} s  |  {label}{tags}', fontsize=10)

        spl, show = splines[k], state['show']
        have = spl is not None and np.isfinite(centers[i]).all()
        if spl is not None and show['spline']:
            spline_line.set_data(spl[:, 1], spl[:, 0])
            head_pt.set_data([spl[0, 1]], [spl[0, 0]])
        else:
            spline_line.set_data([], [])
            head_pt.set_data([], [])
        if have and show['strip outline']:
            c, nr = centers[i], normals[i]
            hw = n_grid[-1]
            poly = np.r_[c + hw * nr, (c - hw * nr)[::-1], (c + hw * nr)[:1]]
            outline_line.set_data(poly[:, 1], poly[:, 0])
        else:
            outline_line.set_data([], [])
        if have:
            poly, mid = roi_polygon_xy(i)
            if show['ROI outline']:
                roi_line.set_data(poly[:, 1], poly[:, 0])
            else:
                roi_line.set_data([], [])
            (x0, x1), (y0, y1) = ax_img.get_xlim(), ax_img.get_ylim()
            if show['follow ROI'] and (x1 - x0) < 0.95 * W:
                hx, hy = (x1 - x0) / 2, (y0 - y1) / 2
                ax_img.set_xlim(mid[1] - hx, mid[1] + hx)
                ax_img.set_ylim(mid[0] + hy, mid[0] - hy)
        else:
            roi_line.set_data([], [])

    def update_strip_panel(k, i):
        mode, X = state['strip_mode'], S()
        reg = state['show']['register strips']
        ckey = (mode, state['i'] if mode == 'median' else None, reg,
                an['chance'] if mode == 'power' else None)
        if mode == 'raw':
            im = X[i]
            title = 'straightened head'
        elif mode == 'median':
            ii = state['i']
            a, b = max(0, i - ii), min(T, i + ii + 1)
            im = X[i] - _nanquiet(np.nanmedian, X[a:b], axis=0)
            title = f'strip \u2212 median(k\u00b1{ii})'
        else:
            half = int(round(state['window_s'] * fps / 2))
            a, b = max(0, i - half), min(T, i + half + 1)
            key_ = (a, b, state['band'], state['show']['register strips'])
            if an.get('power_key') != key_:
                an['power_map'], an['power_abs'] = band_power_map(X[a:b], fps, an['band'])
                an['power_key'] = key_
            im = an['power_map']
            title = f'band-power fraction, {(b - a) / fps:.0f} s window'
        changed = an.get('strip_ckey') != ckey
        if changed:  # colour scale fixed per mode (computed once) -> valid colorbar
            an['strip_ckey'] = ckey
            if mode == 'raw':
                lo, hi = _nanquiet(np.nanpercentile, X[::max(1, T // 500)], [1, 99.5])
                im_strip.set_cmap(_cmap('gray'))
                im_strip.set_clim(lo, hi if hi > lo else lo + 1)
            elif mode == 'median':
                ii, vals = state['i'], []
                for j in np.linspace(0, T - 1, min(T, 40)).astype(int):
                    a, b = max(0, j - ii), min(T, j + ii + 1)
                    vals.append(np.abs(X[j] - _nanquiet(np.nanmedian, X[a:b], axis=0)).ravel())
                v = float(_nanquiet(np.nanpercentile, np.concatenate(vals), 99.5)) or 1.0
                im_strip.set_cmap(_cmap('RdBu_r'))
                im_strip.set_clim(-v, v)
            else:
                im_strip.set_cmap(_cmap('viridis'))
                im_strip.set_clim(an['chance'], 1.0)
        im_strip.set_data(np.asarray(im).T)
        sl = roi_slices()
        s_a, s_b = s_grid[sl[0].start] - ds / 2, s_grid[sl[0].stop - 1] + ds / 2
        n_a, n_b = n_grid[sl[1].start] - ds / 2, n_grid[sl[1].stop - 1] + ds / 2
        roi_patch.set_bounds(s_a, n_a, s_b - s_a, n_b - n_a)
        new_title = f'{title}{"  (registered)" if reg else ""}  \u00b7  drag/click = ROI'
        if ax_strip.get_title() != new_title:
            ax_strip.set_title(new_title, fontsize=10)
            changed = True
        return changed

    page = {'t0': None, 'win': None, 'ver': None}

    def update_time_panels(k, i):
        """Move cursors; re-page the signal/kymograph window only when the
        cursor nears its edge (that needs a full redraw, so it's rare)."""
        t, win = k / fps, state['window_s']
        t0 = page['t0']
        full = (t0 is None or page['win'] != win or page['ver'] != an.get('ver')
                or not (t0 + 0.1 * win <= t <= t0 + 0.9 * win))
        if full:
            t0 = page['t0'] = t - win / 2
            page['win'], page['ver'] = win, an.get('ver')
            ax_sig.set_xlim(t0, t0 + win)
            a, b = max(0, int(t0 * fps) - start), min(T, int((t0 + win) * fps) - start + 1)
            d = an['det']
            yy = np.r_[d['score'][a:b], d['aux'][a:b], state['det_thr'][state['det_method']]]
            yy = yy[np.isfinite(yy)]
            if yy.size:
                lo_, hi_ = np.percentile(yy, [0.5, 99.5])
                hi_ = max(hi_, state['det_thr'][state['det_method']])
                pad = 0.1 * (hi_ - lo_ or 1.0)
                ax_sig.set_ylim(lo_ - pad, hi_ + 3 * pad)  # headroom for the event markers
            ax_kymo.set_ylim(t0 + win, t0)
            ax_kymo.set_title('kymograph (ROI n-band)' +
                              ('  high-passed' if state['show']['kymo high-pass'] else ''),
                              fontsize=10)
        for line in (sig_cur, spec_cur, idx_cur):
            line.set_xdata([t, t])
        kymo_cur.set_ydata([t, t])
        ax_spec.set_title(f'spectrogram  |  now: index {an["index_frame"][i]:.2f}, '
                          f'peak {an["fpeak_frame"][i]:.1f} Hz', fontsize=10)
        return full

    # Per-frame content is 'animated': it is left out of normal draws and
    # painted on top of a cached background, so stepping frames does not
    # redraw axes, ticks or widgets. Everything else triggers a full draw.
    animated = [im_frame, spline_line, head_pt, outline_line, roi_line, zoom_box,
                ax_img.title, im_strip, roi_patch, roi_drag, kymo_cur, sig_cur,
                spec_cur, idx_cur, ax_spec.title]
    # ipympl/webagg report supports_blit=False but implement blit() by sending
    # the current buffer, which is all we need.
    use_blit = all(hasattr(fig.canvas, m) for m in ('copy_from_bbox', 'restore_region', 'blit'))
    if use_blit:
        for a in animated:
            a.set_animated(True)
    blit_bg = {'img': None, 'stale': True}

    def draw_animated():
        for a in animated:
            fig.draw_artist(a)

    def on_draw(event):
        if use_blit and not fig.canvas.is_saving():
            blit_bg['img'] = fig.canvas.copy_from_bbox(fig.bbox)
            blit_bg['stale'] = False
            draw_animated()

    def refresh(full=False):
        if full or not use_blit or blit_bg['stale'] or blit_bg['img'] is None:
            blit_bg['stale'] = use_blit  # until the full draw has happened
            fig.canvas.draw_idle()
            return
        fig.canvas.restore_region(blit_bg['img'])
        draw_animated()
        fig.canvas.blit(fig.bbox)

    def render(full=False):
        k = state['k']
        i = k - start
        update_frame_panel(k, i)
        full |= update_strip_panel(k, i)
        full |= update_time_panels(k, i)
        refresh(full)

    # ------------------------------------------------------- control panel
    x0, w = 0.006, 0.125

    def header(y, text):
        fig.text(x0 + 0.003, y, text, fontsize=10, weight='bold')

    def radio(y, h, options, current):
        r = RadioButtons(fig.add_axes([x0, y, w, h]), list(options),
                         active=list(options.values()).index(current))
        for t_ in r.labels:
            t_.set_fontsize(9)
        return r

    def textbox(y, label, value):
        return TextBox(fig.add_axes([x0 + 0.072, y, 0.048, 0.028]), label + ' ',
                       initial=f'{value:g}')

    header(0.962, 'Frame display')
    radio_frame = radio(0.865, 0.093, FRAME_MODES, state['frame_mode'])
    header(0.845, 'Strip display')
    radio_strip = radio(0.748, 0.093, STRIP_MODES, state['strip_mode'])
    txt_i = textbox(0.712, 'i (frames)', state['i'])
    header(0.688, 'Pumping signal')
    radio_metric = radio(0.591, 0.093, METRICS, state['metric'])

    header(0.568, 'ROI  (yellow box, px)')

    def roi_box(x, y, label, value):
        return TextBox(fig.add_axes([x, y, 0.036, 0.028]), label, initial=f'{value:.0f}')

    r0 = state['roi']
    fig.text(x0 + 0.003, 0.538, 'along s', fontsize=9)
    txt_s0 = roi_box(x0 + 0.050, 0.532, '', r0[0])
    txt_s1 = roi_box(x0 + 0.090, 0.532, 'to ', r0[1])
    fig.text(x0 + 0.003, 0.503, 'across n', fontsize=9)
    txt_n0 = roi_box(x0 + 0.050, 0.497, '', r0[2])
    txt_n1 = roi_box(x0 + 0.090, 0.497, 'to ', r0[3])
    roi_boxes = (txt_s0, txt_s1, txt_n0, txt_n1)

    header(0.468, 'Options')
    check_labels = list(state['show'])
    checks = CheckButtons(fig.add_axes([x0, 0.312, w, 0.152]), check_labels,
                          [state['show'][l] for l in check_labels])
    for t_ in checks.labels:
        t_.set_fontsize(9)
    txt_win = textbox(0.276, 'window (s)', state['window_s'])
    txt_lo = textbox(0.244, 'band lo (Hz)', state['band'][0])
    txt_hi = textbox(0.212, 'band hi (Hz)', state['band'][1])
    txt_thr = textbox(0.180, 'index thr', state['thr'])
    fig.text(x0 + 0.003, 0.165,
             'ROI: type s/n, drag or click\n'
             '  head strip, or Auto ROI (A)\n'
             'Frame: scroll zoom, drag box,\n'
             '  right-drag pan, V reset\n'
             'Pumps: P mark/unmark frame,\n'
             '  right-click signal = same\n'
             '  N/B next/prev label\n'
             '  E/shift+E next/prev error\n'
             'Keys: \u2190\u2192 \u00b11  \u2191\u2193 \u00b110\n'
             'Click any time plot = jump',
             fontsize=7.5, color='0.3', va='top', family='monospace')

    ax_slider = fig.add_axes([0.165, 0.118, 0.75, 0.022])
    slider = Slider(ax_slider, 'frame', start, stop - 1, valinit=state['k'],
                    valstep=1, valfmt='%d')
    slider.drawon = False  # we redraw it ourselves (blitted) on every frame
    for a_ in (getattr(slider, 'poly', None), getattr(slider, '_handle', None), slider.valtext):
        if a_ is not None and use_blit:
            a_.set_animated(True)
            animated.append(a_)

    def button(x, wd, label, y=0.064):
        return Button(fig.add_axes([x, y, wd, 0.036]), label)

    btn_m10, btn_m1 = button(0.165, 0.045, '\u221210'), button(0.215, 0.045, '\u22121')
    btn_p1, btn_p10 = button(0.265, 0.045, '+1'), button(0.315, 0.045, '+10')
    btn_auto = button(0.40, 0.08, 'Auto ROI')
    btn_view = button(0.49, 0.08, 'Reset view')
    btn_save = button(0.58, 0.08, 'Save frame')
    btn_export = button(0.67, 0.09, 'Export signals')
    btn_fit = button(0.775, 0.07, 'Fit thr')
    # pump detection row
    y2 = 0.014

    def small_box(x, label, value, wd=0.04):
        b = TextBox(fig.add_axes([x, y2, wd, 0.034]), label + ' ', initial=f'{value:g}')
        b.label.set_fontsize(9)
        return b

    btn_method = button(0.165, 0.1, f'detector: {state["det_method"]}', y=y2)
    btn_pol = button(0.27, 0.09, f'polarity: {state["polarity"]}', y=y2)
    txt_dthr = small_box(0.40, 'thr (z)', state['det_thr'][state['det_method']])
    txt_ipi = small_box(0.515, 'min IPI (ms)', state['min_ipi_ms'])
    txt_tol = small_box(0.61, 'tol (ms)', state['tol_ms'])
    txt_loff = small_box(0.735, 'label offset (s)', state['label_offset_s'], wd=0.05)
    btn_savelab = button(0.80, 0.085, 'Save labels', y=y2)
    btn_jump = button(0.89, 0.065, 'Next error', y=y2)
    text_boxes = (txt_i, txt_win, txt_lo, txt_hi, txt_thr, *roi_boxes,
                  txt_dthr, txt_ipi, txt_tol, txt_loff)

    # ----------------------------------------------------------- frame nav
    timer = None
    try:
        if throttle_ms <= 0:
            raise RuntimeError('throttling disabled')
        timer = fig.canvas.new_timer(interval=throttle_ms)
        if type(timer) is TimerBase:  # non-interactive backend: no timers
            timer = None
        else:
            timer.single_shot = True
    except Exception:
        timer = None
    pending = {'running': False}

    def flush():
        pending['running'] = False
        render()

    if timer is not None:
        timer.add_callback(flush)

    def on_slider(val):
        state['k'] = int(val)
        if timer is None:
            render()
        elif not pending['running']:  # throttle: at most one render per tick
            pending['running'] = True
            timer.start()

    def set_frame(k):
        k = int(np.clip(k, start, stop - 1))
        if k != int(slider.val):
            slider.set_val(k)
        else:
            state['k'] = k
            render()

    # ------------------------------------------------------------ actions
    def reset_view(event=None):
        ax_img.set_xlim(*full_view[0])
        ax_img.set_ylim(*full_view[1])
        refresh()

    def set_roi(s0, s1, n0, n1):
        s0, s1 = sorted((s0, s1))
        n0, n1 = sorted((n0, n1))
        state['roi'] = (s0, max(s1, s0 + ds), n0, max(n1, n0 + ds))
        for box, v in zip(roi_boxes, state['roi']):  # keep the boxes in sync
            box.eventson = False
            box.set_val(f'{v:.0f}')
            box.eventson = True
        recompute()
        render(full=True)

    def auto_roi(event=None):
        i = state['k'] - start
        half = int(round(state['window_s'] * fps / 2))
        a, b = max(0, i - half), min(T, i + half + 1)
        frac, bpow = band_power_map(S()[a:b], fps, an['band'])
        score = gaussian_filter(np.nan_to_num(frac), 2)
        strong = gaussian_filter(np.nan_to_num(bpow), 2)
        score[strong < np.percentile(strong, 75)] = 0
        score[s_grid < 0] = 0
        si, ni = np.unravel_index(np.argmax(score), score.shape)
        s0, s1, n0, n1 = state['roi']
        hs, hn = (s1 - s0) / 2, (n1 - n0) / 2
        print(f'Auto ROI: s={s_grid[si]:.0f} px, n={n_grid[ni]:.0f} px '
              f'(band-power fraction {frac[si, ni]:.2f})')
        set_roi(s_grid[si] - hs, s_grid[si] + hs, n_grid[ni] - hn, n_grid[ni] + hn)

    def save_frame(event=None):
        k = state['k']
        path = os.path.join(output_dir, f'{k}.png')
        plt.imsave(path, get_img(k), cmap='gray')
        plt.imsave(os.path.join(output_dir, f'{k}_strip.png'), S()[k - start].T, cmap='gray')
        print(f'Saved frame {k} and its strip to {output_dir}')

    def export(event=None):
        frames = np.arange(start, stop)
        pump = an['index_frame'] > state['thr']
        base = os.path.join(output_dir, 'pumping_signals')
        np.savez(base + '.npz', frames=frames, time_s=t_all, signal=an['sig'],
                 highpassed=an['hp'], bandpassed=an['bp'],
                 index=an['index_frame'], peak_hz=an['fpeak_frame'], pumping=pump,
                 spec_t=an['t_spec'], spec_f=an['f'], spec=an['Sxx'],
                 roi=np.array(state['roi']), band=np.array(an['band']),
                 metric=state['metric'], threshold=state['thr'],
                 registered=state['show']['register strips'])
        np.savetxt(base + '.csv',
                   np.c_[frames, t_all, an['sig'], an['bp'], an['index_frame'],
                         an['fpeak_frame'], pump],
                   delimiter=',', fmt=['%d', '%.4f', '%.6g', '%.6g', '%.4f', '%.3f', '%d'],
                   header='frame,time_s,signal,bandpassed,index,peak_hz,pumping',
                   comments='')
        det = an['det']
        np.savez(base + '_pumps.npz', detected_frames=det['events_abs'],
                 detected_time_s=det['events_abs'] / fps, label_frames=state['labels'],
                 detector=state['det_method'], threshold=state['det_thr'][state['det_method']],
                 polarity=det['polarity'], min_ipi_ms=state['min_ipi_ms'],
                 label_offset_s=state['label_offset_s'], score=det['score'])
        det_dir = os.path.dirname(os.path.abspath(labels_path)) if labels_path else output_dir
        det_path = os.path.join(det_dir, 'pumps_detected.csv')
        save_pump_labels(det_path, det['events_abs'] / fps - state['label_offset_s'])
        print(f'Exported {base}.npz, {base}.csv, {base}_pumps.npz')
        print(f'Saved {len(det["events_abs"])} detected pumps to {det_path}')

    # -------------------------------------------------------------- widgets
    def numeric_box(box, apply, cast=float, minimum=None):
        def handler(text):
            try:
                v = cast(float(text))
                if minimum is not None:
                    v = max(minimum, v)
            except ValueError:
                return
            apply(v)
        box.on_submit(handler)

    def set_i(v):
        state['i'] = v
        render()

    def set_window(v):
        state['window_s'] = v
        an['power_key'] = None
        render(full=True)

    def set_band(lo=None, hi=None):
        b = list(state['band'])
        if lo is not None:
            b[0] = lo
        if hi is not None:
            b[1] = hi
        state['band'] = tuple(b)
        recompute()
        render(full=True)

    def set_thr(v):
        state['thr'] = v
        draw_analysis()
        render(full=True)

    numeric_box(txt_i, set_i, int, 1)
    numeric_box(txt_win, set_window, float, 1.0 / fps * 16)
    numeric_box(txt_lo, lambda v: set_band(lo=v), float, 0.05)
    numeric_box(txt_hi, lambda v: set_band(hi=v), float, 0.1)
    numeric_box(txt_thr, set_thr, float, 0.0)

    def set_roi_part(j, v):
        r = list(state['roi'])
        r[j] = v
        set_roi(*r)

    for j, box in enumerate(roi_boxes):
        numeric_box(box, lambda v, j=j: set_roi_part(j, v))

    # ---- pump controls
    def redetect():
        run_detection()
        render(full=True)

    def cycle_method(event=None):
        i_ = DETECTORS.index(state['det_method'])
        state['det_method'] = DETECTORS[(i_ + 1) % len(DETECTORS)]
        btn_method.label.set_text(f'detector: {state["det_method"]}')
        txt_dthr.eventson = False
        txt_dthr.set_val(f'{state["det_thr"][state["det_method"]]:g}')
        txt_dthr.eventson = True
        redetect()

    def cycle_polarity(event=None):
        order = ['auto', 1, -1]
        state['polarity'] = order[(order.index(state['polarity']) + 1) % 3]
        btn_pol.label.set_text(f'polarity: {state["polarity"]}')
        redetect()

    def set_det_thr(v):
        state['det_thr'][state['det_method']] = v
        redetect()

    def set_ipi(v):
        state['min_ipi_ms'] = v
        redetect()

    def set_tol(v):
        state['tol_ms'] = v
        redetect()

    def set_label_offset(v):
        shift = int(round((v - state['label_offset_s']) * fps))
        state['label_offset_s'] = v
        lab = state['labels'] + shift
        state['labels'] = lab[(lab >= start) & (lab < stop)]
        if state['fixed_span'] and state['label_span'] is not None:
            a, b = state['label_span']
            state['label_span'] = (a + shift, b + shift)
        redetect()

    def toggle_label(k):
        k = int(np.clip(k, start, stop - 1))
        lab = state['labels']
        near = np.flatnonzero(np.abs(lab - k) <= 1)
        if near.size:
            state['labels'] = np.delete(lab, near[np.argmin(np.abs(lab[near] - k))])
            print(f'removed pump label at frame {k}')
        else:
            state['labels'] = np.sort(np.r_[lab, k]).astype(int)
            print(f'added pump label at frame {k}')
        redetect()

    def fit_thr(event=None):
        lab, span = state['labels'], current_span()
        if len(lab) < 5 or span is None:
            print('Fit thr needs at least 5 labels')
            return
        tol = max(0, int(round(state['tol_ms'] / 1000 * fps)))
        thr, f1 = fit_threshold(an['sig'], fps, lab - start, tol,
                                (span[0] - start, span[1] - start), state['det_method'],
                                an['det']['polarity'], state['min_ipi_ms'] / 1000, an['band'])
        if thr is None:
            print('Fit thr: no threshold gave any hits')
            return
        print(f'Fit thr: {state["det_method"]} thr {thr:g} gives F1 {f1:.2f} on the labels')
        state['det_thr'][state['det_method']] = thr
        txt_dthr.eventson = False
        txt_dthr.set_val(f'{thr:g}')
        txt_dthr.eventson = True
        redetect()

    def save_labels(event=None):
        path = os.path.join(output_dir, 'pumps_labels.csv')
        save_pump_labels(path, state['labels'] / fps - state['label_offset_s'])
        print(f'Saved {len(state["labels"])} labels to {path}')

    def jump_label(direction):
        lab, k = state['labels'], state['k']
        nxt = lab[lab > k] if direction > 0 else lab[lab < k][::-1]
        if nxt.size:
            set_frame(int(nxt[0]))

    def jump_error(direction=1):
        ev = an['det'].get('eval')
        if ev is None:
            return
        errs = np.r_[state['labels'][~ev['lab_hit']],
                     an['det']['events_abs'][ev['det_status'] == 0]]
        errs = np.sort(errs)
        k = state['k']
        nxt = errs[errs > k] if direction > 0 else errs[errs < k][::-1]
        if nxt.size:
            set_frame(int(nxt[0]))

    btn_method.on_clicked(cycle_method)
    btn_pol.on_clicked(cycle_polarity)
    btn_savelab.on_clicked(save_labels)
    btn_fit.on_clicked(fit_thr)
    btn_jump.on_clicked(lambda e: jump_error(1))
    numeric_box(txt_dthr, set_det_thr, float, 0.0)
    numeric_box(txt_ipi, set_ipi, float, 1000.0 / fps)
    numeric_box(txt_tol, set_tol, float, 0.0)
    numeric_box(txt_loff, set_label_offset, float)

    def on_radio_frame(label):
        state['frame_mode'] = FRAME_MODES[label]
        render()

    def on_radio_strip(label):
        state['strip_mode'] = STRIP_MODES[label]
        render()

    def on_radio_metric(label):
        state['metric'] = METRICS[label]
        recompute()
        render(full=True)

    def on_check(label):
        state['show'][label] = not state['show'][label]
        heavy = label in ('register strips', 'kymo high-pass')
        if heavy:
            recompute()
        render(full=heavy)

    radio_frame.on_clicked(on_radio_frame)
    radio_strip.on_clicked(on_radio_strip)
    radio_metric.on_clicked(on_radio_metric)
    checks.on_clicked(on_check)
    slider.on_changed(on_slider)
    btn_m10.on_clicked(lambda e: set_frame(state['k'] - 10))
    btn_m1.on_clicked(lambda e: set_frame(state['k'] - 1))
    btn_p1.on_clicked(lambda e: set_frame(state['k'] + 1))
    btn_p10.on_clicked(lambda e: set_frame(state['k'] + 10))
    btn_auto.on_clicked(auto_roi)
    btn_view.on_clicked(reset_view)
    btn_save.on_clicked(save_frame)
    btn_export.on_clicked(export)

    # ---------------------------------------------------------- mouse/keys
    time_axes = (ax_sig, ax_spec, ax_idx)

    def toolbar_active():
        tb = fig.canvas.toolbar
        return tb is not None and bool(getattr(tb, 'mode', ''))

    def on_press(event):
        ax = event.inaxes
        if ax is None or toolbar_active() or event.xdata is None:
            return
        if ax is ax_img:
            if event.dblclick:
                reset_view()
            elif event.button == 1:
                drag.update(mode='zoom', x=event.x, y=event.y,
                            p0=(event.xdata, event.ydata), p1=(event.xdata, event.ydata))
            elif event.button in (2, 3):
                drag.update(mode='pan', x=event.x, y=event.y,
                            lims=(ax_img.get_xlim(), ax_img.get_ylim()))
        elif ax is ax_strip and event.button == 1:
            drag.update(mode='roi', x=event.x, y=event.y,
                        p0=(event.xdata, event.ydata), p1=(event.xdata, event.ydata))
        elif ax is ax_sig and event.button == 3:
            toggle_label(round(event.xdata * fps))
        elif ax in time_axes and event.button == 1:
            if event.dblclick and ax in (ax_spec, ax_idx):
                drag['time_zoomed'] = False
                set_time_range(t_all[0], t_all[-1])
                refresh(full=True)
            else:
                set_frame(round(event.xdata * fps))
        elif ax is ax_kymo and event.button == 1:
            set_frame(round(event.ydata * fps))

    def on_motion(event):
        mode = drag.get('mode')
        if mode is None:
            return
        if mode == 'pan':
            (x0_, x1_), (y0_, y1_) = drag['lims']
            dx = (event.x - drag['x']) * (x1_ - x0_) / ax_img.bbox.width
            dy = (event.y - drag['y']) * (y1_ - y0_) / ax_img.bbox.height
            ax_img.set_xlim(x0_ - dx, x1_ - dx)
            ax_img.set_ylim(y0_ - dy, y1_ - dy)
            refresh()
            return
        ax, box = (ax_img, zoom_box) if mode == 'zoom' else (ax_strip, roi_drag)
        if event.inaxes is ax and event.xdata is not None:
            drag['p1'] = (event.xdata, event.ydata)
            (a, b), (c, d) = drag['p0'], drag['p1']
            box.set_bounds(min(a, c), min(b, d), abs(c - a), abs(d - b))
            box.set_visible(True)
            refresh()

    def on_release(event):
        mode = drag.pop('mode', None)
        if mode is None:
            return
        moved = np.hypot(event.x - drag['x'], event.y - drag['y']) > 5
        zoom_box.set_visible(False)
        roi_drag.set_visible(False)
        if mode == 'zoom':
            if moved:
                (a, b), (c, d) = drag['p0'], drag['p1']
                if abs(c - a) > 2 and abs(d - b) > 2:
                    ax_img.set_xlim(min(a, c), max(a, c))
                    ax_img.set_ylim(max(b, d), min(b, d))
            refresh()
        elif mode == 'roi':
            (a, b), (c, d) = drag['p0'], drag['p1']
            if moved:
                set_roi(a, c, b, d)
            else:
                s0, s1, n0, n1 = state['roi']
                hs, hn = (s1 - s0) / 2, (n1 - n0) / 2
                set_roi(a - hs, a + hs, b - hn, b + hn)

    def on_scroll(event):
        ax = event.inaxes
        if ax is None or event.xdata is None:
            return
        f = 1 / 1.25 if event.button == 'up' else 1.25
        if ax is ax_img:
            cx, cy = event.xdata, event.ydata
            (x0_, x1_), (y0_, y1_) = ax_img.get_xlim(), ax_img.get_ylim()
            ax_img.set_xlim(cx + (x0_ - cx) * f, cx + (x1_ - cx) * f)
            ax_img.set_ylim(cy + (y0_ - cy) * f, cy + (y1_ - cy) * f)
            refresh()
        elif ax in (ax_spec, ax_idx):
            cx = event.xdata
            x0_, x1_ = ax_spec.get_xlim()
            set_time_range(max(t_all[0], cx + (x0_ - cx) * f),
                           min(t_all[-1], cx + (x1_ - cx) * f))
            drag['time_zoomed'] = True
            refresh(full=True)

    def on_key(event):
        if any(b.capturekeystrokes for b in text_boxes):
            return
        win = max(1, int(state['window_s'] * fps))
        steps = {'left': -1, 'right': 1, 'shift+left': -10, 'shift+right': 10,
                 'down': -10, 'up': 10, 'pagedown': win, 'pageup': -win}
        if event.key in steps:
            set_frame(state['k'] + steps[event.key])
        elif event.key in ('v', 'V'):
            reset_view()
        elif event.key in ('a', 'A'):
            auto_roi()
        elif event.key in ('p', 'P'):
            toggle_label(state['k'])
        elif event.key in ('n', 'N'):
            jump_label(1)
        elif event.key in ('b', 'B'):
            jump_label(-1)
        elif event.key == 'e':
            jump_error(1)
        elif event.key in ('E', 'shift+e', 'shift+E'):
            jump_error(-1)

    mgr = fig.canvas.manager
    if mgr is not None and getattr(mgr, 'key_press_handler_id', None) is not None:
        fig.canvas.mpl_disconnect(mgr.key_press_handler_id)
    for attr, val in (('capture_scroll', True), ('toolbar_visible', False),
                      ('header_visible', False)):
        if hasattr(fig.canvas, attr):  # ipympl options
            try:
                setattr(fig.canvas, attr, val)
            except Exception:
                pass

    fig.canvas.mpl_connect('button_press_event', on_press)
    fig.canvas.mpl_connect('motion_notify_event', on_motion)
    fig.canvas.mpl_connect('button_release_event', on_release)
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('close_event', lambda e: h5f.close())
    fig.canvas.mpl_connect('draw_event', on_draw)

    recompute()
    render(full=True)
    plt.show()

    return {
        'fig': fig, 'state': state, 'head': head, 'analysis': an,
        'widgets': [slider, radio_frame, radio_strip, radio_metric, checks,
                    btn_m10, btn_m1, btn_p1, btn_p10, btn_auto, btn_view,
                    btn_save, btn_export, btn_fit, btn_method, btn_pol, btn_savelab, btn_jump,
                    *text_boxes],
        'set_frame': set_frame, 'set_roi': set_roi, 'auto_roi': auto_roi,
        'toggle_label': toggle_label, 'save_labels': save_labels, 'fit_thr': fit_thr,
        'redetect': redetect,
        'export': export, 'close': h5f.close,
    }



# ============================================================================
# Non-interactive entry point
# ============================================================================
def auto_roi_from_strips(S, s_grid, n_grid, fps, band=(0.7, 6.0), window_s=10.0, n_windows=12,
                         roi_len_px=40.0, roi_wid_px=16.0):
    """ROI (s0, s1, n0, n1) in px around the strip pixel with the strongest pumping-band power,
    averaged over ``n_windows`` windows spread through the recording."""
    T = len(S)
    half = int(round(window_s * fps / 2))
    centers = np.linspace(half, max(half, T - half - 1), n_windows).astype(int)
    score = np.zeros(S.shape[1:], np.float32)
    strong = np.zeros(S.shape[1:], np.float32)
    for c in np.unique(centers):
        a, b = max(0, c - half), min(T, c + half + 1)
        frac, bpow = band_power_map(S[a:b], fps, band)
        score += np.nan_to_num(frac)
        strong += np.nan_to_num(bpow)
    score = gaussian_filter(score, 2)
    strong = gaussian_filter(strong, 2)
    score[strong < np.percentile(strong, 75)] = 0
    score[s_grid < 0] = 0
    si, ni = np.unravel_index(np.argmax(score), score.shape)
    hs, hn = roi_len_px / 2, roi_wid_px / 2
    return (s_grid[si] - hs, s_grid[si] + hs, n_grid[ni] - hn, n_grid[ni] + hn)


def roi_slices(roi, s_grid, n_grid):
    s0, s1, n0, n1 = roi
    ds = float(s_grid[1] - s_grid[0])
    Ls, Wn = len(s_grid), len(n_grid)
    a = int(np.clip(np.floor((min(s0, s1) - s_grid[0]) / ds), 0, Ls - 1))
    b = int(np.clip(np.ceil((max(s0, s1) - s_grid[0]) / ds) + 1, a + 1, Ls))
    c = int(np.clip(np.floor((min(n0, n1) - n_grid[0]) / ds), 0, Wn - 1))
    d = int(np.clip(np.ceil((max(n0, n1) - n_grid[0]) / ds) + 1, c + 1, Wn))
    return slice(a, b), slice(c, d)


def run(ds, force=False, band=(0.7, 6.0), detector='peaks', thr=None, min_ipi_ms=150, metric='pc1',
        register=True, verbose=True):
    """Detect pumps for one dataset -> ``<ds>/nir/pumps_detected.csv`` and ``nir/pump/pumping_signals.csv``."""
    from .params import Params
    from .rez import load_rez_h5

    nir_dir = ds.nir_dir
    out_csv = os.path.join(nir_dir, 'pumps_detected.csv')
    if os.path.exists(out_csv) and not force:
        print(f'[pumps] {ds.name}: {out_csv} exists (use --force)')
        return True
    rez_path = os.path.join(nir_dir, 'nir_rez.h5')
    if not os.path.exists(rez_path):
        print(f'[pumps] {ds.name}: no nir_rez.h5; run `g5ht nir run` first')
        return False
    params_path = os.path.join(nir_dir, 'nir_params.json')
    p = Params.from_json(params_path) if os.path.exists(params_path) else Params()
    fps = float(p.save_nir_fps)
    rez = load_rez_h5(rez_path, load_per_frame=True)
    pump_dir = os.path.join(nir_dir, 'pump')
    os.makedirs(pump_dir, exist_ok=True)
    head = extract_head_strips(ds.nir_h5, rez['splines'], cache_path=os.path.join(pump_dir, 'head_strips.npz'),
                               verbose=verbose)
    S = head['strips']
    if register:
        S, _ = register_strips(S)
    s_grid, n_grid, start = head['s_grid'], head['n_grid'], int(head['start'])
    roi = auto_roi_from_strips(S, s_grid, n_grid, fps, band=band)
    if verbose:
        print(f'[pumps] auto ROI s=[{roi[0]:.0f}, {roi[1]:.0f}] px behind the nose, n=[{roi[2]:.0f}, {roi[3]:.0f}] px')
    sl = roi_slices(roi, s_grid, n_grid)
    sig = roi_signal(S, sl, metric, fps)
    z = robust_z(sig, fps)
    polarity = 1 if _nanquiet(np.nanmean, z ** 3) >= 0 else -1
    thr = DEFAULT_DET_THR[detector] if thr is None else float(thr)
    det = detect_pumps(sig, fps, method=detector, thr=thr, min_ipi_s=min_ipi_ms / 1000, polarity=polarity, band=band)
    events_abs = det['events'] + start
    times = events_abs / fps
    save_pump_labels(out_csv, times)
    an = analyze_signal(sig, fps, band)
    frames = np.arange(start, start + len(sig))
    t_all = frames / fps
    idx_f = np.interp(t_all, start / fps + an['t'], an['index'])
    np.savetxt(os.path.join(pump_dir, 'pumping_signals.csv'),
               np.c_[frames, t_all, an['sig'] if 'sig' in an else sig, an['bp'], idx_f],
               delimiter=',', fmt=['%d', '%.4f', '%.6g', '%.6g', '%.4f'],
               header='frame,time_s,signal,bandpassed,index', comments='')
    with open(os.path.join(pump_dir, 'pumps_detected_params.json'), 'w') as fh:
        json.dump(dict(roi=[float(v) for v in roi], band=list(band), detector=detector, threshold=thr,
                       polarity=int(polarity), min_ipi_ms=min_ipi_ms, metric=metric, registered=bool(register),
                       fps=fps, n_events=int(len(events_abs))), fh, indent=2)
    if verbose:
        rate = len(events_abs) / max(t_all[-1] - t_all[0], 1e-9) * 60
        print(f'[pumps] {len(events_abs)} pumps detected ({rate:.0f}/min over the recording) -> {out_csv}')
    return True
