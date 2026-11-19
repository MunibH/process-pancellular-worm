"""Nose bending at 20 Hz: a signed angle (deg), its amplitude, and its frequency (Hz).

Plain words
    The NIR centreline (``kin.splines``, (N, 101, 2) px as (row, col), index 0 = nose) is cut at fixed distances
    from the nose tip, in µm (not at fractions of the visible length, which change when the tail leaves the image):

            nose tip (tip_um = 0)        vertex (vertex_um = 40)             back (back_um = 80)
                 *--------- front ---------o----------- back segment -----------*

    The nose angle is the turn from the back segment's direction (back -> vertex) to the front segment's
    (vertex -> tip). 0 deg = straight. It is signed: + = the nose turns counter-clockwise ON SCREEN (as drawn by
    imshow with row 0 at the top). Dorsal / ventral is not known from the NIR image, so + / - are only sides.
    |angle| is the bending amplitude at that moment. 'chord' measures each segment between its end points;
    'line' fits a straight line through the segment's points (``NoseCfg.fit``).

Quality control (``qc``): a frame counts when it has a centreline at least back_um long whose analysed stretch is
clear of the image border, and whose nose sits within max_dlc_px of the DLC nose (head/tail flips and heads cut
short fail this). Failing frames are NaN everywhere.

Amplitude and frequency
    The signed angle is despiked, bridged over short gaps and lightly smoothed (``deg``). Then:
    - ``bp``: band-passed (band_hz, zero phase) inside each valid run. This is the oscillation, posture drift removed.
    - ``env``: Hilbert envelope of bp = the oscillation's amplitude (deg). "Bending" = env >= env_min_deg.
    - three frequency estimates (Hz), NaN where the nose is not bending:
        f_hilb  instantaneous frequency, d(Hilbert phase)/dt / 2 pi (0.5 s running median): the most local
        f_spec  peak of a sliding spectrum (spec_win_s windows): robust, but one value per window
        f_zc    zero crossings of bp: (half-cycles in a zc_win_s window) / 2 / window: the most literal
      For a clean oscillation the three agree. Disagreement means it is irregular (look at the trace).
    - ``halves``: one row per half-cycle (zero crossing to zero crossing of bp) with its peak angle, side and
      duration. This is the event table for future analyses (e.g. "bends per forward run").
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..kinematics import posture as P
from ..kinematics.posture import runs

UM_PER_PX = 1000.0 / 791.0         # = kinematics.data.UM_PER_PX (g5ht_processing.nir.params mm_per_px = 1 / 791)
IMG_H, IMG_W = P.IMG_H, P.IMG_W

FRAME_COLS = ('raw', 'deg', 'abs', 'speed', 'bp', 'env', 'f_hilb', 'f_spec', 'f_zc', 'kp_deg')
LABELS = {'raw': 'nose angle, raw (deg)', 'deg': 'nose angle (deg)', 'abs': '|nose angle| (deg)',
          'speed': 'nose bending speed |dθ/dt| (deg/s)', 'bp': 'nose oscillation, band-passed (deg)',
          'env': 'nose oscillation amplitude (deg)', 'f_hilb': 'nose frequency, Hilbert (Hz)',
          'f_spec': 'nose frequency, spectral peak (Hz)', 'f_zc': 'nose frequency, zero crossings (Hz)',
          'kp_deg': 'DLC head angle (deg)', 'bending': 'fraction of time bending'}


# ----------------------------------------------------------------------------- geometry
def points_at(splines: np.ndarray, length_um: np.ndarray, s_um) -> np.ndarray:
    """(N, k, 2) centreline points (row, col; px) at ``s_um`` µm of arc from the nose (point 0). The 101 spline
    points are equally spaced in arc length, so point i sits at i / 100 * length. NaN where the centreline is
    missing or shorter than s."""
    spl = np.asarray(splines, float)
    N, n, _ = spl.shape
    s = np.atleast_1d(np.asarray(s_um, float))
    with np.errstate(all='ignore'):
        pos = s[None, :] / np.asarray(length_um, float)[:, None] * (n - 1)
    bad = ~np.isfinite(pos) | (pos > n - 1 + 1e-9) | (pos < 0)
    pos = np.where(bad, 0.0, np.clip(pos, 0, n - 1))
    i0 = np.floor(pos).astype(int).clip(0, n - 2)
    w = (pos - i0)[..., None]
    r = np.arange(N)[:, None]
    out = spl[r, i0] * (1 - w) + spl[r, i0 + 1] * w
    out[bad] = np.nan
    return out


def seg_dir(splines, length_um, s_front: float, s_back: float, fit: str = 'chord', n_fit: int = 9) -> np.ndarray:
    """(N, 2) unit direction (row, col) of the centreline stretch s_back -> s_front (pointing toward the nose)."""
    if fit == 'chord':
        p = points_at(splines, length_um, [s_front, s_back])
        v = p[:, 0] - p[:, 1]
    elif fit == 'line':
        p = points_at(splines, length_um, np.linspace(s_front, s_back, max(int(n_fit), 2)))
        c = p - p.mean(1, keepdims=True)
        a, b, cc = (c[..., 0] ** 2).mean(1), (c[..., 0] * c[..., 1]).mean(1), (c[..., 1] ** 2).mean(1)
        phi = 0.5 * np.arctan2(2 * b, a - cc)                       # principal axis of the 2x2 covariance
        v = np.stack([np.cos(phi), np.sin(phi)], -1)
        chord = p[:, 0] - p[:, -1]
        v *= np.where((v * chord).sum(-1) < 0, -1.0, 1.0)[:, None]  # orient it toward the nose
    else:
        raise ValueError(f"nose.fit {fit!r}: chord | line")
    with np.errstate(all='ignore'):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def signed_angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Signed turn (deg, -180..180) from direction u to direction v, both (..., 2) as (row, col).
    + = counter-clockwise on screen (row axis pointing down)."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return np.degrees(np.arctan2(cross, (u * v).sum(-1)))


def nose_angle(splines, length_um, tip_um=0.0, vertex_um=40.0, back_um=80.0, fit='chord', n_fit=9) -> np.ndarray:
    """(N,) signed nose bending angle (deg): the turn from the back segment (back_um -> vertex_um) to the front
    segment (vertex_um -> tip_um). See the module docstring for the sign."""
    u = seg_dir(splines, length_um, vertex_um, back_um, fit, n_fit)
    v = seg_dir(splines, length_um, tip_um, vertex_um, fit, n_fit)
    return signed_angle(u, v)


def kp_angle(kp: np.ndarray, min_conf: float = 0.5) -> np.ndarray:
    """(N,) the same kind of angle from the 3 DLC keypoints: turn from (grinder -> metacorpus) to
    (metacorpus -> nose). Coarser (the vertex is the metacorpus, ~60-70 µm back), but independent of the spline.
    kp: (N, 3, 3) = [x, y, conf] x [nose, metacorpus, grinder] in camera px."""
    if kp is None or not np.size(kp):
        return None
    rc = kp[:, 1::-1, :].astype(float)                               # (N, [row, col], part)
    ok = (kp[:, 2, :] >= min_conf).all(1) & np.isfinite(rc).all((1, 2))
    a = signed_angle(rc[:, :, 1] - rc[:, :, 2], rc[:, :, 0] - rc[:, :, 1])
    return np.where(ok, a, np.nan)


def qc(splines, length_um, kp, valid, nc) -> pd.DataFrame:
    """(N,) boolean checks, one column each, and ``ok`` = all of them."""
    spl = np.asarray(splines, float)
    L = np.asarray(length_um, float)
    has = np.isfinite(spl).all((1, 2)) & np.isfinite(L) & (np.ones(len(spl), bool) if valid is None
                                                           else np.asarray(valid, bool))
    with np.errstate(invalid='ignore'):
        long_enough = L >= nc.back_um
    off_edge = P.edge_ok(spl, L, nc.back_um, nc.edge_px)
    q = dict(has_spline=has, long_enough=long_enough, off_edge=off_edge)
    if nc.max_dlc_px and kp is not None and np.size(kp):
        nose_rc = kp[:, 1::-1, 0].astype(float)
        conf = kp[:, 2, 0] >= nc.dlc_min_conf
        with np.errstate(invalid='ignore'):
            dist = np.linalg.norm(spl[:, 0] - nose_rc, axis=1)
            near = dist <= nc.max_dlc_px
        q['dlc_agrees'] = np.where(conf & np.isfinite(dist), near, not nc.require_dlc)
    Q = pd.DataFrame(q)
    Q['ok'] = Q.all(axis=1)
    return Q


# ----------------------------------------------------------------------------- time series
def _ma(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x.copy()
    return pd.Series(x).rolling(n, center=True, min_periods=max(1, n // 2)).mean().to_numpy(float)


def clean(raw: np.ndarray, ok: np.ndarray, fs: float, nc) -> tuple:
    """(smoothed angle with NaN on failing frames, usable mask = valid or bridged). Despike -> bridge short gaps ->
    moving average inside each run. (Not unwrapped: nose bends stay well inside ±180 deg, and unwrapping across a
    gap could add a spurious 360.)"""
    x = np.where(ok, raw, np.nan)
    fin = np.isfinite(x)
    x = P.despike(x, fin, nc.despike_frames, max_gap=int(round(nc.max_gap_s * fs))) if nc.despike_frames > 1 else x
    xf, use = P.bridge(x, np.isfinite(x), int(round(nc.max_gap_s * fs)))
    out = np.full(len(x), np.nan)
    n = int(round(nc.smooth_s * fs))
    for a, b in runs(use):
        out[a:b] = _ma(xf[a:b], n)
    return out, use


def bandpass(x: np.ndarray, use: np.ndarray, fs: float, band=(0.15, 3.0), order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth band-pass inside each usable run (runs shorter than 2 periods of the low edge are NaN)."""
    from scipy.signal import butter, sosfiltfilt
    lo, hi = band
    hi = min(hi, 0.45 * fs)
    sos = butter(order, [lo, hi], btype='band', fs=fs, output='sos')
    min_len = max(int(2 * fs / lo), 3 * (2 * len(sos) + 1) + 1)
    out = np.full(len(x), np.nan)
    for a, b in runs(use & np.isfinite(x)):
        if b - a >= min_len:
            seg = x[a:b] - np.mean(x[a:b])
            out[a:b] = sosfiltfilt(sos, seg)
    return out


def hilbert_runs(bp: np.ndarray, fs: float, band=(0.15, 3.0), median_s: float = 0.5) -> tuple:
    """(envelope deg, phase rad, instantaneous frequency Hz) of the band-passed angle, inside each finite run.
    The frequency is d(phase)/dt / 2 pi, running-median filtered over median_s and NaN outside band."""
    from scipy.ndimage import median_filter
    from scipy.signal import hilbert
    env, ph, f = (np.full(len(bp), np.nan) for _ in range(3))
    m = max(1, int(round(median_s * fs)) | 1)
    for a, b in runs(np.isfinite(bp)):
        z = hilbert(bp[a:b])
        env[a:b] = np.abs(z)
        p = np.unwrap(np.angle(z))
        ph[a:b] = np.angle(z)
        fi = np.gradient(p) * fs / (2 * np.pi)
        f[a:b] = median_filter(fi, size=m, mode='nearest') if b - a > m else fi
    with np.errstate(invalid='ignore'):
        f[(f < band[0] * 0.5) | (f > band[1] * 1.5)] = np.nan
    return env, ph, f


def spectrogram(x: np.ndarray, use: np.ndarray, fs: float, win_s: float = 4.0, step_s: float = 0.25,
                min_valid: float = 0.9, fmax: float = 5.0, band=(0.15, 3.0)) -> dict:
    """Sliding power spectrum of the (smoothed, not band-passed) angle.

    Returns dict(t_idx (W,) centre frame of each window, f (F,) Hz, power (W, F) deg^2/Hz (NaN rows = too few
    valid frames), peak (W,) Hz of the largest power inside band, peak_frac (W,) its share of the in-band power)."""
    n = max(int(round(win_s * fs)), 8)
    step = max(int(round(step_s * fs)), 1)
    N = len(x)
    good = use & np.isfinite(x)
    idx = np.arange(N)
    xf = np.interp(idx, idx[good], x[good]) if good.sum() >= 2 else np.zeros(N)
    nfft = int(2 ** np.ceil(np.log2(4 * n)))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    keep = f <= fmax
    if N < n:                                                           # shorter than one window
        e = np.zeros(0)
        return dict(t_idx=e, f=f[keep], power=np.zeros((0, keep.sum())), peak=e, peak_frac=e, win_s=n / fs)
    starts = np.arange(0, N - n + 1, step)
    win = np.hanning(n)
    seg = np.lib.stride_tricks.sliding_window_view(xf, n)[starts]
    frac = np.lib.stride_tricks.sliding_window_view(good.astype(float), n)[starts].mean(1)
    tt = np.arange(n) - (n - 1) / 2
    slope = (seg * tt).sum(1) / (tt ** 2).sum()
    seg = seg - seg.mean(1, keepdims=True) - slope[:, None] * tt         # linear detrend
    Pw = np.abs(np.fft.rfft(seg * win, nfft, axis=1)) ** 2 / (fs * (win ** 2).sum())
    Pw[:, 1:] *= 2
    Pw[frac < min_valid] = np.nan
    inb = (f >= band[0]) & (f <= band[1])
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        PB = np.where(np.isfinite(Pw[:, inb]), Pw[:, inb], -1)
        j = PB.argmax(1)
        peak = np.where(frac >= min_valid, f[inb][j], np.nan)
        peak_frac = PB[np.arange(len(j)), j] / np.nansum(Pw[:, inb], 1)
    return dict(t_idx=starts + (n - 1) / 2, f=f[keep], power=Pw[:, keep], peak=peak,
                peak_frac=np.where(frac >= min_valid, peak_frac, np.nan), win_s=n / fs)


def per_frame(values: np.ndarray, t_idx: np.ndarray, N: int) -> np.ndarray:
    """Window values -> (N,) by the nearest window centre."""
    if not len(t_idx):
        return np.full(N, np.nan)
    j = np.clip(np.searchsorted(t_idx, np.arange(N)), 1, len(t_idx) - 1) if len(t_idx) > 1 else np.zeros(N, int)
    if len(t_idx) > 1:
        j = np.where(np.abs(t_idx[j - 1] - np.arange(N)) <= np.abs(t_idx[j] - np.arange(N)), j - 1, j)
    return np.asarray(values, float)[j]


def half_cycles(bp: np.ndarray, deg: np.ndarray, t: np.ndarray, fs: float, min_half_s: float = 0.1) -> pd.DataFrame:
    """One row per half-cycle of the band-passed angle: between consecutive zero crossings inside a finite run.

    Columns: t_start, t_end (s, interpolated crossing times), dur_s, freq_hz (= 1 / (2 dur)), k_peak (frame of the
    largest |bp|), t_peak, peak_deg (bp there, signed: the swing about the running posture), angle_deg (the
    smoothed nose angle there: absolute, includes any held bend), side (+1 / -1)."""
    rows = []
    tt = np.arange(len(bp)) / fs
    for a, b in runs(np.isfinite(bp)):
        x = bp[a:b]
        s = np.sign(x)
        zc = np.flatnonzero(s[:-1] * s[1:] < 0)
        if zc.size < 2:
            continue
        tz = tt[a + zc] + x[zc] / (x[zc] - x[zc + 1]) / fs          # linear interpolation of each crossing
        for i in range(len(zc) - 1):
            i0, i1 = zc[i] + 1, zc[i + 1] + 1
            dur = tz[i + 1] - tz[i]
            if dur < min_half_s:
                continue
            k = a + i0 + int(np.argmax(np.abs(x[i0:i1])))
            rows.append(dict(t_start=np.interp(tz[i], tt, t), t_end=np.interp(tz[i + 1], tt, t), dur_s=dur,
                             freq_hz=1 / (2 * dur), k_peak=k, t_peak=t[k], peak_deg=bp[k], angle_deg=deg[k],
                             side=int(np.sign(bp[k]))))
    cols = ['t_start', 't_end', 'dur_s', 'freq_hz', 'k_peak', 't_peak', 'peak_deg', 'angle_deg', 'side']
    return pd.DataFrame(rows, columns=cols)


def zc_frequency(H: pd.DataFrame, t: np.ndarray, usable: np.ndarray, fs: float, win_s: float,
                 min_amp: float) -> np.ndarray:
    """(N,) frequency from the half-cycles (|peak| >= min_amp) whose peak falls in a centred win_s window:
    n / (2 x their summed duration), i.e. 1 / (2 x mean half-cycle duration). Hz. (Counting crossings per window
    instead would only resolve 1 / (2 win_s) = 0.125 Hz at 4 s.) NaN where < half the window is usable."""
    N = len(t)
    cnt, dur = np.zeros(N), np.zeros(N)
    if len(H):
        big = H[H.peak_deg.abs() >= min_amp]
        k = big.k_peak.to_numpy(int)
        np.add.at(cnt, k, 1)
        np.add.at(dur, k, big.dur_s.to_numpy(float))
    w = min(max(int(round(win_s * fs)), 1), max(N, 1))          # 'same' returns max(N, w) samples
    c = np.convolve(cnt, np.ones(w), 'same')
    s = np.convolve(dur, np.ones(w), 'same')
    u = np.convolve(usable.astype(float), np.ones(w), 'same') / fs
    with np.errstate(all='ignore'):
        return np.where((u >= 0.5 * win_s) & (c >= 1), c / (2 * s), np.nan)


# ----------------------------------------------------------------------------- the result
@dataclass
class Nose:
    """20 Hz nose bending of one recording (``compute``). Arrays are (N,), aligned with ``kin`` frames."""
    name: str
    fs: float
    t: np.ndarray                 # s from the encounter (confocal clock) = kin.t
    raw: np.ndarray               # deg, signed, straight from the geometry (NaN on QC failures)
    deg: np.ndarray               # deg, signed, despiked + smoothed (bridged gaps NaN again)
    abs: np.ndarray               # deg, |deg|
    speed: np.ndarray             # deg/s, |d deg / dt|
    bp: np.ndarray                # deg, band-passed oscillation
    env: np.ndarray               # deg, its Hilbert envelope (amplitude)
    phase: np.ndarray             # rad, its Hilbert phase
    f_hilb: np.ndarray            # Hz, NaN where not bending
    f_spec: np.ndarray            # Hz
    f_zc: np.ndarray              # Hz
    bending: np.ndarray           # bool, env >= env_min_deg
    ok: np.ndarray                # bool, passed QC
    qc: pd.DataFrame              # the individual checks
    kp_deg: np.ndarray            # deg, DLC keypoint head angle (cross-check)
    pts: np.ndarray               # (N, 3, 2) px (row, col): tip, vertex, back points (for drawing)
    spec: dict                    # ``spectrogram`` output
    halves: pd.DataFrame          # ``half_cycles`` output
    cfg: object = None
    extra: dict = field(default_factory=dict)

    def window(self, t0: float, t1: float) -> np.ndarray:
        return (self.t >= t0) & (self.t <= t1)

    def frames(self) -> pd.DataFrame:
        """The 20 Hz columns as a table (one row per NIR frame)."""
        cols = {'t': self.t, **{c: getattr(self, c) for c in FRAME_COLS}, 'bending': self.bending, 'ok': self.ok}
        return pd.DataFrame(cols)

    def describe(self) -> pd.Series:
        ok = self.ok
        b = self.bending & ok
        H = self.halves
        big = H[H.peak_deg.abs() >= self.cfg.nose.env_min_deg] if len(H) else H
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return pd.Series({
                'frames passing QC': f'{ok.mean():.1%} of {len(ok)}',
                'median |angle| (deg)': round(float(np.nanmedian(self.abs)), 1),
                '95th pct |angle| (deg)': round(float(np.nanpercentile(self.abs, 95)), 1),
                'fraction of time bending': round(float(np.mean(b[ok])) if ok.any() else np.nan, 3),
                'median amplitude while bending (deg)': round(float(np.nanmedian(self.env[b])), 1),
                'median f_hilb / f_spec / f_zc (Hz)': tuple(round(float(np.nanmedian(getattr(self, c)[b])), 2)
                                                           for c in ('f_hilb', 'f_spec', 'f_zc')),
                'half-cycles (|peak| >= env_min)': len(big),
                'r(spline angle, DLC angle)': round(_r(self.deg, self.kp_deg), 2),
            })

    def volumes(self, kin) -> pd.DataFrame:
        """(T,) per-volume summaries, with ``t``: nose_deg (signed mean), nose_abs, nose_env, nose_speed, nose_f_*
        (mean over the volume's bending frames), nose_bending (fraction of frames bending), nose_frac (valid)."""
        nc = self.cfg.nose
        agg = lambda x, okm=None, mf=nc.min_valid_frac: P.to_volumes(x, kin.vol, kin.T, okm, nc.agg, mf)[0]  # noqa
        ok = np.isfinite(self.deg)
        cols = dict(t=kin.t_vol, nose_frac=P.to_volumes(self.ok.astype(float), kin.vol, kin.T)[0],
                    nose_deg=agg(self.deg), nose_abs=agg(self.abs), nose_env=agg(self.env), nose_speed=agg(self.speed),
                    nose_bending=agg(np.where(ok, self.bending.astype(float), np.nan)))
        for c in ('f_hilb', 'f_spec', 'f_zc'):
            cols[f'nose_{c}'] = agg(getattr(self, c), None, 0.0)
        return pd.DataFrame(cols)


def _r(a, b) -> float:
    if b is None:
        return np.nan
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else np.nan


def compute(kin, cfg) -> Nose:
    """Nose bending of every frame of ``kin`` (a ``kinematics.data.Kin``: needs splines, length_um, t, fs; uses kp
    and valid_nir / valid when present) with ``cfg.nose``. Re-run after changing cfg.nose."""
    nc = cfg.nose
    fs = float(kin.fs)
    spl = np.asarray(kin.splines, float)
    valid = getattr(kin, 'valid_nir', None)
    valid = getattr(kin, 'valid', None) if valid is None else valid
    kp = getattr(kin, 'kp', None)
    Q = qc(spl, kin.length_um, kp, valid, nc)
    ok = Q['ok'].to_numpy(bool)
    raw = nose_angle(spl, kin.length_um, nc.tip_um, nc.vertex_um, nc.back_um, nc.fit, nc.n_fit)
    raw = np.where(ok, raw, np.nan)
    deg, use = clean(raw, ok, fs, nc)
    speed = np.abs(P.derivative(deg, use, fs, 'savgol', nc.deriv_window_s, 3, nc.max_gap_s))
    bp = bandpass(deg, use, fs, nc.band_hz, nc.filt_order)
    env, ph, f_h = hilbert_runs(bp, fs, nc.band_hz)
    with np.errstate(invalid='ignore'):
        bending = env >= nc.env_min_deg
    spec = spectrogram(deg, use, fs, nc.spec_win_s, nc.spec_step_s, nc.spec_min_valid, nc.fmax_hz, nc.band_hz)
    f_s = per_frame(spec['peak'], spec['t_idx'], len(deg))
    t = np.asarray(kin.t, float)
    H = half_cycles(bp, deg, t, fs, nc.min_half_s)
    f_z = zc_frequency(H, t, use & np.isfinite(bp), fs, nc.zc_win_s, nc.env_min_deg)
    gone = ~ok                                                          # bridged frames back to NaN
    for x in (deg, speed, bp, env, ph, f_h):
        x[gone] = np.nan
    f_h, f_s, f_z = (np.where(bending & ok, f, np.nan) for f in (f_h, f_s, f_z))
    kpd = kp_angle(kp, cfg.kin.kp_min_conf) if kp is not None else None
    kpd = np.full(len(deg), np.nan) if kpd is None else kpd
    pts = points_at(spl, kin.length_um, [nc.tip_um, nc.vertex_um, nc.back_um])
    return Nose(name=getattr(kin, 'name', ''), fs=fs, t=t, raw=raw, deg=deg, abs=np.abs(deg), speed=speed, bp=bp,
                env=env, phase=ph, f_hilb=f_h, f_spec=f_s, f_zc=f_z, bending=bending & ok, ok=ok, qc=Q,
                kp_deg=kpd, pts=pts, spec=spec, halves=H, cfg=cfg)
