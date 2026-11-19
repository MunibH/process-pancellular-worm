"""Nose, head and body bending: angles, bending events, frequency and amplitude (20 Hz).

Plain words
    A bending angle is measured at a vertex point on the centreline, between the piece in front of it and the
    piece behind it. 0 deg = straight; the sign says which side the front piece points to (left / right in the
    image; dorsal / ventral is not known). It is the construction of swt ``bending.ipynb`` (two vectors from a
    vertex, bending = 180 deg - interior angle) with a sign added so side-to-side swings can be counted.

        nose   vertex 40 µm from the nose:  (80 µm -> 40 µm) against (40 µm -> nose tip)      [Huang et al. 2008]
        head   vertex 110 µm (~grinder):    (220 µm -> 110 µm) against (110 µm -> nose tip)
        body   vertex in the middle of the analysed stretch: (end -> middle) against (middle -> nose)
        kp     the head angle from the DLC keypoints: (grinder -> metacorpus) against (metacorpus -> nose)

    Bending event (Huang et al. 2008, foraging): find the local extrema of b(t). Every three consecutive extrema
    (start SP, middle MP, end EP: max-min-max or min-max-min), with no invalid frame in between, are one event if
        (1) sign SP = sign EP = -sign MP          the tip crosses the midline and comes back, or
        (2) all the same sign and |SP - MP| > alpha |SP|   it does not cross, but swings by a large fraction.
    Consecutive events share extrema (the EP of one is the MP of the next), so a steady oscillation at f Hz gives
    2 f events per second: bending frequency (Hz) = events per second / 2.

    Extrema must stand out from frame jitter: prominence >= prom_k x the jitter SD of the raw angle (from its
    second differences), or bend.min_prom_deg.

Outputs of ``compute`` (all (N,) at 20 Hz unless noted):
    b_nose, b_head, b_body, b_kp     deg, signed, despiked and smoothed
    b_nose_rel                       deg, b_nose with the part predicted linearly from b_head removed
    d_nose, d_head, d_nose_rel       deg/s, |db/dt|
    nose_freq, head_freq             Hz, bending frequency in a sliding window (0 = no events)
    nose_amp, head_amp               deg, |SP - MP| of the event(s) covering the frame (0 = none)
    deep                             bool, inside a deep body bend
    events                           {'nose': DataFrame, 'head': DataFrame}; deep_bends DataFrame
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..kinematics import posture as P
from ..kinematics.data import UM_PER_PX
from ..kinematics.posture import runs

VOL_COLS = ('b_nose_abs', 'b_head_abs', 'b_body_abs', 'd_nose', 'd_head', 'd_nose_rel', 'nose_freq', 'head_freq',
            'nose_amp', 'head_amp', 'deep')
LABELS = {'b_nose': 'nose angle (deg)', 'b_head': 'head angle (deg)', 'b_body': 'body angle (deg)',
          'b_kp': 'DLC head angle (deg)', 'b_nose_rel': 'nose angle, head removed (deg)',
          'b_nose_abs': '|nose angle| (deg)', 'b_head_abs': '|head angle| (deg)', 'b_body_abs': '|body angle| (deg)',
          'd_nose': 'nose bending speed (deg/s)', 'd_head': 'head bending speed (deg/s)',
          'd_nose_rel': 'nose bending speed, head removed (deg/s)',
          'nose_freq': 'nose bending frequency (Hz)', 'head_freq': 'head bending frequency (Hz)',
          'nose_amp': 'nose bending amplitude (deg)', 'head_amp': 'head bending amplitude (deg)',
          'deep': 'fraction of time in a deep bend', 'p_nose': 'P(move_nose)', 'p_headbend': 'P(bend_head)'}


# ----------------------------------------------------------------------------- geometry
def points_at(splines: np.ndarray, length_um: np.ndarray, s_um) -> np.ndarray:
    """(N, k, 2) centreline points (row, col; px) at ``s_um`` µm from the nose (index 0). NaN where the centreline
    is shorter than that or missing."""
    spl = np.asarray(splines, float)
    N, n, _ = spl.shape
    s = np.atleast_1d(np.asarray(s_um, float))
    with np.errstate(all='ignore'):
        pos = s[None, :] / np.asarray(length_um, float)[:, None] * (n - 1)          # fractional point index
    bad = ~np.isfinite(pos) | (pos > n - 1) | (pos < 0)
    pos = np.where(bad, 0.0, pos)
    i0 = np.floor(pos).astype(int).clip(0, n - 2)
    w = (pos - i0)[..., None]
    rows = np.arange(N)[:, None]
    out = spl[rows, i0] * (1 - w) + spl[rows, i0 + 1] * w
    out[bad] = np.nan
    return out


def angle(front: np.ndarray, vertex: np.ndarray, back: np.ndarray) -> np.ndarray:
    """Signed bending angle (deg) at ``vertex``: the turn from (back -> vertex) to (vertex -> front). 0 = straight,
    |angle| = 180 deg - interior angle between the vectors vertex->front and vertex->back."""
    u = np.asarray(vertex, float) - np.asarray(back, float)
    v = np.asarray(front, float) - np.asarray(vertex, float)
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    dot = (u * v).sum(-1)
    return np.degrees(np.arctan2(cross, dot))


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return np.asarray(x, float).copy()
    return pd.Series(x).rolling(n, center=True, min_periods=max(1, n // 2)).mean().to_numpy(float).copy()


def jitter_sd(x: np.ndarray, fs: float = 20.0) -> float:
    """Frame-to-frame jitter SD of x from its second differences x[i-1] - 2 x[i] + x[i+1] (white noise of SD s
    gives second differences of SD s * sqrt(6); a smooth movement contributes almost nothing at 20 Hz)."""
    d2 = x[:-2] - 2 * x[1:-1] + x[2:]
    d2 = d2[np.isfinite(d2)]
    return float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6)) if d2.size else np.nan


# ----------------------------------------------------------------------------- events
def extrema(b: np.ndarray, prom: float) -> tuple:
    """Alternating local extrema of b (NaN-free runs only). Returns (index, +1 max / -1 min)."""
    from scipy.signal import find_peaks
    idx, kind = [], []
    for a, e in runs(np.isfinite(b)):
        if e - a < 5:
            continue
        seg = b[a:e]
        mx, _ = find_peaks(seg, prominence=prom)
        mn, _ = find_peaks(-seg, prominence=prom)
        i = np.r_[mx, mn]
        k = np.r_[np.ones(len(mx), int), -np.ones(len(mn), int)]
        o = np.argsort(i)
        i, k = i[o], k[o]
        keep = []                                     # enforce alternation: of neighbours of one kind keep the extreme
        for j in range(len(i)):
            if keep and k[keep[-1]] == k[j]:
                if k[j] * seg[i[j]] > k[j] * seg[i[keep[-1]]]:
                    keep[-1] = j
            else:
                keep.append(j)
        idx.extend(a + i[keep])
        kind.extend(k[keep])
    return np.asarray(idx, int), np.asarray(kind, int)


def events(b: np.ndarray, t: np.ndarray, prom: float, alpha: float = 0.5, max_cycle_s: float = 6.0) -> pd.DataFrame:
    """Bending events of b(t): every three consecutive extrema meeting criterion 1 or 2 (module docstring).
    Columns: i_sp, i_mp, i_ep, t_sp, t_mp, t_ep, sp, mp, ep (deg), amp = |SP - MP|, dur_s, crit (1 | 2)."""
    idx, _ = extrema(b, prom)
    fin = np.isfinite(b)
    rows = []
    for j in range(len(idx) - 2):
        i0, i1, i2 = idx[j:j + 3]
        if not fin[i0:i2 + 1].all() or t[i2] - t[i0] > max_cycle_s:
            continue
        sp, mp, ep = b[i0], b[i1], b[i2]
        if np.sign(sp) == np.sign(ep) == -np.sign(mp) and sp != 0:
            crit = 1
        elif np.sign(sp) == np.sign(ep) == np.sign(mp) and abs(sp - mp) > alpha * abs(sp):
            crit = 2
        else:
            continue
        rows.append(dict(i_sp=i0, i_mp=i1, i_ep=i2, t_sp=t[i0], t_mp=t[i1], t_ep=t[i2], sp=sp, mp=mp, ep=ep,
                         amp=abs(sp - mp), dur_s=t[i2] - t[i0], crit=crit))
    return pd.DataFrame(rows, columns=['i_sp', 'i_mp', 'i_ep', 't_sp', 't_mp', 't_ep', 'sp', 'mp', 'ep', 'amp',
                                       'dur_s', 'crit'])


def frequency(ev: pd.DataFrame, valid: np.ndarray, fs: float, win_s: float) -> np.ndarray:
    """Bending frequency (Hz) = events whose middle extremum falls in a centred window of win_s / 2 / (valid time in
    the window). NaN where less than half the window is valid."""
    N = len(valid)
    hits = np.zeros(N)
    if len(ev):
        np.add.at(hits, ev['i_mp'].to_numpy(int), 1.0)
    n = max(1, int(round(win_s * fs)))
    cnt = pd.Series(hits).rolling(n, center=True, min_periods=1).sum().to_numpy(float).copy()
    val = pd.Series(valid.astype(float)).rolling(n, center=True, min_periods=1).sum().to_numpy(float).copy()
    with np.errstate(all='ignore'):
        f = cnt / 2.0 / (val / fs)
    f[(val < n / 2) | ~valid] = np.nan
    return f


def amplitude(ev: pd.DataFrame, valid: np.ndarray) -> np.ndarray:
    """|SP - MP| (deg) of the largest event covering each frame; 0 outside events, NaN on invalid frames."""
    a = np.zeros(len(valid))
    for e in ev.itertuples():
        a[e.i_sp:e.i_ep + 1] = np.maximum(a[e.i_sp:e.i_ep + 1], e.amp)
    a[~valid] = np.nan
    return a


def deep_bends(b_body: np.ndarray, t: np.ndarray, fs: float, thr: float = 90.0, min_s: float = 0.5) -> pd.DataFrame:
    """Runs of |body angle| > thr lasting >= min_s (swt bending.ipynb ``detect_omega_bends``). The tail is usually
    out of view, so these are deep bends of the anterior body, not certified omega turns."""
    above = np.nan_to_num(np.abs(b_body), nan=0.0) > thr
    rows = [dict(i0=a, i1=e, t0=t[a], t1=t[e - 1], dur_s=(e - a) / fs, peak_deg=float(np.nanmax(np.abs(b_body[a:e]))))
            for a, e in runs(above) if (e - a) / fs >= min_s]
    return pd.DataFrame(rows, columns=['i0', 'i1', 't0', 't1', 'dur_s', 'peak_deg'])


# ----------------------------------------------------------------------------- everything for one worm
def raw_angles(kin, cfg) -> dict:
    """The raw (unsmoothed) signed angles (deg) and the points they are measured at."""
    bc = cfg.bend
    body_um = bc.body_um or (cfg.feat.arc_um / 2.0, cfg.feat.arc_um)
    s = [0.0, *bc.nose_um, *bc.head_um, *body_um]
    pts = points_at(kin.splines, kin.length_um, s)
    nose = pts[:, 0]
    out = dict(b_nose=angle(nose, pts[:, 1], pts[:, 2]), b_head=angle(nose, pts[:, 3], pts[:, 4]),
               b_body=angle(nose, pts[:, 5], pts[:, 6]), points=pts, s_um=np.asarray(s))
    if kin.kp is not None and kin.kp.size:
        xy = kin.kp[:, :2, :].astype(float)                         # (N, [x, y], [nose, metacorpus, grinder])
        ok = (kin.kp[:, 2, :] >= cfg.kin.kp_min_conf).all(1) & np.isfinite(xy).all((1, 2))
        rc = lambda j: xy[:, ::-1, j]                               # noqa: E731  (row, col) like the centreline
        out['b_kp'] = np.where(ok, angle(rc(0), rc(1), rc(2)), np.nan)
    else:
        out['b_kp'] = np.full(len(kin.t), np.nan)
    return out


def compute(kin, cfg) -> dict:
    """All bending measures of one worm (module docstring) from ``kin`` (a kinematics ``Kin``; only its centrelines,
    keypoints and clocks are used, so any kin.arc_um works)."""
    bc, fs = cfg.bend, kin.fs
    raw = raw_angles(kin, cfg)
    base = np.asarray(kin.valid_nir if kin.valid_nir is not None else kin.valid, bool)
    n_s = max(1, int(round(bc.smooth_s * fs)))
    B = dict(raw=raw, fs=fs, t=kin.t, prom={}, jitter={}, events={})
    d = lambda x, ok: P.derivative(x, ok, fs, 'savgol', cfg.kin.sg_window_s, cfg.kin.sg_order, cfg.kin.max_gap_s)  # noqa
    for k in ('b_nose', 'b_head', 'b_body', 'b_kp'):
        ok = (base if k != 'b_kp' else np.ones(len(base), bool)) & np.isfinite(raw[k])
        B['jitter'][k] = jitter_sd(np.where(ok, raw[k], np.nan), fs)
        x = P.despike(np.where(ok, raw[k], np.nan), ok, bc.despike_frames)
        xs = _smooth(x, n_s)
        xs[~ok] = np.nan
        B[k] = xs
        B[f'ok_{k}'] = ok
    hn = np.isfinite(B['b_nose']) & np.isfinite(B['b_head'])
    slope = (np.polyfit(B['b_head'][hn], B['b_nose'][hn], 1) if hn.sum() > 100 else np.array([0.0, 0.0]))
    B['b_nose_rel'] = B['b_nose'] - np.polyval(slope, B['b_head'])
    B['nose_head_slope'] = float(slope[0])
    for k, src in (('d_nose', 'b_nose'), ('d_head', 'b_head'), ('d_nose_rel', 'b_nose_rel')):
        B[k] = np.abs(d(B[src], np.isfinite(B[src])))
    for name in ('nose', 'head'):
        b = B[f'b_{name}']
        prom = bc.min_prom_deg if bc.min_prom_deg is not None else bc.prom_k * B['jitter'][f'b_{name}']
        B['prom'][name] = float(prom)
        ev = events(b, kin.t, prom, bc.alpha, bc.max_cycle_s)
        B['events'][name] = ev
        ok = np.isfinite(b)
        B[f'{name}_freq'] = frequency(ev, ok, fs, bc.win_s)
        B[f'{name}_amp'] = amplitude(ev, ok)
    B['deep_bends'] = deep_bends(B['b_body'], kin.t, fs, bc.deep_thr_deg, bc.deep_min_s)
    deep = np.zeros(len(kin.t))
    for e in B['deep_bends'].itertuples():
        deep[e.i0:e.i1] = 1.0
    deep[~np.isfinite(B['b_body'])] = np.nan
    B['deep'] = deep
    for k in ('nose', 'head', 'body'):
        B[f'b_{k}_abs'] = np.abs(B[f'b_{k}'])
    return B


def volumes(B: dict, kin) -> pd.DataFrame:
    """Per-volume means of the bending measures (``VOL_COLS``), with ``t``."""
    cols = dict(t=kin.t_vol)
    for k in VOL_COLS:
        cols[k] = P.to_volumes(B[k], kin.vol, kin.T, None, 'mean', cfg_min_frac(kin))[0]
    return pd.DataFrame(cols)


def cfg_min_frac(kin) -> float:
    return kin.cfg.kin.min_valid_frac if kin.cfg is not None else 0.5


def add(d, B: dict) -> dict:
    """Join the per-volume bending measures to ``d.D`` and add P(move_nose) (``bend.nose_source`` rescaled 0-1 like
    P(move): move.lo_pct -> 0, move.hi_pct -> 1) and P(bend_head) (|d b_head/dt| likewise; the notebook-16
    P(move_head) from the head shape velocity stays as ``p_head``)."""
    from ..kinematics import movement as M
    from ..kinematics.data import align
    kin = d.extra['kin']
    V = volumes(B, kin)
    j = align(d.D, V, d.dt)
    for c in V.columns:
        if c != 't':
            d.D[c] = np.where(j >= 0, V[c].to_numpy(float)[np.clip(j, 0, None)], np.nan)
    mc, out = d.cfg.move, {}
    for col, src in (('p_nose', d.cfg.bend.nose_source), ('p_headbend', 'd_head')):
        x = M.smooth(d.D[src].to_numpy(float), d.dt, mc.smooth_s)
        lo, hi = M.limits(x, mc)
        d.D[col] = M.scale(x, lo, hi, mc.log)
        out[col] = dict(source=src, label=LABELS[col], lo=lo, hi=hi, unit=LABELS[src])
    d.extra['bends'] = B
    d.extra['bend_scale'] = out
    return out


def describe(B: dict) -> pd.DataFrame:
    """One row per angle: jitter, prominence threshold, events, median frequency while bending, amplitude."""
    rows = []
    T = np.isfinite(B['b_nose']).sum() / B['fs']
    for name in ('nose', 'head'):
        ev = B['events'][name]
        f = B[f'{name}_freq']
        rows.append(dict(angle=name, jitter_sd_deg=B['jitter'][f'b_{name}'], min_prominence_deg=B['prom'][name],
                         sd_deg=float(np.nanstd(B[f'b_{name}'])), n_events=len(ev),
                         crossing=int((ev.crit == 1).sum()), same_side=int((ev.crit == 2).sum()),
                         events_per_min=len(ev) / T * 60 if T else np.nan,
                         median_cycle_s=float(ev.dur_s.median()) if len(ev) else np.nan,
                         median_amp_deg=float(ev.amp.median()) if len(ev) else np.nan,
                         frac_time_bending=float(np.nanmean(B[f'{name}_amp'] > 0)),
                         median_freq_hz_when_bending=float(np.nanmedian(f[f > 0])) if np.nansum(f > 0) else np.nan))
    return pd.DataFrame(rows).set_index('angle')
