"""Where the apparent flow leaves from (source, at each rise) and where it converges (sink, after each peak).

Positions are A-P (µm from the nose, posterior +). Three families of estimators, deliberately independent:

  flow, 1-D    the sign flip of the A-P kymograph of u_x: − in front, + behind = a source (field points away on
               both sides); + in front, − behind = a sink. Found with a step detector (mean of u_x over the
               ``step_um`` behind minus the ``step_um`` in front), refined to the nearest zero crossing, with a
               bootstrap over frames.
  flow, 2-D    focus of expansion / contraction: u_x ≈ α_x (x − x₀), u_y ≈ α_y (y − y₀) fitted to the mean field
               of the window (α > 0 expansion, α < 0 contraction, 1/s), and the extremum of the divergence profile.
  signal only  no flow involved: the peak and width of the rise increment ΔS(x) = S(peak) − S(trough), the
               position that starts rising first (onset latency), the peak of the decrement during the fall, and
               the peak of the signal profile itself.

Because u_x ∝ −(∂S/∂t)/(∂S/∂x) along A-P, the flow sign flip is expected at the peak of the *current* signal profile
(where ∂S/∂x = 0). ``flip_track`` follows both through a rise → fall cycle so that can be checked directly.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from .config import PX_UM, Config, ReleaseCfg


def _nanmean(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def smooth_profile(p: np.ndarray, sigma_um: float) -> np.ndarray:
    """NaN-aware Gaussian along the last axis (σ in µm); NaN where the profile has no support."""
    s = sigma_um / PX_UM
    if s <= 0:
        return np.asarray(p, float)
    m = np.isfinite(p)
    num = ndimage.gaussian_filter1d(np.where(m, p, 0.0), s, axis=-1, mode='nearest')
    den = ndimage.gaussian_filter1d(m.astype(float), s, axis=-1, mode='nearest')
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0.3, num / den, np.nan)


def peak_pos(p: np.ndarray, x: np.ndarray) -> float:
    """Position of the maximum of a profile, parabolic sub-bin refinement."""
    if not np.isfinite(p).any():
        return np.nan
    i = int(np.nanargmax(p))
    if 0 < i < p.size - 1 and np.isfinite(p[i - 1]) and np.isfinite(p[i + 1]):
        d = p[i - 1] - 2 * p[i] + p[i + 1]
        o = 0.5 * (p[i - 1] - p[i + 1]) / d if d < 0 else 0.0
        return float(x[i] + np.clip(o, -1, 1) * (x[1] - x[0]))
    return float(x[i])


def half_width(p: np.ndarray, x: np.ndarray, frac: float = 0.5) -> float:
    """Width (µm) of the contiguous region around the maximum where the profile ≥ ``frac`` × its maximum."""
    if not np.isfinite(p).any() or np.nanmax(p) <= 0:
        return np.nan
    i = int(np.nanargmax(p))
    ok = np.nan_to_num(p, nan=-np.inf) >= frac * p[i]
    a = b = i
    while a > 0 and ok[a - 1]:
        a -= 1
    while b < p.size - 1 and ok[b + 1]:
        b += 1
    return float((b - a + 1) * (x[1] - x[0]))


# ----------------------------------------------------------------------------- flow, 1-D
def step_score(u: np.ndarray, w: int, min_n: int = 3) -> np.ndarray:
    """score[i] = mean(u[i+1 … i+w]) − mean(u[i−w … i−1]) (NaN-aware; NaN if a side has < min_n values).
    > 0: u goes from − (front) to + (behind) across i = a source; < 0 = a sink."""
    f = np.isfinite(u)
    c = np.concatenate([[0.0], np.cumsum(np.where(f, u, 0.0))])
    n = np.concatenate([[0], np.cumsum(f)])
    i = np.arange(u.size)
    r0, r1 = np.clip(i + 1, 0, u.size), np.clip(i + 1 + w, 0, u.size)
    l0, l1 = np.clip(i - w, 0, u.size), np.clip(i, 0, u.size)
    nr, nl = n[r1] - n[r0], n[l1] - n[l0]
    with np.errstate(invalid='ignore', divide='ignore'):
        s = (c[r1] - c[r0]) / nr - (c[l1] - c[l0]) / nl
    s[(nr < min_n) | (nl < min_n)] = np.nan
    return s


def step_locate(u: np.ndarray, x: np.ndarray, sign: int, rc: ReleaseCfg) -> dict:
    """Source (sign = +1) or sink (−1) position of one u_x(x) profile: dict(x, score, x_step). ``x`` is the zero
    crossing of the smoothed profile nearest the best step (within step_um), or the step itself; NaN if the best
    step has the wrong sign. ``score`` = the velocity jump across it (µm/s, > 0 for the requested sign)."""
    w = max(2, int(round(rc.step_um / PX_UM)))
    us = smooth_profile(u, rc.smooth_um)
    s = sign * step_score(us, w)
    if not np.isfinite(s).any() or np.nanmax(s) <= 0:
        return dict(x=np.nan, score=np.nan, x_step=np.nan)
    i = int(np.nanargmax(s))
    v = sign * us
    j = np.flatnonzero(np.isfinite(v[:-1]) & np.isfinite(v[1:]) & (v[:-1] < 0) & (v[1:] >= 0))
    xz = x[j] + (x[j + 1] - x[j]) * (-v[j]) / (v[j + 1] - v[j]) if j.size else np.array([])
    near = xz[np.abs(xz - x[i]) <= rc.step_um] if xz.size else xz
    xs = float(near[np.argmin(np.abs(near - x[i]))]) if near.size else float(x[i])
    return dict(x=xs, score=float(s[i]), x_step=float(x[i]))


def locate(ux: np.ndarray, x: np.ndarray, sign: int, rc: ReleaseCfg, seed: int = 0) -> dict:
    """Position from the frames of one window (n, W) of the u_x kymograph, with a bootstrap over frames:
    dict(x, score, lo, hi (2.5 / 97.5 %), n)."""
    ux = np.asarray(ux, float)
    n = ux.shape[0]
    if n < rc.min_frames or not np.isfinite(ux).any():
        return dict(x=np.nan, score=np.nan, lo=np.nan, hi=np.nan, n=n)
    r = step_locate(_nanmean(ux, 0), x, sign, rc)
    lo = hi = np.nan
    if rc.n_boot > 0 and np.isfinite(r['x']):
        rng = np.random.default_rng(seed)
        bs = np.array([step_locate(_nanmean(ux[rng.integers(0, n, n)], 0), x, sign, rc)['x'] for _ in range(rc.n_boot)])
        if np.isfinite(bs).sum() >= 10:
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(x=r['x'], score=r['score'], lo=float(lo), hi=float(hi), n=n)


# ----------------------------------------------------------------------------- flow, 2-D
def focus(u_x: np.ndarray, u_y: np.ndarray, x_um: np.ndarray, y_um: np.ndarray, min_px: int = 30) -> dict:
    """Focus of expansion (α > 0) or contraction (α < 0) of the mean field of a window (n, H, W):
    u_x = α_x (x − x₀) and u_y = α_y (y − y₀), each a weighted line fit (weight = number of frames with an
    estimate). Returns dict(x0, y0, ax, ay (1/s), r2x, r2y, n_px)."""
    mx, my = _nanmean(u_x, 0), _nanmean(u_y, 0)
    w = np.isfinite(u_x).sum(0).astype(float)
    out = dict(x0=np.nan, y0=np.nan, ax=np.nan, ay=np.nan, r2x=np.nan, r2y=np.nan, n_px=int((w > 0).sum()))
    X, Y = np.meshgrid(x_um, y_um)
    for key, m, c in (('x', mx, X), ('y', my, Y)):
        ok = np.isfinite(m) & (w > 0)
        if ok.sum() < min_px:
            continue
        ww, cc, vv = w[ok], c[ok], m[ok]
        cm, vm = np.average(cc, weights=ww), np.average(vv, weights=ww)
        sxx = np.sum(ww * (cc - cm) ** 2)
        if sxx <= 0:
            continue
        a = np.sum(ww * (cc - cm) * (vv - vm)) / sxx
        res = vv - (vm + a * (cc - cm))
        tot = np.sum(ww * (vv - vm) ** 2)
        out[f'a{key}'] = float(a)
        out[f'{key}0'] = float(cm - vm / a) if a != 0 else np.nan
        out[f'r2{key}'] = float(1 - np.sum(ww * res ** 2) / tot) if tot > 0 else np.nan
    return out


def div_extremum(div: np.ndarray, x: np.ndarray, sign: int, rc: ReleaseCfg) -> float:
    """A-P position of the largest (sign = +1) or most negative (−1) mean divergence of a window (n, W)."""
    p = smooth_profile(_nanmean(div, 0), rc.smooth_um)
    return peak_pos(sign * p, x)


# ----------------------------------------------------------------------------- signal only
def _level(S: np.ndarray, f: int, pad: int) -> np.ndarray:
    return _nanmean(S[max(0, f - pad):f + pad + 1], 0)


def increment(S: np.ndarray, f0: int, f1: int, x: np.ndarray, rc: ReleaseCfg, pad: int = 2) -> dict:
    """ΔS(x) = S(f1) − S(f0) (each a ± pad-frame mean), smoothed: dict(profile, x_peak, width (µm at half maximum),
    sign (+1 rise, −1 fall; the peak is that of |ΔS| in the event's direction))."""
    d = smooth_profile(_level(S, f1, pad) - _level(S, f0, pad), rc.smooth_um)
    sgn = 1.0 if np.nansum(d) >= 0 else -1.0
    return dict(profile=d, x_peak=peak_pos(sgn * d, x), width=half_width(sgn * d, x), sign=sgn)


def onset_latency(S: np.ndarray, f0: int, f1: int, dt: float, x: np.ndarray, rc: ReleaseCfg, level: float = 0.1,
                  pad: int = 2) -> dict:
    """Time (s after f0) at which each position has completed ``level`` of its own rise, where the local rise is at
    least ``amp_frac`` × the largest. dict(lat (W,), x_first = position of the earliest onset (smoothed))."""
    a0, a1 = _level(S, f0, pad), _level(S, f1, pad)
    amp = smooth_profile(a1 - a0, rc.smooth_um)
    seg = smooth_profile(S[f0:f1 + 1], rc.smooth_um)
    with np.errstate(invalid='ignore', divide='ignore'):
        prog = (seg - a0[None]) / amp[None]
    lat = np.full(S.shape[1], np.nan)
    good = np.isfinite(amp) & (amp >= rc.amp_frac * np.nanmax(amp)) if np.isfinite(amp).any() else np.zeros(S.shape[1], bool)
    for j in np.flatnonzero(good):
        k = np.flatnonzero(np.nan_to_num(prog[:, j], nan=-1) >= level)
        if k.size:
            i = k[0]
            if i > 0 and np.isfinite(prog[i - 1, j]) and prog[i, j] > prog[i - 1, j]:
                lat[j] = (i - 1 + (level - prog[i - 1, j]) / (prog[i, j] - prog[i - 1, j])) * dt
            else:
                lat[j] = i * dt
    ls = smooth_profile(lat, rc.smooth_um)
    ls[~good] = np.nan
    return dict(lat=lat, x_first=peak_pos(-ls, x) if np.isfinite(ls).any() else np.nan, amp=amp)


def near(p: np.ndarray, x: np.ndarray, x_ref, win_um: float) -> np.ndarray:
    """The bump of the profile that ``x_ref`` sits on: start at x_ref, walk uphill to the nearest local maximum (at
    most ``win_um`` away), and keep the profile from there down to the first dip on each side (again at most win_um);
    everything else is blanked. So a brighter but separate region elsewhere along the head is not mixed in.
    Unchanged if x_ref is None / NaN."""
    if x_ref is None or not np.isfinite(x_ref) or not np.isfinite(p).any():
        return p
    q = np.where(np.isfinite(p), p, -np.inf)
    w = max(1, int(round(win_um / abs(x[1] - x[0]))))
    i0 = int(np.argmin(np.abs(x - x_ref)))
    i = i0
    while True:                                            # uphill
        j = i + 1 if (i + 1 < q.size and q[i + 1] > q[i] and q[i + 1] >= (q[i - 1] if i > 0 else -np.inf)) else \
            (i - 1 if (i > 0 and q[i - 1] > q[i]) else i)
        if j == i or abs(j - i0) > w:
            break
        i = j
    a = b = i
    while a > 0 and i - a < w and q[a - 1] <= q[a] and np.isfinite(q[a - 1]):
        a -= 1
    while b < q.size - 1 and b - i < w and q[b + 1] <= q[b] and np.isfinite(q[b + 1]):
        b += 1
    out = np.full(p.shape, np.nan)
    out[a:b + 1] = p[a:b + 1]
    return out


def profile_peak(S: np.ndarray, f: int, x: np.ndarray, rc: ReleaseCfg, pad: int = 2, x_ref=None) -> float:
    """A-P position of the maximum of the (smoothed) signal profile at frame f; with ``x_ref``, of the bump within
    ``rc.peak_win_um`` of it (so a brighter, unrelated region elsewhere along the head is not picked)."""
    return peak_pos(near(smooth_profile(_level(S, f, pad), rc.smooth_um), x, x_ref, rc.peak_win_um), x)


# ----------------------------------------------------------------------------- tables
def _window_rows(B, K, f0, f1, sign, rc, which, seed):
    x = K['x']
    U = B[which]
    sl = slice(int(f0), int(f1) + 1)
    r = locate(K['ux'][sl], x, sign, rc, seed)
    fo = focus(U['u_x'][sl], U['u_y'][sl], B['x_um'], B['y_um'])
    good = np.isfinite(fo['ax']) and np.sign(fo['ax']) == sign
    return dict(x_flow=r['x'], x_flow_lo=r['lo'], x_flow_hi=r['hi'], jump=r['score'],
                x_focus=fo['x0'] if good else np.nan, y_focus=fo['y0'] if good and np.sign(fo['ay']) == sign else np.nan,
                alpha_x=fo['ax'], alpha_y=fo['ay'], r2_focus=fo['r2x'], x_div=div_extremum(K['div'][sl], x, sign, rc))


def rise_table(B: dict, K: dict, EV: dict, cfg: Config | None = None, which: str = 'u') -> pd.DataFrame:
    """One row per used rise: source position by every estimator.

    x_flow [lo, hi], jump (µm/s across the source), x_focus, y_focus, alpha_x / alpha_y (1/s), x_div (flow);
    x_inc, w_inc (peak and half-maximum width of the rise increment), x_onset (first position to rise),
    x_peak0 / x_peak1 (signal-profile maximum at the trough / at the peak)."""
    cfg = Config() if cfg is None else cfg
    rc, x, S = cfg.release, K['x'], K['S']
    rows = []
    for k, e in enumerate(EV['used'][EV['used'].kind == 'rise'].itertuples()):
        r = dict(id=e.id, t0=e.t0, t1=e.t1, f0=int(e.f0), f1=int(e.f1), amp=e.amp, duration_s=e.duration_s)
        r.update(_window_rows(B, K, e.f0, e.f1, +1, rc, which, k))
        inc = increment(S, int(e.f0), int(e.f1), x, rc)
        r.update(x_inc=inc['x_peak'], w_inc=inc['width'], x_onset=onset_latency(S, int(e.f0), int(e.f1), B['dt'], x, rc)['x_first'],
                 x_peak0=profile_peak(S, int(e.f0), x, rc, x_ref=r['x_flow']), x_peak1=profile_peak(S, int(e.f1), x, rc, x_ref=r['x_flow']))
        rows.append(r)
    return pd.DataFrame(rows)


def fall_table(B: dict, K: dict, EV: dict, cfg: Config | None = None, which: str = 'u') -> pd.DataFrame:
    """One row per used fall: sink position over the first ``sink_win_s`` of the fall (f0 … fw).

    Flow columns as in ``rise_table`` (sink sign); x_dec, w_dec (peak / width of the signal lost over the window),
    x_peak0 / x_peak1 (signal-profile maximum at the peak / at the end of the window)."""
    cfg = Config() if cfg is None else cfg
    rc, x, S = cfg.release, K['x'], K['S']
    nw = int(round(rc.sink_win_s / B['dt']))
    rows = []
    for k, e in enumerate(EV['used'][EV['used'].kind == 'fall'].itertuples()):
        fw = int(min(e.f1, e.f0 + nw))
        r = dict(id=e.id, t0=e.t0, t1=e.t1, f0=int(e.f0), f1=int(e.f1), fw=fw, amp=e.amp, duration_s=e.duration_s)
        r.update(_window_rows(B, K, e.f0, fw, -1, rc, which, 1000 + k))
        dec = increment(S, int(e.f0), fw, x, rc)
        r.update(x_dec=dec['x_peak'], w_dec=dec['width'], x_peak0=profile_peak(S, int(e.f0), x, rc, x_ref=r['x_flow']),
                 x_peak1=profile_peak(S, fw, x, rc, x_ref=r['x_flow']))
        rows.append(r)
    return pd.DataFrame(rows)


def cycle_table(R: pd.DataFrame, Fa: pd.DataFrame, cyc: pd.DataFrame) -> pd.DataFrame:
    """Rise and following fall side by side: source (rise) and sink (fall) positions and their offsets
    (sink − source, µm; + = the sink lies posterior of the source)."""
    if not len(cyc) or not len(R) or not len(Fa):
        return pd.DataFrame()
    r, f = R.set_index('id'), Fa.set_index('id')
    rows = []
    for c in cyc.itertuples():
        if c.rise not in r.index or c.fall not in f.index:
            continue
        a, b = r.loc[c.rise], f.loc[c.fall]
        rows.append(dict(rise=c.rise, fall=c.fall, tp=c.tp, x_source=a.x_flow, x_sink=b.x_flow, offset_flow=b.x_flow - a.x_flow,
                         x_source_focus=a.x_focus, x_sink_focus=b.x_focus, offset_focus=b.x_focus - a.x_focus,
                         x_inc=a.x_inc, x_dec=b.x_dec, offset_signal=b.x_dec - a.x_inc,
                         x_peak_trough=a.x_peak0, x_peak_peak=a.x_peak1, x_peak_after=b.x_peak1,
                         peak_drift=b.x_peak1 - a.x_peak1, src_minus_inc=a.x_flow - a.x_inc,
                         sink_minus_peak=b.x_flow - 0.5 * (b.x_peak0 + b.x_peak1)))
    return pd.DataFrame(rows)


def paired_stats(v, n_boot: int = 2000, seed: int = 0) -> dict:
    """Median of per-event values with a bootstrap CI, the fraction > 0, and a sign-test / Wilcoxon p against 0."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return dict(n=int(v.size), median=float(np.median(v)) if v.size else np.nan, lo=np.nan, hi=np.nan,
                    frac_pos=float((v > 0).mean()) if v.size else np.nan, p_sign=np.nan, p_wilcoxon=np.nan)
    rng = np.random.default_rng(seed)
    bs = np.median(v[rng.integers(0, v.size, (n_boot, v.size))], 1)
    nz = v[v != 0]
    p_sign = stats.binomtest(int((nz > 0).sum()), nz.size, 0.5).pvalue if nz.size else np.nan
    try:
        p_w = stats.wilcoxon(v).pvalue
    except ValueError:
        p_w = np.nan
    return dict(n=int(v.size), median=float(np.median(v)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                frac_pos=float((v > 0).mean()), p_sign=float(p_sign), p_wilcoxon=float(p_w))


def summary(R: pd.DataFrame, Fa: pd.DataFrame, C: pd.DataFrame) -> pd.DataFrame:
    """Median [IQR] of each position estimate and the paired offsets (with CI and sign test)."""
    rows = []

    def pos(name, v):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        rows.append(dict(quantity=name, n=v.size, median=np.median(v) if v.size else np.nan,
                         q25=np.percentile(v, 25) if v.size else np.nan, q75=np.percentile(v, 75) if v.size else np.nan))
    for lab, T, cols in (('source', R, ('x_flow', 'x_focus', 'x_div', 'x_inc', 'x_onset', 'x_peak1')),
                         ('sink', Fa, ('x_flow', 'x_focus', 'x_div', 'x_dec', 'x_peak0', 'x_peak1'))):
        for c in cols:
            if len(T) and c in T:
                pos(f'{lab}: {c} (µm)', T[c])
    for c in ('offset_flow', 'offset_focus', 'offset_signal', 'peak_drift', 'src_minus_inc', 'sink_minus_peak'):
        if len(C) and c in C:
            s = paired_stats(C[c])
            rows.append(dict(quantity=f'paired: {c} (µm)', n=s['n'], median=s['median'], q25=s['lo'], q75=s['hi'],
                             frac_pos=s['frac_pos'], p_sign=s['p_sign'], p_wilcoxon=s['p_wilcoxon']))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- through a cycle
def flip_track(K: dict, f0: int, f1: int, dt: float, cfg: Config | None = None, x_ref=None) -> pd.DataFrame:
    """Frame by frame through f0 … f1: the dominant sign flip of u_x (running mean over ``track_s``), as a source
    (kind = +1) or a sink (−1), with its position and jump; the position of the signal-profile maximum (x_peak);
    and ``out`` = mean u_x · sign(x − x_peak) (> 0 spreading away from the peak, < 0 converging on it)."""
    cfg = Config() if cfg is None else cfg
    rc, x = cfg.release, K['x']
    h = max(0, int(round(0.5 * rc.track_s / dt)))
    rows = []
    for f in range(int(f0), int(f1) + 1):
        u = _nanmean(K['ux'][max(0, f - h):f + h + 1], 0)
        src, snk = step_locate(u, x, +1, rc), step_locate(u, x, -1, rc)
        kind = 0
        if np.isfinite(src['score']) or np.isfinite(snk['score']):
            kind = 1 if np.nan_to_num(src['score'], nan=-1) >= np.nan_to_num(snk['score'], nan=-1) else -1
        best = src if kind == 1 else snk
        xp = profile_peak(K['S'], f, x, rc, pad=h, x_ref=x_ref)
        with np.errstate(invalid='ignore'):
            out = _nanmean(u * np.sign(x - xp)) if np.isfinite(xp) and np.isfinite(u).any() else np.nan
        rows.append(dict(f=f, t=K['t'][f], kind=kind, x_flip=best['x'] if kind else np.nan, jump=best['score'] if kind else np.nan,
                         x_source=src['x'], x_sink=snk['x'], x_peak=xp, out=out))
    return pd.DataFrame(rows)


def flip_latency(tr: pd.DataFrame, tp: float) -> float:
    """Time (s, relative to the signal peak at ``tp``) at which ``out`` changes from spreading (> 0) to converging
    (< 0), nearest the peak. ≈ 0 is what a field that only reports the sign of ∂S/∂t would give."""
    o, t = tr['out'].to_numpy(float), tr['t'].to_numpy(float)
    j = np.flatnonzero(np.isfinite(o[:-1]) & np.isfinite(o[1:]) & (o[:-1] > 0) & (o[1:] <= 0))
    if not j.size:
        return np.nan
    tz = t[j] + (t[j + 1] - t[j]) * o[j] / (o[j] - o[j + 1])
    return float(tz[np.argmin(np.abs(tz - tp))] - tp)
