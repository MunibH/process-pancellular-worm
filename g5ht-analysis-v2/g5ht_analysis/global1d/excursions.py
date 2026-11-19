"""Rises and falls of the 1-D global signal: detection and per-event metrics.

An **excursion** is a monotone stretch of the smoothed signal between two extrema: a *rise* runs from a trough to the
next peak, a *fall* from a peak to the next trough. Three detectors, all on the same smoothed trace:

    find_peaks   the legacy rule (signal_behavior.find_events / decay_compare.falls_of): scipy ``find_peaks`` on the
                 trace and on its negative *independently* (prominence, minimum distance), then a fall = a peak and
                 the next trough with no other peak between (a rise likewise). With prominence alone, peaks and
                 troughs mostly alternate in the middle of a trace; what loses events is (i) the minimum distance,
                 which deletes the lower of two extrema closer than ``min_sep_s`` however deep the swing between
                 them (and the pairing then drops the stretch it bounded: ``n_dropped``), (ii) the heavy smoothing
                 it was used with (20 s in signal_behavior), (iii) the edges: no extremum is ever reported at the
                 first / last sample, so the first and last swing of every segment are lost, and (iv) in the
                 original ``falls_of`` (not here) NaN gaps were filled with the trace median, which can create or
                 hide extrema next to a long gap. Only falls were ever paired, and only amp / duration measured.
    zigzag       alternating turning points with hysteresis: a peak is confirmed once the trace has dropped by at
                 least ``delta`` below its running maximum, a trough once it has risen by ``delta`` above its running
                 minimum. Peaks and troughs alternate by construction, every confirmed rise / fall has amplitude
                 ≥ delta, and nothing depends on a minimum distance.
    derivative   runs of dS/dt beyond ± ``slope_thr`` (runs closer than ``merge_s`` merged), each extended outward to
                 the extrema of the smoothed trace and kept if its amplitude ≥ delta. Generalises the legacy
                 *decay* (decay_compare.decays_of: dm0/dt < −0.05 pooled SD/s). A slope threshold misses slow
                 swings whatever their amplitude, and the outward extension stops at the first wiggle.

Every extremum-to-extremum definition makes a swing that starts from (or ends in) a flat, noisy stretch look long:
the extremum lands wherever the noise happens to be highest / lowest. ``dur_10_90`` (and t50) do not have that problem.

``delta`` (the prominence threshold) is ``prominence`` × (SD of the smoothed trace | 1 | smoothed-noise SD) for
``prom_mode`` 'sd' | 'abs' | 'noise'. Extrema are never paired across a NaN gap longer than ``max_gap_s``.

Per-event metrics (``measure``), on the smoothed trace unless stated (units = the signal's units, s = seconds):
    t0, t1, duration_s        extremum-to-extremum (s from encounter); duration = t1 − t0
    y0, y1, amp               level at start / end and |y1 − y0|
    snr                       amp / SD of smoothed noise (validation-free estimate: white noise at the frame noise)
    t10, t50, t90             time (from t0) at which 10 / 50 / 90 % of the amplitude is completed (interpolated)
    dur_10_90                 t90 − t10: a duration that does not depend on where a flat extremum is placed
    shape                     t50 / duration: 0.5 = symmetric (linear or sigmoid), < 0.5 = front-loaded (exponential)
    slope_max, t_slope_max    max |dS/dt| inside the event (units/s; derivative window deriv_s) — the legacy
                              "decay rate" (decay_compare 'depth') — and when it happens (s from t0)
    slope_mean, slope_10_90   amp / duration and 0.8·amp / dur_10_90 (units/s)
    tau, tau_r2, lin_r2       exponential relaxation fit z(t) = b + A(1 − e^{−t/τ}) to the progress z = ±(y − y0)
                              (raw trace by default) from t10 on (``fit_from``; an exponential's τ does not depend
                              on where the fit starts, a flat stretch at the extremum does), its R² and the R² of a
                              straight line over the same samples; fit_x0 = where the fit starts (s from t0);
                              tau_ok = τ < tau_max_frac × the fitted span and R²(exp) ≥ R²(line): otherwise the
                              event is effectively linear and τ is not a measurement (summaries use tau_ok only)
    tau_over_dur              τ / duration: ≫ 1 means the event is effectively linear, ≈ 0.3 means it is done in ~3τ
    frac_forward/pause/reverse, vel_mean   behaviour inside the event
    n_rev_on, rev_within_h, t_first_rev   reversal onsets inside, whether one starts within horizon_s of t0, latency
    prev_amp, next_amp, gap_prev_s        the adjacent opposite excursion's amplitude, time since the previous one
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..common.signals import fill_short_gaps, lowpass, runs, savgol, segments
from .config import Config, DetectCfg, MetricsCfg

KINDS = ('rise', 'fall')
SIGN = {'rise': 1, 'fall': -1}
EVENT_COLS = ['id', 'kind', 'i0', 'i1', 't0', 't1', 'duration_s', 'y0', 'y1', 'amp', 'complete', 'short', 'seg']


# ----------------------------------------------------------------------------- the trace
def frame_noise(y: np.ndarray) -> float:
    """Frame-to-frame noise SD: MAD of the first difference / √2 (white-noise estimate, robust to slow changes)."""
    d = np.diff(np.asarray(y, float))
    d = d[np.isfinite(d)]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) if d.size else np.nan


def smooth(y: np.ndarray, dt: float, dc: DetectCfg) -> np.ndarray:
    """The trace the detectors run on: gaps ≤ max_gap_s interpolated, then ``dc.smoother`` over ``dc.smooth_s``."""
    yf = fill_short_gaps(np.asarray(y, float), int(round(dc.max_gap_s / dt)))
    if dc.smoother == 'savgol':
        return savgol(yf, int(round(dc.smooth_s / dt)), dt)
    if dc.smoother == 'lowpass':
        return lowpass(yf, dt, 1.0 / dc.smooth_s, max_gap_s=dc.max_gap_s)
    if dc.smoother == 'none':
        return yf
    raise ValueError(f'smoother {dc.smoother!r}: savgol | lowpass | none')


def derivative(y: np.ndarray, dt: float, dc: DetectCfg) -> np.ndarray:
    """dS/dt: Savitzky–Golay derivative over ``deriv_s`` of the gap-filled raw trace (as the legacy decays)."""
    yf = fill_short_gaps(np.asarray(y, float), int(round(dc.max_gap_s / dt)))
    return savgol(yf, int(round(dc.deriv_s / dt)), dt, deriv=1)


def smoothing_gain(dt: float, dc: DetectCfg, n: int = 4000, seed: int = 0) -> float:
    """SD of white noise (SD 1) after ``smooth``: the factor from frame noise to smoothed noise."""
    e = np.random.default_rng(seed).standard_normal(n)
    return float(np.nanstd(smooth(e, dt, dc)))


def unit(s: np.ndarray, y: np.ndarray, dt: float, dc: DetectCfg) -> float:
    """What 1 'prominence' means under ``dc.prom_mode`` (signal units)."""
    if dc.prom_mode == 'abs':
        return 1.0
    if dc.prom_mode == 'sd':
        return float(np.nanstd(s))
    if dc.prom_mode == 'noise':
        return frame_noise(y) * smoothing_gain(dt, dc)
    raise ValueError(f'prom_mode {dc.prom_mode!r}: sd | abs | noise')


# ----------------------------------------------------------------------------- detectors (one finite segment each)
def _zigzag(s: np.ndarray, delta: float) -> list:
    """Alternating extrema [(index, +1 peak | -1 trough, confirmed)] of a finite 1-D array with hysteresis
    ``delta``. The last extremum is unconfirmed (the trace never retraced by delta after it)."""
    n = s.size
    if n < 2:
        return []
    out = []
    hi = lo = s[0]
    ihi = ilo = 0
    mode = 0
    for i in range(1, n):
        x = s[i]
        if mode == 0:
            if x > hi:
                hi, ihi = x, i
            if x < lo:
                lo, ilo = x, i
            if x - lo >= delta and ilo < i:
                out.append((ilo, -1, True)); mode = 1; hi, ihi = x, i
            elif hi - x >= delta and ihi < i:
                out.append((ihi, 1, True)); mode = -1; lo, ilo = x, i
        elif mode == 1:
            if x > hi:
                hi, ihi = x, i
            elif hi - x >= delta:
                out.append((ihi, 1, True)); mode = -1; lo, ilo = x, i
        else:
            if x < lo:
                lo, ilo = x, i
            elif x - lo >= delta:
                out.append((ilo, -1, True)); mode = 1; hi, ihi = x, i
    if mode == 1:
        out.append((ihi, 1, False))
    elif mode == -1:
        out.append((ilo, -1, False))
    return out


def _find_peaks_pairs(s: np.ndarray, delta: float, dist: int) -> tuple:
    """Legacy pairing. Returns (extrema list as in _zigzag with confirmed=True, pairs [(i0, i1, kind)], n dropped)."""
    from scipy.signal import find_peaks
    pk, _ = find_peaks(s, prominence=delta, distance=max(1, dist))
    tr, _ = find_peaks(-s, prominence=delta, distance=max(1, dist))
    pairs, dropped = [], 0
    for a, b, kind in ((pk, tr, 'fall'), (tr, pk, 'rise')):
        for p in a:
            nxt = b[b > p]
            if not nxt.size:
                continue
            if np.any((a > p) & (a < nxt[0])):
                dropped += 1                      # another extremum of the same type first: legacy drops this one
                continue
            pairs.append((int(p), int(nxt[0]), kind))
    ext = sorted([(int(i), 1, True) for i in pk] + [(int(i), -1, True) for i in tr])
    return ext, pairs, dropped


def _derivative_pairs(s: np.ndarray, ds: np.ndarray, thr: float, delta: float, merge: int) -> tuple:
    pairs = set()
    for sign, kind in ((1, 'rise'), (-1, 'fall')):
        m = np.isfinite(ds) & (sign * ds > thr)
        rr = runs(m)
        merged = []
        for a, b in rr:
            if merged and a - merged[-1][1] < merge:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        for a, b in merged:
            i0, i1 = a, b - 1
            while i0 > 0 and sign * (s[i0] - s[i0 - 1]) > 0:
                i0 -= 1
            while i1 < s.size - 1 and sign * (s[i1 + 1] - s[i1]) > 0:
                i1 += 1
            if i1 > i0 and sign * (s[i1] - s[i0]) >= delta:
                pairs.add((i0, i1, kind))
    pairs = sorted(pairs)
    ext = sorted({(i0, -SIGN[k], True) for i0, i1, k in pairs} | {(i1, SIGN[k], True) for i0, i1, k in pairs})
    return ext, pairs, 0


# ----------------------------------------------------------------------------- detect
def detect(y: np.ndarray, dt: float, dc: DetectCfg, t: np.ndarray = None) -> dict:
    """Rises and falls of ``y`` (signal units, one sample per volume) under ``dc``.

    Returns dict(events = one row per excursion (EVENT_COLS), extrema = one row per turning point, s = smoothed
    trace, ds = derivative, delta = amplitude threshold (signal units), unit = what prominence 1 means,
    slope_thr = derivative threshold (units/s), n_dropped = extrema the legacy pairing discarded, cfg = dc)."""
    y = np.asarray(y, float)
    t = np.arange(y.size) * dt if t is None else np.asarray(t, float)
    s = smooth(y, dt, dc)
    ds = derivative(y, dt, dc)
    u = unit(s, y, dt, dc)
    delta = dc.prominence * u
    thr = dc.slope_thr * u
    rows, erows, dropped = [], [], 0
    min_len = max(5, int(round(2 * dc.smooth_s / dt)) if dc.smoother != 'none' else 5)
    for k, (a, b) in enumerate(segments(np.isfinite(s), min_len)):
        seg = s[a:b]
        if dc.method == 'zigzag':
            ext = _zigzag(seg, delta)
            pairs = [(e0[0], e1[0], 'rise' if e0[1] == -1 else 'fall') for e0, e1 in zip(ext[:-1], ext[1:])]
            conf = {e[0]: e[2] for e in ext}
        elif dc.method == 'find_peaks':
            ext, pairs, nd = _find_peaks_pairs(seg, delta, int(round(dc.min_sep_s / dt)))
            dropped += nd
            conf = {e[0]: True for e in ext}
        elif dc.method == 'derivative':
            ext, pairs, _ = _derivative_pairs(seg, ds[a:b], thr, delta, int(round(dc.merge_s / dt)))
            conf = {e[0]: True for e in ext}
        else:
            raise ValueError(f'method {dc.method!r}: zigzag | find_peaks | derivative')
        ne = int(round(dc.edge_s / dt))
        at_edge = lambda i: i < ne or i > b - a - 1 - ne                    # noqa: E731
        for i, typ, c in ext:
            erows.append({'i': a + i, 't': t[a + i], 'type': 'peak' if typ == 1 else 'trough', 'confirmed': c,
                          'edge': at_edge(i), 'seg': k, 'y': seg[i]})
        for i0, i1, kind in pairs:
            edge = at_edge(i0) or at_edge(i1)
            rows.append({'kind': kind, 'i0': a + i0, 'i1': a + i1, 't0': t[a + i0], 't1': t[a + i1],
                         'duration_s': (i1 - i0) * dt, 'y0': seg[i0], 'y1': seg[i1],
                         'amp': SIGN[kind] * (seg[i1] - seg[i0]),
                         'complete': bool(not edge and conf.get(i0, True) and conf.get(i1, True)), 'seg': k})
    ev = pd.DataFrame(rows, columns=[c for c in EVENT_COLS if c not in ('id', 'short')])
    ev = ev.sort_values(['t0', 'kind']).reset_index(drop=True)
    ev['short'] = ev['duration_s'] < dc.min_dur_s
    ev.insert(0, 'id', [f"{'R' if k == 'rise' else 'F'}{j:02d}" for j, k in
                        zip(ev.groupby('kind').cumcount() + 1, ev['kind'])] if len(ev) else [])
    return dict(events=ev[EVENT_COLS], extrema=pd.DataFrame(erows, columns=['i', 't', 'type', 'confirmed', 'edge', 'seg', 'y']),
                s=s, ds=ds, y=y, t=t, dt=dt, delta=delta, unit=u, slope_thr=thr, n_dropped=dropped, cfg=dc)


def kept(ev: pd.DataFrame, mc: MetricsCfg) -> pd.DataFrame:
    """The events summaries use: complete and long enough, per ``mc.exclude_*``."""
    m = np.ones(len(ev), bool)
    if mc.exclude_short and 'short' in ev:
        m &= ~ev['short'].to_numpy(bool)
    if mc.exclude_incomplete and 'complete' in ev:
        m &= ev['complete'].to_numpy(bool)
    return ev[m]


# ----------------------------------------------------------------------------- metrics
def _crossings(prog: np.ndarray, tt: np.ndarray, levels) -> list:
    out = []
    for lev in levels:
        k = np.flatnonzero(np.isfinite(prog) & (prog >= lev))
        if not k.size:
            out.append(np.nan)
            continue
        k = k[0]
        if k == 0:
            out.append(tt[0])
            continue
        p0, p1 = prog[k - 1], prog[k]
        out.append(tt[k - 1] + (lev - p0) / (p1 - p0) * (tt[k] - tt[k - 1]) if p1 != p0 else tt[k])
    return out


def exp_fit(x: np.ndarray, z: np.ndarray, amp: float, t50: float, dt: float) -> dict:
    """Fit z = b + A(1 − exp(−x/τ)) (A, τ > 0). Returns dict(tau, A, b, r2, lin_r2, params) (NaN when it fails)."""
    from scipy.optimize import curve_fit
    ok = np.isfinite(x) & np.isfinite(z)
    out = dict(tau=np.nan, A=np.nan, b=np.nan, r2=np.nan, lin_r2=np.nan)
    if ok.sum() < 6 or not np.isfinite(amp) or amp <= 0:
        return out
    x, z = x[ok], z[ok]
    dur = max(x[-1], dt)
    sst = np.sum((z - z.mean()) ** 2)
    if sst <= 0:
        return out
    c = np.polyfit(x, z, 1)
    out['lin_r2'] = 1 - np.sum((z - np.polyval(c, x)) ** 2) / sst
    f = lambda xx, A, tau, b: b + A * (1 - np.exp(-xx / tau))           # noqa: E731
    tau0 = float(np.clip((t50 if np.isfinite(t50) else dur / 2) / np.log(2), dt, 10 * dur))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            p, _ = curve_fit(f, x, z, p0=(amp, tau0, 0.0), bounds=([0, dt / 2, -amp], [20 * amp, 50 * dur, amp]),
                             maxfev=4000)
        out.update(A=p[0], tau=p[1], b=p[2], r2=1 - np.sum((z - f(x, *p)) ** 2) / sst)
    except Exception:  # noqa: BLE001
        pass
    return out


def measure(det: dict, D: pd.DataFrame, mc: MetricsCfg | None = None, noise_sd: float | None = None) -> pd.DataFrame:
    """The detection's event table with every metric of the module docstring. ``D`` = the ``Data.D`` table the
    trace came from (behaviour columns, ``rev``); ``noise_sd`` = smoothed-noise SD for ``snr`` (default: frame
    noise × smoothing gain)."""
    mc = MetricsCfg() if mc is None else mc
    ev = det['events'].copy()
    s, ds, y, t, dt = det['s'], det['ds'], det['y'], det['t'], det['dt']
    if noise_sd is None:
        noise_sd = frame_noise(y) * smoothing_gain(dt, det['cfg'])
    rev = D['rev'].to_numpy(float) if 'rev' in D else np.full(len(D), np.nan)
    ons = np.array([a for a, b in runs(rev == 1)], int)
    st = D['state'].to_numpy(float)
    vel = D['vel_lp'].to_numpy(float) if 'vel_lp' in D else D['velocity'].to_numpy(float)
    h = int(round(mc.horizon_s / dt))
    fit_src = y if mc.fit_on == 'raw' else s
    rows = []
    for r in ev.itertuples(index=False):
        sg = SIGN[r.kind]
        i0, i1 = int(r.i0), int(r.i1)
        sl = slice(i0, i1 + 1)
        tt = t[sl] - t[i0]
        prog = sg * (s[sl] - s[i0]) / r.amp if r.amp > 0 else np.full(i1 - i0 + 1, np.nan)
        t10, t50, t90 = (_crossings(prog, tt, mc.levels) + [np.nan] * 3)[:3]
        dsl = sg * ds[sl]
        j = int(np.nanargmax(dsl)) if np.isfinite(dsl).any() else None
        m = dict(snr=r.amp / noise_sd if noise_sd > 0 else np.nan, t10=t10, t50=t50, t90=t90,
                 dur_10_90=t90 - t10, shape=t50 / r.duration_s if r.duration_s > 0 else np.nan,
                 slope_max=dsl[j] if j is not None else np.nan, t_slope_max=tt[j] if j is not None else np.nan,
                 slope_mean=r.amp / r.duration_s if r.duration_s > 0 else np.nan,
                 slope_10_90=(mc.levels[-1] - mc.levels[0]) * r.amp / (t90 - t10) if np.isfinite(t90 - t10) and t90 > t10 else np.nan,
                 nan_frac=float(np.mean(~np.isfinite(y[sl]))))
        if mc.fit_exp:
            x0 = t10 if mc.fit_from == 't10' and np.isfinite(t10) else 0.0
            fm = tt >= x0 - 1e-9
            fx = exp_fit(tt[fm] - x0, sg * (fit_src[sl][fm] - s[i0]), r.amp, t50 - x0, dt)
            span = r.duration_s - x0
            m.update(tau=fx['tau'], tau_r2=fx['r2'], lin_r2=fx['lin_r2'], fit_A=fx['A'], fit_b=fx['b'], fit_x0=x0,
                     tau_over_dur=fx['tau'] / r.duration_s if r.duration_s > 0 else np.nan,
                     tau_ok=bool(np.isfinite(fx['tau']) and fx['tau'] < mc.tau_max_frac * span
                                 and fx['r2'] >= fx['lin_r2'] + mc.tau_min_r2_gain))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            stt = st[sl]
            for k, nm in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
                m[f'frac_{nm}'] = float(np.nanmean(np.where(np.isfinite(stt), stt == k, np.nan)))
            m['vel_mean'] = float(np.nanmean(vel[sl]))
        inside = ons[(ons >= i0) & (ons <= i1)]
        after = ons[(ons >= i0) & (ons <= i0 + h)]
        m.update(n_rev_on=int(inside.size), rev_within_h=bool(after.size), rev_at_start=bool(rev[i0] == 1),
                 t_first_rev=float(t[ons[ons >= i0][0]] - t[i0]) if (ons >= i0).any() else np.nan)
        rows.append(m)
    out = pd.concat([ev.reset_index(drop=True), pd.DataFrame(rows, index=range(len(ev)))], axis=1)
    # neighbours: the opposite excursion that ends where this one starts / starts where this one ends
    by_end = {(int(r.i1), r.kind): r.amp for r in out.itertuples()}
    by_start = {(int(r.i0), r.kind): r.amp for r in out.itertuples()}
    opp = {'rise': 'fall', 'fall': 'rise'}
    out['prev_amp'] = [by_end.get((int(r.i0), opp[r.kind]), np.nan) for r in out.itertuples()]
    out['next_amp'] = [by_start.get((int(r.i1), opp[r.kind]), np.nan) for r in out.itertuples()]
    out['gap_prev_s'] = out.groupby('kind')['t0'].diff()
    out.attrs.update(noise_sd=noise_sd, delta=det['delta'], unit=det['unit'], method=det['cfg'].method,
                     T_s=float(np.isfinite(y).sum() * dt))
    return out


def run(data, cfg: Config | None = None, **detect_overrides) -> tuple:
    """detect + measure on ``data.y`` (a ``global1d.data.Data``). Returns (detection dict, measured event table)."""
    cfg = data.cfg if cfg is None else cfg
    if detect_overrides:
        cfg = cfg.with_(detect=detect_overrides)
    det = detect(data.y, data.dt, cfg.detect, t=data.t)
    return det, measure(det, data.D, cfg.metrics)


# ----------------------------------------------------------------------------- summaries
SUMMARY_METRICS = {'amp': 'amplitude', 'duration_s': 'duration (s)', 'dur_10_90': '10–90 % duration (s)',
                   't50': 'half-time t50 (s)', 'shape': 't50 / duration', 'slope_max': 'max |dS/dt| (/s)',
                   'slope_mean': 'mean slope (/s)', 'tau': 'τ exp. fit (s)', 'tau_r2': 'R² exp. fit',
                   'lin_r2': 'R² line', 'snr': 'amp / smoothed noise', 'frac_reverse': 'time reversing (frac.)',
                   'n_rev_on': 'reversal onsets inside'}


def summary(ev: pd.DataFrame, mc: MetricsCfg | None = None, metrics=None) -> pd.DataFrame:
    """Median [IQR] per kind of each metric (complete, long-enough events per ``mc``), plus counts."""
    mc = MetricsCfg() if mc is None else mc
    metrics = metrics or [m for m in SUMMARY_METRICS if m in ev]
    k = kept(ev, mc)
    rows = {}
    for kind in KINDS:
        e = k[k.kind == kind]
        r = {'n (all detected)': int((ev.kind == kind).sum()), 'n (used)': len(e)}
        if 'tau_ok' in e:
            r['n with τ measured (tau_ok)'] = int(e['tau_ok'].sum())
        for m in metrics:
            v = (e.loc[e['tau_ok'].astype(bool), m] if m in ('tau', 'tau_r2') and 'tau_ok' in e else e[m]).astype(float).dropna()
            r[SUMMARY_METRICS.get(m, m)] = (f'{v.median():.3g} [{v.quantile(.25):.3g}, {v.quantile(.75):.3g}]'
                                            if len(v) else '—')
        if len(e):
            r['P(reversal within horizon)'] = f"{e['rev_within_h'].mean():.2f}"
        rows[kind] = r
    return pd.DataFrame(rows)
