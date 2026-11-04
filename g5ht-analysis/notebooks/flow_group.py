"""Per-worm 1-D projections, event-triggered 1-D velocity and release-spread analyses of the chosen flow estimator
(flow_methods ``stlk_bc``), and the group stage that pools them across worms.

Everything here reads the bench caches (``bench_<worm>_stlk_bc.npz``: the past-only / causal field is what is used,
so nothing leads the signal) and the events caches (``events_<worm>.npz``: onsets of encounter, 5-HT rises / falls,
forward / reverse onsets). Nulls are circular shifts of the onset train (as in flow.py's ETAs).

Per frame (``field_series``), on the *active* pixels (a vector is reported: gate open and texture above the noise):
  speed_q50    median |u| (µm/s)
  frac_active  fraction of the eroded support that is active
  net_ux/uy    mean u_x (posterior-ward +) / u_y (down +): a net drift of the signal
  out_ap/dv    mean of u_x·sign(x − x_c) / u_y·sign(y − y_c) with (x_c, y_c) the signal-weighted centroid: + = the
               signal is spreading away from its centre along A-P / D-V, − = contracting
1-D projections: A-P kymographs u_x(t, x) per dorsal / middle / ventral strip and D-V kymographs u_y(t, y) per
anterior / middle / posterior third (NaN-mean over the strip of the active pixels).
Release spread (``event_extent``): for each rise / fall / encounter, the active region's distance from its origin
(the active centroid when the event starts) vs time — how far and how fast the flow reaches — and the median speed
inside it.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import flow as fl  # noqa: E402
import flow_methods as fm  # noqa: E402

PX_UM = fl.PX_UM
METHOD = 'stlk_bc'
EVENT_KINDS = ('encounter', 'rise', 'fall', 'forward_on', 'reverse_on')
EVENT_WIN_S, EVENT_BASE_S = (-10.0, 30.0), (-10.0, -2.0)
N_SHIFT, MIN_SHIFT_S = 200, 60.0
ACTIVE_SPEED = 0.15                      # µm/s: a pixel counts as "flowing" in the spread analysis above this
EXTENTS_UM = (10.0, 20.0, 30.0, 45.0, 60.0)
SPREAD_KINDS = ('rise', 'fall', 'encounter')


# --------------------------------------------------------------------------- geometry helpers
def ap_thirds(support: np.ndarray, n: int = 3) -> np.ndarray:
    """(n,H,W) masks: anterior / middle / posterior thirds of the support's A-P extent."""
    cols = np.flatnonzero(support.any(0))
    edges = np.linspace(cols[0], cols[-1] + 1, n + 1).round().astype(int)
    out = np.zeros((n,) + support.shape, bool)
    for i in range(n):
        out[i, :, edges[i]:edges[i + 1]] = support[:, edges[i]:edges[i + 1]]
    return out


def dv_kymo(F: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(T,H) NaN-mean over x of a (T,H,W) field inside ``mask``."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.where(mask[None], F, np.nan), axis=2).astype(np.float32)


def signal_weights(X: np.ndarray, levels) -> np.ndarray:
    """Soft weight of the signal (0 below the gate's lower level, 1 above its upper level)."""
    g0, g1 = float(levels[0]), float(levels[1])
    return np.clip((np.nan_to_num(X, nan=g0) - g0) / max(g1 - g0, 1e-9), 0, 1).astype(np.float32)


# --------------------------------------------------------------------------- per-frame series and projections
def field_series(d: dict, causal: bool = True) -> pd.DataFrame:
    """Per-frame scalars of one bench cache (see the module docstring)."""
    F = d['causal'] if (causal and 'causal' in d) else d
    u_x, u_y, cls = F['u_x'], F['u_y'], F['cls']
    X, mask, ok = d['X'], d['mask'], d['ok']
    T, H, W = X.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    w = signal_weights(X, d['gate_levels']) * mask[None]
    wsum = np.maximum(w.sum((1, 2)), 1e-9)
    xc = (w * xx[None]).sum((1, 2)) / wsum
    yc = (w * yy[None]).sum((1, 2)) / wsum
    act = (cls > 0) & mask[None] & np.isfinite(u_x)
    sp = np.hypot(u_x, u_y)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        flat = lambda A: np.where(act, A, np.nan).reshape(T, -1)  # noqa: E731
        out = pd.DataFrame({'t': np.asarray(d['t'], float),
                            'speed_q50': np.nanmedian(flat(sp), 1), 'speed_q90': np.nanpercentile(flat(sp), 90, axis=1),
                            'frac_active': act[:, mask].mean(1),
                            'net_ux': np.nanmean(flat(u_x), 1), 'net_uy': np.nanmean(flat(u_y), 1),
                            'out_ap': np.nanmean(flat(u_x * np.sign(xx[None] - xc[:, None, None])), 1),
                            'out_dv': np.nanmean(flat(u_y * np.sign(yy[None] - yc[:, None, None])), 1),
                            'xc_um': fl.st.ap_um(xc) if hasattr(fl.st, 'ap_um') else xc * PX_UM, 'yc_um': yc * PX_UM,
                            'signal': np.nanmean(np.where(mask[None], X, np.nan).reshape(T, -1), 1)})
    out.loc[~ok, out.columns.difference(['t'])] = np.nan
    if d.get('D') is not None and 'state' in d['D']:
        out['state'] = d['D']['state'].to_numpy(float)
        out['vel_lp'] = d['D']['vel_lp'].to_numpy(float) if 'vel_lp' in d['D'] else np.nan
    return out


def projections(d: dict, causal: bool = True, n_strips: int = 3) -> dict:
    """A-P kymographs of u_x per D-V strip and D-V kymographs of u_y per A-P third (+ the signal's), active pixels."""
    F = d['causal'] if (causal and 'causal' in d) else d
    X, support, mask = d['X'], d['support'], d['mask']
    act = (F['cls'] > 0) & mask[None]
    K, strips = fm.strip_kymos(X, support, n_strips)
    thirds = ap_thirds(support, n_strips)
    ux = np.where(act, F['u_x'], np.nan)
    uy = np.where(act, F['u_y'], np.nan)
    return dict(K=K.astype(np.float32), strips=strips, thirds=thirds,
                ux_ap=np.stack([fl.ap_kymo(ux, strips[i]) for i in range(n_strips)]),
                uy_ap=np.stack([fl.ap_kymo(uy, strips[i]) for i in range(n_strips)]),
                K_dv=np.stack([dv_kymo(X, thirds[i]) for i in range(n_strips)]),
                uy_dv=np.stack([dv_kymo(uy, thirds[i]) for i in range(n_strips)]),
                ux_dv=np.stack([dv_kymo(ux, thirds[i]) for i in range(n_strips)]),
                ux_all=fl.ap_kymo(ux, mask), uy_all=dv_kymo(uy, mask), act_ap=fl.ap_kymo(act.astype(np.float32), mask))


# --------------------------------------------------------------------------- event-triggered averages with shift nulls
def _shift_onsets(ons: np.ndarray, T: int, rng, min_shift: int) -> np.ndarray:
    s = rng.integers(min_shift, max(min_shift + 1, T - min_shift))
    return (ons + s) % T


def eta(A: np.ndarray, ons: np.ndarray, dt: float, win_s=EVENT_WIN_S, base_s=EVENT_BASE_S, n_shift: int = N_SHIFT,
        min_shift_s: float = MIN_SHIFT_S, seed: int = 0, baseline: bool = False) -> dict:
    """Event-triggered mean of a (T,) series or (T,X) kymograph around onsets ``ons``: mean, SEM, n, tau (s), and the
    2.5 / 97.5 % band of the mean under ``n_shift`` circular shifts of the onset train (plus the shifted means
    themselves, for pooling across worms). ``baseline``: subtract the mean over base_s per event."""
    A = np.asarray(A, np.float32)
    T = A.shape[0]
    lo, hi = int(round(win_s[0] / dt)), int(round(win_s[1] / dt))
    tau = np.arange(lo, hi + 1) * dt
    ons = np.asarray(ons, int)
    rng = np.random.default_rng(seed)

    def mean_for(o):
        ix = fl._win_idx(o, T, lo, hi)
        if ix.size == 0:
            return np.full((hi - lo + 1,) + A.shape[1:], np.nan, np.float32), 0
        S = A[ix]
        if baseline:
            b0, b1 = int(round(base_s[0] / dt)) - lo, int(round(base_s[1] / dt)) - lo
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                S = S - np.nanmean(S[:, b0:b1 + 1], axis=1, keepdims=True)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(S, 0).astype(np.float32), int(ix.shape[0])
    m, n = mean_for(ons)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ix = fl._win_idx(ons, T, lo, hi)
        sem = (np.nanstd(A[ix], 0) / np.sqrt(max(n, 1))).astype(np.float32) if n else np.full_like(m, np.nan)
        windows = A[ix].astype(np.float32) if (n and A.ndim == 1) else None
    ms = int(round(min_shift_s / dt))
    null = np.stack([mean_for(_shift_onsets(ons, T, rng, ms))[0] for _ in range(n_shift)]) if (n_shift and n and T > 2 * ms + 2) else np.full((max(n_shift, 1),) + m.shape, np.nan, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        lo_b, hi_b = np.nanpercentile(null, 2.5, axis=0), np.nanpercentile(null, 97.5, axis=0)
    out = dict(mean=m, sem=sem, n=n, tau=tau.astype(np.float32), null_lo=lo_b.astype(np.float32), null_hi=hi_b.astype(np.float32),
               null=null.astype(np.float32))
    if windows is not None:
        out['windows'] = windows
    return out


SERIES_KEYS = ('speed_q50', 'frac_active', 'net_ux', 'net_uy', 'out_ap', 'out_dv', 'signal')


def event_etas(ser: pd.DataFrame, proj: dict, E: dict, dt: float, kinds=EVENT_KINDS, n_shift: int = N_SHIFT) -> dict:
    """ETAs of every series key (baseline-subtracted for the signed ones) and of the A-P u_x / D-V u_y kymographs."""
    out = {}
    for kd in kinds:
        ons = np.asarray(E['events'].get(kd, np.array([], int)), int)
        if ons.size == 0:
            continue
        o = {'n_events': int(ons.size)}
        for key in SERIES_KEYS:
            o[key] = eta(ser[key].to_numpy(np.float32), ons, dt, n_shift=n_shift, baseline=key in ('signal',))
        o['ux_ap'] = eta(proj['ux_all'], ons, dt, n_shift=min(n_shift, 60))
        o['uy_dv'] = eta(proj['uy_all'], ons, dt, n_shift=min(n_shift, 60))
        o['K_ap'] = eta(proj['K'].mean(0), ons, dt, n_shift=0, baseline=True)
        out[kd] = o
    return out


# --------------------------------------------------------------------------- release spread: extent and speed
def event_extent(d: dict, E: dict, kinds=SPREAD_KINDS, win_s=EVENT_WIN_S, thr: float = ACTIVE_SPEED, extents=EXTENTS_UM,
                 min_px: int = 20, causal: bool = True) -> pd.DataFrame:
    """For every event of the given kinds: per τ the flowing region (active ∧ |u| > thr): its area (µm²), its 90th
    percentile distance from the origin (µm; origin = centroid of the flowing region at the first τ ≥ 0 with ≥ min_px
    pixels, else the signal centroid at onset), its anterior / posterior reach along A-P, the median speed inside it
    and the mean outward A-P / D-V velocity; and the first τ at which the extent reaches each of ``extents``."""
    F = d['causal'] if (causal and 'causal' in d) else d
    u_x, u_y, cls = F['u_x'], F['u_y'], F['cls']
    X, mask, ok, dt = d['X'], d['mask'], d['ok'], float(d['dt'])
    T, H, W = X.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sp = np.hypot(u_x, u_y)
    act = (cls > 0) & mask[None] & (np.nan_to_num(sp) > thr)
    lo, hi = int(round(win_s[0] / dt)), int(round(win_s[1] / dt))
    wsig = signal_weights(X, d['gate_levels']) * mask[None]
    rows = []
    for kd in kinds:
        for j, on in enumerate(np.asarray(E['events'].get(kd, np.array([], int)), int)):
            if on + lo < 0 or on + hi >= T:
                continue
            # origin
            origin = None
            for tt in range(on, min(on + hi, T - 1) + 1):
                if ok[tt] and act[tt].sum() >= min_px:
                    origin = ndimage.center_of_mass(act[tt])
                    break
            if origin is None:
                w = wsig[on]
                if w.sum() > 0:
                    origin = ((w * yy).sum() / w.sum(), (w * xx).sum() / w.sum())
                else:
                    continue
            oy, ox = origin
            dist = np.hypot(yy - oy, xx - ox) * PX_UM
            for k_ in range(lo, hi + 1):
                tt = on + k_
                a = act[tt] if ok[tt] else np.zeros_like(mask)
                n = int(a.sum())
                if n >= min_px:
                    dd = dist[a]
                    ext = float(np.percentile(dd, 90))
                    x_rel = (xx[a] - ox) * PX_UM
                    rows.append(dict(kind=kd, event=j, onset=int(on), tau=k_ * dt, area_um2=n * PX_UM ** 2, extent_um=ext,
                                     reach_ant=float(np.percentile(x_rel, 5)), reach_post=float(np.percentile(x_rel, 95)),
                                     speed_q50=float(np.nanmedian(sp[tt][a])), speed_q90=float(np.nanpercentile(sp[tt][a], 90)),
                                     out_ap=float(np.nanmean(u_x[tt][a] * np.sign(xx[a] - ox))), out_dv=float(np.nanmean(u_y[tt][a] * np.sign(yy[a] - oy))),
                                     origin_x_um=float(ox * PX_UM), origin_y_um=float(oy * PX_UM)))
                else:
                    rows.append(dict(kind=kd, event=j, onset=int(on), tau=k_ * dt, area_um2=n * PX_UM ** 2, extent_um=np.nan, reach_ant=np.nan,
                                     reach_post=np.nan, speed_q50=np.nan, speed_q90=np.nan, out_ap=np.nan, out_dv=np.nan,
                                     origin_x_um=float(ox * PX_UM), origin_y_um=float(oy * PX_UM)))
    df = pd.DataFrame(rows)
    return df


def time_to_extent(df: pd.DataFrame, extents=EXTENTS_UM) -> pd.DataFrame:
    """First τ ≥ 0 at which each event's extent reaches d, for every d in ``extents`` (NaN if never)."""
    rows = []
    if not len(df):
        return pd.DataFrame(columns=['kind', 'event', 'extent_um', 'tau_s'])
    for (kd, ev), g in df.groupby(['kind', 'event']):
        g = g[g['tau'] >= 0].sort_values('tau')
        for dx in extents:
            hit = g[g['extent_um'] >= dx]
            rows.append(dict(kind=kd, event=ev, extent_um=dx, tau_s=float(hit['tau'].iloc[0]) if len(hit) else np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- event-averaged fields
FIELD_WIN_S = (0.0, 20.0)


def event_fields(d: dict, E: dict, kinds=EVENT_KINDS, win_s=FIELD_WIN_S, causal: bool = True, min_n: int = 3) -> dict:
    """For each event kind: the field over the window ``win_s`` after every onset, summarised per pixel as the vector
    mean, the component-wise median and the vector of largest speed (``max``), with the mean signal over the same
    frames and the number of frames per pixel (a pixel needs ≥ min_n defined samples)."""
    F = d['causal'] if (causal and 'causal' in d) else d
    u_x, u_y, cls = F['u_x'], F['u_y'], F['cls']
    X, mask, ok, dt = d['X'], d['mask'], d['ok'], float(d['dt'])
    T = X.shape[0]
    lo, hi = int(round(win_s[0] / dt)), int(round(win_s[1] / dt))
    out = {}
    for kd in kinds:
        ons = np.asarray(E['events'].get(kd, np.array([], int)), int)
        if ons.size == 0:
            continue
        ix = fl._win_idx(ons, T, lo, hi).ravel()
        ix = ix[ok[ix]]
        if ix.size == 0:
            continue
        act = (cls[ix] > 0) & mask[None]
        ux = np.where(act, u_x[ix], np.nan)
        uy = np.where(act, u_y[ix], np.nan)
        sp = np.hypot(ux, uy)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            n = act.sum(0)
            good = n >= min_n
            mean_x, mean_y = np.nanmean(ux, 0), np.nanmean(uy, 0)
            med_x, med_y = np.nanmedian(ux, 0), np.nanmedian(uy, 0)
            imax = np.nanargmax(np.where(np.isfinite(sp), sp, -1), axis=0)
            max_x = np.take_along_axis(ux, imax[None], 0)[0]
            max_y = np.take_along_axis(uy, imax[None], 0)[0]
            sig = np.nanmean(np.where(mask[None], X[ix], np.nan), 0)
        f = lambda A: np.where(good, A, np.nan).astype(np.float16)  # noqa: E731
        out[kd] = dict(n_events=int(ons.size), n_frames=int(ix.size), n=n.astype(np.int16),
                       mean_x=f(mean_x), mean_y=f(mean_y), median_x=f(med_x), median_y=f(med_y), max_x=f(max_x), max_y=f(max_y),
                       signal=sig.astype(np.float16), win_s=np.array(win_s, np.float32))
    return out


# --------------------------------------------------------------------------- per-worm summary and group stage
def worm_summary(name: str, cache_dir: str = fl.CACHE_DIR, method: str = METHOD, log=print) -> dict:
    t0 = time.time()
    d = fm.load_bench(name, method, cache_dir)
    E = fl.load_events(name, cache_dir)
    ser = field_series(d)
    proj = projections(d)
    out = dict(name=name, method=method, dt=float(d['dt']), t=np.asarray(d['t'], np.float32), enc=d.get('enc'), series=ser, proj=proj,
               scores=d['scores'], gate_levels=np.asarray(d['gate_levels'], np.float32), s_lo=float(d['s_lo']), s_hi=float(d['s_hi']),
               lag_s=float(d['causal'].get('lag_s', np.nan)) if 'causal' in d else np.nan, support=d['support'], mask=d['mask'],
               rfp=d.get('rfp', {}).get('scores', {}), null=d.get('null', {}).get('scores', {}))
    sp = ser['speed_q50'].to_numpy(float)
    st_ = ser['state'].to_numpy(float) if 'state' in ser else np.full(sp.size, np.nan)
    out['stats'] = dict(speed_q50=float(np.nanmedian(sp)), frac_active=float(np.nanmean(ser['frac_active'])),
                        net_ux=float(np.nanmean(ser['net_ux'])), out_ap=float(np.nanmean(ser['out_ap'])), out_dv=float(np.nanmean(ser['out_dv'])),
                        **{f'speed_{nm}': float(np.nanmedian(sp[st_ == sv])) if np.any(st_ == sv) else np.nan for sv, nm in fl.STATES.items()})
    if E is not None:
        out['events'] = {k: np.asarray(v, int) for k, v in E['events'].items()}
        out['eta'] = event_etas(ser, proj, E, out['dt'])
        out['extent'] = event_extent(d, E)
        out['time_to'] = time_to_extent(out['extent'])
        out['fields'] = event_fields(d, E)
    log(f'  [{name}] {method}: speed q50 {out["stats"]["speed_q50"]:.3f} µm/s, active {out["stats"]["frac_active"]:.2f}, '
        f'outward A-P {out["stats"]["out_ap"]:+.3f}, D-V {out["stats"]["out_dv"]:+.3f}; {len(out.get("extent", []))} spread rows; {time.time() - t0:.0f}s')
    return out


def pool_eta(items: list) -> dict:
    """Pool per-worm ETAs of one key: mean of the worm means (tau from the first), per-worm means kept, pooled null
    = per-shift average across worms (the j-th shifted mean of every worm averaged) → 95 % band."""
    items = [e for e in items if e is not None and e['n'] > 0]
    if not items:
        return None
    tau = items[0]['tau']
    M = np.stack([e['mean'] for e in items])
    nulls = [e['null'] for e in items if np.isfinite(e['null']).any()]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(M, 0)
        if nulls:
            n_min = min(n.shape[0] for n in nulls)
            N = np.nanmean(np.stack([n[:n_min] for n in nulls]), 0)
            lo, hi = np.nanpercentile(N, 2.5, axis=0), np.nanpercentile(N, 97.5, axis=0)
        else:
            lo = hi = np.full_like(mean, np.nan)
    return dict(tau=tau, mean=mean.astype(np.float32), worms=M.astype(np.float32), n=[e['n'] for e in items],
                null_lo=lo.astype(np.float32), null_hi=hi.astype(np.float32))


def run_bench_group(names, cache_dir: str = fl.CACHE_DIR, method: str = METHOD, log=print) -> dict:
    """Group stage: per-worm summaries (series, projections, ETAs, spread) and the pooled ETAs / spread tables."""
    worms = {}
    for n in names:
        if os.path.exists(fm.bench_path(n, method, cache_dir)):
            worms[n] = worm_summary(n, cache_dir, method, log)
        else:
            log(f'  [{n}] no {method} bench cache — skipped')
    if not worms:
        raise FileNotFoundError('no bench caches')
    pooled = {}
    for kd in EVENT_KINDS:
        have = [w for w in worms.values() if 'eta' in w and kd in w['eta']]
        if not have:
            continue
        pooled[kd] = {'n_events': int(sum(w['eta'][kd]['n_events'] for w in have)), 'worms': [w['name'] for w in have]}
        for key in SERIES_KEYS:                       # scalars only: the A-P / D-V axes are not registered across worms
            pooled[kd][key] = pool_eta([w['eta'][kd].get(key) for w in have])
            # pooled over events (all worms' event windows together): mean and SEM over events
            wins = [w['eta'][kd][key]['windows'] for w in have if w['eta'][kd].get(key) is not None and 'windows' in w['eta'][kd][key]]
            if wins and pooled[kd][key] is not None:
                Wn = np.concatenate(wins)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    pooled[kd][key]['ev_mean'] = np.nanmean(Wn, 0).astype(np.float32)
                    pooled[kd][key]['ev_sem'] = (np.nanstd(Wn, 0) / np.sqrt(np.maximum(np.isfinite(Wn).sum(0), 1))).astype(np.float32)
                    pooled[kd][key]['ev_n'] = int(Wn.shape[0])
    ext = pd.concat([w['extent'].assign(worm=w['name']) for w in worms.values() if 'extent' in w and len(w['extent'])], ignore_index=True) if any('extent' in w for w in worms.values()) else pd.DataFrame()
    tto = pd.concat([w['time_to'].assign(worm=w['name']) for w in worms.values() if 'time_to' in w and len(w['time_to'])], ignore_index=True) if any('time_to' in w for w in worms.values()) else pd.DataFrame()
    rows = []
    for w in worms.values():
        sc = w['scores']
        rows.append(dict(worm=w['name'], **w['stats'], r2fit_k8=sc.get('r2fit_u_k8', np.nan), r2fit_k8_lo=sc.get('r2fit_u_k8_lo', np.nan),
                         r2fit_k8_hi=sc.get('r2fit_u_k8_hi', np.nan), null_r2fit=w['null'].get('r2fit_u_k8', np.nan), null_r2fit_sd=w['null'].get('r2fit_u_k8_sd', np.nan),
                         rfp_r2fit=w['rfp'].get('r2fit_u_k8', np.nan), rfp_speed=w['rfp'].get('speed', {}).get('q50', np.nan), ratio_rfp=w['rfp'].get('ratio_q50', np.nan),
                         ang_change=sc['stab']['ang_q50'], lag_s=w['lag_s'], n_rise=int(w.get('events', {}).get('rise', np.array([])).size),
                         n_fall=int(w.get('events', {}).get('fall', np.array([])).size), n_reverse=int(w.get('events', {}).get('reverse_on', np.array([])).size)))
    tab = pd.DataFrame(rows)
    log(tab.round(3).to_string(index=False))
    return dict(names=list(worms), method=method, worms=worms, pooled=pooled, extent=ext, time_to=tto, table=tab, git=fl.git_hash(),
                params=dict(active_speed=ACTIVE_SPEED, extents=np.array(EXTENTS_UM), win_s=np.array(EVENT_WIN_S), n_shift=N_SHIFT))


def group_path(cache_dir: str = fl.CACHE_DIR, method: str = METHOD) -> str:
    return os.path.join(cache_dir, f'bench_group_{method}.npz')


def load_group(cache_dir: str = fl.CACHE_DIR, method: str = METHOD) -> dict | None:
    p = group_path(cache_dir, method)
    if not os.path.exists(p):
        return None
    G = fl.load_npz(p)
    for w in G['worms'].values():
        for k in ('support', 'mask'):
            w[k] = np.asarray(w[k], bool)
        if 'proj' in w:
            for k in ('strips', 'thirds'):
                w['proj'][k] = np.asarray(w['proj'][k], bool)
    return G
