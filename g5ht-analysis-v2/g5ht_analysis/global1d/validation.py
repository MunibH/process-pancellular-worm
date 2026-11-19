"""Is the rise / fall detection trustworthy on this recording? Four checks, all cheap (one worm, seconds):

    noise_floor       how large are excursions of pure noise after the same smoothing? Noise = white noise at the
                      frame-to-frame noise level, or AR(1) noise matched to the residual (raw − smoothed), with the
                      recording's NaN pattern. Every turning-point pair (delta → 0) of real and noise traces gives an
                      amplitude distribution; the false-positive rate is the number of noise events per minute that
                      pass the actual threshold.
    sweep             the detection on a grid of smoothing windows × prominences: counts and median metrics. A good
                      setting sits on a plateau, not on a cliff.
    robustness        for every event of the chosen setting, the fraction of grid settings (and methods) that find
                      an overlapping event of the same kind (interval IoU ≥ ``iou_min``), and how much its start /
                      end move when they do.
    match / compare   pair the events of two detections by overlap; agreement tables between methods.
    legacy            the legacy functions themselves (decay_compare.falls_of / decays_of, signal_behavior.find_events)
                      run on the same trace, for side-by-side comparison with their re-implementation here.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd

from . import excursions as X
from .config import Config, MetricsCfg


# ----------------------------------------------------------------------------- noise floor
def _ar1(n: int, sd: float, phi: float, rng) -> np.ndarray:
    e = rng.standard_normal(n) * sd * np.sqrt(max(1e-9, 1 - phi ** 2))
    x = np.empty(n)
    x[0] = rng.standard_normal() * sd
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def _all_amplitudes(s: np.ndarray) -> np.ndarray:
    """Amplitudes of every excursion between consecutive local extrema (zigzag with delta → 0) of each finite segment."""
    from ..common.signals import segments
    out = []
    for a, b in segments(np.isfinite(s), 5):
        ext = X._zigzag(s[a:b], 1e-12)
        out += [abs(s[a + e1[0]] - s[a + e0[0]]) for e0, e1 in zip(ext[:-1], ext[1:])]
    return np.array(out)


def noise_floor(data, cfg: Config | None = None, model: str = 'ar1', n_sur: int = 50, seed: int = 0) -> dict:
    """Noise-only surrogates detected exactly like the data (same smoothing, same absolute threshold delta).

    Returns dict(model, sigma (noise SD per frame), phi (AR(1) coefficient; 0 for white), sd_smooth (noise SD after
    smoothing), delta (threshold), real_amps / noise_amps (every turning-point pair), fp_per_min (noise events per
    minute above delta, mean over surrogates), real_per_min, amp95 (95th percentile of noise amplitudes),
    n_sur)."""
    cfg = data.cfg if cfg is None else cfg
    dc = cfg.detect
    y, dt = data.y, data.dt
    det = X.detect(y, dt, dc, t=data.t)
    s = det['s']
    if model == 'white':
        sigma, phi = X.frame_noise(y), 0.0
    elif model == 'ar1':
        r = y - s
        r = r - np.nanmean(r)
        ok = np.isfinite(r[:-1]) & np.isfinite(r[1:])
        sigma = float(np.nanstd(r))
        phi = float(np.clip(np.corrcoef(r[:-1][ok], r[1:][ok])[0, 1], 0, 0.99)) if ok.sum() > 10 else 0.0
    else:
        raise ValueError("model: 'white' | 'ar1'")
    rng = np.random.default_rng(seed)
    nanmask = ~np.isfinite(y)
    noise_amps, fp, sds = [], [], []
    minutes = np.isfinite(y).sum() * dt / 60
    dc_abs = cfg.with_(detect=dict(prom_mode='abs', prominence=det['delta'],
                                   slope_thr=det['slope_thr'])).detect
    for _ in range(n_sur):
        e = _ar1(y.size, sigma, phi, rng) if phi > 0 else rng.standard_normal(y.size) * sigma
        e[nanmask] = np.nan
        dn = X.detect(e, dt, dc_abs)
        sds.append(np.nanstd(dn['s']))
        noise_amps.append(_all_amplitudes(dn['s']))
        fp.append(len(dn['events']) / minutes)
    ev = det['events']
    na = np.concatenate(noise_amps) if noise_amps else np.array([])
    return dict(model=model, sigma=sigma, phi=phi, sd_smooth=float(np.mean(sds)), delta=det['delta'],
                real_amps=_all_amplitudes(s), noise_amps=na, fp_per_min=float(np.mean(fp)),
                real_per_min=len(ev) / minutes, amp95=float(np.percentile(na, 95)) if na.size else np.nan,
                amp_max=float(np.max(na)) if na.size else np.nan, n_sur=n_sur)


def noise_table(nf: dict) -> pd.Series:
    return pd.Series({'noise model': nf['model'], 'noise SD per frame': round(nf['sigma'], 4),
                      'AR(1) φ': round(nf['phi'], 3), 'noise SD after smoothing': round(nf['sd_smooth'], 4),
                      'threshold δ (units)': round(nf['delta'], 4),
                      'δ / smoothed noise SD': round(nf['delta'] / nf['sd_smooth'], 1) if nf['sd_smooth'] > 0 else np.nan,
                      'noise excursion amp, 95th pct': round(nf['amp95'], 4),
                      'noise excursion amp, max': round(nf['amp_max'], 4),
                      'false events / min (noise only)': round(nf['fp_per_min'], 3),
                      'detected events / min (data)': round(nf['real_per_min'], 3)})


# ----------------------------------------------------------------------------- sweep
SWEEP_SMOOTH = (2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0)
SWEEP_PROM = (0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5)


def sweep(data, cfg: Config | None = None, smooth_grid=SWEEP_SMOOTH, prom_grid=SWEEP_PROM, methods=None,
          fit_exp: bool = True) -> pd.DataFrame:
    """One row per (method, smooth_s, prominence, kind): counts and median metrics of the kept events."""
    cfg = data.cfg if cfg is None else cfg
    methods = methods or [cfg.detect.method]
    mc = MetricsCfg(**{**cfg.metrics.__dict__, 'fit_exp': fit_exp})
    rows = []
    for m, sm_, pr in itertools.product(methods, smooth_grid, prom_grid):
        c = cfg.with_(detect=dict(method=m, smooth_s=float(sm_), prominence=float(pr)))
        det = X.detect(data.y, data.dt, c.detect, t=data.t)
        ev = X.measure(det, data.D, mc)
        k = X.kept(ev, mc)
        if 'tau_ok' in k:
            k = k.assign(tau=k.tau.where(k.tau_ok.astype(bool)), tau_r2=k.tau_r2.where(k.tau_ok.astype(bool)))
        for kind in X.KINDS:
            e = k[k.kind == kind]
            rows.append({'method': m, 'smooth_s': sm_, 'prominence': pr, 'kind': kind, 'n': len(e),
                         'n_all': int((ev.kind == kind).sum()), 'delta': det['delta'],
                         **{f'med_{q}': float(e[q].median()) if len(e) and q in e else np.nan
                            for q in ('amp', 'duration_s', 'dur_10_90', 't50', 'slope_max', 'tau', 'tau_r2')}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- matching
def iou(a0, a1, b0, b1) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def match(ev_a: pd.DataFrame, ev_b: pd.DataFrame, iou_min: float = 0.5) -> pd.DataFrame:
    """For each event of ``ev_a``: the best-overlapping event of the same kind in ``ev_b`` (IoU of [t0, t1]),
    its id, IoU and start / end shifts (b − a, s); unmatched rows have NaN."""
    rows = []
    for r in ev_a.itertuples():
        cand = ev_b[ev_b.kind == r.kind]
        best, bi = 0.0, None
        for q in cand.itertuples():
            v = iou(r.t0, r.t1, q.t0, q.t1)
            if v > best:
                best, bi = v, q
        ok = bi is not None and best >= iou_min
        rows.append({'id': r.id, 'kind': r.kind, 'match': bi.id if ok else None, 'iou': best,
                     'dt0': bi.t0 - r.t0 if ok else np.nan, 'dt1': bi.t1 - r.t1 if ok else np.nan})
    return pd.DataFrame(rows, columns=['id', 'kind', 'match', 'iou', 'dt0', 'dt1'])


def agreement(dets: dict, mc: MetricsCfg | None = None, iou_min: float = 0.5) -> pd.DataFrame:
    """Rows = detection a, columns = detection b: fraction of a's kept events with a match in b (all of b's events)."""
    mc = MetricsCfg() if mc is None else mc
    names = list(dets)
    M = pd.DataFrame(index=names, columns=names, dtype=float)
    for a, b in itertools.product(names, names):
        ea = X.kept(dets[a], mc)
        M.loc[a, b] = match(ea, dets[b], iou_min)['match'].notna().mean() if len(ea) else np.nan
    return M


def compare(data, cfg: Config | None = None, variants: dict | None = None) -> dict:
    """{name: measured event table} for each detect-override dict in ``variants`` (default: config.PRESETS)."""
    from .config import PRESETS
    cfg = data.cfg if cfg is None else cfg
    variants = PRESETS if variants is None else variants
    out = {}
    for name, ov in variants.items():
        _, ev = X.run(data, cfg.with_(detect=ov))
        out[name] = ev
    return out


def compare_table(evs: dict, mc: MetricsCfg | None = None) -> pd.DataFrame:
    mc = MetricsCfg() if mc is None else mc
    rows = []
    for name, ev in evs.items():
        k = X.kept(ev, mc)
        r = {'detector': name}
        for kind in X.KINDS:
            e = k[k.kind == kind]
            r[f'{kind}s (all)'] = int((ev.kind == kind).sum())
            r[f'{kind}s (kept)'] = len(e)
            r[f'{kind} median dur (s)'] = round(float(e.duration_s.median()), 1) if len(e) else np.nan
            r[f'{kind} median amp'] = round(float(e.amp.median()), 3) if len(e) else np.nan
        r['time covered (frac)'] = round(float((k.duration_s.sum()) / (ev.attrs.get('T_s', np.nan))), 3) \
            if 'T_s' in ev.attrs else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index('detector')


# ----------------------------------------------------------------------------- robustness
def robustness(data, ref: pd.DataFrame, cfg: Config | None = None, smooth_grid=(4.0, 6.0, 8.0, 12.0, 16.0),
               prom_grid=(0.3, 0.4, 0.5, 0.75, 1.0), methods=('zigzag', 'find_peaks', 'derivative'),
               iou_min: float = 0.5) -> pd.DataFrame:
    """``ref`` with columns robust (fraction of settings × methods that find it), robust_<method> (per method),
    jit_t0 / jit_t1 (SD of the matched start / end shifts, s) and n_settings."""
    cfg = data.cfg if cfg is None else cfg
    hits = {m: [] for m in methods}
    dt0, dt1 = [], []
    for m, sm_, pr in itertools.product(methods, smooth_grid, prom_grid):
        c = cfg.with_(detect=dict(method=m, smooth_s=float(sm_), prominence=float(pr)))
        ev = X.detect(data.y, data.dt, c.detect, t=data.t)['events']
        mm = match(ref, ev, iou_min)
        hits[m].append(mm['match'].notna().to_numpy())
        dt0.append(mm['dt0'].to_numpy(float)); dt1.append(mm['dt1'].to_numpy(float))
    out = ref.copy()
    allh = np.concatenate([np.array(h) for h in hits.values()], 0)
    out['robust'] = allh.mean(0) if allh.size else np.nan
    for m in methods:
        out[f'robust_{m}'] = np.array(hits[m]).mean(0) if hits[m] else np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out['jit_t0'] = np.nanstd(np.array(dt0), 0)
        out['jit_t1'] = np.nanstd(np.array(dt1), 0)
    out['n_settings'] = allh.shape[0]
    return out


# ----------------------------------------------------------------------------- the legacy functions themselves
def legacy(data, cfg: Config | None = None) -> dict:
    """Run the legacy code paths on this recording's trace (same units):

    falls_of   decay_compare.falls_of(y, dt) -> peak / trough / amp / duration_s (their 5 s smoothing, 0.5 abs
               prominence, 8 s distance, NaN filled with the median)
    decays     decay_compare.decays_of(y, rev, dt) -> the derivative-threshold decays with depth (min dS/dt),
               delta_level, pre_level, duration_s, t_to_rev (the metrics shown in notebook 07 §8)
    find_events  signal_behavior.find_events(D, 0.5, 40) on D.S_s (prep.smooth_s smoothing) -> peaks, troughs
    """
    from ..behavior import signal_behavior as sb
    from ..reversals import decay_compare as dc
    y, dt = data.y, data.dt
    falls, s5 = dc.falls_of(y, dt)
    falls = falls.assign(t0=data.t[falls.peak.to_numpy(int)] if len(falls) else [],
                         t1=data.t[falls.trough.to_numpy(int)] if len(falls) else [])
    dec = dc.decays_of(y, data.D['rev'].to_numpy(float), dt)
    if len(dec):
        dec = dec.assign(t=data.t[dec.frame.to_numpy(int)])
    pk, tr = sb.find_events(data.D, prominence_sd=0.5, min_sep_s=40.0)
    return dict(falls=falls, s=s5, decays=dec, peaks=pk, troughs=tr)
