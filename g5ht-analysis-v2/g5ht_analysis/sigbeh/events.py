"""Behaviour bouts and their metrics.

Plain words
    A bout is an uninterrupted stretch of one behaviour. Kinds:
        forward, pause, reverse   the velocity state of notebook 15: low-passed velocity above +v_thresh, between,
                                  below -v_thresh (frame by frame, so brief flickers make short bouts)
        reversal                  the 'merged' reversal rule (raw velocity < -2 µm/s, gaps < 5 s stitched, bouts
                                  < 1 s dropped): fewer, longer reversals than the 'reverse' state
        moving                    motion energy (ev.move_col) above the ev.move_pct percentile of the recording
        nose bending              nose bending amplitude >= nose.env_min_deg (notebook 18's definition)
        pumping                   pumping rate above ev.pump_hi x its median until below ev.pump_lo x its median
    For the last three, gaps shorter than ev.merge_s are filled and bouts shorter than ev.min_s dropped.

    Per bout: when it starts and ends, how long it lasts, the INTERVAL since the previous bout of the same kind
    (start to start) and the GAP (previous end to this start), the mean and peak of the behaviour, the distance
    travelled, and the signal around it: S and dS/dt at the onset, the change in S over the bout and over the
    ev.post_s after the onset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.events import stitched_mask
from ..common.signals import runs

KINDS = ('forward', 'pause', 'reverse', 'reversal', 'moving', 'nose bending', 'pumping')
COLORS = {'forward': '#2c7bb6', 'pause': '#999999', 'reverse': '#d7191c', 'reversal': '#7f0000', 'moving': '#01665e',
          'nose bending': '#e6550d', 'pumping': '#b2182b'}
VALUE_COL = {'forward': 'vel_um', 'pause': 'speed_um', 'reverse': 'vel_um', 'reversal': 'vel_um', 'moving': 'vpost_up',
             'nose bending': 'nose_env', 'pumping': 'pump_lp'}


def hysteresis(x: np.ndarray, hi: float, lo: float) -> np.ndarray:
    """True from the moment x exceeds ``hi`` until it drops below ``lo`` (NaN samples are False and reset it)."""
    out = np.zeros(len(x), bool)
    on = False
    for i, v in enumerate(x):
        if not np.isfinite(v):
            on = False
            continue
        on = (v > hi) if not on else (v > lo)
        out[i] = on
    return out


def masks(d) -> tuple:
    """({kind: (T,) bool}, {kind: threshold description}) on the volume clock; kinds without data are left out."""
    D, ec, dt = d.D, d.cfg.ev, d.dt
    st = D['state'].to_numpy(float)
    M = {'forward': st == 1, 'pause': st == 0, 'reverse': st == -1, 'reversal': D['rev'].to_numpy(float) == 1}
    thr = {k: f'|low-passed velocity| vs {d.cfg.prep.v_thresh * 1000:g} µm/s' for k in ('forward', 'pause', 'reverse')}
    thr['reversal'] = f"reversal rule '{d.cfg.prep.reversal_rule}'"
    mc = ec.move_col if ec.move_col in D and np.isfinite(D[ec.move_col]).sum() > 50 else 'vpost_up'
    if mc in D and np.isfinite(D[mc]).sum() > 50:
        from .data import info
        x = D[mc].to_numpy(float)
        t = float(np.nanpercentile(x, ec.move_pct))
        M['moving'] = stitched_mask(np.nan_to_num(x, nan=-np.inf) > t, dt, ec.merge_s, ec.min_s)
        thr['moving'] = f'{info(mc)["label"]} > {t:.2f} ({ec.move_pct:g}th percentile)'
    if 'nose_env' in D and np.isfinite(D['nose_env']).sum() > 50:
        x = D['nose_env'].to_numpy(float)
        t = d.cfg.nose.env_min_deg
        M['nose bending'] = stitched_mask(np.nan_to_num(x, nan=-np.inf) >= t, dt, ec.merge_s, ec.min_s)
        thr['nose bending'] = f'nose bending amplitude >= {t:g} deg'
    if 'pump_lp' in D and np.isfinite(D['pump_lp']).sum() > 50:
        x = D['pump_lp'].to_numpy(float)
        med = float(np.nanmedian(x))
        M['pumping'] = stitched_mask(hysteresis(x, ec.pump_hi * med, ec.pump_lo * med), dt, ec.merge_s, ec.min_s)
        thr['pumping'] = f'pumping > {ec.pump_hi * med:.2f} Hz until < {ec.pump_lo * med:.2f} Hz (median {med:.2f})'
    return M, thr


def table(d, M: dict | None = None) -> pd.DataFrame:
    """One row per bout of every kind (columns in the module docstring). Bouts touching the start or end of the
    recording, or a gap in the data, are flagged ``complete = False`` (their duration is a lower bound)."""
    D, dt, ec = d.D, d.dt, d.cfg.ev
    M = masks(d)[0] if M is None else M
    vcol = dict(VALUE_COL, moving=ec.move_col if ec.move_col in D else 'vpost_up')
    t = D['t'].to_numpy(float)
    S, dS = D['S_s'].to_numpy(float), D['dS'].to_numpy(float)
    vel = D['vel_um'].to_numpy(float)
    post = int(round(ec.post_s / dt))
    rows = []
    for kind, m in M.items():
        v = D[vcol[kind]].to_numpy(float) if vcol[kind] in D else np.full(len(D), np.nan)
        prev_on = prev_off = None
        for a, b in runs(m):
            seg = v[a:b]
            fin = np.isfinite(seg)
            rows.append(dict(
                kind=kind, i0=a, i1=b, t_on=t[a], t_off=t[b - 1] + dt, dur_s=(b - a) * dt,
                interval_s=(a - prev_on) * dt if prev_on is not None else np.nan,
                gap_s=(a - prev_off) * dt if prev_off is not None else np.nan,
                complete=bool(a > 0 and b < len(t) and np.isfinite(v[a - 1]) and np.isfinite(v[min(b, len(t) - 1)])),
                value_mean=float(seg[fin].mean()) if fin.any() else np.nan,
                value_peak=float(seg[fin][np.argmax(np.abs(seg[fin]))]) if fin.any() else np.nan,
                distance_um=float(np.nansum(vel[a:b]) * dt),
                S_on=S[a], dS_on=dS[a], dS_bout=S[b - 1] - S[a],
                dS_post=S[a + post] - S[a] if a + post < len(S) else np.nan))
            prev_on, prev_off = a, b
    return pd.DataFrame(rows)


def summary(B: pd.DataFrame, d) -> pd.DataFrame:
    """Per kind: number of bouts, bouts per minute, fraction of time, median [IQR] duration, interval and gap."""
    T = len(d.D) * d.dt
    q = lambda x: (f'{np.nanmedian(x):.1f} [{np.nanpercentile(x, 25):.1f}, {np.nanpercentile(x, 75):.1f}]'  # noqa: E731
                   if np.isfinite(x).any() else '–')
    rows = []
    for kind in [k for k in KINDS if (B.kind == k).any()]:
        b = B[B.kind == kind]
        rows.append({'kind': kind, 'bouts': len(b), 'per minute': round(len(b) / T * 60, 2),
                     'fraction of time': round(b.dur_s.sum() / T, 3),
                     'duration (s), median [IQR]': q(b.dur_s.to_numpy(float)),
                     'interval start→start (s)': q(b.interval_s.to_numpy(float)),
                     'gap end→start (s)': q(b.gap_s.to_numpy(float)),
                     'longest (s)': round(float(b.dur_s.max()), 1)})
    return pd.DataFrame(rows).set_index('kind')


def onsets(B: pd.DataFrame, kind: str, min_s: float = 0.0, min_gap_s: float = 0.0) -> np.ndarray:
    """Rows of d.D where bouts of ``kind`` start: bouts at least ``min_s`` long that begin at least ``min_gap_s``
    after the previous bout of that kind ended (the first bout always counts unless it starts at row 0)."""
    b = B[(B.kind == kind) & (B.dur_s >= min_s) & (B.i0 > 0)]
    b = b[b.gap_s.isna() | (b.gap_s >= min_gap_s)]
    return b.i0.to_numpy(int)


def offsets(B: pd.DataFrame, kind: str, min_s: float = 0.0) -> np.ndarray:
    b = B[(B.kind == kind) & (B.dur_s >= min_s) & B.complete]
    return b.i1.to_numpy(int)


def min_len(d, kind: str) -> float:
    return d.cfg.ev.loco_min_s if kind in ('forward', 'pause', 'reverse') else 0.0


def all_onsets(d, B: pd.DataFrame) -> dict:
    """{kind: onset rows} for every kind present (forward / pause / reverse bouts need ev.loco_min_s)."""
    return {k: onsets(B, k, min_len(d, k)) for k in KINDS if (B.kind == k).any()}


def all_offsets(d, B: pd.DataFrame) -> dict:
    """{kind: rows where a bout of that kind ENDS} (complete bouts only; same minimum length as the onsets)."""
    return {k: offsets(B, k, min_len(d, k)) for k in KINDS if (B.kind == k).any()}
