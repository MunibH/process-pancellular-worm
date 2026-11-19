"""P(move), P(move_head), P(speed) and P(move_all): how much the worm, its head, and its position move, from 0 to 1.

Plain words
    P(move) = the eigenworm posture velocity v_posture = sqrt(sum_i (d alpha_i / dt)^2) (rad/s; ``posture``),
    rescaled to 0-1: 0 = this worm's noise floor (``lo_pct`` percentile), 1 = its vigorous movement (``hi_pct``
    percentile), clipped outside. The eigenworms span the whole body, nose to tail, so a head swing with the body
    still raises P(move) too (notebook §1 checks how much of the head's bending the modes capture).
    P(move_head) = the same for the head alone: by default the head shape velocity, the RMS over the head segments
    (``kin.head_region``) of d theta / dt from the spline, rescaled the same way. It is computed independently of
    P(move). ``head_source='nose_rel_speed'`` uses the DLC nose speed relative to the grinder instead.

    P(speed) = the NIR locomotion speed (metacorpus, lab frame; ``speed_source``), rescaled the same way.
    P(move_all) = max(P(move), P(speed)) (``combine='max'``): the worm counts as moving when its shape changes OR it
    travels. The eigenworms only see the shape of the first ``kin.arc_um`` µm; a worm that glides, is pushed, or
    moves with a shape the modes miss still has a speed. Where one of the two is missing (no usable centreline,
    no keypoints), P(move_all) is the other. ``combine='rms'`` instead averages them (both must be high for 1).

    These are AMOUNTS, not probabilities from a classifier: 0.6 means "60 % of the way from still to this worm's
    vigorous movement". The rescaling is linear (``log=False``), so Pearson correlations with P equal those with the
    raw metric except where the clipping bites; Spearman correlations do not depend on the rescaling at all.

    ``scope='worm'`` takes the percentiles from this worm (P compares moments within a recording); ``'pooled'``
    from every cached worm (the same P means the same rad/s in every worm, but worms with a higher noise floor
    never reach 0).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .posture import runs

LABELS = {'p_move': 'P(move)', 'p_head': 'P(move_head)', 'p_speed': 'P(speed)', 'p_all': 'P(move_all)'}
P_COLS = ('p_move', 'p_head', 'p_speed', 'p_all')
SOURCE_LABELS = {'v_post': 'v_posture (rad/s)', 'head_vpost': 'head shape velocity (rad/s)',
                 'nose_rel_speed': 'nose speed rel. grinder (µm/s)', 'k_speed': 'NIR speed (mm/s)',
                 'speed_lp': 'speed (mm/s)'}
_POOLED = {}


def smooth(p: np.ndarray, dt: float, smooth_s: float) -> np.ndarray:
    if smooth_s <= 0:
        return np.asarray(p, float).copy()
    w = max(1, int(round(smooth_s / dt)))
    return pd.Series(p).rolling(w, center=True, min_periods=max(1, w // 2)).mean().to_numpy(float)


def _tf(x, log):
    x = np.asarray(x, float)
    if not log:
        return x
    with np.errstate(all='ignore'):
        return np.log10(np.where(x > 0, x, np.nan))


def limits(x: np.ndarray, mc) -> tuple:
    """(lo, hi) in the (log10 when mc.log) units of the source: its lo_pct / hi_pct percentiles."""
    v = _tf(x, mc.log)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, mc.lo_pct)), float(np.percentile(v, mc.hi_pct))


def scale(x: np.ndarray, lo: float, hi: float, log: bool = False) -> np.ndarray:
    """clip((x - lo) / (hi - lo), 0, 1); NaN stays NaN."""
    v = _tf(x, log)
    with np.errstate(all='ignore'):
        return np.clip((v - lo) / (hi - lo), 0, 1)


def pooled_limits(cfg, source: str, dt: float) -> tuple:
    """lo / hi from every worm with a kinematics cache (smoothed volume means of ``source``, same cfg.kin)."""
    from ..common.registry import ALL
    from . import data as KD
    key = (source, repr(cfg.kin), cfg.move.lo_pct, cfg.move.hi_pct, cfg.move.log, cfg.move.smooth_s)
    if key not in _POOLED:
        xs = []
        for n in ALL:
            if os.path.exists(KD.kin_path(n)):
                V = KD.load_kin(n).compute(cfg).volumes()
                xs.append(smooth(V[source].to_numpy(float), dt, cfg.move.smooth_s))
        _POOLED[key] = limits(np.concatenate(xs), cfg.move)
    return _POOLED[key]


def combine(p_move: np.ndarray, p_speed: np.ndarray, how: str = 'max') -> np.ndarray:
    """P(move_all) from P(move) and P(speed); where one is NaN the other is used."""
    a, b = np.asarray(p_move, float), np.asarray(p_speed, float)
    if how == 'max':
        with np.errstate(all='ignore'):
            return np.fmax(a, b)
    if how == 'rms':
        out = np.sqrt((a ** 2 + b ** 2) / 2)
        return np.where(np.isnan(a), b, np.where(np.isnan(b), a, out))
    raise ValueError(f"move.combine {how!r}: 'max' | 'rms'")


def add(d) -> dict:
    """Write p_move, p_head, p_speed (0-1; the source smoothed over move.smooth_s, then rescaled) and p_all (their
    combination, see the module docstring) into ``d.D``; ``p_all_speed`` = 1 where P(speed) is the larger
    (0 = P(move), NaN = neither available).
    Returns {'p_move': dict(source, lo, hi, ...), ...} (also in d.extra['move'])."""
    mc = d.cfg.move
    out = {}
    for col, src in (('p_move', mc.source), ('p_head', mc.head_source), ('p_speed', mc.speed_source)):
        if src not in d.D:
            raise KeyError(f'{src!r} not in d.D (a kinematic column, e.g. v_post, head_vpost, nose_rel_speed, k_speed)')
        x = smooth(d.D[src].to_numpy(float), d.dt, mc.smooth_s)
        lo, hi = pooled_limits(d.cfg, src, d.dt) if mc.scope == 'pooled' else limits(x, mc)
        d.D[col] = scale(x, lo, hi, mc.log)
        out[col] = dict(source=src, label=LABELS[col], lo=lo, hi=hi, log=mc.log, scope=mc.scope,
                        unit=SOURCE_LABELS.get(src, src), lo_raw=10 ** lo if mc.log else lo,
                        hi_raw=10 ** hi if mc.log else hi)
    pm, ps = d.D['p_move'].to_numpy(float), d.D['p_speed'].to_numpy(float)
    d.D['p_all'] = combine(pm, ps, mc.combine)
    d.D['p_all_speed'] = np.where(np.isnan(pm) & np.isnan(ps), np.nan,
                                  (np.nan_to_num(ps, nan=-1) > np.nan_to_num(pm, nan=-1)).astype(float))
    out['p_all'] = dict(source=f'{mc.combine}(P(move), P(speed))', label=LABELS['p_all'], lo=np.nan, hi=np.nan,
                        log=mc.log, scope=mc.scope, unit='', lo_raw=np.nan, hi_raw=np.nan)
    d.extra['move'] = out
    return out


def describe(d) -> pd.DataFrame:
    """Per P: its source and where 0 / 1 sit, the fraction clipped at 0 and 1, and the median per velocity state."""
    rows = []
    D = d.D
    st = D['state'].to_numpy()
    for col, r in d.extra['move'].items():
        p = D[col].to_numpy(float)
        row = dict(P=r['label'], source=r['source'], scope=r['scope'], zero_at=r['lo_raw'], one_at=r['hi_raw'],
                   frac_at_0=float(np.nanmean(p == 0)), frac_at_1=float(np.nanmean(p == 1)),
                   median=float(np.nanmedian(p)))
        for k, name in ((1, 'forward'), (0, 'pause'), (-1, 'reverse')):
            sel = p[st == k]
            row[f'median_{name}'] = float(np.nanmedian(sel)) if np.isfinite(sel).any() else np.nan
        if col == 'p_all':
            row['frac_from_speed'] = float(np.nanmean(D['p_all_speed']))
            row['median_gain_over_p_move'] = float(np.nanmedian(p - D['p_move'].to_numpy(float)))
        rows.append(row)
    return pd.DataFrame(rows).set_index('P')


def agreement(d, cols=('p_move', 'p_head', 'p_speed', 'p_all', 'k_speed', 'speed_lp', 'vel_lp', 'nose_rel_speed', 'head_vpost')
              ) -> pd.DataFrame:
    """Spearman correlations between the movement measures (volume clock): how much do they say the same thing?"""
    cols = [c for c in cols if c in d.D]
    return d.D[cols].corr(method='spearman')


# ----------------------------------------------------------------------------- bouts (for triggered averages)
def transitions(p: np.ndarray, dt: float, thr: float = 0.5, min_bout_s: float = 3.0) -> dict:
    """Onsets (below -> above thr) and offsets (above -> below) of p, with >= min_bout_s on both sides.
    Returns {'onset': idx, 'offset': idx} (index of the first volume of the new state)."""
    m = int(round(min_bout_s / dt))
    mov = np.asarray(p, float) > thr
    fin = np.isfinite(p)
    out = {'onset': [], 'offset': []}
    for a, b in runs(mov & fin):
        if b - a >= m and a - m >= 0 and fin[a - m:a].all() and not mov[a - m:a].any():
            out['onset'].append(a)
        if b - a >= m and b + m <= len(p) and fin[b:b + m].all() and not mov[b:b + m].any():
            out['offset'].append(b)
    return {k: np.array(v, int) for k, v in out.items()}
