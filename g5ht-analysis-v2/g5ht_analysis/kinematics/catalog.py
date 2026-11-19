"""Behaviour episodes for checking the movement amounts (notebook 16 §3d-§3i).

Plain words
    To check that P(move), P(move_head), P(speed) and P(move_all) are high when the worm moves and low when it does
    not, we need moments whose behaviour we know WITHOUT looking at the P's. Each category below is defined only
    from the raw measures (this worm's percentiles, after a ``cat.smooth_s`` moving average, volume clock):

        speed   NIR locomotion speed (metacorpus, lab frame)          k_speed, mm/s
        vel     NIR velocity (> 0 forward, < 0 reverse)               k_vel, mm/s
        shape   eigenworm posture velocity                            v_post, rad/s
        head    head shape velocity (first kin.head_um)               head_vpost, rad/s
        body    shape velocity of the rest (head excluded)            body_vpost, rad/s

    thr = cat.vel_thr, or (None) the lo_pct percentile of speed: |velocity| above the noise floor has a direction.
    lo / hi / top = the cat.lo_pct / hi_pct / top_pct percentiles of that measure in this worm; p50 = its median.
    An EPISODE is a run of >= cat.min_s of volumes that meet a definition, each with >= cat.min_kin_frac valid NIR
    frames (so the video and the centreline exist). The longest ones are drawn and made into movies.

    What each P should do in each category is in ``EXPECT``; ``profile`` and ``coverage`` measure it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .movement import P_COLS, smooth
from .posture import runs

def _thr(q, c):
    return c.vel_thr if c.vel_thr is not None else q('speed', c.lo_pct)


def vel_threshold(d) -> float:
    """mm/s: the |velocity| above which a volume has a direction (cat.vel_thr or the speed noise floor)."""
    c = d.cfg.cat
    return c.vel_thr if c.vel_thr is not None else float(np.nanpercentile(measures(d)['speed'], c.lo_pct))


# key: (label, plain definition, mask(m, q, thr))   m = smoothed measures, q(name, pct) = percentile
CATS = {
    'still': ('still', 'speed < lo, shape < lo and head < lo: nothing moves',
              lambda m, q, c: (m['speed'] < q('speed', c.lo_pct)) & (m['shape'] < q('shape', c.lo_pct))
              & (m['head'] < q('head', c.lo_pct))),
    'pause': ('pause (no travel)', 'speed < lo: the worm does not travel; head / body may still move',
              lambda m, q, c: m['speed'] < q('speed', c.lo_pct)),
    'head_only': ('head only', 'head > hi, body < p50 and speed < lo: the head moves, the rest does not',
                  lambda m, q, c: (m['head'] > q('head', c.hi_pct)) & (m['body'] < q('body', 50))
                  & (m['speed'] < q('speed', c.lo_pct))),
    'shape_no_travel': ('shape change, no travel', 'shape > hi and speed < lo',
                        lambda m, q, c: (m['shape'] > q('shape', c.hi_pct)) & (m['speed'] < q('speed', c.lo_pct))),
    'travel_little_shape': ('travel, little shape change', 'speed > hi and shape < lo: what P(speed) adds',
                            lambda m, q, c: (m['speed'] > q('speed', c.hi_pct)) & (m['shape'] < q('shape', c.lo_pct))),
    'slow_forward': ('slow forward', 'velocity > +thr and speed <= p50',
                     lambda m, q, c: (m['vel'] > _thr(q, c)) & (m['speed'] <= q('speed', 50))),
    'fast_forward': ('fast forward', 'velocity > +thr and speed > hi',
                     lambda m, q, c: (m['vel'] > _thr(q, c)) & (m['speed'] > q('speed', c.hi_pct))),
    'slow_reverse': ('slow reverse', 'velocity < -thr and speed <= p50',
                     lambda m, q, c: (m['vel'] < -_thr(q, c)) & (m['speed'] <= q('speed', 50))),
    'fast_reverse': ('fast reverse', 'velocity < -thr and speed > hi',
                     lambda m, q, c: (m['vel'] < -_thr(q, c)) & (m['speed'] > q('speed', c.hi_pct))),
    'vigorous': ('vigorous', 'shape > top or speed > top',
                 lambda m, q, c: (m['shape'] > q('shape', c.top_pct)) | (m['speed'] > q('speed', c.top_pct))),
}
LABELS = {k: v[0] for k, v in CATS.items()}
DEFINITIONS = {k: v[1] for k, v in CATS.items()}

# what each P should do: 'low' (near 0), 'high', 'mid' (above still, below vigorous), '' (no expectation)
EXPECT = pd.DataFrame({
    'p_move':  dict(still='low', pause='', head_only='mid', shape_no_travel='high', travel_little_shape='low',
                    slow_forward='mid', fast_forward='mid', slow_reverse='mid', fast_reverse='mid', vigorous='high'),
    'p_head':  dict(still='low', pause='', head_only='high', shape_no_travel='', travel_little_shape='',
                    slow_forward='', fast_forward='', slow_reverse='', fast_reverse='', vigorous=''),
    'p_speed': dict(still='low', pause='low', head_only='low', shape_no_travel='low', travel_little_shape='high',
                    slow_forward='mid', fast_forward='high', slow_reverse='mid', fast_reverse='high', vigorous=''),
    'p_all':   dict(still='low', pause='', head_only='mid', shape_no_travel='high', travel_little_shape='high',
                    slow_forward='mid', fast_forward='high', slow_reverse='mid', fast_reverse='high', vigorous='high'),
})

MEASURES = {'speed': 'k_speed', 'vel': 'k_vel', 'shape': 'v_post', 'head': 'head_vpost', 'body': 'body_vpost'}
# independent measures for the coverage table: (column, label, transform)
COVERAGE = (('v_post', 'shape velocity (eigenworms)', None), ('head_vpost', 'head shape velocity', None),
            ('body_vpost', 'body shape velocity (no head)', None), ('k_speed', 'NIR speed', None),
            ('k_vel', '|velocity|', np.abs), ('nose_rel_speed', 'nose speed rel. grinder (DLC)', None),
            ('kp_head_angvel', '|d head angle/dt| (DLC)', None), ('curv_rate', '|d|κ|/dt|', None),
            ('body_angvel', '|body angular velocity|', None))


def measures(d) -> pd.DataFrame:
    """The raw measures (MEASURES), smoothed over cat.smooth_s, on the volume clock."""
    c = d.cfg.cat
    return pd.DataFrame({k: smooth(d.D[col].to_numpy(float), d.dt, c.smooth_s) if col in d.D
                         else np.full(len(d.D), np.nan) for k, col in MEASURES.items()})


def masks(d) -> pd.DataFrame:
    """(T, n_categories) bool: which volumes meet each definition (NaN measures -> False). Column 'ok' = enough
    valid NIR frames for video."""
    c = d.cfg.cat
    m = measures(d)
    q = lambda k, p: np.nanpercentile(m[k], p) if np.isfinite(m[k]).any() else np.nan   # noqa: E731
    with np.errstate(invalid='ignore'):
        out = pd.DataFrame({k: np.asarray(f(m, q, c), bool) for k, (_, _, f) in CATS.items()}, index=d.D.index)
    out['ok'] = (d.D['kin_frac'].to_numpy(float) >= c.min_kin_frac) if 'kin_frac' in d.D else True
    return out


def episodes(d, M: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every run of >= cat.min_s volumes meeting a definition (and 'ok'), longest first within a category.
    Columns: cat, label, rank, i0, i1 (row slice of d.D), t0, t1 (s), dur_s, the median of each P and measure."""
    c = d.cfg.cat
    M = masks(d) if M is None else M
    m = measures(d)
    t = d.D['t'].to_numpy(float)
    n_min = max(1, int(np.ceil(c.min_s / d.dt)))
    rows = []
    for k in CATS:
        for a, b in runs(M[k].to_numpy() & M['ok'].to_numpy()):
            if b - a < n_min:
                continue
            r = dict(cat=k, label=LABELS[k], i0=a, i1=b, t0=t[a], t1=t[b - 1] + d.dt, dur_s=(b - a) * d.dt)
            for p in P_COLS:
                if p in d.D:
                    r[p] = float(np.nanmedian(d.D[p].to_numpy(float)[a:b]))
            for name in MEASURES:
                r[name] = float(np.nanmedian(m[name].to_numpy()[a:b]))
            rows.append(r)
    E = pd.DataFrame(rows)
    if E.empty:
        return E
    E = E.sort_values(['cat', 'dur_s'], ascending=[True, False])
    E['rank'] = E.groupby('cat').cumcount()
    order = {k: i for i, k in enumerate(CATS)}
    return E.sort_values(['cat', 'rank'], key=lambda s: s.map(order) if s.name == 'cat' else s).reset_index(drop=True)


def examples(E: pd.DataFrame, n: int) -> pd.DataFrame:
    """The n longest episodes per category."""
    return E[E['rank'] < n].reset_index(drop=True) if len(E) else E


def profile(d, M: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per category (all its volumes): share of time, and the 25 / 50 / 75th percentile of each P."""
    M = masks(d) if M is None else M
    rows = []
    for k in CATS:
        sel = M[k].to_numpy()
        r = dict(cat=k, label=LABELS[k], definition=DEFINITIONS[k], n=int(sel.sum()), frac_time=float(sel.mean()))
        for p in P_COLS:
            x = d.D[p].to_numpy(float)[sel]
            x = x[np.isfinite(x)]
            for qq in (25, 50, 75):
                r[f'{p}_q{qq}'] = float(np.percentile(x, qq)) if x.size else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index('cat')


def check(prof: pd.DataFrame, d, lo: float = 0.25, hi_pct: float = 60.0) -> pd.DataFrame:
    """EXPECT against the category medians: 'low' passes when the median < lo, 'high' when it is above the P's
    hi_pct percentile over the whole recording (clearly above typical), 'mid' when it is above the 'still' median.
    Returns a table of '✓ 0.12 (low)' / '✗ 0.71 (low)' strings (blank = no expectation)."""
    out = pd.DataFrame(index=prof.index, columns=list(EXPECT.columns), dtype=object)
    for p in EXPECT.columns:
        hi = float(np.nanpercentile(d.D[p], hi_pct))
        still = prof.loc['still', f'{p}_q50'] if 'still' in prof.index else 0.0
        for k in prof.index:
            e, v = EXPECT.loc[k, p], prof.loc[k, f'{p}_q50']
            if not e or not np.isfinite(v):
                out.loc[k, p] = '' if not e else 'none found'
                continue
            ok, ref = {'low': (v < lo, f'< {lo:g}'), 'high': (v > hi, f'> {hi:.2f}'),
                       'mid': (v > still, f'> still {still:.2f}')}[e]
            out.loc[k, p] = f'{"✓" if ok else "✗"} {v:.2f} ({e}: {ref})'
    out.index = [LABELS[k] for k in out.index]
    return out


def coverage(d) -> pd.DataFrame:
    """Does each P see the movement each independent measure sees? Rows: measures; for the volumes where that
    measure is in this worm's top (100 - cat.top_pct) %, the fraction where the P is >= cat.cov_thr. Last row
    'still': the fraction of 'still' volumes where the P is < cat.cov_thr (should be near 1)."""
    c = d.cfg.cat
    rows = []
    for col, lab, f in COVERAGE:
        if col not in d.D:
            continue
        x = smooth(d.D[col].to_numpy(float), d.dt, c.smooth_s)
        x = f(x) if f is not None else x
        if not np.isfinite(x).any():
            continue
        top = x > np.nanpercentile(x, c.top_pct)
        r = dict(measure=lab, n=int(top.sum()))
        for p in P_COLS:
            r[p] = float(np.mean(d.D[p].to_numpy(float)[top] >= c.cov_thr))
        rows.append(r)
    still = masks(d)['still'].to_numpy()
    r = dict(measure='still (P < thr)', n=int(still.sum()))
    for p in P_COLS:
        r[p] = float(np.mean(d.D[p].to_numpy(float)[still] < c.cov_thr)) if still.any() else np.nan
    rows.append(r)
    return pd.DataFrame(rows).set_index('measure')


def missed(d, col: str = 'p_all', min_vol: int = 2) -> pd.DataFrame:
    """Moments some independent measure calls clearly moving (top (100 - top_pct) %) while ``col`` < cov_thr:
    runs of >= min_vol volumes, with the measure that flags them (the one at the highest percentile). Most
    extreme first. An empty table = nothing missed."""
    c = d.cfg.cat
    P_ = d.D[col].to_numpy(float)
    ranks, labs = [], []
    for mcol, lab, f in COVERAGE:
        if mcol not in d.D:
            continue
        x = smooth(d.D[mcol].to_numpy(float), d.dt, c.smooth_s)
        x = f(x) if f is not None else x
        if not np.isfinite(x).any():
            continue
        ranks.append(pd.Series(x).rank(pct=True).to_numpy() * 100)
        labs.append(lab)
    R = np.vstack(ranks)
    best = np.nanargmax(np.where(np.isfinite(R), R, -1), axis=0)
    rmax = R[best, np.arange(R.shape[1])]
    flag = (rmax > c.top_pct) & (P_ < c.cov_thr)
    t = d.D['t'].to_numpy(float)
    rows = []
    for a, b in runs(flag):
        if b - a < min_vol:
            continue
        j = a + int(np.nanargmax(rmax[a:b]))
        rows.append(dict(i0=a, i1=b, t0=t[a], t1=t[b - 1] + d.dt, dur_s=(b - a) * d.dt, measure=labs[best[j]],
                         pct=float(rmax[j]), **{col: float(np.nanmedian(P_[a:b]))}))
    E = pd.DataFrame(rows)
    return E.sort_values('pct', ascending=False).reset_index(drop=True) if len(E) else E
