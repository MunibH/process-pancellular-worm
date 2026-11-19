"""Motion energy: one number for how much the worm is moving, from posture change and translation together.

Plain words
    Two measures of movement exist at 20 Hz:
        v_posture (rad/s)   how fast the body SHAPE changes (eigenworm posture velocity; ``kin.v_post``)
        speed (µm/s)        how fast the worm TRANSLATES (NIR stage tracking; ``kin.speed`` x 1000)
    They are different things in different units (a worm sweeping its head on the spot has shape change without
    translation), and neither is a subset of the other (rank correlation 0.2 - 0.65 across recordings). The motion
    energy puts each on a common scale and adds them like the two terms of a kinetic energy:

        E = sqrt( w_p * P^2 + w_s * T^2 )        P = posture term, T = translation term, w_p + w_s = 1

    so E = 0 when the worm is still, E = 1 when both terms are at their "vigorous" level (their 95th percentile),
    and one term alone at that level gives sqrt(0.5) = 0.71.

    The steps (``energy``):
    1. Glitches. Single mis-tracked NIR frames give v_posture of 50 - 140 rad/s (real values stay below ~25).
       Runs of v_posture above ``clip_k`` x its 95th percentile that last <= 0.25 s are replaced by a straight line
       between their neighbours; longer runs are clipped to that ceiling (they still read as "maximal").
    2. Time scale. Within every bending cycle v_posture dips (the body is momentarily still at the extreme of a
       bend), so the default posture term is its UPPER ENVELOPE (``envelope``; ``posture='mean'`` = plain average) and the translation term is the
       speed averaged over the same window: both then describe the last ~2 s, not the phase of one swing.
       ``E_inst`` is the same formula on the 20 Hz values without envelope / averaging (resolves single swings).
    3. Scale. Each term is divided by its own 95th percentile over the ANALYSED stretch of the recording
       (``norm='p95'``; not the fast movement before the encounter), with zero left at zero. The 95th
       percentile barely moves when glitches are present; the maximum (min-max scaling) and the 99th percentile do.
       ``v_ref`` / ``speed_ref`` replace the percentiles by fixed values (same scale in every worm).
    4. Combine in quadrature with equal weights (``combine``, ``weights``).

    ``candidates`` builds the alternatives (other scalings, weights, PC1, sum, max, instantaneous) and
    ``diagnostics`` scores them; notebook 19 section 2f shows why the default was chosen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.signals import runs
from . import envelope as EN

NORMS = ('p95', 'p99', 'minmax', 'mad', 'floor')
COMBOS = ('quad', 'quad_ivar', 'pc1', 'sum', 'max')
STATES = ('quiescent', 'head only', 'forward', 'reversal', 'sharp turn')
STATE_COLORS = {'quiescent': '#999999', 'head only': '#e6550d', 'forward': '#2c7bb6', 'reversal': '#7f0000',
                'sharp turn': '#6a3d9a'}


# ----------------------------------------------------------------------------- building blocks
def clip_glitches(v: np.ndarray, clip_k: float | None = 3.0, pct: float = 95.0, fs: float | None = None,
                  max_gap_s: float = 0.25, use: np.ndarray | None = None) -> tuple:
    """(cleaned v, the ceiling, fraction of finite samples above it). The ceiling is clip_k x the ``pct`` percentile.
    Runs above the ceiling that last at most ``max_gap_s`` (needs ``fs``) are single mis-tracked frames: they are
    replaced by a straight line between their neighbours. Longer runs are clipped to the ceiling."""
    v = np.asarray(v, float)
    f = np.isfinite(v)
    if not clip_k or f.sum() < 10:
        return v.copy(), np.inf, 0.0
    top = float(clip_k * np.percentile(v[f if use is None else f & use], pct))
    big = f & (np.nan_to_num(v, nan=0.0) > top)
    out = np.where(big, top, v)
    if fs:
        n = int(round(max_gap_s * fs))
        for a, b in runs(big):
            if b - a <= n and a > 0 and b < len(v) and f[a - 1] and f[b]:
                out[a:b] = np.interp(np.arange(a, b), [a - 1, b], [v[a - 1], v[b]])
    return out, top, float(big[f if use is None else f & use].mean())


def smooth(x: np.ndarray, fs: float, win_s: float, max_gap_s: float = 0.25) -> np.ndarray:
    """Centred moving average over ``win_s`` within each finite stretch (gaps up to ``max_gap_s`` bridged)."""
    from scipy.ndimage import uniform_filter1d
    x = np.asarray(x, float)
    n = max(1, int(round(win_s * fs)) | 1)
    xf, use = EN._bridge(x, int(round(max_gap_s * fs)))
    out = np.full(x.size, np.nan)
    for a, b in runs(use):
        out[a:b] = uniform_filter1d(xf[a:b], n, mode='nearest')
    out[~np.isfinite(x)] = np.nan
    return out


def scale_of(x: np.ndarray, how: str = 'p95') -> tuple:
    """(offset, scale) so that (x - offset) / scale is the normalised value.

    'p95' / 'p99'  0 stays 0, the 95th / 99th percentile becomes 1
    'minmax'       minimum -> 0, maximum -> 1 (one glitch sets the scale)
    'mad'          median -> 0, 1 = one robust SD (1.4826 x MAD); still periods become NEGATIVE
    'floor'        5th percentile -> 0, 95th -> 1 (values below the floor are clipped to 0 by ``normalise``)
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return 0.0, np.nan
    if how in ('p95', 'p99'):
        return 0.0, float(np.percentile(x, float(how[1:])))
    if how == 'minmax':
        return float(x.min()), float(x.max() - x.min())
    if how == 'mad':
        m = float(np.median(x))
        return m, float(1.4826 * np.median(np.abs(x - m)))
    if how == 'floor':
        lo, hi = np.percentile(x, [5, 95])
        return float(lo), float(hi - lo)
    raise ValueError(f'norm {how!r}: one of {NORMS}')


def normalise(x: np.ndarray, how: str = 'p95', ref: float | None = None, use: np.ndarray | None = None) -> tuple:
    """(normalised x, offset, scale). ``ref`` (same unit as x) replaces the scale and sets the offset to 0.
    ``use`` (bool, like x): the samples the scale is measured on (default all)."""
    off, sc = (0.0, float(ref)) if ref else scale_of(x if use is None else np.asarray(x, float)[use], how)
    y = (np.asarray(x, float) - off) / sc if sc and np.isfinite(sc) else np.full(np.shape(x), np.nan)
    return (np.maximum(y, 0.0) if how == 'floor' and not ref else y), off, sc


def combine(p: np.ndarray, s: np.ndarray, how: str = 'quad', weights=(0.5, 0.5), use: np.ndarray | None = None) -> tuple:
    """(E, (w_posture, w_translation)) from the normalised posture and translation terms.

    'quad'       sqrt(w_p p^2 + w_s s^2), the given weights (normalised to sum 1)
    'quad_ivar'  the same with weights proportional to 1 / variance of each term (equal spread)
    'pc1'        w_p p + w_s s with the loadings of the first principal component (squared loadings sum to 1)
    'sum'        (p + s) / 2
    'max'        the larger of the two (notebook 16's P(move_all))
    """
    p, s = np.asarray(p, float), np.asarray(s, float)
    fin = np.isfinite(p) & np.isfinite(s)
    ok = fin if use is None else fin & use
    w = np.asarray(weights, float) / np.sum(weights)
    if how == 'quad_ivar':
        iv = 1.0 / np.array([np.var(p[ok]), np.var(s[ok])])
        w = iv / iv.sum()
    if how in ('quad', 'quad_ivar'):
        return np.sqrt(w[0] * p ** 2 + w[1] * s ** 2), tuple(w)
    if how == 'pc1':
        _, vec = np.linalg.eigh(np.cov(np.c_[p[ok], s[ok]].T))
        w = np.abs(vec[:, -1])
        return w[0] * p + w[1] * s, tuple(w)
    if how == 'sum':
        return (p + s) / 2, (0.5, 0.5)
    if how == 'max':
        return np.where(fin, np.maximum(p, s), np.nan), (0.5, 0.5)
    raise ValueError(f'combine {how!r}: one of {COMBOS}')


def energy(v: np.ndarray, speed: np.ndarray, fs: float, mc, env_cfg=None, max_gap_s: float = 0.25,
           use: np.ndarray | None = None) -> dict:
    """The motion energy from 20 Hz v_posture (rad/s) and speed (µm/s). ``use`` (bool): the samples every
    percentile is measured on (``add`` passes the analysed stretch of the recording, so that the fast movement
    before the encounter does not set what 'vigorous' means). Returns 20 Hz arrays:
    E (envelope version), E_inst (instantaneous), post / trans (normalised terms of E), post_inst / trans_inst,
    v_clip, up (rad/s), speed_s (µm/s), and the scales used."""
    win = mc.win_s if mc.win_s else (env_cfg.win_s if env_cfg is not None else 2.0)
    method = env_cfg.method if env_cfg is not None else 'rolling'
    vc, top, frac = clip_glitches(v, mc.clip_k, fs=fs, max_gap_s=max_gap_s, use=use)
    up = (EN.envelope(vc, fs, win, method, max_gap_s)[0] if mc.posture == 'envelope'
          else smooth(vc, fs, win, max_gap_s))
    sp = np.asarray(speed, float)
    sp_s = smooth(sp, fs, win, max_gap_s)
    post, _, sc_up = normalise(up, mc.norm, mc.v_ref, use)
    trans, _, sc_sp = normalise(sp_s, mc.norm, mc.speed_ref, use)
    pi, _, sc_v = normalise(vc, mc.norm, mc.v_ref_inst, use)
    ti, _, sc_spi = normalise(sp, mc.norm, mc.speed_ref, use)
    E, w = combine(post, trans, mc.combine, mc.weights, use)
    Ei, _ = combine(pi, ti, mc.combine, mc.weights, use)
    return dict(E=E, E_inst=Ei, post=post, trans=trans, post_inst=pi, trans_inst=ti, v_clip=vc, up=up, speed=sp,
                speed_s=sp_s, weights=w, win_s=win, clip_at=top, clip_frac=frac,
                scale=dict(up=sc_up, speed_s=sc_sp, v=sc_v, speed=sc_spi))


def add(d) -> dict:
    """Compute the motion energy of a loaded recording and add its volume means to ``d.D``:
    motion (E), motion_inst (E_inst), motion_post / motion_trans (the two normalised terms of E).
    The 20 Hz arrays go to ``d.extra['motion']`` (with ``t``)."""
    from ..kinematics.data import align
    from ..kinematics.posture import to_volumes
    kin, mc = d.extra['kin'], d.cfg.motion
    inside = (kin.t >= d.t[0]) & (kin.t <= d.t[-1])                # the analysed stretch sets every percentile
    r = energy(kin.v_post, kin.speed * 1000.0, kin.fs, mc, d.cfg.env, d.cfg.kin.max_gap_s, use=inside)
    r['t'], r['inside'] = kin.t, inside
    j = align(d.D, pd.DataFrame(dict(t=kin.t_vol)), d.dt)
    for name, key in (('motion', 'E'), ('motion_inst', 'E_inst'), ('motion_post', 'post'), ('motion_trans', 'trans')):
        x = to_volumes(r[key], kin.vol, kin.T, None, 'mean', mc.min_valid_frac)[0]
        d.D[name] = np.where(j >= 0, x[np.clip(j, 0, None)], np.nan)
    d.extra['motion'] = r
    return r


# ----------------------------------------------------------------------------- candidates and their scores
def candidates(v: np.ndarray, speed: np.ndarray, fs: float, mc, env_cfg=None, max_gap_s: float = 0.25,
               use: np.ndarray | None = None) -> dict:
    """{name: dict(E, post, trans, family)} of the formulations compared in notebook 19 section 2f (20 Hz arrays).

    Families: 'default' (the configured metric), 'scaling' (how each term is normalised), 'weights' (how the two
    are combined), 'time scale' (instantaneous / envelope / plain average), 'input' (min-max without glitch
    clipping, as a first attempt would do; one term alone)."""
    from dataclasses import replace
    base = energy(v, speed, fs, mc, env_cfg, max_gap_s, use)
    out = {'default': dict(E=base['E'], post=base['post'], trans=base['trans'], family='default')}

    def put(name, family, **kw):
        r = energy(v, speed, fs, replace(mc, **kw), env_cfg, max_gap_s, use)
        out[name] = dict(E=r['E'], post=r['post'], trans=r['trans'], family=family)

    for n in NORMS:
        put(f'scale: {n}', 'scaling', norm=n, v_ref=None, speed_ref=None, v_ref_inst=None)
    put('scale: min-max, no glitch clipping', 'input', norm='minmax', clip_k=None, v_ref=None, speed_ref=None,
        v_ref_inst=None)
    for c in COMBOS:
        put(f'combine: {c}', 'weights', combine=c)
    out['time: instantaneous (v, speed)'] = dict(E=base['E_inst'], post=base['post_inst'], trans=base['trans_inst'],
                                                 family='time scale')
    put('time: plain average of v', 'time scale', posture='mean' if mc.posture == 'envelope' else 'envelope')
    nan = np.full(len(base['E']), np.nan)
    out['posture term alone'] = dict(E=base['post'], post=base['post'], trans=nan, family='input')
    out['translation term alone'] = dict(E=base['trans'], post=nan, trans=base['trans'], family='input')
    return out


def _held_out(feats: dict, fs: float, win_s: float) -> np.ndarray:
    """Activity from movement features the metric does not use (DLC nose speed relative to the grinder, head
    curvature rate, body angular velocity): mean of their within-recording ranks (0-1) after ``win_s`` smoothing."""
    from scipy.stats import rankdata
    R = []
    for k in ('nose_rel_speed', 'head_curv_rate', 'body_angvel'):
        x = feats.get(k)
        if x is None or np.isfinite(x).sum() < 100:
            continue
        y = smooth(np.abs(np.asarray(x, float)), fs, win_s)
        r = np.full(y.size, np.nan)
        f = np.isfinite(y)
        r[f] = rankdata(y[f]) / f.sum()
        R.append(r)
    return np.mean(R, 0) if R else None


def states(velocity: np.ndarray, feats: dict, fs: float, v_thresh: float, win_s: float = 2.0) -> np.ndarray:
    """(N,) object array of behaviour labels at 20 Hz, from measures the metric does not use directly
    ('' = none of them). Later rules overwrite earlier ones.

        quiescent    held-out activity (``_held_out``) in its lowest 15 % and |velocity| below the threshold
        head only    DLC nose speed (relative to the grinder) above its median while |velocity| is below threshold
        forward      smoothed velocity above +threshold
        reversal     smoothed velocity below -threshold
        sharp turn   |body angular velocity| (smoothed) in its top 5 %
    velocity in µm/s, v_thresh in µm/s."""
    vel = smooth(np.asarray(velocity, float), fs, win_s)
    lab = np.full(vel.size, '', dtype=object)
    H = _held_out(feats, fs, win_s)
    slow = np.abs(vel) < v_thresh
    nose = feats.get('nose_rel_speed')
    if nose is not None and np.isfinite(nose).sum() > 100:
        ns = smooth(np.asarray(nose, float), fs, win_s)
        lab[slow & (ns > np.nanmedian(ns))] = 'head only'
    if H is not None:
        lab[slow & (H < np.nanpercentile(H, 15))] = 'quiescent'
    lab[vel > v_thresh] = 'forward'
    lab[vel < -v_thresh] = 'reversal'
    av = feats.get('body_angvel')
    if av is not None and np.isfinite(av).sum() > 100:
        a = smooth(np.abs(np.asarray(av, float)), fs, win_s)
        lab[a > np.nanpercentile(a, 95)] = 'sharp turn'
    lab[~np.isfinite(vel)] = ''
    return lab


def _auc(a: np.ndarray, b: np.ndarray) -> float:
    """P(a random value of b exceeds a random value of a) (0.5 = no separation, 1 = b always higher)."""
    from scipy.stats import rankdata
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 20 or len(b) < 20:
        return np.nan
    r = rankdata(np.r_[a, b])
    return float((r[len(a):].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))


def diagnostics(cand: dict, lab: np.ndarray, held: np.ndarray | None = None, v_raw: np.ndarray | None = None,
                clip_k: float = 3.0) -> pd.DataFrame:
    """One row per candidate (all computed on the 20 Hz samples where the candidate is finite).

        share_posture   mean(P^2) / (mean(P^2) + mean(T^2)): 0.5 = neither term dominates
        r_posture, r_translation   rank correlation of E with each term (both should be clearly positive)
        still_level     median E in 'quiescent' / median E overall (an energy should be near 0 when still)
        range_used      99th percentile / maximum of E: near 1 = the scale is not set by a few extreme samples
        glitch_shift    relative change of the median E when the glitch frames are removed BEFORE scaling
                        (0 = the scaling does not depend on them); needs ``v_raw``
        auc_<state>     P(E in that state > E in 'quiescent'); auc_min = the worst of them
        order_ok        medians ordered quiescent < head only < forward (the composite should rank shape change
                        without translation between stillness and crawling)
        r_held_out      rank correlation with the held-out activity (``_held_out``)
    """
    from scipy.stats import spearmanr
    rows = []
    q = lab == 'quiescent'
    for name, c in cand.items():
        E, P, T = c['E'], c['post'], c['trans']
        f = np.isfinite(E)
        r = dict(candidate=name, family=c['family'], n=int(f.sum()))
        both = f & np.isfinite(P) & np.isfinite(T)
        if both.sum() > 100:
            r['share_posture'] = float(np.mean(P[both] ** 2) / (np.mean(P[both] ** 2) + np.mean(T[both] ** 2)))
            r['r_posture'] = float(spearmanr(E[both], P[both])[0])
            r['r_translation'] = float(spearmanr(E[both], T[both])[0])
        med = float(np.median(E[f]))
        r['still_level'] = float(np.median(E[f & q]) / med) if (f & q).sum() > 20 and med else np.nan
        r['range_used'] = float(np.percentile(E[f], 99) / E[f].max()) if E[f].max() > 0 else np.nan
        for s in STATES[1:]:
            r[f'auc_{s}'] = _auc(E[q], E[lab == s])
        r['auc_min'] = float(np.nanmin([r[f'auc_{s}'] for s in STATES[1:]])) if q.sum() > 20 else np.nan
        m = {s: (np.median(E[f & (lab == s)]) if (f & (lab == s)).sum() > 20 else np.nan) for s in STATES}
        r['order_ok'] = bool(m['quiescent'] < m['head only'] < m['forward']) if np.isfinite(
            [m['quiescent'], m['head only'], m['forward']]).all() else np.nan
        if held is not None:
            g = f & np.isfinite(held)
            r['r_held_out'] = float(spearmanr(E[g], held[g])[0]) if g.sum() > 100 else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index('candidate')


def glitch_shift(v: np.ndarray, speed: np.ndarray, fs: float, mc, env_cfg=None, near_s: float = 0.5) -> pd.DataFrame:
    """How much each scaling depends on glitch frames: the scale of the posture term computed on all frames and on
    the frames that are neither extreme (> 3 x the 95th percentile of v_posture) nor within ``near_s`` + the envelope window
    of such a frame or of an invalid one. Columns: scale_all, scale_clean, change = scale_all / scale_clean - 1 (0 = robust). Rows: each
    scaling with the envelope of the UNCLIPPED v_posture (what a first attempt would use), and of the clipped one."""
    from scipy.ndimage import binary_dilation
    v = np.asarray(v, float)
    f = np.isfinite(v)
    bad = ~f | (np.nan_to_num(v, nan=0.0) > 3 * np.percentile(v[f], 95))
    win = mc.win_s if mc.win_s else (env_cfg.win_s if env_cfg is not None else 2.0)
    n_bad = float(bad[f].mean())
    bad = binary_dilation(bad, iterations=max(1, int(round((near_s + win) * fs))))     # the envelope spreads a glitch over win
    rows = []
    for tag, vv in (('unclipped', v), ('clipped', clip_glitches(v, mc.clip_k, fs=fs)[0])):
        up = EN.envelope(vv, fs, win, 'rolling')[0]
        for how in NORMS:
            a, b = scale_of(up, how)[1], scale_of(np.where(bad, np.nan, up), how)[1]
            rows.append(dict(input=tag, scaling=how, scale_all=a, scale_clean=b, change=a / b - 1 if b else np.nan))
    return pd.DataFrame(rows).set_index(['input', 'scaling']).assign(glitch_frac=n_bad)


def explore(d) -> dict:
    """Everything section 2f shows for one recording: dict(base, cand, lab, held, diag, glitch, inputs)."""
    kin, mc = d.extra['kin'], d.cfg.motion
    v, sp = kin.v_post, kin.speed * 1000.0
    inside = (kin.t >= d.t[0]) & (kin.t <= d.t[-1])                # labels and scores: the analysed stretch only
    feats = {k: np.where(inside, np.asarray(x, float), np.nan) for k, x in kin.feats.items()
             if x is not None and np.ndim(x) == 1}
    base = d.extra['motion'] if 'motion' in d.extra else add(d)
    cand = candidates(v, sp, kin.fs, mc, d.cfg.env, d.cfg.kin.max_gap_s, use=inside)
    lab = states(np.where(inside, kin.velocity * 1000.0, np.nan), feats, kin.fs, d.cfg.prep.v_thresh * 1000.0, base['win_s'])
    held = _held_out(feats, kin.fs, base['win_s'])
    lab = np.where(inside, lab, '')
    cand = {k: dict(c, E=np.where(inside, c['E'], np.nan)) for k, c in cand.items()}
    held = None if held is None else np.where(inside, held, np.nan)
    return dict(base=base, cand=cand, lab=lab, held=held, diag=diagnostics(cand, lab, held),
                glitch=glitch_shift(v[inside], sp[inside], kin.fs, mc, d.cfg.env), inside=inside,
                inputs=input_table(v[inside], base['up'][inside], sp[inside], kin.fs))


def input_table(v, up, speed, fs) -> pd.DataFrame:
    """Distribution of the three inputs: NaN fraction, percentiles, robust SD, skewness, max / 99th percentile,
    share of the variance faster than 0.2 Hz (within bending cycles)."""
    from scipy import signal, stats
    rows = {}
    for nm, x, unit in (('v_posture', v, 'rad/s'), ('upper envelope', up, 'rad/s'), ('speed', speed, 'µm/s')):
        x = np.asarray(x, float)
        f = np.isfinite(x)
        xx = x[f]
        q = np.percentile(xx, [5, 50, 95, 99])
        fr, P = signal.welch(np.where(f, x, np.median(xx)) - xx.mean(), fs, nperseg=min(len(x), int(60 * fs)))
        rows[f'{nm} ({unit})'] = {'NaN fraction': 1 - f.mean(), '5th pct': q[0], 'median': q[1], '95th pct': q[2],
                                  '99th pct': q[3], 'maximum': xx.max(), 'robust SD': stats.median_abs_deviation(xx) * 1.4826,
                                  'skewness': stats.skew(xx), 'max / 99th pct': xx.max() / q[3],
                                  'variance above 0.2 Hz': P[fr > 0.2].sum() / P[fr > 0].sum()}
    return pd.DataFrame(rows).T
