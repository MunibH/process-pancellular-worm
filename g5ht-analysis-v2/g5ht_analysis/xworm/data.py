"""Data of notebook 26: which worms are in, and their signals stacked on one time grid and one spatial frame.

    table(cfg)            one row per candidate worm: decision, maps, encounter, coverage, used or not and why
    load(cfg, what)       the bundle D (below)
    regions(D, cfg)       A-P region traces (between neighbouring reference points of notebook 22)
    sub(D, worms)         the same bundle for a subset of its worms

The bundle ``D``
    names, groups         worms used, in worms.csv order            flag {worm: '' | 'unsure' | ...}
    avg (W,) bool         worms that enter the averages
    t (Tg,)               s from the encounter, 0 on the grid       dt
    enc_s (W,)            encounter time, s from the recording start
    cover (W, 2)          first / last recorded time of each worm, s from the encounter
    win [W]               each worm's quiet window (``baseline.quiet_window``)
    amp (W,)              each worm's response size (``scale.amp_pct`` percentile of its A-P kymograph after the
                          encounter); the signals are divided by it when ``scale.how = 'worm_amp'``
    g (W, Tg)             whole-head trace (mean of the A-P kymograph over the worm's valid columns), re-based
    g_raw (W, Tg)         the same in product units (before re-basing)
    ap    (W, Tg, 166)    A-P kymograph on worm001's columns        x_um (166,)
    ap_b  (W, 166)        the level removed per column (product units), on worm001's columns
    apdv  (W, Tg, 66, 166) float32   A-P x D-V maps on worm001's columns, worm001's D-V orientation   y_um (66,)
    apdv_b, r0 (W, 66, 166)   the level removed per pixel, and the product's R0 there (ratio signal only): the
                          absolute ratio is (1 + apdv) * (1 + apdv_b) * r0
    sec   (W, Tg, 39, 66) float32    nerve-ring section [M-L, D-V] on worm001's section
    polar (W, Tg, 36, 24) float32    the section unrolled on each worm's own ring [angle, radius]
    ang   (W, Tg, 36)     angle x time: polar averaged over the ring thickness (rho 1-2)
    rad   (W, Tg, 24)     radius x time: polar averaged over all angles
    zones (W, Tg, 3)      inside the inner edge / the ring / just outside       zone_names
    sect  (W, Tg, 4)      the ring (rho 1-2) in four 90-degree sectors          sect_names
    has_ring (W,) bool    worms with a fitted ring and a signal cache (the others are NaN in the ring arrays)
    ref_ring              worm001's ring (aligned frame), for drawing on ``sec``
    theta (36,) radians, rho (24,), ml_um (39,), dv_um (66,)

``load.signal`` = 'gfp' or 'rfp' gives the same bundle for one channel alone (``channels``). The extra low-pass
of ``cfg.filter`` is applied first of all, on each worm's own time.

Everything is re-based first (``baseline``), on the worm's own grid, then mapped onto the common frame; mapping is
linear interpolation, so the order does not matter for per-worm baselines. Time alignment uses the encounter
frame stored in the product (the same one preprocessing used for its own baseline).
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np

from ..apalign import data as AD
from ..apalign import mapping as AM
from ..common import registry
from ..nralign import data as ND
from ..nralign import ring as R
from . import baseline as B
from .config import Config

STUDY = 'xworm'
SECT_NAMES = ('right', 'bottom', 'left', 'top')         # centred on 0, 90, 180, 270 degrees (notebook 23's angles)
WHAT = ('ap', 'apdv', 'ring')


def _nan(fn, a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, **kw)


# ----------------------------------------------------------------------------- who is in
def candidates(cfg: Config) -> list:
    """Worms considered: ``load.worms`` if given, else every worm of ``load.groups``; minus ``load.exclude``."""
    if cfg.load.worms:
        unknown = [n for n in cfg.load.worms if n not in registry.ALL]
        if unknown:
            raise KeyError(f'not in worms.csv: {unknown}')
        names = list(cfg.load.worms)
    else:
        names = [n for n, w in registry.ALL.items() if w.group in cfg.load.groups]
    return [n for n in names if n not in cfg.load.exclude]


def judge(verdict, aspects: dict, stale: bool, has_map: bool, has_enc: bool, cfg: Config) -> tuple:
    """(used, in_average, flag, why) of one worm from its notebook-25 decision and what exists for it.

    verdict: 'usable' | 'not_usable' | 'unsure' | None (not reviewed). ``flag`` is shown next to the worm's name
    in every figure ('' = nothing to say); ``why`` explains a worm that is left out."""
    L = cfg.load
    flag = []
    if not has_map:
        return False, False, '', 'no A-P map (notebook 22)'
    if not has_enc:
        return False, False, '', 'no encounter in the product'
    if L.use_decision:
        if verdict == 'not_usable':
            return False, False, '', 'decided not usable (notebook 25)'
        if verdict == 'usable':
            off = [a for a in L.aspects if not aspects.get(a, True)]
            if off:
                return False, False, '', f"decided usable, but not for: {', '.join(off)}"
        else:
            flag.append('unsure' if verdict == 'unsure' else 'not reviewed')
            if not L.include_unsure:
                return False, False, '', f'{flag[0]} (load.include_unsure is off)'
        if stale and verdict is not None:
            flag.append('decision older than the product')
    unsure = bool(flag) and flag[0] in ('unsure', 'not reviewed')
    return True, (L.average_unsure or not unsure), '; '.join(flag), ''


def _pp(worm: str):
    from g5ht_processing.preproc.io import load_preprocessed
    return load_preprocessed(registry.worm(worm).nd2)


def _label_volume(worm: str):
    p = os.path.join(registry.worm(worm).dir, 'qc', 'encounter.json')
    try:
        with open(p) as f:
            v = json.load(f).get('confocal_volume')
        return None if v is None or int(v) < 0 else int(v)
    except (OSError, ValueError):
        return None


def table(cfg: Config):
    """One row per candidate worm.

        decision     the notebook-25 verdict            flag   what every figure shows next to the name
        ap_map       has a notebook-22 map              ring   'fitted' | 'guess' | '' (notebook 23)
        ring_signal  state of the section cache
        enc_s        encounter, s from the recording start (product)
        label        'same' = the hand label (qc/encounter.json) names the same volume as the product |
                     'differs (label N, product M)': re-run the signal stage of preprocessing | 'no label'
        before_s / after_s   recorded time before / after the encounter
        used, in_average, why"""
    import pandas as pd
    apc, nrc = cfg.ap_cfg(), cfg.nr_cfg()
    rows = []
    for w in candidates(cfg):
        try:
            d = registry.decision(w)
            verdict, aspects, stale, state = d.verdict, d.aspects, d.stale, d.state
        except Exception as e:  # noqa: BLE001  (an unreadable decision must not hide the worm)
            verdict, aspects, stale, state = None, {}, False, f'unreadable ({e})'
        try:
            has_map = AD.load_map(w, apc) is not None
        except (ValueError, KeyError):
            has_map = False
        try:
            rec = ND.load_record(w, nrc)
            ring = '' if rec['ring'] is None else 'guess' if rec['ring_guess'] else 'fitted'
            sig = ND.cache_state(w, nrc, rec)
        except ValueError:
            ring, sig = '', ''
        enc_s = before = after = np.nan
        label = 'no label'
        try:
            pp = _pp(w)
            t = np.asarray(pp.t_s, float)
            f, lv = pp.encounter_frame, _label_volume(w)
            if f is not None:
                enc_s, before, after = t[int(f)], t[int(f)] - t[0], t[-1] - t[int(f)]
            if lv is not None:
                label = 'same' if f is not None and int(f) == lv else f'differs (label {lv}, product {f})'
        except Exception as e:  # noqa: BLE001
            label = f'product unreadable ({type(e).__name__})'
        used, in_avg, flag, why = judge(verdict, aspects, stale, has_map, np.isfinite(enc_s), cfg)
        rows.append({'worm': w, 'group': registry.worm(w).group, 'decision': state, 'flag': flag, 'ap_map': has_map,
                     'ring': ring, 'ring_signal': sig, 'enc_s': enc_s, 'label': label, 'before_s': before,
                     'after_s': after, 'used': used, 'in_average': in_avg, 'why': why})
    return pd.DataFrame(rows).set_index('worm') if rows else pd.DataFrame()


# ----------------------------------------------------------------------------- one worm, own grid
def raw(worm: str, cfg: Config, what=WHAT) -> dict:
    """Everything of one worm on its own grid, product units, straight from the product and notebook 23's cache.

        t (T,)  s from the recording start        t_enc  encounter (s from the start; NaN = none)
        K (T, 166)      A-P kymograph, bad frames and invalid columns NaN       apmap  ApMap | None
        img (T, 66, 166) | None    A-P x D-V maps, invalid pixels NaN ('apdv')
        sec (T, 39, 66) | None     nerve-ring section, RAW frame ('ring')        ringmap  RingMap | None"""
    apc, nrc = cfg.ap_cfg(), cfg.nr_cfg()
    pp = _pp(worm)
    t = np.asarray(pp.t_s, float)
    ok = np.asarray(pp.frame_ok, bool)
    f = pp.encounter_frame
    K = np.array(getattr(pp, cfg.load.kymo), float)
    valid = np.asarray(getattr(pp, 'pooled_ap_valid' if pp.has('pooled_ap_valid') else 'ap_valid'), bool)
    K[~ok] = np.nan
    K[:, ~valid] = np.nan
    out = {'worm': worm, 't': t, 't_enc': np.nan if f is None else float(t[int(f)]), 'K': K,
           'apmap': AD.load_map(worm, apc), 'img': None, 'sec': None, 'ringmap': None, 'r0': None}
    chan = None
    if cfg.load.signal != 'ratio':                       # a single channel instead of the ratio
        from . import channels as CH
        chan = CH.load(worm, cfg, pp)                    # FileNotFoundError names the command that makes it
        K = np.array(chan['K'], float)
        K[:, ~valid] = np.nan
        out['K'] = K
    pv = np.asarray(pp.pooled_valid, bool) if pp.has('pooled_valid') else None
    if 'apdv' in what and chan is not None:
        img = np.array(chan['img'], np.float32)
        if pv is not None:
            img[:, ~pv] = np.nan
        out['img'] = img
    elif 'apdv' in what and pp.has(cfg.load.image):
        img = np.array(pp.array(cfg.load.image), np.float32)
        if pv is not None and cfg.load.image.startswith('pooled'):
            img[:, ~pv] = np.nan
        img[~ok] = np.nan
        out['img'] = img
        if pp.has('pooled_R0') and cfg.load.image.startswith('pooled'):
            out['r0'] = np.asarray(pp.pooled_R0, float)
    if 'ring' in what:
        try:
            m = ND.load_map(worm, nrc)
            if m is not None:
                s = ND.load_signal(worm, nrc)
                if len(s['X']) == len(t):
                    out['sec'], out['ringmap'] = s['X'], m
                    if chan is not None:
                        if chan['sec'] is None:
                            out['sec'], out['ringmap'] = None, None
                        else:                            # the same pixels as the ratio section
                            sec = np.array(chan['sec'], np.float32)
                            sec[:, ~np.isfinite(s['X']).any(0)] = np.nan
                            out['sec'] = sec
        except (FileNotFoundError, ValueError):
            pass
    return out


# ----------------------------------------------------------------------------- the bundle
def _grid(tb: float, ta: float, dt: float) -> np.ndarray:
    return dt * np.arange(-int(np.ceil(tb / dt)), int(np.floor(ta / dt)) + 1)


def _on(X, t, tg):
    return AD.on_grid({'K': X, 't': t}, tg)


def _win_for(win: dict, t) -> dict:
    """The quiet window as sample indices of another time vector with the same clock."""
    if not np.isfinite(win['t0']):
        return win
    dt = float(np.nanmedian(np.diff(t)))
    return {**win, 'i0': int(np.searchsorted(t, win['t0'] - dt / 2)), 'i1': int(np.searchsorted(t, win['t1'] + dt / 2))}


def load(cfg: Config | None = None, what=WHAT, names=None, raw_fn=None, verbose: bool = True) -> dict:
    """The bundle ``D`` (module docstring). ``what``: any of 'ap' (always loaded), 'apdv', 'ring'.
    ``names`` / ``raw_fn`` replace the worm selection and the per-worm reader (tests)."""
    cfg = cfg or Config()
    raw_fn = raw_fn or raw
    flags, avg = {}, {}
    if names is None:
        tab = table(cfg)
        names = []
        for w, r in tab.iterrows():
            if r['used']:
                names.append(w)
                flags[w], avg[w] = r['flag'], bool(r['in_average'])
            elif verbose:
                print(f"[xworm] {w}: left out ({r['why']})")
            if r['used'] and verbose and str(r['label']).startswith('differs'):
                print(f"[xworm] {w}: encounter label {r['label']}; time 0 is the product's")
    per = []
    for w in names:
        r = raw_fn(w, cfg, what)
        if r['apmap'] is None or not np.isfinite(r['t_enc']):
            if verbose:
                print(f'[xworm] {w}: left out (no A-P map or no encounter)')
            continue
        per.append(r)
    th, rho = R.polar_grid(cfg.nr_cfg().ring.n_theta, cfg.nr_cfg().ring.n_rho, cfg.nr_cfg().ring.rho_max)
    D = {'names': [r['worm'] for r in per], 'cfg': cfg, 'x_um': AM.col_um(), 'y_um': R.centres(R.N_DVP, R.DVP_UM),
         'theta': th, 'rho': rho, 'ml_um': R.centres(R.N_ML, R.ML_UM), 'dv_um': R.centres(R.N_DVP, R.DVP_UM),
         'zone_names': tuple(R.ZONES), 'sect_names': SECT_NAMES, 'what': tuple(what)}
    D['groups'] = [registry.ALL[w].group if w in registry.ALL else '' for w in D['names']]
    D['flag'] = {w: flags.get(w, '') for w in D['names']}
    D['avg'] = np.array([avg.get(w, True) for w in D['names']], bool)
    W = len(per)
    if not W:
        return {**D, 't': np.zeros(0), 'dt': np.nan}
    dt = cfg.time.dt_s or float(np.median([np.nanmedian(np.diff(r['t'])) for r in per]))
    tb = cfg.time.t_before_s or max(r['t_enc'] - r['t'][0] for r in per)
    tg = _grid(tb, cfg.time.t_after_s, dt)
    Tg = len(tg)
    D.update(t=tg, dt=dt, enc_s=np.array([r['t_enc'] for r in per]),
             cover=np.array([[r['t'][0] - r['t_enc'], r['t'][-1] - r['t_enc']] for r in per]))
    ap = np.full((W, Tg, AM.N_COL), np.nan)
    ap_b = np.full((W, AM.N_COL), np.nan)
    g, g_raw = np.full((W, Tg), np.nan), np.full((W, Tg), np.nan)
    apdv = np.full((W, Tg, R.N_DVP, AM.N_COL), np.nan, np.float32) if 'apdv' in what else None
    ring = 'ring' in what
    sec = np.full((W, Tg, R.N_ML, R.N_DVP), np.nan, np.float32) if ring else None
    polar = np.full((W, Tg, len(th), len(rho)), np.nan, np.float32) if ring else None
    zones = np.full((W, Tg, len(R.ZONES)), np.nan) if ring else None
    has_ring = np.zeros(W, bool)
    wins = []
    apdv_b = np.full((W, R.N_DVP, AM.N_COL), np.nan) if apdv is not None else None
    r0 = np.full((W, R.N_DVP, AM.N_COL), np.nan) if apdv is not None else None
    for i, r in enumerate(per):
        t = r['t'] - r['t_enc']
        m = r['apmap']
        for k in ('K', 'img', 'sec'):                      # the extra low-pass, before anything else
            if r.get(k) is not None:
                r[k] = B.lowpass(r[k], t, cfg)
        graw = _nan(np.nanmean, r['K'], axis=1)
        win = B.quiet_window(graw, t, cfg, r['worm'])
        wins.append(win)
        rb = B.rebase(r['K'], t, cfg, win)
        ap[i] = _on(AM.warp_columns(rb['X'], m), t, tg)
        ap_b[i] = AM.warp_columns(rb['b'], m)
        g[i] = _on(_nan(np.nanmean, rb['X'], axis=1), t, tg)
        g_raw[i] = _on(graw, t, tg)
        if apdv is not None and r['img'] is not None:
            rb2 = B.rebase(r['img'], t, cfg, win)
            apdv[i] = _on(AM.warp_image(rb2['X'], m, native=False), t, tg)
            apdv_b[i] = AM.warp_image(rb2['b'][None], m, native=False)[0]
            if r.get('r0') is not None:
                r0[i] = AM.warp_image(np.where(np.isfinite(rb2['b']), r['r0'], np.nan)[None], m, native=False)[0]
        if ring and r['sec'] is not None:
            rm = r['ringmap']
            X = _on(B.rebase(r['sec'], t, cfg, _win_for(win, t))['X'], t, tg)
            sec[i] = R.warp_section(X, rm)
            polar[i] = R.unroll(X, rm.target, rm.dv_flip, n_theta=len(th), n_rho=len(rho),
                                rho_max=cfg.nr_cfg().ring.rho_max)
            zones[i] = R.zone_means(X, rm.target, rm.dv_flip)
            has_ring[i] = True
            D.setdefault('ref_ring', rm.reference)
        if verbose and win['how'] not in (cfg.baseline.method, 'by hand'):
            print(f"[xworm] {r['worm']}: baseline window is '{win['how']}' "
                  f"({win['t0']:.0f} to {win['t1']:.0f} s from the encounter)")
    post = (tg > 0) & (tg <= cfg.time.t_after_s)
    amp = np.array([_nan(np.nanpercentile, a[post], q=cfg.scale.amp_pct) if np.isfinite(a[post]).any() else np.nan
                    for a in ap])
    D.update(win=wins, amp=amp, g=g, g_raw=g_raw, ap=ap, ap_b=ap_b, has_ring=has_ring)
    if apdv is not None:
        D.update(apdv=apdv, apdv_b=apdv_b, r0=r0)
    if ring:
        D.update(sec=sec, polar=polar, zones=zones)
        in_ring = (rho >= 1) & (rho < 2)
        D['ang'] = _nan(np.nanmean, polar[..., in_ring], axis=3)
        D['rad'] = _nan(np.nanmean, polar, axis=2)
        deg = np.degrees(th)
        D['sect'] = np.stack([_nan(np.nanmean, D['ang'][..., _sector(deg, c)], axis=2) for c in (0, 90, 180, 270)],
                             axis=-1)
    if cfg.scale.how == 'worm_amp':
        scale_by(D, amp)
    elif cfg.scale.how != 'none':
        raise ValueError(f"scale.how must be 'none' or 'worm_amp', not {cfg.scale.how!r}")
    D['scaled'] = cfg.scale.how == 'worm_amp'
    D['raw_fn'] = None if raw_fn is raw else raw_fn
    return D


SIGNALS = ('g', 'ap', 'apdv', 'sec', 'polar', 'zones', 'ang', 'rad', 'sect')     # arrays with a leading (W, Tg)


def _sector(deg, centre: float):
    return np.abs((deg - centre + 180) % 360 - 180) < 45


def scale_by(D: dict, f) -> dict:
    """Divide every signal of ``D`` by one number per worm (in place)."""
    f = np.asarray(f, float)
    for k in SIGNALS:
        if k in D:
            D[k] = (D[k] / f.reshape((-1,) + (1,) * (D[k].ndim - 1))).astype(D[k].dtype)
    return D


def sub(D: dict, worms) -> dict:
    """The bundle restricted to ``worms`` (names, in the bundle's order)."""
    keep = [i for i, w in enumerate(D['names']) if w in set(worms)]
    out = dict(D)
    out['names'] = [D['names'][i] for i in keep]
    out['groups'] = [D['groups'][i] for i in keep]
    out['flag'] = {w: D['flag'][w] for w in out['names']}
    out['win'] = [D['win'][i] for i in keep]
    for k in SIGNALS + ('avg', 'enc_s', 'cover', 'amp', 'g_raw', 'ap_b', 'has_ring', 'apdv_b', 'r0'):
        if k in D:
            out[k] = D[k][keep]
    return out


def label(D: dict, i: int) -> str:
    """Name of worm i for titles: a '*' marks a flagged worm (unsure / not reviewed / stale decision)."""
    w = D['names'][i]
    return w + (' *' if D['flag'].get(w) else '')


# ----------------------------------------------------------------------------- A-P regions
def regions(D: dict, cfg: Config | None = None) -> dict:
    """Traces of the A-P regions between neighbouring reference points (notebook 22), on worm001's axis.

        regions   [{'label': '1-2', 'lo_um', 'hi_um', 'n_col'}, ...] anterior first
        X (W, Tg, n_regions)   mean of each worm's mapped kymograph over the region's columns"""
    cfg = cfg or D['cfg']
    apc = cfg.ap_cfg()
    try:
        ref = AD.load_landmarks(cfg.load.reference, apc) or {}
    except (ValueError, KeyError, OSError):
        ref = {}
    ids = sorted(ref, key=lambda k: ref[k])
    num = AM.numbers(ref) if hasattr(AM, 'numbers') else {i: i for i in ids}
    x = D['x_um']
    regs, cols = [], []
    for a, b in zip(ids[:-1], ids[1:]):
        lo, hi = ref[a] * AM.PX_UM, ref[b] * AM.PX_UM
        selc = (x >= lo) & (x < hi)
        if not selc.any():
            continue
        regs.append({'label': f'{num.get(a, a)}-{num.get(b, b)}', 'lo_um': lo, 'hi_um': hi, 'n_col': int(selc.sum())})
        cols.append(selc)
    X = np.stack([_nan(np.nanmean, D['ap'][:, :, c], axis=2) for c in cols], axis=-1) if cols \
        else np.zeros(D['ap'].shape[:2] + (0,))
    return {'regions': regs, 'X': X, 'ref_um': {num.get(i, i): ref[i] * AM.PX_UM for i in ids}}
