"""Data access for notebook 23: the nerve-ring files, section images, and the cached signal sections.

Nerve-ring file (one per worm, hand-made with ``tool.nr_align_tool``):
    <dataset>/landmarks/nr_landmarks.json      (or <cfg.load.landmark_dir>/<worm>_nr_landmarks.json)
    {"worm", "band_px": [ap0, ap1], "band_mode": "manual" | "predicted", "ring": {c_ml, c_dv, r_in{4}, r_out{4}},
     "ring_guess": bool, "ring_band_px": [ap0, ap1], "reference", "units", "labeled_at", "note"}
``band_px`` = the two A-P positions (native px) that bound the nerve ring. ``band_mode`` 'predicted' = the band was
taken from the reference worm's band through this worm's A-P map (notebook 22); 'manual' = set by hand. ``ring`` is
in the RAW image frame, µm (see ``ring.py``); ``ring_guess`` true = it was saved without being adjusted (not used
for maps); ``ring_band_px`` = the band the section had when the ring was fitted. The previous file is kept as
``.bak``. The D-V flip is NOT stored here: it is read from notebook 22's file, the one place it lives.

Signal sections (heavy to make: the whole 4-D product is read once per worm -> ``extract``, a Slurm stage):
    cache/nralign/<worm>_xsec.npz   mean, max (T, 39, 66) of the signal over the band, n (39, 66) valid voxels,
                                    t_s, frame_ok, t0 (encounter time; NaN = no label), band_px, cols
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import warnings

import numpy as np

from ..apalign import data as AD
from ..apalign.mapping import N_NATIVE, PX_UM, px_to_col
from ..common import registry
from ..common.paths import cache_dir
from . import ring as R
from .config import Config
from .ring import Ring, RingMap

STUDY = 'nralign'
BAND_TOL = 0.5          # native px: bands closer than this are "the same band"

worms = AD.worms        # the worms of this study, reference first (reads cfg.load.reference / cfg.load.worms)
group = AD.group


# ----------------------------------------------------------------------------- notebook 22 (A-P map, D-V flip)
def dv_flip(worm: str, cfg: Config) -> bool:
    """The worm's saved D-V flip (notebook 22); False when it has none or its file cannot be read."""
    try:
        return AD.load_dv_flip(worm, cfg.ap_cfg())
    except (ValueError, KeyError):
        return False


def ap_map(worm: str, cfg: Config):
    """The worm's saved A-P map onto the reference (notebook 22), None when there is none."""
    try:
        return AD.load_map(worm, cfg.ap_cfg())
    except (ValueError, KeyError):
        return None


def ap_points(worm: str, cfg: Config) -> dict:
    """{number: native px} of the worm's notebook-22 points ({} when none): drawn faintly for orientation."""
    try:
        return AD.load_landmarks(worm, cfg.ap_cfg(), seed=False) or {}
    except (ValueError, KeyError):
        return {}


def clean_band(band, min_width: float = 3.0) -> tuple:
    """(ap0, ap1) sorted, inside the image and at least ``min_width`` native px wide."""
    a, b = sorted(float(v) for v in band)
    a = min(max(a, 0.0), N_NATIVE - 1 - min_width)
    b = min(max(b, a + min_width), N_NATIVE - 1.0)
    return a, b


def predicted_band(worm: str, cfg: Config, ref_band, m='load') -> tuple | None:
    """Where the reference worm's band lies on ``worm`` according to its A-P map; None without a map (or band)."""
    if ref_band is None:
        return None
    if worm == cfg.load.reference:
        return tuple(ref_band)
    m = ap_map(worm, cfg) if isinstance(m, str) else m
    if m is None:
        return None
    return clean_band(np.asarray(m.to_target(np.asarray(ref_band, float))), cfg.band.min_width_px)


def same_band(a, b) -> bool:
    return a is not None and b is not None and max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= BAND_TOL


def band_slice(band) -> slice:
    """Native px covered by a band (at least one)."""
    a = int(np.floor(band[0] + 0.5))
    b = int(np.floor(band[1] + 0.5))
    a = min(max(a, 0), N_NATIVE - 1)
    return slice(a, max(min(b, N_NATIVE - 1), a) + 1)


def band_cols(band, n_col: int = 166) -> slice:
    """Product columns whose centre lies in the band (at least one: the nearest)."""
    c0, c1 = int(np.ceil(px_to_col(band[0]))), int(np.floor(px_to_col(band[1])))
    if c1 < c0:
        c0 = c1 = int(round(float(px_to_col((band[0] + band[1]) / 2))))
    c0 = min(max(c0, 0), n_col - 1)
    return slice(c0, min(max(c1, c0), n_col - 1) + 1)


# ----------------------------------------------------------------------------- nerve-ring files
def landmark_path(worm: str, cfg: Config) -> str:
    if cfg.load.landmark_dir:
        return os.path.join(cfg.load.landmark_dir, f'{worm}_nr_landmarks.json')
    return os.path.join(registry.worm(worm).dir, 'landmarks', 'nr_landmarks.json')


def empty_record(worm: str, cfg: Config) -> dict:
    return {'worm': worm, 'saved': False, 'band': None, 'band_mode': 'predicted', 'ring': None, 'ring_guess': False,
            'ring_band': None, 'note': '', 'labeled_at': None, 'reference': None, 'path': landmark_path(worm, cfg)}


def load_record(worm: str, cfg: Config) -> dict:
    """What is stored for one worm:

        saved        the file exists
        band         (ap0, ap1) native px | None        band_mode  'manual' | 'predicted'
        ring         ``Ring`` in the RAW frame | None    ring_guess  True = saved without being adjusted
        ring_band    the band when the ring was fitted
        note, labeled_at, reference, path
    An unreadable file raises ``ValueError`` naming it."""
    out = empty_record(worm, cfg)
    p = out['path']
    if not os.path.exists(p):
        return out
    try:
        with open(p) as f:
            d = json.load(f)
        ring = Ring.from_dict(d['ring']) if d.get('ring') else None
        if ring is not None and ring.problems():
            raise ValueError('; '.join(ring.problems()))
        tup = lambda v: None if v is None else (float(v[0]), float(v[1]))        # noqa: E731
        out.update(saved=True, band=tup(d.get('band_px')), band_mode=str(d.get('band_mode') or 'manual'),
                   ring=ring, ring_guess=bool(d.get('ring_guess', False)), ring_band=tup(d.get('ring_band_px')),
                   note=str(d.get('note') or ''), labeled_at=d.get('labeled_at'), reference=d.get('reference'))
    except (ValueError, KeyError, TypeError, IndexError) as e:
        raise ValueError(f'{p} is not a readable nerve-ring file ({type(e).__name__}: {e}); its previous version '
                         f'is {p}.bak') from e
    return out


def save_record(worm: str, cfg: Config, band, band_mode: str = 'manual', ring: Ring | None = None,
                ring_guess: bool = False, ring_band=None, note: str = '') -> str:
    """Write the nerve-ring file (``ring`` in the RAW frame). Written to a temporary name and moved into place (a
    crash cannot leave half a file); the previous file is kept as ``.bak``. Returns the path."""
    if band_mode not in ('manual', 'predicted'):
        raise ValueError(f"band_mode must be 'manual' or 'predicted', not {band_mode!r}")
    if ring is not None and ring.problems():
        raise ValueError('; '.join(ring.problems()))
    p = landmark_path(worm, cfg)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    band = clean_band(band, cfg.band.min_width_px)
    try:
        dataset = os.path.basename(registry.worm(worm).dir)
    except KeyError:
        dataset = ''
    out = {'schema': 1, 'worm': worm, 'dataset': dataset,
           'band_px': [round(band[0], 2), round(band[1], 2)],
           'band_um': [round(band[0] * PX_UM, 2), round(band[1] * PX_UM, 2)], 'band_mode': band_mode,
           'ring': None if ring is None else ring.as_dict(), 'ring_guess': bool(ring_guess) and ring is not None,
           'ring_band_px': None if ring is None else [round(float(v), 2) for v in (ring_band or band)],
           'dv_flip_when_saved': dv_flip(worm, cfg), 'reference': cfg.load.reference,
           'units': 'band_px: native px along the straightened A-P axis (0.36 um / px, anterior = 0). ring: um in '
                    'the RAW cross-section frame, c_ml = medio-lateral (imaging depth z, 1.08 um / slice, 0 = first '
                    'slice), c_dv = dorso-ventral (image rows, 0.36 um / native row, 0 = first row); r_in / r_out = '
                    'radius of the inner / outer edge at the 4 sides (right = +M-L, left = -M-L, bottom = +D-V, top '
                    '= -D-V). The D-V flip lives in ap_landmarks.json (notebook 22); dv_flip_when_saved is a record '
                    'only',
           'image': 'max over the band of rfp_ref_native (time-median registered RFP)',
           'labeled_at': _dt.datetime.now().isoformat(timespec='seconds'), 'note': note}
    tmp = p + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(p):
        shutil.copy2(p, p + '.bak')
    os.replace(tmp, p)
    return p


def review_reasons(rec: dict, predicted=None) -> list:
    """Why a saved worm needs another look ([] = up to date). ``predicted`` = where the A-P map now puts the
    reference worm's band on this worm (None = unknown / not applicable)."""
    if not rec['saved']:
        return []
    out = []
    if rec['band'] is None:
        out.append('no band')
    if rec['ring'] is None:
        out.append('ring not fitted')
    elif rec['ring_guess']:
        out.append('ring is still the starting guess')
    elif rec['band'] is not None and rec['ring_band'] is not None and not same_band(rec['band'], rec['ring_band']):
        out.append('band moved since the ring was fitted')
    if rec['band'] is not None and rec['band_mode'] == 'predicted' and predicted is not None \
            and not same_band(rec['band'], predicted):
        out.append('band is no longer where the A-P map predicts (reference band or A-P map changed)')
    return out


def usable(rec: dict) -> bool:
    """A record that gives a map: saved, with a band and an adjusted ring."""
    return bool(rec['saved'] and rec['band'] is not None and rec['ring'] is not None and not rec['ring_guess'])


def load_map(worm: str, cfg: Config | None = None):
    """The saved ``RingMap`` of ``worm`` onto the reference worm; None when either has no usable ring. The
    reference maps onto itself."""
    cfg = cfg or Config()
    ref, rec = load_record(cfg.load.reference, cfg), load_record(worm, cfg)
    if not usable(ref) or not usable(rec):
        return None
    r = ref['ring'].aligned(dv_flip(cfg.load.reference, cfg))
    f = dv_flip(worm, cfg)
    return RingMap(rec['ring'].aligned(f), r, worm, cfg.load.reference, dv_flip=f)


def load_maps(cfg: Config, verbose: bool = True) -> dict:
    """{worm: RingMap} for every worm with a usable ring (reference first). The others are reported and skipped;
    worms that need review are reported and used."""
    out, missing = {}, []
    try:
        ref_band = load_record(cfg.load.reference, cfg)['band']
    except ValueError:
        ref_band = None
    for w in worms(cfg):
        try:
            m = load_map(w, cfg)
            rec = load_record(w, cfg)
        except ValueError as e:
            if verbose:
                print(f'[nralign] {w}: skipped ({e})')
            continue
        if m is None:
            missing.append(w)
            continue
        out[w] = m
        why = review_reasons(rec, predicted_band(w, cfg, ref_band))
        if verbose and why:
            print(f"[nralign] {w}: used, but check it in the tool ({'; '.join(why)})")
    if verbose and missing:
        print(f'[nralign] no usable ring yet (skipped): {", ".join(missing)}')
    return out


def status(cfg: Config):
    """One row per worm: band (native px) and how it was set, ring state, D-V flip and A-P map (from notebook 22),
    state of the signal cache, and ``review`` = why the worm should be looked at again ('' = up to date)."""
    import pandas as pd
    rows = []
    try:
        ref_band = load_record(cfg.load.reference, cfg)['band']
    except ValueError:
        ref_band = None
    for w in worms(cfg):
        try:
            r = load_record(w, cfg)
            why = '; '.join(review_reasons(r, predicted_band(w, cfg, ref_band)))
        except ValueError as e:
            r, why = {**empty_record(w, cfg), 'saved': True}, str(e)
        rows.append({'worm': w, 'group': group(w), 'role': 'reference' if w == cfg.load.reference else 'target',
                     'saved': r['saved'],
                     'band_px': '' if r['band'] is None else f"{r['band'][0]:.0f}-{r['band'][1]:.0f}",
                     'band_mode': r['band_mode'] if r['saved'] else '',
                     'ring': '' if r['ring'] is None else 'guess' if r['ring_guess'] else 'fitted',
                     'dv_flip': dv_flip(w, cfg), 'ap_map': ap_map(w, cfg) is not None,
                     'signal': cache_state(w, cfg, r), 'review': why, 'labeled_at': r['labeled_at'] or '',
                     'file': r['path']})
    return pd.DataFrame(rows).set_index('worm')


# ----------------------------------------------------------------------------- anatomy volumes and sections
def _pp(worm: str):
    from g5ht_processing.preproc.io import load_preprocessed
    return load_preprocessed(registry.worm(worm).nd2)


def load_volume(worm: str, cfg: Config | None = None) -> dict:
    """The two time-median anatomy volumes of one worm, RAW frame, straight from the product (two small reads):

        rfp (39, 200, 500)  rfp_ref_native, native resolution (z 1.08 µm, rows / A-P 0.36 µm)
        gfp (39, 66, 166)   gfp_ref, product resolution (1.08 µm)"""
    pp = _pp(worm)
    return {'rfp': np.nan_to_num(np.asarray(pp.rfp_ref_native, np.float32)),
            'gfp': np.nan_to_num(np.asarray(pp.gfp_ref, np.float32))}


def mip(vol: dict, channel: str = 'rfp') -> np.ndarray:
    """z-max projection (D-V, A-P) of a channel, RAW frame."""
    return vol[channel].max(axis=0)


def section(vol: dict, band, channel: str = 'rfp') -> tuple:
    """Cross-section of a channel = max over the A-P band -> (img [M-L, D-V] RAW frame, (d_ml, d_dv) µm / pixel)."""
    if channel == 'rfp':
        return vol['rfp'][:, :, band_slice(band)].max(axis=2), (R.ML_UM, R.DV_UM)
    return vol['gfp'][:, :, band_cols(band, vol['gfp'].shape[2])].max(axis=2), (R.ML_UM, R.DVP_UM)


# ----------------------------------------------------------------------------- signal sections (cached)
def _cache_dir(cfg: Config) -> str:
    if cfg.load.cache_dir:
        os.makedirs(cfg.load.cache_dir, exist_ok=True)
        return cfg.load.cache_dir
    return cache_dir(STUDY)


def cache_path(worm: str, cfg: Config) -> str:
    return os.path.join(_cache_dir(cfg), f'{worm}_xsec.npz')


def cache_state(worm: str, cfg: Config, rec: dict | None = None) -> str:
    """'ok' | 'missing' | 'stale' (cut from another band or another array than the worm's current ones, or the
    product's encounter time changed since) | 'no band'."""
    rec = rec or load_record(worm, cfg)
    if rec['band'] is None:
        return 'no band'
    p = cache_path(worm, cfg)
    if not os.path.exists(p):
        return 'missing'
    try:
        with np.load(p) as z:
            ok = same_band(tuple(z['band_px']), rec['band']) and str(z['array']) == cfg.signal.array
            t0 = float(z['t0'])
    except Exception:  # noqa: BLE001  (unreadable cache = rebuild)
        return 'stale'
    return 'ok' if ok and _same_encounter(worm, t0) else 'stale'


def _same_encounter(worm: str, t0: float) -> bool:
    """Is the encounter time frozen in the cache (NaN = none) still the product's? The cache keeps its own copy,
    so a recording whose encounter was re-labelled and re-preprocessed must be cut again. True when the product
    cannot be read (nothing to compare with)."""
    try:
        pp = _pp(worm)
        enc = pp.encounter_frame
        now = np.nan if enc is None else float(np.asarray(pp.t_s, float)[int(enc)])
    except Exception:  # noqa: BLE001
        return True
    return bool((np.isnan(t0) and np.isnan(now)) or abs(t0 - now) < 1e-6)


def extract(worm: str, cfg: Config | None = None, verbose: bool = True) -> str | None:
    """Cut the worm's signal sections and cache them. Reads the whole (T, 39, 66, 166) product array once (about
    2 GB): run it through Slurm (``g5ht-analysis slurm nralign --stage extract --all-worms``), not on a login
    node. Only voxels of the product's ``valid_mask`` enter. Returns the cache path; None when the worm has no
    saved band, or the cache is already up to date (``cfg.load.recompute`` forces)."""
    cfg = cfg or Config()
    rec = load_record(worm, cfg)
    state = cache_state(worm, cfg, rec)
    if state == 'no band':
        if verbose:
            print(f'[nralign] {worm}: no saved band, nothing to extract (set it in the tool)')
        return None
    p = cache_path(worm, cfg)
    if state == 'ok' and not cfg.load.recompute:
        if verbose:
            print(f'[nralign] {worm}: cache up to date ({p})')
        return None
    pp = _pp(worm)
    arr = pp.array(cfg.signal.array)
    T, nz, ny, nx = arr.shape
    cols = band_cols(rec['band'], nx)
    vm = np.asarray(pp.valid_mask, bool)[:, :, cols]
    mean = np.full((T, nz, ny), np.nan, np.float32)
    mx = np.full((T, nz, ny), np.nan, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for z in range(nz):
            if not vm[z].any():
                continue
            blk = np.asarray(arr[:, z, :, cols], np.float32)
            blk[:, ~vm[z]] = np.nan
            mean[:, z] = np.nanmean(blk, axis=-1)
            mx[:, z] = np.nanmax(blk, axis=-1)
    t = np.asarray(pp.t_s, float)
    enc = pp.encounter_frame
    tmp = p[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, mean=mean, max=mx, n=vm.sum(-1).astype(np.int16), t_s=t,
                        frame_ok=np.asarray(pp.frame_ok, bool), t0=np.nan if enc is None else float(t[int(enc)]),
                        band_px=np.asarray(rec['band'], float), cols=np.array([cols.start, cols.stop]),
                        array=cfg.signal.array)
    os.replace(tmp, p)
    if verbose:
        print(f'[nralign] {worm}: columns {cols.start}-{cols.stop - 1}, {int(vm.any(-1).sum())} section pixels with '
              f'signal -> {p}')
    return p


def load_signal(worm: str, cfg: Config | None = None) -> dict:
    """The worm's cached signal sections on its own grid (RAW frame):

        X (T, 39, 66)   ``cfg.signal.project`` over the band; bad frames and pixels resting on fewer than
                        ``cfg.signal.min_voxels`` voxels NaN; scaled as ``cfg.signal.scale``
        t (T,)          s from the encounter (from the recording start when there is no label: has_enc False)
        n (39, 66)      valid voxels along the band behind each pixel       dt, band, group
    Raises ``FileNotFoundError`` when the cache is missing or stale (run the extract stage)."""
    cfg = cfg or Config()
    state = cache_state(worm, cfg)
    if state != 'ok':
        raise FileNotFoundError(f'{worm}: signal cache is {state}; run `g5ht-analysis slurm nralign --stage extract '
                                f'--worms {worm}`')
    if cfg.signal.project not in ('mean', 'max'):
        raise ValueError(f"signal.project must be 'mean' or 'max', not {cfg.signal.project!r}")
    with np.load(cache_path(worm, cfg)) as z:
        X = z[cfg.signal.project].astype(np.float32)
        t, ok, t0, n, band = z['t_s'], z['frame_ok'], float(z['t0']), z['n'], tuple(z['band_px'])
    X[~ok] = np.nan
    X[:, n < cfg.signal.min_voxels] = np.nan
    if cfg.signal.scale == 'worm_sd':
        X = X / np.nanstd(X)
    elif cfg.signal.scale != 'none':
        raise ValueError(f"signal.scale must be 'none' or 'worm_sd', not {cfg.signal.scale!r}")
    has = np.isfinite(t0)
    return {'worm': worm, 'X': X, 't': t - (t0 if has else 0.0), 'n': n, 'dt': float(np.nanmedian(np.diff(t))),
            'has_enc': bool(has), 'band': band, 'group': group(worm)}


def stack(cfg: Config, maps: dict | None = None, verbose: bool = True) -> dict:
    """Every usable worm's signal sections on a common time grid, before and after ring alignment.

        names, groups, maps
        t (Tg,)                    s from the encounter
        before (W, Tg, 39, 66)     each worm's own section [M-L, D-V], RAW frame (no flip, no alignment)
        after  (W, Tg, 39, 66)     on the reference worm's section (ALIGNED frame): same pixel = same place
        polar  (W, Tg, n_theta, n_rho)   unrolled on each worm's own ring; theta (radians), rho = the bin centres
        zones  (W, Tg, 3)          mean over the pixels inside the inner edge / in the ring / just outside it
        ml_um (39,), dv_um (66,)   pixel centres
    Worms without a usable ring, without an up-to-date signal cache, excluded ones, and (if required) those
    without an encounter label are left out and named."""
    maps = load_maps(cfg, verbose) if maps is None else maps
    sig = {}
    for w in maps:
        if w in cfg.signal.exclude:
            continue
        try:
            s = load_signal(w, cfg)
        except FileNotFoundError as e:
            if verbose:
                print(f'[nralign] {e}')
            continue
        if cfg.signal.require_encounter and not s['has_enc']:
            if verbose:
                print(f'[nralign] {w}: no encounter label, left out of the time-aligned comparison')
            continue
        sig[w] = s
    th, rho = R.polar_grid(cfg.ring.n_theta, cfg.ring.n_rho, cfg.ring.rho_max)
    out = {'names': list(sig), 'groups': [s['group'] for s in sig.values()], 'maps': maps, 'theta': th, 'rho': rho,
           'ml_um': R.centres(R.N_ML, R.ML_UM), 'dv_um': R.centres(R.N_DVP, R.DVP_UM), 'ref': cfg.load.reference}
    if not sig:
        z = np.zeros((0, 0, R.N_ML, R.N_DVP), np.float32)
        return {**out, 't': np.zeros(0), 'before': z, 'after': z, 'polar': np.zeros((0, 0, len(th), len(rho))),
                'zones': np.zeros((0, 0, 3))}
    dt = cfg.signal.dt_s or float(np.median([s['dt'] for s in sig.values()]))
    tg = np.arange(-cfg.signal.t_before_s, cfg.signal.t_after_s + dt / 2, dt)
    bef, aft, pol, zon = [], [], [], []
    for w, s in sig.items():
        m = maps[w]
        X = AD.on_grid({'K': s['X'], 't': s['t']}, tg)
        bef.append(X)
        aft.append(R.warp_section(X, m).astype(np.float32))
        pol.append(R.unroll(X, m.target, m.dv_flip, n_theta=cfg.ring.n_theta, n_rho=cfg.ring.n_rho,
                            rho_max=cfg.ring.rho_max).astype(np.float32))
        zon.append(R.zone_means(X, m.target, m.dv_flip))
    return {**out, 't': tg, 'before': np.stack(bef), 'after': np.stack(aft), 'polar': np.stack(pol),
            'zones': np.stack(zon)}
