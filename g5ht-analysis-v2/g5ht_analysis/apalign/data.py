"""Data access for notebook 22: RFP anatomy images, A-P kymographs and the landmark files.

Landmark file (one per worm, hand-made with ``tool.ap_align_tool``):
    <dataset>/landmarks/ap_landmarks.json      (or <cfg.load.landmark_dir>/<worm>_ap_landmarks.json)
    {"worm", "landmarks_px": {point id: native px}, "landmarks_um": {...}, "dv_flip": bool, "reference",
     "reference_landmarks_px", "units", "labeled_at", "note"}
Points are numbered '1', '2', ...; the same number = the same anatomical place in every worm. ``dv_flip`` True =
the worm's dorso-ventral axis is reversed relative to the reference (apply with ``mapping.flip_dv``). Files saved
before the points were numbered (keys nose, pc_mc, ...) are read as points 1 .. 6.
The previous file is kept as ``.bak``. The reference worm's landmarks start from its existing
``landmarks/landmarks.csv`` (fixed frame of the landmark-registration pilot) when it has no file yet.

Everything read here is light (one 39 x 200 x 500 volume and one (T, 166) array per worm).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import warnings

import numpy as np

from ..common import registry
from ..common.paths import cache_dir
from .config import Config
from .mapping import N_COL, PX_UM, ApMap

STUDY = 'apalign'
# the named landmarks of the landmark-registration pilot / of files saved before points were numbered
LEGACY_NAMES = {'nose': '1', 'pc_mc': '2', 'mc': '3', 'isthmus': '4', 'grinder': '5', 'phx_int': '6'}


def _ids(lm: dict) -> dict:
    """Keys as point ids ('1', '2', ...): legacy names are translated, unknown names dropped."""
    out = {}
    for k, v in lm.items():
        k = LEGACY_NAMES.get(str(k), str(k))
        if k.isdigit():
            out[k] = float(v)
    return out


def sort_ids(ids) -> list:
    return sorted({str(i) for i in ids}, key=int)


def point_colors(ids, cmap: str = 'turbo') -> dict:
    """{point id: colour} from a continuous colour map, in id order (the same id = the same colour in every
    worm and every figure, for a given set of ids)."""
    import matplotlib.pyplot as plt
    ids = sort_ids(ids)
    cm = plt.get_cmap(cmap)
    return {i: cm(0.06 + 0.88 * (k / max(len(ids) - 1, 1))) for k, i in enumerate(ids)}


# ----------------------------------------------------------------------------- worms
def worms(cfg: Config) -> list:
    """The worms of this study, reference first."""
    names = list(cfg.load.worms) or list(registry.ALL)
    unknown = [n for n in names if n not in registry.ALL]
    if unknown:
        raise KeyError(f'not in worms.csv: {unknown}')
    ref = cfg.load.reference
    return [ref] + [n for n in names if n != ref]


def group(worm: str) -> str:
    return registry.worm(worm).group


# ----------------------------------------------------------------------------- landmark files
def landmark_path(worm: str, cfg: Config) -> str:
    if cfg.load.landmark_dir:
        return os.path.join(cfg.load.landmark_dir, f'{worm}_ap_landmarks.json')
    return os.path.join(registry.worm(worm).dir, 'landmarks', 'ap_landmarks.json')


def seed_reference(worm: str) -> dict:
    """Points of ``worm`` from its landmark-pilot ``landmarks/landmarks.csv`` (fixed-frame row), {} if absent."""
    import pandas as pd
    try:
        w = registry.worm(worm)
        p = os.path.join(w.dir, 'landmarks', 'landmarks.csv')
        if not os.path.exists(p):
            return {}
        df = pd.read_csv(p)
        g = df[df['frame'] == int(w.dataset.fixed_index)]
        return _ids({str(n): float(x) for n, x in zip(g['name'], g['x'])})
    except Exception:  # noqa: BLE001  (no pilot labels, unreadable csv: start empty)
        return {}


def load_record(worm: str, cfg: Config, seed: bool = True) -> dict:
    """Everything stored for one worm, keyed by point ID (not number):

        points {id: native px}   saved (file exists)   dv_flip   note   labeled_at
        snapshot {id: px} | None   the reference's points when this worm was saved
        reference                  the reference worm the file was labelled against (None = unknown)
    A worm without a file has no points, except the reference when ``cfg.map.seed_from_pilot`` (pilot points).
    An unreadable file raises ``ValueError`` naming it."""
    p = landmark_path(worm, cfg)
    out = {'worm': worm, 'points': {}, 'saved': False, 'dv_flip': False, 'note': '', 'labeled_at': None,
           'snapshot': None, 'reference': None, 'path': p}
    if os.path.exists(p):
        try:
            with open(p) as f:
                d = json.load(f)
            out.update(points=_ids(d['landmarks_px']), saved=True, dv_flip=bool(d.get('dv_flip', False)),
                       note=str(d.get('note') or ''), labeled_at=d.get('labeled_at'), reference=d.get('reference'),
                       snapshot=_ids(d['reference_landmarks_px']) if d.get('reference_landmarks_px') else None)
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f'{p} is not a readable landmark file ({type(e).__name__}: {e}); its previous version '
                             f'is {p}.bak') from e
    elif seed and worm == cfg.load.reference and cfg.map.seed_from_pilot:
        out['points'] = seed_reference(worm)
    return out


def load_landmarks(worm: str, cfg: Config, seed: bool = True, numbered: bool = True):
    """The worm's points as {number: native px}, or None when it has none.

    ``numbered`` (default): keys are the point NUMBERS ('1' = most anterior on the reference), and only points the
    reference has are returned: this is what maps and figures use. ``numbered=False``: keys are the stable point
    ids of the file."""
    pts = load_record(worm, cfg, seed)['points']
    if numbered:
        from .mapping import renumber
        ref = pts if worm == cfg.load.reference else load_record(cfg.load.reference, cfg, seed)['points']
        pts = renumber(pts, ref)
    return pts or None


def load_dv_flip(worm: str, cfg: Config | None = None) -> bool:
    """The saved D-V flip of ``worm`` (False when it has no file or the file predates the flip)."""
    return load_record(worm, cfg or Config(), seed=False)['dv_flip']


def save_landmarks(worm: str, landmarks: dict, cfg: Config, note: str = '', reference_landmarks: dict | None = None,
                   dv_flip: bool = False):
    """Write the landmark file; ``landmarks`` and ``reference_landmarks`` are keyed by point ID. The file is written
    to a temporary name and moved into place (a crash cannot leave half a file); the previous file is kept as
    ``.bak``. Returns the path."""
    p = landmark_path(worm, cfg)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    lm = {k: float(landmarks[k]) for k in sorted(landmarks, key=lambda k: float(landmarks[k]))}
    try:
        dataset = os.path.basename(registry.worm(worm).dir)
    except KeyError:
        dataset = ''
    out = {'schema': 2, 'worm': worm, 'dataset': dataset,
           'landmarks_px': lm, 'landmarks_um': {k: round(v * PX_UM, 2) for k, v in lm.items()},
           'dv_flip': bool(dv_flip), 'reference': cfg.load.reference,
           'reference_landmarks_px': None if reference_landmarks is None
           else {k: float(v) for k, v in reference_landmarks.items()},
           'units': 'landmarks_px: native px along the straightened A-P axis (0.36 um / px, anterior = 0); '
                    'product column = (px - 1) / 3. Keys = stable point ids (same id = same anatomical place in '
                    'every worm); the NUMBER shown in the tool and figures is the rank of the point along the '
                    'reference worm. dv_flip true = reverse the D-V (row) axis to match the reference',
           'image': 'z-max of rfp_ref_native (time-median registered RFP)',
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


def is_labelled(worm: str, cfg: Config) -> bool:
    return os.path.exists(landmark_path(worm, cfg))


def review_reasons(rec: dict, ref_points: dict, cfg: Config) -> list:
    """Why a saved worm needs another look ([] = up to date); see ``mapping.review``."""
    from .mapping import review
    if not rec['saved'] or rec['worm'] == cfg.load.reference:
        return []
    out = review(rec['points'], ref_points, rec['snapshot'])
    if rec['reference'] not in (None, cfg.load.reference):
        out.insert(0, f"labelled against {rec['reference']}, not {cfg.load.reference}")
    return out


def status(cfg: Config):
    """One row per worm: group, saved?, points shared with the reference (those make the map) out of the
    reference's, D-V flip, and ``review`` = why a saved worm should be looked at again ('' = up to date)."""
    import pandas as pd
    rows = []
    ref = load_record(cfg.load.reference, cfg)['points']
    for w in worms(cfg):
        try:
            r = load_record(w, cfg)
            why = '; '.join(review_reasons(r, ref, cfg))
        except ValueError as e:
            r, why = {'saved': True, 'points': {}, 'dv_flip': False, 'labeled_at': None, 'path': landmark_path(w, cfg)}, str(e)
        rows.append({'worm': w, 'group': group(w), 'role': 'reference' if w == cfg.load.reference else 'target',
                     'saved': r['saved'], 'points': f"{len(set(r['points']) & set(ref))}/{len(ref)}",
                     'dv_flip': r['dv_flip'], 'review': why, 'labeled_at': r['labeled_at'] or '', 'file': r['path']})
    return pd.DataFrame(rows).set_index('worm')


def load_map(worm: str, cfg: Config | None = None):
    """The saved ``ApMap`` of ``worm`` onto the reference worm (points keyed by number); None when the worm or the
    reference is not labelled. The reference worm maps onto itself."""
    cfg = cfg or Config()
    ref = load_landmarks(cfg.load.reference, cfg)
    lm = load_landmarks(worm, cfg)
    if ref is None or lm is None or len(ref) < 2:
        return None
    flip = load_dv_flip(worm, cfg)
    if worm == cfg.load.reference:
        return ApMap.identity(ref, worm, dv_flip=flip)
    return ApMap(lm, ref, cfg.map.extrapolate, worm=worm, ref=cfg.load.reference, dv_flip=flip)


def load_maps(cfg: Config, verbose: bool = True) -> dict:
    """{worm: ApMap} for every labelled worm (reference first). Worms without points, or with unusable ones, are
    reported and skipped; worms that need review are reported and used."""
    out, missing = {}, []
    ref = load_record(cfg.load.reference, cfg)['points']
    for w in worms(cfg):
        try:
            m = load_map(w, cfg)
            why = review_reasons(load_record(w, cfg), ref, cfg)
        except ValueError as e:
            if verbose:
                print(f'[apalign] {w}: skipped ({e})')
            continue
        if m is None:
            missing.append(w)
            continue
        out[w] = m
        if verbose and why:
            print(f"[apalign] {w}: used, but check it in the tool ({'; '.join(why)})")
    if verbose and missing:
        print(f'[apalign] not labelled yet (skipped): {", ".join(missing)}')
    return out


# ----------------------------------------------------------------------------- anatomy (RFP)
def _pp(worm: str):
    from g5ht_processing.preproc.io import load_preprocessed
    return load_preprocessed(registry.worm(worm).nd2)


def load_anatomy(worm: str, cfg: Config | None = None) -> dict:
    """RFP anatomy of one worm in the straightened frame the kymograph columns come from.

        mip      (200, 500) z-max of the time-median registered RFP (native px)
        profile  (500,)     its mean over the dorso-ventral axis: the 1-D RFP A-P profile
        valid    (166,)     bool, product columns with enough valid voxels
        edge_px  float      anterior edge of the tissue (first native px where the profile passes 15 % of its max)
    Cached in cache/apalign/<worm>_anat.npz."""
    cfg = cfg or Config()
    p = os.path.join(cache_dir(STUDY), f'{worm}_anat.npz')
    if os.path.exists(p) and not cfg.load.recompute:
        with np.load(p) as z:
            return {k: (z[k] if z[k].ndim else float(z[k])) for k in z.files}
    pp = _pp(worm)
    vol = np.asarray(pp.rfp_ref_native, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mip = np.nanmax(vol, axis=0)
    mip = np.nan_to_num(mip, nan=0.0).astype(np.float32)
    prof = mip.mean(axis=0)
    name = cfg.load.valid if pp.has(cfg.load.valid) else 'ap_valid'
    valid = np.asarray(getattr(pp, name), bool)
    sm = np.convolve(prof, np.ones(5) / 5, mode='same')
    above = np.flatnonzero(sm > 0.15 * np.percentile(sm, 99))
    out = {'mip': mip, 'profile': prof.astype(np.float32), 'valid': valid,
           'edge_px': float(above[0]) if len(above) else 0.0}
    np.savez_compressed(p, **out)
    return out


# ----------------------------------------------------------------------------- kymographs
def load_kymo(worm: str, cfg: Config | None = None) -> dict:
    """The A-P kymograph of one worm on its own columns.

        K (T, 166)  cfg.load.kymo, bad frames NaN, scaled as cfg.kymo.scale
        t (T,)      s from the encounter (from the recording start when there is no encounter label: has_enc False)
        valid (166,) bool      dt  median volume period (s)      group"""
    cfg = cfg or Config()
    pp = _pp(worm)
    K = np.array(getattr(pp, cfg.load.kymo), float)
    name = cfg.load.valid if pp.has(cfg.load.valid) else 'ap_valid'
    valid = np.asarray(getattr(pp, name), bool)
    t = np.asarray(pp.t_s, float)
    ok = np.asarray(pp.frame_ok, bool)
    K[~ok] = np.nan
    K[:, ~valid] = np.nan
    enc = pp.encounter_frame
    t0 = float(t[int(enc)]) if enc is not None else 0.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        if cfg.kymo.scale == 'worm_sd':
            K = K / np.nanstd(K)
        elif cfg.kymo.scale == 'demean':
            K = K - np.nanmean(K, axis=0, keepdims=True)
        elif cfg.kymo.scale != 'none':
            raise ValueError(f"kymo.scale must be 'none', 'worm_sd' or 'demean', not {cfg.kymo.scale!r}")
    return {'worm': worm, 'K': K, 't': t - t0, 'valid': valid, 'dt': float(np.nanmedian(np.diff(t))),
            'has_enc': enc is not None, 'group': group(worm)}


def time_grid(kymos: dict, cfg: Config) -> np.ndarray:
    dt = cfg.kymo.dt_s or float(np.median([k['dt'] for k in kymos.values()]))
    return np.arange(-cfg.kymo.t_before_s, cfg.kymo.t_after_s + dt / 2, dt)


def on_grid(k: dict, tg: np.ndarray) -> np.ndarray:
    """``k['K']`` on the common time grid ``tg`` (nearest volume within one grid step, NaN otherwise)."""
    t = k['t']
    i = np.clip(np.searchsorted(t, tg), 1, len(t) - 1)
    i = np.where(np.abs(t[i - 1] - tg) <= np.abs(t[i] - tg), i - 1, i)
    out = k['K'][i].copy()
    out[np.abs(t[i] - tg) > (tg[1] - tg[0])] = np.nan
    return out


def stack(cfg: Config, maps: dict | None = None, verbose: bool = True) -> dict:
    """Every labelled worm's kymograph on the common time grid, before and after mapping.

        names, groups     worms used (labelled; excluded ones and, if required, those without encounter dropped)
        t (Tg,)           s from the encounter           x_um (166,) column centres, µm
        before (W, Tg, 166)   on each worm's own columns
        after  (W, Tg, 166)   on the reference worm's columns
        maps              {worm: ApMap}"""
    from .mapping import col_um, warp_columns
    maps = load_maps(cfg, verbose) if maps is None else maps
    ks = {}
    for w in maps:
        if w in cfg.kymo.exclude:
            continue
        k = load_kymo(w, cfg)
        if cfg.kymo.require_encounter and not k['has_enc']:
            if verbose:
                print(f'[apalign] {w}: no encounter label, left out of the time-aligned comparison')
            continue
        ks[w] = k
    if not ks:
        return {'names': [], 'groups': [], 't': np.zeros(0), 'x_um': col_um(), 'before': np.zeros((0, 0, N_COL)),
                'after': np.zeros((0, 0, N_COL)), 'maps': maps}
    tg = time_grid(ks, cfg)
    before = np.stack([on_grid(k, tg) for k in ks.values()])
    after = np.stack([warp_columns(b, maps[w]) for b, w in zip(before, ks)])
    return {'names': list(ks), 'groups': [k['group'] for k in ks.values()], 't': tg, 'x_um': col_um(),
            'before': before, 'after': after, 'maps': maps}
