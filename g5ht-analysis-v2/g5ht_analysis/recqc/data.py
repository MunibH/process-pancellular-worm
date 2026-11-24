"""Data of notebook 25: which recordings, what must exist first, and the per-recording QC cache.

    recordings(cfg)        the recordings under review (a section of g5ht-processing/datasets.txt), each a ``Rec``
    prerequisites(cfg)     one row per recording: what exists, what is missing, and the command that makes it
    build(rec, cfg)        compute everything the QC figures need -> cache/recqc/<dataset>.npz (a Slurm stage)
    load(rec, cfg)         -> ``Bundle``: arrays ``b['name']``, ``b.meta``, time axes

The cache holds only small things (per-volume traces, 20 Hz behaviour, projections, kymographs, numbers), so the
notebook and the decision tool stay fast. ``build`` reads the product's 2-D / 3-D arrays (never the 4-D movie) and
the NIR results; about 20-60 s per recording.

Clocks. Every figure uses seconds from the START of the recording (first confocal volume = 0), because the whole
recording is under review; the encounter is a marked time on that axis. ``Bundle.t`` (T,) is the volume clock,
``Bundle.t20`` (N,) the 20 Hz NIR clock on the same axis.

Every recording, registered in worms.csv or not, gets its own 20 Hz kinematics file cache/recqc/kin/<dataset>.npz,
read from the NIR results when the QC cache is built. The analysis cache cache/kinematics/<worm>.npz is not used.
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass

import numpy as np

from ..common import registry
from ..common import usable as U
from ..common.paths import cache_dir
from .config import Config

STUDY = 'recqc'
BUILD_VERSION = 1            # bump when the cache content changes: older caches then count as stale
BAD_BITS = {'manual': 1, 'zncc': 2, 'intensity': 4, 'missing': 8, 'startup': 16}
KP_NAMES = ('nose', 'metacorpus', 'grinder')
STATICS = {'rfp': 'rfp_ref', 'gfp': 'gfp_ref', 'snr': 'snr_map', 'valid': 'valid_mask'}
AXES = ('z', 'y', 'x')       # projection along M-L (depth) / D-V / A-P -> top, side, end view


# ----------------------------------------------------------------------------- recordings
@dataclass(frozen=True)
class Rec:
    nd2: str
    note: str = ''             # the "(...)" note of datasets.txt

    @property
    def dir(self) -> str:
        return U.dataset_dir(self.nd2)

    @property
    def name(self) -> str:
        return U.dataset_name(self.nd2)

    @property
    def worm(self) -> str:
        """Registry name ('' when the recording is not in worms.csv)."""
        return _BY_ND2().get(os.path.abspath(self.nd2), '')

    @property
    def group(self) -> str:
        if self.worm:
            return registry.worm(self.worm).group
        n = self.name.lower()
        return ('gfp' if 'gfprfp' in n else 'adft' if ('tetx' in n or 'adft' in n) else 'nsmt' if 'nsmt' in n
                else 'g5ht' if 'g5ht' in n else 'other')

    @property
    def label(self) -> str:
        """Short label: the worm name when registered, else date + worm number."""
        if self.worm:
            return self.worm
        import re
        d = re.search(r'date-(\d+)', self.name)
        w = re.search(r'(worm\d+)', self.name)
        s = re.search(r'strain-([^_]+)', self.name)
        return '_'.join(x.group(1) for x in (d, s, w) if x) or self.name

    def file(self, *parts) -> str:
        return os.path.join(self.dir, *parts)


def _BY_ND2() -> dict:
    return {os.path.abspath(w.nd2): n for n, w in registry.ALL.items()}


def recordings(cfg: Config) -> list:
    """The recordings under review, in datasets.txt order (registered worms that are not in the section are
    appended). ``cfg.load.datasets`` narrows it by dataset name, worm name or nd2 path."""
    from ..global1d import browse as BR
    items = list(BR.section_items(cfg.load.section, cfg.load.datasets_txt or None))
    have = {os.path.abspath(p) for p, _ in items}
    items += [(w.nd2, 'in worms.csv, not in this section') for w in registry.ALL.values()
              if os.path.abspath(w.nd2) not in have]
    recs = [Rec(p, note) for p, note in items]
    if cfg.load.registered_only:
        recs = [r for r in recs if r.worm]
    if cfg.load.datasets:
        want = {str(x) for x in cfg.load.datasets}
        want_abs = {os.path.abspath(x) for x in want if x.endswith('.nd2')}
        hit = [r for r in recs if r.name in want or r.worm in want or r.label in want or os.path.abspath(r.nd2) in want_abs]
        found = {x for r in hit for x in (r.name, r.worm, r.label, os.path.abspath(r.nd2))}
        missing = [x for x in want if x not in found and os.path.abspath(x) not in found]
        extra = [Rec(x) for x in missing if x.endswith('.nd2')]          # a path outside the section is allowed
        missing = [x for x in missing if not x.endswith('.nd2')]
        if missing:
            raise KeyError(f'not found in section {cfg.load.section!r} or worms.csv: {missing}')
        recs = hit + extra
    return recs


def rec(x, cfg: Config | None = None) -> Rec:
    """A ``Rec`` from a Rec, an nd2 path, a worm name, a dataset name or a label."""
    if isinstance(x, Rec):
        return x
    x = str(x)
    if x in registry.ALL:
        return Rec(registry.worm(x).nd2)
    if x.endswith('.nd2') or os.path.isabs(x):
        return Rec(x if x.endswith('.nd2') else x + '.nd2')
    for r in recordings(cfg or Config()):
        if x in (r.name, r.label):
            return r
    raise KeyError(f'no recording {x!r}')


# ----------------------------------------------------------------------------- paths
def _cache_dir(cfg: Config) -> str:
    if cfg.load.cache_dir:
        os.makedirs(cfg.load.cache_dir, exist_ok=True)
        return cfg.load.cache_dir
    return cache_dir(STUDY)


def cache_path(r: Rec, cfg: Config) -> str:
    return os.path.join(_cache_dir(cfg), f'{r.name}.npz')


def kin_file(r: Rec, cfg: Config) -> tuple:
    """(name, folder) of the recording's own 20 Hz kinematics file, cache/recqc/kin/<dataset>.npz. The QC does not
    read cache/kinematics/<worm>.npz: that file may predate the product (other volume count, other encounter),
    and a recording must be reviewable whatever state the analysis caches are in."""
    return r.name, os.path.join(_cache_dir(cfg), 'kin')


def cache_state(r: Rec, cfg: Config) -> str:
    """'ok' | 'missing' | 'stale' (the product, the NIR file or the QC code changed since it was built)."""
    p = cache_path(r, cfg)
    if not os.path.exists(p):
        return 'missing'
    try:
        with np.load(p, allow_pickle=False) as z:
            m = json.loads(str(z['meta_json']))
    except Exception:  # noqa: BLE001
        return 'stale'
    if m.get('build_version') != BUILD_VERSION:
        return 'stale'
    now = U.fingerprint(r.nd2)
    return 'ok' if all(m.get('fingerprint', {}).get(k) == now.get(k) for k in U.FP_KEYS) else 'stale'


# ----------------------------------------------------------------------------- prerequisites
def _product_state(r: Rec) -> tuple:
    """(state, detail): 'ok' | 'old schema' | 'legacy' | 'missing'."""
    z = r.file('preprocess', 'preprocessed.zarr')
    if not os.path.exists(z):
        return 'missing', 'no preprocess/preprocessed.zarr'
    fp = U.fingerprint(r.nd2)
    s = fp.get('schema') or '?'
    try:
        major, minor = (int(v) for v in s.split('.'))
    except ValueError:
        return 'legacy', f'schema {s}'
    if major < 2:
        return 'legacy', f'schema {s}'
    return ('ok', f'schema {s}') if (major, minor) >= (2, 2) else ('old schema', f'schema {s} (< 2.2: no pooled product)')


def _nir_state(r: Rec) -> tuple:
    rez = r.file('nir', 'nir_rez.h5')
    if not os.path.exists(rez):
        return 'missing', 'no nir/nir_rez.h5'
    v = U.fingerprint(r.nd2).get('nir_format')
    return ('ok', f'format {v}') if (v or 1) >= 2 else ('v1', 'format 1: velocity has the sign bug')


def _sync_file(r: Rec) -> str:
    return next((p for p in (r.file('nir', 'sync_results.h5'), r.file('sync_results.h5')) if os.path.exists(p)), '')


def basis_ok() -> bool:
    from ..kinematics import basis as B
    return os.path.exists(B.path())


def prerequisites(cfg: Config, recs=None):
    """One row per recording: every input notebook 25 needs, and ``fix`` = the first command to run.

    product   preprocessed.zarr (schema >= 2.2)             g5ht slurm preprocess
    nir       NIR behaviour results, format 2               g5ht slurm nir / nir-locomotion
    sync      NIR <-> confocal synchronisation              g5ht slurm nir
    encounter hand label qc/encounter.json                  g5ht encounter set (or label_encounter.ipynb)
    pumps     hand-labelled pumping (optional)              g5ht labels export / import --kind pumps
    review    automatic scorecard + review figures          g5ht review
    movies    review movies (optional, section 2h)          g5ht slurm review-movies
    basis     pooled eigenworm basis (once, for v_posture)  notebook 24 / g5ht-analysis slurm kinematics --stage basis
    qc_cache  this notebook's cache                         notebook 24 / g5ht-analysis slurm recqc --stage build
    """
    import pandas as pd
    rows = []
    b_ok = basis_ok()
    for r in (recs if recs is not None else recordings(cfg)):
        prod, pd_ = _product_state(r)
        nir, nd_ = _nir_state(r)
        enc = 'ok' if os.path.exists(r.file('qc', 'encounter.json')) else 'missing'
        mov = all(os.path.exists(r.file('review', f'{k}.mp4')) for k in ('mip_all', 'mip_z'))
        row = {'recording': r.label, 'worm': r.worm, 'group': r.group, 'product': prod, 'nir': nir,
               'sync': 'ok' if _sync_file(r) else 'missing', 'encounter': enc,
               'pumps': 'ok' if os.path.exists(r.file('nir', 'pumps.csv')) else 'none',
               'review': 'ok' if os.path.exists(r.file('review', 'scorecard.json')) else 'missing',
               'movies': 'ok' if mov else 'none', 'basis': 'ok' if b_ok else 'missing',
               'qc_cache': cache_state(r, cfg) if prod in ('ok', 'old schema') else '-'}
        nd = f'--nd2 {r.nd2}'
        fix = ''
        if prod in ('missing', 'legacy'):
            fix = f'g5ht slurm preprocess {nd}   # {pd_}'
        elif row['qc_cache'] != 'ok':
            fix = f'g5ht-analysis slurm recqc --stage build -- --dataset {r.name}   # or notebook 24'
        elif nir == 'missing':
            fix = f'g5ht slurm nir {nd}   # then: g5ht slurm preprocess {nd} -- --stages signal'
        elif nir == 'v1':
            fix = f'g5ht slurm nir-locomotion {nd}   # then: g5ht slurm preprocess {nd} -- --stages signal'
        elif enc == 'missing':
            fix = f'g5ht encounter suggest {nd}   # then set / accept; or g5ht-processing/notebooks/label_encounter.ipynb'
        elif row['review'] == 'missing':
            fix = f'g5ht review {nd}'
        elif prod == 'old schema':
            fix = f'g5ht slurm preprocess {nd} -- --stages signal   # {pd_}'
        elif not b_ok:
            fix = 'g5ht-analysis slurm kinematics --stage basis   # after --stage extract; or notebook 24'
        row['fix'] = fix
        rows.append(row)
    return pd.DataFrame(rows).set_index('recording')


# ----------------------------------------------------------------------------- build
def _proj(vol, how: str, axis: int):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return (np.nanmax if how == 'max' else np.nanmean)(vol, axis=axis).astype(np.float32)


def _beh_cfg(basis: str = 'pooled'):
    from ..sigbeh.config import Config as BehConfig
    return BehConfig().with_(kin=dict(basis=basis))


def _kinematics(r: Rec, cfg: Config, t_s: np.ndarray, T: int, log: list) -> dict:
    """20 Hz behaviour from the NIR results -> arrays for the cache ({} when there are no NIR results)."""
    from ..kinematics import data as KD
    from ..kinematics import movement as MV
    from ..kinematics import posture as P
    from ..nose import metrics as NM
    from ..sigbeh import envelope as EN
    from ..sigbeh import motion as MO
    name, folder = kin_file(r, cfg)
    f = KD.kin_path(name, folder)
    newer = lambda a, b: os.path.exists(a) and os.path.exists(b) and os.path.getmtime(a) > os.path.getmtime(b)  # noqa: E731
    rez = r.file('nir', 'nir_rez.h5')
    fresh = os.path.exists(f) and not newer(rez, f) and not newer(_sync_file(r), f) and not cfg.load.recompute
    if fresh:
        with np.load(f, allow_pickle=False) as z:
            fresh = int(z['T']) == T and np.allclose(z['t_s'], t_s)
    if not fresh:
        KD.extract(name, out_dir=folder, allow_v1=cfg.load.allow_v1, nd2=r.nd2)
    kin = KD.load_kin(name, folder)
    basis = 'pooled' if basis_ok() else 'own'
    if basis == 'own':
        log.append('pooled eigenworm basis missing: v_posture computed on this recording\'s own eigenworms '
                   '(not comparable across recordings)')
    bc = _beh_cfg(basis)
    kin.compute(bc)
    V = kin.volumes()
    nose = NM.compute(kin, bc)
    NV = nose.volumes(kin)
    ok20 = np.isfinite(kin.v_post)
    E = MO.energy(kin.v_post, kin.speed * 1000.0, kin.fs, bc.motion, bc.env, bc.kin.max_gap_s, use=ok20)
    vol = lambda x, mf=0.5: P.to_volumes(x, kin.vol, kin.T, None, 'mean', mf)[0]      # noqa: E731
    dt = float(np.nanmedian(np.diff(t_s)))
    out = {'kin_frac': V['kin_frac'], 'v_post': V['v_post'], 'k_speed_um': V['k_speed'] * 1000.0,
           'k_vel_um': V['k_vel'] * 1000.0, 'head_vpost': V['head_vpost'],
           'vpost_up': vol(E['up']), 'motion': vol(E['E']), 'motion_post': vol(E['post']),
           'motion_trans': vol(E['trans'])}
    for col, src in (('p_move', out['v_post']), ('p_speed', out['k_speed_um'])):
        x = MV.smooth(np.asarray(src, float), dt, bc.move.smooth_s)
        if np.isfinite(x).sum() > 10:
            lo, hi = MV.limits(x, bc.move)
            out[col] = MV.scale(x, lo, hi, bc.move.log)
        else:
            out[col] = np.full(T, np.nan)
    out['p_all'] = MV.combine(out['p_move'], out['p_speed'], bc.move.combine)
    for c in ('nose_frac', 'nose_deg', 'nose_abs', 'nose_env', 'nose_bending', 'nose_f_spec'):
        out[c] = NV[c]
    # tracking quality per volume
    n_nir = np.bincount(kin.vol[kin.vol >= 0], minlength=T)[:T]
    out['n_nir'] = n_nir.astype(np.int16)
    out['loco_frac'] = P.to_volumes(kin.loco_valid.astype(float), kin.vol, kin.T)[0]
    raw_valid = kin.valid_nir if kin.valid_nir is not None else kin.valid
    out['spline_frac'] = P.to_volumes(raw_valid.astype(float), kin.vol, kin.T)[0]
    kp_ok = np.full((len(kin.t), 3), np.nan)
    if kin.kp is not None and kin.kp.size:
        kp_ok = (kin.kp[:, 2, :] >= bc.kin.kp_min_conf).astype(float)
    out['kp_frac'] = P.to_volumes(kp_ok, kin.vol, kin.T)[0]
    out = {k: np.asarray(v, np.float32) for k, v in out.items()}
    # 20 Hz traces for the close-ups (recording clock)
    off = (kin.t_vol[0] - 0.0)                       # kin.t and kin.t_vol share a clock; volume 0 -> t = 0
    Q = nose.qc
    out.update(t20=(kin.t - off).astype(np.float32), v_post20=kin.v_post.astype(np.float32),
               vpost_up20=E['up'].astype(np.float32), speed20=(kin.speed * 1000.0).astype(np.float32),
               vel20=(kin.velocity * 1000.0).astype(np.float32), motion20=E['E'].astype(np.float32),
               nose_deg20=nose.deg.astype(np.float32), nose_env20=nose.env.astype(np.float32),
               nose_ok20=nose.ok.astype(bool), spline_ok20=raw_valid.astype(bool))
    info = {'fs': float(kin.fs), 'n_frames': int(len(kin.t)), 'format_version': int(kin.format_version),
            'basis': basis, 'spline_frac': float(np.mean(raw_valid)), 'analysed_frac': float(np.mean(kin.valid)),
            'loco_frac': float(np.mean(kin.loco_valid)), 'nose_ok_frac': float(np.mean(nose.ok)),
            'nose_qc': {c: float(np.mean(Q[c])) for c in Q.columns},
            'kp_frac': {n: float(np.nanmean(kp_ok[:, i])) for i, n in enumerate(KP_NAMES)},
            'glitch_frac': float(E['clip_frac']), 'glitch_at': float(E['clip_at']),
            'scale_vpost_up': float(E['scale']['up']), 'scale_speed': float(E['scale']['speed_s']),
            'unmapped_frac': float(np.mean(n_nir == 0)), 'nir_per_volume': float(np.median(n_nir[n_nir > 0])) if (n_nir > 0).any() else 0.0,
            'median_length_um': float(np.nanmedian(kin.length_um[raw_valid])) if raw_valid.any() else np.nan}
    return {'arrays': out, 'info': info}


def build(r, cfg: Config | None = None, verbose: bool = True) -> str | None:
    """Compute the QC cache of one recording. Returns the path; None when it is up to date
    (``cfg.load.recompute`` forces). Raises ``FileNotFoundError`` / ``ValueError`` when there is no usable product."""
    from g5ht_processing.preproc.io import load_preprocessed
    cfg = cfg or Config()
    r = rec(r, cfg)
    p = cache_path(r, cfg)
    if cache_state(r, cfg) == 'ok' and not cfg.load.recompute:
        if verbose:
            print(f'[recqc] {r.label}: cache up to date')
        return None
    pp = load_preprocessed(r.nd2)
    m = pp.meta
    log, A = [], {}
    get = lambda k: np.asarray(getattr(pp, k)) if pp.has(k) else None        # noqa: E731
    t_s = np.asarray(pp.t_s, float)
    T = len(t_s)
    t = t_s - t_s[0]
    enc = pp.encounter_frame
    A['t'] = t.astype(np.float32)
    ok = np.asarray(pp.frame_ok, bool) if pp.has('frame_ok') else np.ones(T, bool)
    A['frame_ok'] = ok
    for k in ('bad_reason_t', 'zncc_patch_mean_t', 'invalid_frac_t', 'missing_frac_t', 'pooled_cover_t', 'global_rfp',
              'global_gfp', 'bleach_rfp', 'bleach_gfp', 'null_region_t', 'volume_dropped', 'global_signal',
              'beh_velocity', 'beh_speed', 'beh_reversal', 'beh_pumping', 'beh_posture_head_curv', 'zncc_tz',
              'bad_tz', 'kymo_ap_t', 'pooled_kymo_ap_t', 'ap_valid', 'pooled_ap_valid'):
        v = get(k)
        if v is not None:
            A[k] = v.astype(np.float32) if v.dtype.kind == 'f' else v
    # ---- signal: z-projection movie -> S, time-averaged maps, snapshots
    zm = get('zmip')
    if zm is None:
        raise ValueError(f'{r.name}: the product has no zmip (re-run g5ht preprocess -- --stages signal)')
    zm = zm.astype(np.float32)
    zm[~ok] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        A['S'] = np.nanmean(zm, axis=(1, 2)).astype(np.float32)
        pre = np.arange(T) < enc if enc is not None else np.zeros(T, bool)
        post = ~pre
        for name, sel in (('pre', pre), ('post', post)):
            if sel.sum() >= 3:
                A[f'zmip_mean_{name}'] = np.nanmean(zm[sel], axis=0).astype(np.float32)
                A[f'zmip_max_{name}'] = np.nanmax(zm[sel], axis=0).astype(np.float32)
        n, k = cfg.view.n_strip, max(1, cfg.view.strip_avg)
        centres = np.linspace(k, T - 1 - k, n).round().astype(int)
        A['strip'] = np.stack([np.nanmean(zm[max(0, c - k // 2):c + k // 2 + 1], axis=0) for c in centres]).astype(np.float32)
        A['strip_t'] = t[centres].astype(np.float32)
    del zm
    # ---- space: max and mean projections of the static volumes along the three axes
    for short, key in STATICS.items():
        v = get(key)
        if v is None:
            continue
        v = v.astype(np.float32)
        for ai, ax in enumerate(AXES):
            if short == 'valid':
                A[f'valid_count_{ax}'] = v.sum(axis=ai).astype(np.float32)
            else:
                for how in ('max', 'mean'):
                    A[f'{short}_{how}_{ax}'] = _proj(v, how, ai)
    base = 'R0_pre' if (m.get('baseline') or {}).get('source') == 'pre_encounter' and pp.has('R0_pre') else 'R0_pct'
    v = get(base)
    vm = get('valid_mask')
    if v is not None:
        v = np.where(vm, v, np.nan).astype(np.float32) if vm is not None else v.astype(np.float32)
        for ai, ax in enumerate(AXES):
            A[f'r0_mean_{ax}'] = _proj(v, 'mean', ai)
    tis = get('tissue_frac')
    if tis is not None:
        for ai, ax in enumerate(AXES):
            A[f'tissue_count_{ax}'] = (tis > 0).sum(axis=ai).astype(np.float32)
    # ---- behaviour (20 Hz NIR results)
    kin_info, kin_error = {}, ''
    if os.path.exists(r.file('nir', 'nir_rez.h5')) and _sync_file(r):
        try:
            K = _kinematics(r, cfg, t_s, T, log)
            A.update(K['arrays'])
            kin_info = K['info']
        except Exception as e:  # noqa: BLE001  (a recording with broken tracking must still be reviewable)
            kin_error = f'{type(e).__name__}: {e}'
    else:
        kin_error = 'no NIR results (nir/nir_rez.h5 and sync_results.h5)'
    # ---- numbers
    loco = {}
    rez = r.file('nir', 'nir_rez.h5')
    if os.path.exists(rez):
        try:
            import h5py
            with h5py.File(rez, 'r') as h:
                if 'locomotion' in h:
                    loco = {k: (v.item() if hasattr(v, 'item') else str(v)) for k, v in h['locomotion'].attrs.items()}
                if 'pos_stage_mm' in h:
                    st = np.asarray(h['pos_stage_mm'][...], float)
                    loco['stage_missing_frac'] = float(np.mean(~np.isfinite(st).all(1)))
        except Exception as e:  # noqa: BLE001
            log.append(f'nir_rez.h5 attributes not read ({e})')
    sc = {}
    try:
        from g5ht_processing.qc.recording import scorecard
        sc = {k: v for k, v in scorecard(r.nd2).items() if isinstance(v, (str, int, float, bool, list, type(None)))}
    except Exception as e:  # noqa: BLE001
        log.append(f'automatic scorecard not computed ({type(e).__name__}: {e})')
    pumps = r.file('nir', 'pumps.csv')
    meta = {'build_version': BUILD_VERSION, 'dataset': r.name, 'nd2': r.nd2, 'worm': r.worm, 'group': r.group,
            'label': r.label, 'note': r.note, 'fingerprint': U.fingerprint(r.nd2, fresh=True), 'T': T,
            'fps': float(pp.fps), 'dt': float(np.nanmedian(np.diff(t_s))), 'duration_s': float(t[-1]),
            'encounter_volume': None if enc is None else int(enc),
            't_enc': None if enc is None else float(t[int(enc)]),
            'voxel_um': list(m.get('voxel_size_um_zyx') or [1.08, 1.08, 1.08]),
            'kind': (m.get('baseline') or {}).get('dataset_kind') or sc.get('kind'),
            'pump_source': 'hand-labelled (nir/pumps.csv)' if os.path.exists(pumps) else 'none',
            'kin': kin_info, 'kin_error': kin_error, 'loco': loco, 'scorecard': sc, 'log': log,
            'product': {k: m.get(k) for k in ('encounter', 'encounter_suggestion', 'baseline', 'posture_coupling',
                                              'null_region', 'scatter_test', 'coverage', 'frames', 'mask',
                                              'bleach_fit', 'patches', 'created_at', 'git_rev')}}
    from g5ht_processing.preproc.io import json_safe
    tmp = p[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, meta_json=json.dumps(json_safe(meta)), **A)
    os.replace(tmp, p)
    if verbose:
        print(f"[recqc] {r.label}: {T} volumes, {t[-1]:.0f} s, behaviour: {'ok' if kin_info else kin_error} -> {p}")
    return p


# ----------------------------------------------------------------------------- load
class Bundle:
    """The QC cache of one recording. ``b['S']`` an array (KeyError when absent), ``b.get('S')`` (None when
    absent), ``'S' in b``; ``b.meta`` the numbers; ``b.t`` (T,) and ``b.t20`` (N,) s from the recording start;
    ``b.t_enc`` the encounter on that clock (None = no label); ``b.rec`` the recording."""

    def __init__(self, r: Rec, arrays: dict, meta: dict):
        self.rec, self._a, self.meta = r, arrays, meta
        self.t = arrays['t'].astype(float)
        self.T = len(self.t)
        self.t_enc = meta.get('t_enc')
        self.dt = float(meta.get('dt') or np.nanmedian(np.diff(self.t)))
        self.t20 = arrays['t20'].astype(float) if 't20' in arrays else None

    def __getitem__(self, k):
        return self._a[k]

    def __contains__(self, k):
        return k in self._a

    def get(self, k, default=None):
        return self._a.get(k, default)

    def keys(self):
        return list(self._a)

    @property
    def label(self) -> str:
        return self.rec.label

    @property
    def has_behaviour(self) -> bool:
        return 'v_post' in self._a

    @property
    def ok(self) -> np.ndarray:
        return self._a['frame_ok'].astype(bool)

    def prod(self, key: str) -> dict:
        return (self.meta.get('product') or {}).get(key) or {}

    def title(self) -> str:
        m = self.meta
        enc = 'no encounter label' if self.t_enc is None else f'encounter at {self.t_enc:.0f} s'
        return f"{self.label}  ·  {m.get('group')}  ·  {m['T']} volumes, {m['duration_s']:.0f} s  ·  {enc}"


def load(r, cfg: Config | None = None) -> Bundle:
    """The recording's QC cache. Raises ``FileNotFoundError`` when it is missing (build it: notebook 24, or
    ``g5ht-analysis slurm recqc --stage build``). A stale cache is loaded, with ``b.meta['stale'] = True``."""
    cfg = cfg or Config()
    r = rec(r, cfg)
    p = cache_path(r, cfg)
    if not os.path.exists(p):
        raise FileNotFoundError(f'{r.label}: no QC cache ({p}); run notebook 24 or '
                                f'`g5ht-analysis slurm recqc --stage build -- --dataset {r.name}`')
    with np.load(p, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != 'meta_json'}
        meta = json.loads(str(z['meta_json']))
    meta['stale'] = cache_state(r, cfg) != 'ok'
    return Bundle(r, arrays, meta)


def decision(r, cfg: Config | None = None):
    cfg = cfg or Config()
    return U.load(rec(r, cfg).nd2, cfg.load.decision_dir or None)
