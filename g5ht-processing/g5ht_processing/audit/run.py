"""Run audit variants of one dataset and keep a compact record of each.

    <ds>/preprocess_audit/<variant>/metrics.json     numbers (audit/metrics.py) + the parameters used
    <ds>/preprocess_audit/<variant>/arrays.npz       small arrays for the figures and snippet movies
    <ds>/preprocess_audit/windows.json               the three 30-s snippet windows (same for every variant)

A variant never writes a ``preprocessed.zarr``: stage B runs in memory (``run_signal(write=False)``)
and only the record is kept (tens of MB). Stage-A variants build their own cache in a temporary
``<ds>/preprocess_audit_<variant>/`` folder that is deleted when the record is saved. The dataset's
production outputs in ``<ds>/preprocess/`` are only read.

CLI: ``g5ht audit run`` (Slurm: ``g5ht slurm audit``, one array task per variant).
"""
from __future__ import annotations

import os
import shutil
import time
import warnings
from datetime import datetime

import numpy as np

from ..preproc import io
from ..preproc.params import EXTRACT_FIELDS, PreprocParams
from . import metrics as M
from . import variants as V

SNIP_S = 30.0                           # length of a snippet window (s)
PROJECTION_TASK = 'projection'          # pseudo-variant: one task computes every projection variant


def audit_dir(target) -> str:
    return os.path.join(io.out_dir_from(target), 'preprocess_audit')


def record_dir(target, name: str) -> str:
    return os.path.join(audit_dir(target), name)


def task_names(steps=None) -> list:
    """Slurm task names for the given steps: every pipeline variant plus one 'projection' task."""
    names, proj = [], False
    for v in V.all_variants(steps):
        if v.kind == 'projection':
            proj = True
        else:
            names.append(v.name)
    return names + ([PROJECTION_TASK] if proj else [])


# ------------------------------------------------------------------------------------ snippet windows
def _best_window(x, n, lo, hi, largest=True):
    """Start of the n-long window inside [lo, hi) with the largest (or smallest) mean of x; None if impossible."""
    if x is None or hi - lo < n:
        return None
    x = np.asarray(x, float)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        means = np.array([np.nanmean(x[s:s + n]) if np.isfinite(x[s:s + n]).mean() > 0.5 else np.nan
                          for s in range(lo, hi - n + 1)])
    if not np.isfinite(means).any():
        return None
    return lo + int(np.nanargmax(means) if largest else np.nanargmin(means))


def snippet_windows(target) -> dict:
    """Three windows of ``SNIP_S`` seconds, chosen once from the production run so every variant shows the
    same volumes: fastest movement before the encounter, the encounter itself, and the worst registration.

    Returns:
        {name: {'start': volume, 'stop': volume, 'why': text}}
    """
    out_dir = io.out_dir_from(target)
    path = os.path.join(audit_dir(out_dir), 'windows.json')
    saved = io.read_json(path)
    if saved:                                   # chosen once: every variant (and array task) uses the same volumes
        return saved
    pp = io.load_preprocessed(out_dir)
    T = len(pp.t_s)
    n = int(round(SNIP_S * pp.fps))
    n = min(n, T)
    enc = pp.encounter_frame
    speed = np.asarray(pp.beh_speed, float) if pp.has('beh_speed') else None
    zn = np.asarray(pp.zncc_patch_mean_t, float) if pp.has('zncc_patch_mean_t') else None
    win = {}
    hi = enc if enc is not None and enc > n else T
    s = _best_window(speed, n, 0, hi, largest=True)
    if s is not None:
        win['fast_movement'] = {'start': s, 'stop': s + n, 'why': 'fastest locomotion' + (' before the encounter' if hi != T else '')}
    if enc is not None:
        s = int(np.clip(enc - int(round(10 * pp.fps)), 0, max(T - n, 0)))
        win['encounter'] = {'start': s, 'stop': s + n, 'why': '10 s before to 20 s after the encounter'}
    s = _best_window(zn, n, 0, T, largest=False)
    if s is not None:
        win['worst_registration'] = {'start': s, 'stop': s + n, 'why': 'lowest registration quality (patch ZNCC)'}
    if not win:
        s = max(0, T // 2 - n // 2)
        win['middle'] = {'start': s, 'stop': s + n, 'why': 'middle of the recording'}
    for w in win.values():
        w['t0_s'], w['t1_s'] = float(pp.t_s[w['start']]), float(pp.t_s[min(w['stop'], T) - 1])
    os.makedirs(audit_dir(out_dir), exist_ok=True)
    import json
    tmp = f'{path}.{os.getpid()}.tmp'           # array tasks start together: a private temp name, then an atomic rename
    with open(tmp, 'w') as f:
        json.dump(io.json_safe(win), f, indent=2)
    os.replace(tmp, path)
    return win


# ------------------------------------------------------------------------------------ records
def _zmean(a):
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.nanmean(a, axis=-3)


def _save(out_dir, name, metrics, arrays, variant, params, t0):
    d = record_dir(out_dir, name)
    os.makedirs(d, exist_ok=True)
    metrics = dict(metrics)
    metrics['_info'] = {'variant': name, 'label': variant.label, 'kind': variant.kind, 'note': variant.note,
                        'overrides': variant.overrides, 'dataset': os.path.basename(out_dir),
                        'created_at': datetime.now().isoformat(timespec='seconds'), 'runtime_s': round(time.time() - t0, 1),
                        'params': params.to_dict() if params is not None else None}
    np.savez_compressed(os.path.join(d, 'arrays.npz.tmp.npz'), **{k: v for k, v in arrays.items() if v is not None})
    os.replace(os.path.join(d, 'arrays.npz.tmp.npz'), os.path.join(d, 'arrays.npz'))
    io.write_json(os.path.join(d, 'metrics.json'), metrics)                 # written last: marks the record complete
    return d


def _behaviour(res_or_pp, T):
    """speed (T,), registration quality (T,), body angles (T, S), each or None."""
    r = res_or_pp
    has = getattr(r, 'has', lambda k: getattr(r, k, None) is not None)
    speed = None
    sig = getattr(r, 'enc_signals', None)
    if isinstance(sig, dict) and sig.get('speed') is not None:
        speed = np.asarray(sig['speed'], float)[:T]
    elif has('beh_speed'):
        speed = np.asarray(r.beh_speed, float)[:T]
    zn = np.asarray(r.zncc_patch_mean_t, float)[:T] if has('zncc_patch_mean_t') else None
    ang = None
    post = getattr(r, 'posture', None)
    if isinstance(post, dict) and post.get('posture_angles') is not None:
        ang = np.asarray(post['posture_angles'], float)[:T]
    elif has('beh_posture_angles'):
        ang = np.asarray(r.beh_posture_angles, float)[:T]
    return speed, zn, ang


def build_record(res, windows: dict):
    """(metrics, arrays) of one stage-B result (in-memory ``run_signal`` namespace)."""
    T = len(res.t_s)
    fps = float(res.fps)
    ok = np.asarray(res.frame_ok, bool)
    enc = res.encounter_frame
    win = (res.meta.get('baseline') or {}).get('window')
    speed, zn, ang = _behaviour(res, T)
    v = np.asarray(res.valid_mask, bool)
    m = M.voxel_metrics(res, max_fill_s=float(res.meta['params'].get('max_fill_s', 3.0)))
    m.update(M.profile_metrics(res.kymo_ap_t, res.ap_valid, ok, res.t_s, fps, enc, win, speed, zn, ang))
    pm = M.profile_metrics(res.pooled_kymo_ap_t, res.pooled_ap_valid, ok, res.t_s, fps, enc, win, speed, zn, ang)
    m['pooled'] = pm
    D = np.asarray(res.dRR0_filtered)
    tissue = np.asarray(res.tissue_frac) >= res.meta['params']['min_tissue_frac']
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        K = np.asarray(res.kymo_ap_t, np.float32)
        glob = np.where(ok, np.nanmean(K[:, np.asarray(res.ap_valid, bool)], axis=1), np.nan)
        nan_out = lambda a: np.where(v, a, np.nan)                      # noqa: E731
        arrays = {
            't_s': np.asarray(res.t_s, np.float32), 'frame_ok': ok, 'bad_reason_t': np.asarray(res.bad_reason_t),
            'kymo': K, 'ap_valid': np.asarray(res.ap_valid, bool), 'global': glob.astype(np.float32),
            'kymo_pooled': np.asarray(res.pooled_kymo_ap_t, np.float32), 'ap_valid_pooled': np.asarray(res.pooled_ap_valid, bool),
            'footprint': v.any(0), 'footprint_pooled': np.asarray(res.pooled_valid, bool), 'worm_footprint': tissue.any(0),
            'worm_columns': tissue.any((0, 1)), 'valid_per_z': v.sum((1, 2)).astype(np.int32),
            'tissue_per_z': tissue.sum((1, 2)).astype(np.int32), 'n_valid_z': v.sum(0).astype(np.int16),
            'snr_zmean': _zmean(nan_out(res.snr_map)).astype(np.float32),
            'noise_zmean': _zmean(nan_out(res.noise_map)).astype(np.float32),
            'R0_zmean': _zmean(nan_out(res.R0_pre if m.get('baseline_source') == 'pre_encounter' else res.R0_pct)).astype(np.float32),
            'snr_values': np.asarray(res.snr_map)[v].astype(np.float16),
            'speed': None if speed is None else speed.astype(np.float32),
            'zncc_t': None if zn is None else zn.astype(np.float32),
            'bin_um': np.float32(res.meta['voxel_size_um_zyx'][2]),
        }
        for name, w in windows.items():
            arrays[f'snip__{name}'] = _zmean(D[w['start']:w['stop']]).astype(np.float16)     # (Tw, Hb, Wb) mean over valid z
    m['bin_um'] = float(arrays['bin_um'])
    m['shape_tzhw'] = list(D.shape)
    return m, arrays


def run_variant(target, name: str, n_jobs: int | None = None, force: bool = False, overrides: dict | None = None,
                label: str | None = None):
    """Run one pipeline variant (kind 'signal' or 'extract') and save its record. Returns the record dir.

    ``overrides`` (with ``name='custom'``) runs a user-chosen combination instead of a catalogue variant.
    """
    out_dir = io.out_dir_from(target)
    if name == PROJECTION_TASK:
        return run_projections(out_dir, n_jobs=n_jobs, force=force)
    n_jobs = n_jobs or int(os.environ.get('SLURM_CPUS_PER_TASK', 0)) or min(8, os.cpu_count() or 1)
    if overrides is not None:
        kind = 'extract' if any(k in EXTRACT_FIELDS for k in overrides) else 'signal'
        variant = V.Variant(name, label or 'custom combination', dict(overrides), kind, 'your chosen option at every step')
    else:
        variant = V.get(name)
    if variant.kind == 'projection':
        raise ValueError(f"{name} is a projection variant: run the '{PROJECTION_TASK}' task")
    d = record_dir(out_dir, name)
    if os.path.exists(os.path.join(d, 'metrics.json')) and not force:
        print(f'[audit] {name}: record exists (use --force to recompute)')
        return d
    from ..preproc.extract import run_extract
    from ..preproc.signal import run_signal
    t0 = time.time()
    if not os.path.exists(io.output_path(out_dir)):
        raise FileNotFoundError(f'{out_dir} has no preprocessed output; run `g5ht preprocess` first (the audit compares against it)')
    windows = snippet_windows(out_dir)
    p = V.params_for(out_dir, variant)
    print(f'[audit] {os.path.basename(out_dir)}: variant {name} ({variant.label}); overrides {variant.overrides}', flush=True)
    tmp = None
    old_tag = os.environ.get('G5HT_TAG')
    try:
        if variant.kind == 'extract':
            os.environ['G5HT_TAG'] = f'audit_{name}'
            tmp = io.preprocess_dir(out_dir)                               # <ds>/preprocess_audit_<name>
            run_extract(out_dir, p, n_jobs=n_jobs)
        res = run_signal(out_dir, p, n_jobs=n_jobs, write=False, figures=False, verbose=True)
    finally:
        if old_tag is None:
            os.environ.pop('G5HT_TAG', None)
        else:
            os.environ['G5HT_TAG'] = old_tag
        if tmp and os.path.basename(tmp).startswith('preprocess_audit_') and os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)                         # temporary stage-A cache
    if res.dRR0_filtered.shape[0] != len(io.load_preprocessed(out_dir).t_s):
        raise RuntimeError('variant has a different number of volumes than the production run')
    m, arrays = build_record(res, windows)
    _save(out_dir, name, m, arrays, variant, p, t0)
    print(f"[audit] {name}: footprint {100 * (m.get('footprint_valid_frac') or 0):.1f}%, dropped "
          f"{100 * (m.get('bad_frame_frac') or 0):.1f}%, A-P noise {m.get('kymo_noise')}, saved to {d} "
          f'({time.time() - t0:.0f}s)', flush=True)
    return d


def run_custom(target, overrides: dict, n_jobs: int | None = None, name: str = V.CUSTOM, label: str | None = None):
    """Run the user's combination of options (any ``PreprocParams`` overrides) as variant ``custom``."""
    return run_variant(target, name, n_jobs=n_jobs, force=True, overrides=overrides, label=label)


# ------------------------------------------------------------------------------------ projection variants
POOL_CONFIGS = (('proj_pooled_uniform', 'uniform', {}), ('proj_pooled_snr', 'snr', {}), ('proj_pooled_cut2', 'cut2', {}),
                ('proj_pooled_valid', 'valid_only', {}), ('proj_pooled_cover30', 'uniform', {'pooled_min_cover': 0.3}),
                ('proj_pooled_cover70', 'uniform', {'pooled_min_cover': 0.7}))


def run_projections(target, n_jobs: int | None = None, force: bool = False):
    """Records of every projection variant, all computed from the production (default) run."""
    from .pooling import pooled_variants
    out_dir = io.out_dir_from(target)
    n_jobs = n_jobs or int(os.environ.get('SLURM_CPUS_PER_TASK', 0)) or min(8, os.cpu_count() or 1)
    names = [v.name for v in V.STEP_BY_KEY['projection'].variants]
    if not force and all(os.path.exists(os.path.join(record_dir(out_dir, n), 'metrics.json')) for n in names):
        print('[audit] projection records exist (use --force to recompute)')
        return audit_dir(out_dir)
    t0 = time.time()
    windows = snippet_windows(out_dir)
    res = pooled_variants(out_dir, n_jobs=n_jobs, configs=POOL_CONFIGS)
    pp = res['pp']
    p = PreprocParams.from_dict(pp.meta['params'])
    T = len(pp.t_s)
    fps, ok, enc = float(pp.fps), np.asarray(pp.frame_ok, bool), pp.encounter_frame
    win = (pp.meta.get('baseline') or {}).get('window')
    speed, zn, ang = _behaviour(pp, T)
    v = np.asarray(pp.valid_mask, bool)
    tissue = np.asarray(pp.tissue_frac) >= p.min_tissue_frac
    foot_t, cols_t = tissue.any(0), tissue.any((0, 1))
    D = np.asarray(pp.dRR0_filtered)
    out = {}
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out['proj_voxel_mean'] = dict(kymo=np.asarray(pp.kymo_ap_t, np.float32), ap_valid=np.asarray(pp.ap_valid, bool),
                                      footprint=v.any(0), maps={k: _zmean(D[w['start']:w['stop']]) for k, w in windows.items()})
        zmip = np.asarray(pp.zmip, np.float32)                               # (T, Hb, Wb) max over z of valid voxels
        kz = np.nanmean(zmip, axis=1)                                        # mean over y of the z-max
        fin = np.isfinite(kz[ok]).mean(0) if ok.any() else np.zeros(kz.shape[1])
        out['proj_zmax'] = dict(kymo=kz, ap_valid=(v.sum((0, 1)) >= p.ap_min_voxels) & (fin >= p.ap_min_finite_frac),
                                footprint=v.any(0), maps={k: zmip[w['start']:w['stop']] for k, w in windows.items()})
        for name, _, _ in POOL_CONFIGS:
            r = res['schemes'][name]
            out[name] = dict(kymo=r['pooled_kymo_ap_t'], ap_valid=r['pooled_ap_valid'], footprint=r['pooled_valid'],
                             maps={k: r['pooled_dRR0_filtered'][w['start']:w['stop']] for k, w in windows.items()},
                             extra={**res['weights_summary'][name],
                                    'pixel_noise': M._f(np.nanmedian(r['pooled_noise'][r['pooled_valid']]))})
        for name, o in out.items():
            variant = V.get(name)
            K = np.asarray(o['kymo'], np.float32)
            m = M.profile_metrics(K, o['ap_valid'], ok, pp.t_s, fps, enc, win, speed, zn, ang)
            m.update(footprint_valid_frac=float(o['footprint'].sum() / max(foot_t.sum(), 1)),
                     ap_valid_frac=float(o['ap_valid'].sum() / max(cols_t.sum(), 1)),
                     bad_frame_frac=M._f((~ok).mean()), encounter=enc, bin_um=float(pp.meta['voxel_size_um_zyx'][2]),
                     **o.get('extra', {}))
            arrays = {'t_s': np.asarray(pp.t_s, np.float32), 'frame_ok': ok, 'bad_reason_t': np.asarray(pp.bad_reason_t),
                      'kymo': K, 'ap_valid': np.asarray(o['ap_valid'], bool),
                      'global': np.where(ok, np.nanmean(K[:, np.asarray(o['ap_valid'], bool)], axis=1), np.nan).astype(np.float32),
                      'footprint': np.asarray(o['footprint'], bool), 'worm_footprint': foot_t, 'worm_columns': cols_t,
                      'speed': None if speed is None else speed.astype(np.float32),
                      'zncc_t': None if zn is None else zn.astype(np.float32), 'bin_um': np.float32(m['bin_um'])}
            for k, a in o['maps'].items():
                arrays[f'snip__{k}'] = np.asarray(a, np.float16)
            pv = PreprocParams.from_dict({**p.to_dict(), **variant.overrides})
            _save(out_dir, name, m, arrays, variant, pv, t0)
            print(f"[audit] {name}: footprint {100 * m['footprint_valid_frac']:.1f}%, A-P noise {m.get('kymo_noise')}", flush=True)
    return audit_dir(out_dir)


def status(target, steps=None) -> list:
    """[(step key, variant name, label, done)] for the notebook / CLI."""
    out_dir = io.out_dir_from(target)
    rows = []
    for s in V.STEPS:
        if steps and s.key not in steps:
            continue
        for v in s.variants:
            rows.append((s.key, v.name, v.label, os.path.exists(os.path.join(record_dir(out_dir, v.name), 'metrics.json'))))
    return rows
