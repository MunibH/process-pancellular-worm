"""Structured outputs for downstream (behaviour) models.

``components.h5`` (h5py)
    /                       attrs: dataset, config (json), encounter_frame, fps, smooth_um, pool,
                            voxel_um, grid_shape, created
    t_s, t_rel_encounter_s, frame_ok, epoch, coords_zyx (V, 3), mask (Z,H,W) bool, valid_count
    behavior/<name>         (T,) speed, velocity, pumping (NaN where unknown)
    <window>/               attrs: n_fit_rows, rank, summary (json)
        fit_rows            (T,) bool
        <method>/           attrs: method, k, ve_total, params (json), labels (json), flags (json)
            spatial         (k, Z, H, W) float32 dR/R0 per unit time course (NaN outside mask);
                            complex methods: spatial_amp / spatial_phase
            temporal        (T, k) float32 (complex: temporal_amp / temporal_phase); NaN off fit rows
            ve_solo         (k,)
            parcels: labels_volume (Z,H,W) int32 (-1 = none), traces_dRR0 (T, K), centroid_um, size
            coding: diff_dRR0 (3, Z,H,W), psth_frames, psth_dRR0
            global: trace_dRR0 (T,)
        residual/<method>/  same layout for decompositions of the global-signal residual

``features_long.csv``       one row per (frame, window, variant, method, component): tidy
``rois.csv``                one row per parcel / NMF component / coding direction with centroid,
                            size and anatomical-ROI overlap
"""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from .methods import Decomposition


def _json(o):
    from .methods import _json_safe
    return json.dumps(_json_safe(o))


def _vol(d, values, fill=np.nan):
    return d.to_volume(np.asarray(values, np.float32), fill)


def _write_dec(g, d, name: str, dec: Decomposition, flags=None):
    import h5py  # noqa: F401
    k = dec.k
    sub = g.create_group(name)
    sub.attrs['method'] = dec.method
    sub.attrs['k'] = int(k)
    sub.attrs['ve_total'] = float(dec.ve_total) if np.isfinite(dec.ve_total) else np.nan
    sub.attrs['params'] = _json(dec.params)
    sub.attrs['labels'] = _json(dec.labels)
    sub.attrs['flags'] = _json(flags or [])
    sub.attrs['ve_epoch'] = _json({e: v['total'] for e, v in dec.ve_epoch.items()})
    S = dec.spatial(d)
    opts = dict(compression='gzip', compression_opts=4, shuffle=True)
    if dec.method == 'parcels':
        lab = dec.extras['labels']
        sub.create_dataset('labels_volume', data=_vol(d, lab.astype(np.float32), -1).astype(np.int32), **opts)
        sub.create_dataset('traces_dRR0', data=np.asarray(dec.extras['traces_dRR0'], np.float32), **opts)
        sub.create_dataset('centroid_um', data=np.asarray(dec.extras['centroid_um'], np.float32))
        sub.create_dataset('size', data=np.asarray(dec.extras['size'], np.int32))
        sub.create_dataset('temporal', data=np.asarray(dec.extras['traces_dRR0'], np.float32), **opts)
    else:
        if dec.is_complex:
            sub.create_dataset('spatial_amp', data=np.stack([_vol(d, np.abs(S[i])) for i in range(k)]), **opts)
            sub.create_dataset('spatial_phase', data=np.stack([_vol(d, np.angle(S[i])) for i in range(k)]), **opts)
            sub.create_dataset('temporal_amp', data=np.abs(dec.temporal).astype(np.float32), **opts)
            sub.create_dataset('temporal_phase', data=np.angle(dec.temporal).astype(np.float32), **opts)
        else:
            sub.create_dataset('spatial', data=np.stack([_vol(d, S[i]) for i in range(k)]), **opts)
            sub.create_dataset('temporal', data=np.asarray(dec.temporal, np.float32), **opts)
    sub.create_dataset('ve_solo', data=np.asarray(dec.ve_solo, np.float32))
    for key in ('stability', 'freq_hz', 'tau_s', 'amplitude', 'eig_frac', 'norm', 'split_half_r', 'p_null',
                'mean_abs_z', 'psth_frames', 'psth_dRR0', 'trace_dRR0', 'floor_dRR0'):
        if key in dec.extras and isinstance(dec.extras[key], np.ndarray):
            sub.create_dataset(key, data=np.asarray(dec.extras[key]))
    if dec.method == 'coding':
        sub.create_dataset('diff_dRR0', data=np.stack([_vol(d, v) for v in dec.extras['diff_dRR0']]), **opts)
        sub.attrs['angle_deg'] = float(dec.extras['angle_deg'])
        sub.attrs['window_frames'] = _json(dec.extras['window_frames'])


def write_h5(results: dict, d_all, cfg, path: str, flags_by_window: dict = None) -> str:
    """results: {window: SimpleNamespace(d, decs, val, summary, resid=None|{method: dec})}."""
    import h5py
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with h5py.File(tmp, 'w') as f:
        f.attrs['dataset'] = d_all.name
        f.attrs['config'] = cfg.dumps()
        f.attrs['encounter_frame'] = -1 if d_all.encounter_frame is None else int(d_all.encounter_frame)
        f.attrs['fps'] = float(d_all.fps)
        f.attrs['smooth_um'] = float(d_all.smooth_um)
        f.attrs['pool'] = _json(list(d_all.pool))
        f.attrs['voxel_um'] = _json(d_all.voxel_um.tolist())
        f.attrs['grid_shape'] = _json(list(d_all.grid_shape))
        f.attrs['created'] = datetime.now().isoformat(timespec='seconds')
        f.attrs['units'] = 'spatial maps: dR/R0 per unit time course; temporal: noise-scaled (SNR) units unless *_dRR0'
        t_rel = d_all.t_s - (d_all.t_s[d_all.encounter_frame] if d_all.encounter_frame is not None else 0.0)
        f.create_dataset('t_s', data=np.asarray(d_all.t_s, np.float64))
        f.create_dataset('t_rel_encounter_s', data=np.asarray(t_rel, np.float64))
        f.create_dataset('frame_ok', data=np.asarray(d_all.fit_rows, bool))
        f.create_dataset('epoch', data=np.asarray(d_all.epoch, np.int8))
        f.create_dataset('coords_zyx', data=np.asarray(d_all.zyx, np.int32))
        f.create_dataset('mask', data=_vol(d_all, np.ones(d_all.V, np.float32), 0) > 0)
        f.create_dataset('noise_sigma', data=np.asarray(d_all.noise_sigma, np.float32))
        f.create_dataset('scale', data=np.asarray(d_all.scale, np.float32))
        if d_all.roi is not None:
            f.create_dataset('roi', data=np.asarray(d_all.roi, np.int16))
            f.attrs['roi_names'] = _json(list(d_all.roi_names))
        for key in ('null_region', 'zncc_patch_mean'):
            if key in (d_all.qc or {}):
                f.create_dataset(f'qc/{key}', data=np.asarray(d_all.qc[key], np.float32))
        bg = f.create_group('behavior')
        for k, v in (d_all.behavior or {}).items():
            v = np.asarray(v, np.float32).ravel()[:d_all.T]
            bg.create_dataset(k, data=np.concatenate([v, np.full(d_all.T - len(v), np.nan, np.float32)]))
        for w, res in results.items():
            g = f.create_group(w)
            g.attrs['n_fit_rows'] = int(res.d.fit_rows.sum())
            g.attrs['rank'] = int(res.summary.get('rank', 0))
            g.attrs['summary'] = _json(res.summary)
            g.create_dataset('fit_rows', data=np.asarray(res.d.fit_rows, bool))
            fl = (flags_by_window or {}).get(w, {})
            for name, dec in res.decs.items():
                _write_dec(g, res.d, name, dec, fl.get(name))
            resid = getattr(res, 'resid', None)
            if resid:
                rg = g.create_group('residual')
                for name, dec in resid['decs'].items():
                    _write_dec(rg, resid['d'], name, dec, resid.get('flags', {}).get(name))
    os.replace(tmp, path)
    return path


def features_long(results: dict) -> pd.DataFrame:
    """Tidy per-frame table: frame, t_s, t_rel_encounter_s, window, variant, method, component, value."""
    rows = []
    for w, res in results.items():
        d = res.d
        t_rel = d.t_s - (d.t_s[d.encounter_frame] if d.encounter_frame is not None else 0.0)
        variants = [('full', res.decs)]
        resid = getattr(res, 'resid', None)
        if resid:
            variants.append(('residual', resid['decs']))
        for variant, decs in variants:
            for name, dec in decs.items():
                X = dec.extras['traces_dRR0'] if name == 'parcels' else dec.temporal
                for i, lab in enumerate(dec.labels or [f'c{i + 1}' for i in range(dec.k)]):
                    col = X[:, i]
                    if np.iscomplexobj(col):
                        for part, vals in (('amp', np.abs(col)), ('phase', np.angle(col))):
                            rows.append(pd.DataFrame({'frame': np.arange(d.T), 't_s': d.t_s, 't_rel_encounter_s': t_rel,
                                                      'window': w, 'variant': variant, 'method': name,
                                                      'component': f'{lab}_{part}', 'value': vals.astype(np.float32)}))
                    else:
                        rows.append(pd.DataFrame({'frame': np.arange(d.T), 't_s': d.t_s, 't_rel_encounter_s': t_rel,
                                                  'window': w, 'variant': variant, 'method': name,
                                                  'component': lab, 'value': np.asarray(col, np.float32)}))
    if not rows:
        return pd.DataFrame(columns=['frame', 't_s', 't_rel_encounter_s', 'window', 'variant', 'method', 'component', 'value'])
    df = pd.concat(rows, ignore_index=True)
    return df[df['value'].notna()].reset_index(drop=True)


def roi_table(results: dict) -> pd.DataFrame:
    """One row per parcel / NMF component / coding direction: centroid (um), size, A-P position
    and the fraction of its weight inside each anatomical ROI."""
    from .data import roi_index
    rows = []
    for w, res in results.items():
        d = res.d
        rois = roi_index(d)
        variants = [('full', res.decs)]
        resid = getattr(res, 'resid', None)
        if resid:
            variants.append(('residual', resid['decs']))
        for variant, decs in variants:
            for name, dec in decs.items():
                if name not in ('parcels', 'nmf', 'ica', 'coding'):
                    continue
                S = np.abs(dec.spatial(d))
                for i in range(dec.k):
                    wv = S[i] ** 2
                    tot = float(wv.sum())
                    if tot <= 0:
                        continue
                    c = (wv[:, None] * d.coords_um).sum(0) / tot
                    row = {'window': w, 'variant': variant, 'method': name, 'component': dec.labels[i] if dec.labels else i,
                           'index': i, 'centroid_z_um': c[0], 'centroid_y_um': c[1], 'centroid_x_um': c[2],
                           'ap_um': float((wv * d.ap_um).sum() / tot),
                           'size_voxels': int(dec.extras['size'][i]) if name == 'parcels' else int((wv > 0.1 * wv.max()).sum()),
                           've_solo': float(dec.ve_solo[i])}
                    for rn, m in rois.items():
                        row[f'roi_{rn}'] = float(wv[m].sum() / tot)
                    rows.append(row)
    return pd.DataFrame(rows)


def load_h5(path: str) -> dict:
    """Read components.h5 back into plain dicts of numpy arrays (no DimRedData needed)."""
    import h5py
    out = {'attrs': {}, 'windows': {}}
    with h5py.File(path, 'r') as f:
        out['attrs'] = {k: (json.loads(v) if isinstance(v, str) and v[:1] in '[{' else v) for k, v in f.attrs.items()}
        for k in ('t_s', 't_rel_encounter_s', 'frame_ok', 'epoch', 'coords_zyx', 'mask', 'noise_sigma', 'scale', 'roi'):
            if k in f:
                out[k] = f[k][...]
        out['behavior'] = {k: f['behavior'][k][...] for k in f['behavior']} if 'behavior' in f else {}

        def read_group(g):
            res = {}
            for name, sub in g.items():
                if name in ('fit_rows',):
                    continue
                if name == 'residual':
                    res['residual'] = read_group(sub)
                    continue
                if isinstance(sub, h5py.Dataset):            # plain arrays (the 'qc' group)
                    res[name] = sub[...]
                    continue
                res[name] = {'attrs': {k: (json.loads(v) if isinstance(v, str) and v[:1] in '[{' else v)
                                       for k, v in sub.attrs.items()},
                             **{k: sub[k][...] for k in sub}}
            return res
        for w in f:
            if not isinstance(f[w], h5py.Group) or w == 'behavior':
                continue
            if 'fit_rows' not in f[w]:                       # e.g. the 'qc' group: not a window
                out[w] = read_group(f[w])
                continue
            out['windows'][w] = {'fit_rows': f[w]['fit_rows'][...], 'attrs': dict(f[w].attrs), **read_group(f[w])}
    return out
