"""EXPERIMENT (not part of the pipeline): does weighting the photon-pooled sum by each voxel's
signal-to-noise make the pooled dR/R0 quieter without giving up its coverage?

Background. ``preproc/pooled.py`` forms one ratio per (x, y) column from plain z-sums,

    Q = sum_i G_i / sum_i R_i                    (i = pool voxels of the column)

which is the best weighting only if the noise is pure shot noise. The measured noise model is
``var(G) = a + b * G``: the constant ``a`` (camera read noise, background subtraction) does not
shrink with the signal, so a dim voxel adds almost as much noise as a bright one but far fewer
photons. Over the 43 PREPROCESS recordings the plain sum gave more coverage than the per-voxel
product (2-D footprint 79 % -> 95.5 %) but no lower noise.

Schemes compared here (each is a static per-voxel weight w_i; Q = sum w_i G_i / sum w_i R_i):

    uniform     w = 1                      the pipeline's pooled product (must reproduce it exactly)
    snr         w = g / (a + b g)          matched filter: expected GFP level over its noise variance;
                                           equals 'uniform' when a = 0, down-weights dim voxels otherwise
    cut2        w = 1 if sqrt(a + b g) / g <= 2 else 0     drop only voxels noisier than 200 % per sample
    valid_only  w = 1 on voxels that are valid per voxel   pooling restricted to the per-voxel product

plus ``voxel_mean``, the stored per-voxel A-P profile (``kymo_ap_t``), as the reference.

Nothing in the pipeline is changed: everything is rebuilt from ``preprocess/extract.zarr`` and
``preprocess/preprocessed.zarr`` with the pipeline's own functions (flags, smoothed denominator,
correction, baseline), and results go to ``experiments/pooled_weighting/results/``.

Caveat when reading the results: a weight changes WHICH voxels the column value represents. If
voxels of a column respond differently, 'snr' moves the value toward the bright ones. That is a
change of meaning, not of noise, so amplitude differences between schemes are not errors.
"""
from __future__ import annotations

import json
import os

import numpy as np

from g5ht_processing.preproc import io

SCHEMES = ('uniform', 'snr', 'cut2', 'valid_only')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


from g5ht_processing.audit.pooling import pooled_variants, voxel_weights  # noqa: E402,F401  (the core now lives in the package)


# ------------------------------------------------------------------------------------ metrics
def _hf(K):
    """Median over columns of the frame-to-frame noise (std of first differences / sqrt 2), dR/R0 units."""
    if K.size == 0:
        return float('nan')
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return float(np.nanmedian(np.nanstd(np.diff(K, axis=0), axis=0)) / np.sqrt(2))


def metrics(res: dict) -> dict:
    """Numbers that answer the question, per scheme (and for the stored per-voxel profile 'voxel_mean')."""
    import warnings
    pp = res['pp']
    ok = np.asarray(pp.frame_ok, bool)
    T = len(ok)
    enc = pp.encounter_frame
    win = (pp.meta.get('baseline') or {}).get('window')
    tissue = np.asarray(pp.tissue_frac) >= pp.meta['params']['min_tissue_frac']
    foot, cols = tissue.any(0), tissue.any((0, 1))
    K = {'voxel_mean': np.asarray(pp.kymo_ap_t, float)}
    apv = {'voxel_mean': np.asarray(pp.ap_valid, bool)}
    fp = {'voxel_mean': np.asarray(pp.valid_mask).any(0)}
    for s, r in res['schemes'].items():
        K[s], apv[s], fp[s] = np.asarray(r['pooled_kymo_ap_t'], float), np.asarray(r['pooled_ap_valid'], bool), r['pooled_valid']
    common = np.logical_and.reduce(list(apv.values()))                # columns every scheme can report
    common_px = np.logical_and.reduce([res['schemes'][s]['pooled_valid'] for s in res['schemes']])
    pre = ok & (np.arange(T) < (win[1] if win else (enc if enc is not None else 0)))
    post = ok & (np.arange(T) > enc + 20) if enc is not None else np.zeros(T, bool)
    out = {}
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for s in K:
            x = K[s][ok][:, common]
            m = {'footprint_valid_frac': float(fp[s].sum() / max(foot.sum(), 1)),
                 'ap_valid_frac': float(apv[s].sum() / max(cols.sum(), 1)),
                 'kymo_noise_common': _hf(x),                              # same columns for every scheme
                 'kymo_noise_own': _hf(K[s][ok][:, apv[s]]),
                 'finite_frac_common': float(np.isfinite(x).mean()) if x.size else None,
                 'median': float(np.nanmedian(x)) if x.size else None,
                 'time_std': float(np.nanmedian(np.nanstd(x, 0))) if x.size else None}
            if s in res['schemes']:
                r = res['schemes'][s]
                m['pixel_noise_common'] = float(np.nanmedian(r['pooled_noise'][common_px])) if common_px.any() else None
                m.update(res['weights_summary'][s])
            if pre.sum() >= 10 and post.sum() >= 10 and x.size:
                a = K[s][:, common]
                resp = np.nanmean(a[post], 0) - np.nanmean(a[pre], 0)
                sd = np.nanstd(a[pre], 0)
                m.update(pre_std=float(np.nanmedian(sd)), response=float(np.nanmedian(resp)),
                         response_over_pre_std=float(np.nanmedian(resp / sd)))
            if s != 'uniform' and 'uniform' in K and x.size:
                u = K['uniform'][ok][:, common]
                f = np.isfinite(x) & np.isfinite(u)
                m['corr_with_uniform'] = float(np.corrcoef(x[f], u[f])[0, 1]) if f.sum() > 10 else None
            out[s] = m
    if 'pooled_kymo_ap_t' in pp.keys() and 'uniform' in res['schemes']:      # the reconstruction check
        a, b = np.asarray(pp.pooled_kymo_ap_t, float), K['uniform']
        f = np.isfinite(a) & np.isfinite(b)
        out['_check'] = {'uniform_reproduces_pipeline_max_abs_diff': float(np.abs(a[f] - b[f]).max()) if f.any() else None,
                         'finite_mismatch_frac': float((np.isfinite(a) != np.isfinite(b)).mean())}
    out['_info'] = {'dataset': os.path.basename(pp.out_dir), 'kind': (pp.meta.get('baseline') or {}).get('dataset_kind'),
                    'n_common_columns': int(common.sum()), 'encounter': enc, 'noise_model_gfp': pp.meta['noise_model']['gfp'],
                    'runtime_s': round(res.get('runtime_s', 0), 1)}
    return out


def run(target, n_jobs: int = 8, results_dir: str = RESULTS_DIR, schemes=SCHEMES) -> dict:
    """Compare the schemes on one recording and save ``<results_dir>/<dataset>.{json,npz}``."""
    out_dir = io.out_dir_from(target)
    res = pooled_variants(out_dir, schemes=schemes, n_jobs=n_jobs)
    m = metrics(res)
    os.makedirs(results_dir, exist_ok=True)
    name = os.path.basename(out_dir)
    io.write_json(os.path.join(results_dir, f'{name}.json'), m)
    pp = res['pp']
    arrays = {'t_s': np.asarray(pp.t_s, np.float32), 'frame_ok': np.asarray(pp.frame_ok, bool),
              'kymo__voxel_mean': np.asarray(pp.kymo_ap_t, np.float32), 'ap_valid__voxel_mean': np.asarray(pp.ap_valid, bool),
              'footprint__voxel_mean': np.asarray(pp.valid_mask).any(0),
              'worm_footprint': (np.asarray(pp.tissue_frac) >= pp.meta['params']['min_tissue_frac']).any(0)}
    for s, r in res['schemes'].items():
        arrays[f'kymo__{s}'] = r['pooled_kymo_ap_t'].astype(np.float32)
        arrays[f'ap_valid__{s}'] = r['pooled_ap_valid']
        arrays[f'footprint__{s}'] = r['pooled_valid']
        arrays[f'pixel_noise__{s}'] = r['pooled_noise'].astype(np.float32)
    np.savez_compressed(os.path.join(results_dir, f'{name}.npz'), **arrays)
    print(f'[weighting] {name}: saved to {results_dir}')
    for s in ('voxel_mean',) + tuple(schemes):
        print(f"  {s:11s} footprint {100 * m[s]['footprint_valid_frac']:5.1f}%  A-P {100 * m[s]['ap_valid_frac']:5.1f}%  "
              f"noise(common cols) {m[s]['kymo_noise_common']:.4f}")
    print('  check:', json.dumps(m.get('_check')))
    return m


def load_results(results_dir: str = RESULTS_DIR):
    """All saved metrics as a long pandas DataFrame (one row per dataset x scheme)."""
    import glob

    import pandas as pd
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, '*.json'))):
        d = json.load(open(f))
        info = d.get('_info', {})
        for s, m in d.items():
            if s.startswith('_'):
                continue
            rows.append({'dataset': info.get('dataset', os.path.basename(f)[:-5]), 'kind': info.get('kind'), 'scheme': s, **m,
                         'check_diff': (d.get('_check') or {}).get('uniform_reproduces_pipeline_max_abs_diff')})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    import sys
    for t in sys.argv[1:]:
        run(t, n_jobs=int(os.environ.get('SLURM_CPUS_PER_TASK', 0)) or 8)
