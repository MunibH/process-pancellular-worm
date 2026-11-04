"""Benchmark correction modes on real data (run via Slurm, needs the extract cache).

GFP-control worms (GFP + RFP, no sensor) carry no biological signal, so every bit of variance left
in their dR/R0 is artifact: the best mode minimizes it. On sensor worms the same metrics show what
each mode costs: the post-encounter nerve-ring response must survive, and the negative-control
region (no release sites) must sit at the noise floor before the encounter.
Writes ``<out>/benchmark.csv`` and ``<out>/benchmark.png``.

    g5ht-analysis motion-benchmark --control /path/gfp_ctrl.nd2 --sensor /path/worm001.nd2 [--out DIR]
(default --out: cache/artifacts/benchmarks/motion_<date>; use ``g5ht-analysis slurm motion-benchmark --stage run``)
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import pandas as pd

from g5ht_processing.preproc import io
from g5ht_processing.preproc.access import roi_masks, roi_traces
from g5ht_processing.preproc.extract import cache_is_current, run_extract
from g5ht_processing.preproc.params import resolve_params
from g5ht_processing.preproc.pipeline import default_jobs
from g5ht_processing.preproc.signal import run_signal
from g5ht_processing.preproc.temporal import highpass, nan_corr

from ..common.paths import cache_dir

MODES = ('ratio', 'regress', 'regress_local', 'regress_rfp_modes')
PATCH = (True, False)


def metrics(res, roi: dict | None = None) -> dict:
    v = res.valid_mask
    ok = res.frame_ok
    fps = float(res.fps)
    with np.errstate(all='ignore'):
        X = res.dRR0_filtered[ok][:, v]
        D = res.dRR0[ok][:, v]
        hf = np.nanstd(D - X, axis=0)                     # high-frequency noise per voxel
        lf = np.nanstd(X, axis=0)                         # total low-passed fluctuation per voxel
        pop = np.nanmean(X, axis=1)
        n = max(5, len(pop) // 10)
        drift = float(np.nanmedian(pop[-n:]) - np.nanmedian(pop[:n]))
        pop_full = np.full(len(ok), np.nan)
        pop_full[ok] = pop
        z = np.asarray(getattr(res, 'zncc_patch_mean_t', np.nanmean(np.asarray(res.zncc_tz, float), 1)), float)
        r_z = nan_corr(highpass(pop_full.astype(np.float32), fps, 1 / 60.0), highpass(z.astype(np.float32), fps, 1 / 60.0))
        # per-voxel |r| with the mean ZNCC, median over a voxel subsample
        sub = np.linspace(0, X.shape[1] - 1, min(3000, X.shape[1])).astype(int)
        Xs = np.full((len(ok), len(sub)), np.nan, np.float32)
        Xs[ok] = X[:, sub]
        Xh = highpass(Xs, fps, 1 / 60.0)
        zh = highpass(z.astype(np.float32), fps, 1 / 60.0)
        okm = np.isfinite(Xh) & np.isfinite(zh)[:, None]
        Xc = np.where(okm, Xh - np.nanmean(np.where(okm, Xh, np.nan), 0), 0)
        zc = np.where(okm, zh[:, None] - np.nanmean(np.where(okm, zh[:, None], np.nan), 0), 0)
        rv = (Xc * zc).sum(0) / np.sqrt((Xc ** 2).sum(0) * (zc ** 2).sum(0))
    out = {'n_valid': int(v.sum()), 'hf_noise_median': float(np.nanmedian(hf)),
           'lf_std_median': float(np.nanmedian(lf)), 'pop_std': float(np.nanstd(pop)), 'pop_drift': drift,
           'pct_flagged_samples': float(100 * (res.bad_sample > 0).mean()),
           'r_pop_zncc_hp': float(r_z), 'median_abs_r_voxel_zncc': float(np.nanmedian(np.abs(rv))),
           'n_bad_frames': int((~ok).sum())}
    nr = (res.meta.get('null_region') or {}).get('noise_floor') or {}
    out.update({'null_std_pre': nr.get('std_pre'), 'null_floor_pre': nr.get('floor_pre'),
                'null_r_zncc_pre': nr.get('r_zncc_pre')})
    pc = res.meta.get('posture_coupling') or {}
    for w in ('all', 'pre', 'post'):
        if pc.get(w):
            out[f'posture_r_{w}'] = pc[w]['median']
            out[f'posture_null_{w}'] = pc[w]['null_median']
            out[f'posture_varfrac_{w}'] = pc[w].get('frac_variance')
    with np.errstate(all='ignore'):
        pop = np.nanmean(res.dRR0_filtered[ok][:, v], axis=1)
        out['pop_median'] = float(np.nanmedian(pop))        # a control must sit at 0
    enc = res.encounter_frame
    if roi and enc is not None and 'nerve_ring' in roi:
        tr = roi_traces(res, {'nerve_ring': roi['nerve_ring']})['nerve_ring'].to_numpy()
        T = len(tr)
        post = np.arange(T) >= enc
        pre = (np.arange(T) < enc) & ok
        w = min(int(round(60 * fps)), int(post.sum()))
        with np.errstate(all='ignore'):
            out['nr_response'] = float(np.nanmean(tr[enc:enc + w]) - np.nanmean(tr[pre]))
    return out


def run(datasets: dict, out: str, n_jobs: int, modes=None, patch=None):
    modes = tuple(modes or MODES)
    patch = tuple(patch if patch is not None else PATCH)
    os.makedirs(out, exist_ok=True)
    rows = []
    for kind, paths in datasets.items():
        for nd2 in paths:
            od = io.out_dir_from(nd2)
            p = resolve_params(od)
            _, attrs = io.open_source(od, p.reg_type)
            if not cache_is_current(od, p, attrs):
                run_extract(od, p, n_jobs=n_jobs)
            E = io.load_extract(od)
            shape = (len(E.meta.get('z_index', [])) or E.array('gfp').shape[1],) + tuple(E.array('gfp').shape[2:])
            roi, _, _ = roi_masks(od, shape, int(E.meta['extract_params']['bin_hw']))
            T = int(E.array('gfp').shape[0])
            from g5ht_processing.preproc.posture import posture_signals
            posture = posture_signals(od, T)                 # once per dataset (cold h5 reads take minutes)
            for mode, pf in itertools.product(modes, patch):
                q = resolve_params(od, {'correction': mode, 'patch_zncc_floor': 0.90 if pf else None})
                res = run_signal(od, q, n_jobs=n_jobs, write=False, extract=E, behavior=None, verbose=False,
                                 posture=posture)
                m = metrics(res, roi)
                rows.append({'dataset': os.path.basename(od), 'kind': kind, 'correction': mode, 'patch_flags': pf,
                             'baseline': res.meta['baseline']['source'], **m})
                print(rows[-1], flush=True)
                del res
                pd.DataFrame(rows).to_csv(os.path.join(out, 'benchmark.csv'), index=False)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'benchmark.csv'), index=False)
    plot(df, os.path.join(out, 'benchmark.png'))
    return df


def plot(df: pd.DataFrame, path: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics_ = ['lf_std_median', 'median_abs_r_voxel_zncc', 'r_pop_zncc_hp', 'null_std_pre', 'nr_response',
                'posture_r_all', 'posture_varfrac_all', 'pop_median']
    kinds = list(df['kind'].unique())
    fig, ax = plt.subplots(len(kinds), len(metrics_), figsize=(3.6 * len(metrics_), 3.4 * len(kinds)), squeeze=False)
    df = df.assign(method=df['correction'] + '\n' + np.where(df['patch_flags'], 'patch', 'no patch'))
    order = list(dict.fromkeys(df['method']))
    for i, k in enumerate(kinds):
        sub = df[df['kind'] == k]
        for j, met in enumerate(metrics_):
            a = ax[i, j]
            for ds, g in sub.groupby('dataset'):
                g = g.set_index('method').reindex(order)
                y = g[met].astype(float) if met in g else g['lf_std_median'].astype(float) * np.nan
                a.plot(range(len(order)), y.abs() if met.startswith('r_') else y, 'o-', ms=3, lw=0.8, label=ds[-25:])
            a.set_xticks(range(len(order)), order, rotation=90, fontsize=7)
            a.set_title(f'{k}: {met}', fontsize=9)
        ax[i, 0].legend(fontsize=6)
    fig.suptitle('GFP control: lower is better (all variance is artifact). Sensor: nr_response must survive, null_std_pre low.', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f'[benchmark] -> {path}')


def default_out() -> str:
    from datetime import datetime
    return os.path.join(cache_dir('artifacts'), 'benchmarks', f'motion_{datetime.now():%Y%m%d_%H%M}')


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis motion-benchmark', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None, help='output dir (default cache/artifacts/benchmarks/motion_<date>)')
    ap.add_argument('--control', nargs='*', default=[], help='GFP-control nd2 paths')
    ap.add_argument('--sensor', nargs='*', default=[], help='GRAB-5HT nd2 paths')
    ap.add_argument('--n-jobs', type=int, default=None)
    ap.add_argument('--modes', nargs='*', default=None, help=f'correction modes (default {MODES})')
    ap.add_argument('--patch', nargs='*', type=int, default=None, help='patch flags on/off list, e.g. 1 0 (default both)')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    run({'gfp_control': a.control, 'sensor': a.sensor}, a.out or default_out(), a.n_jobs or default_jobs(), modes=a.modes,
        patch=[bool(x) for x in a.patch] if a.patch is not None else None)
    return 0


if __name__ == '__main__':
    main()
