"""Benchmark correction / bleach modes on real data (run via Slurm, needs the extract cache).

GFP-control worms (GFP + RFP, no sensor) carry no biological signal, so every bit of variance left
in their dR/R0 is artifact: the best mode minimizes it. On sensor worms the same metrics show how
much each mode costs in noise. Writes ``<out>/benchmark.csv`` and ``<out>/benchmark.png``.

    uv run --no-sync python -m g5ht_preproc.benchmark --out benchmarks/corr_20261002 \
        --control /path/gfp_ctrl1.nd2 /path/gfp_ctrl2.nd2 --sensor /path/worm001.nd2
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import pandas as pd

from . import io
from .extract import cache_is_current, run_extract
from .params import resolve_params
from .pipeline import default_jobs
from .signal import run_signal

MODES = ('ratio', 'ratio_static', 'regress')
BLEACH = ('none', 'rfp', 'gfp', 'both')


def metrics(res) -> dict:
    v = res.valid_mask
    ok = res.frame_ok
    with np.errstate(all='ignore'):
        X = res.dRR0_filtered[ok][:, v]
        D = res.dRR0[ok][:, v]
        hf = np.nanstd(D - X, axis=0)                     # high-frequency noise per voxel
        lf = np.nanstd(X, axis=0)                         # total low-passed fluctuation per voxel
        pop = np.nanmean(X, axis=1)
        # slow drift: change of the population trace between first and last 10% of the recording
        n = max(5, len(pop) // 10)
        drift = float(np.nanmedian(pop[-n:]) - np.nanmedian(pop[:n]))
    return {'n_valid': int(v.sum()), 'hf_noise_median': float(np.nanmedian(hf)),
            'lf_std_median': float(np.nanmedian(lf)), 'pop_std': float(np.nanstd(pop)),
            'pop_drift': drift, 'pct_bad_samples': float(100 * res.bad_sample.mean())}


def run(datasets: dict, out: str, n_jobs: int):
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
            for mode, bl in itertools.product(MODES, BLEACH):
                q = resolve_params(od, {'correction': mode, 'bleach': bl})
                res = run_signal(od, q, n_jobs=n_jobs, write=False, extract=E, behavior=None, verbose=False)
                m = metrics(res)
                rows.append({'dataset': os.path.basename(od), 'kind': kind, 'correction': mode, 'bleach': bl,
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
    metrics_ = ['lf_std_median', 'hf_noise_median', 'pop_std', 'pop_drift']
    kinds = list(df['kind'].unique())
    fig, ax = plt.subplots(len(kinds), len(metrics_), figsize=(4.2 * len(metrics_), 3.4 * len(kinds)),
                           squeeze=False)
    df = df.assign(method=df['correction'] + '\n' + df['bleach'])
    order = [f'{m}\n{b}' for m in MODES for b in BLEACH]
    for i, k in enumerate(kinds):
        sub = df[df['kind'] == k]
        for j, met in enumerate(metrics_):
            a = ax[i, j]
            for ds, g in sub.groupby('dataset'):
                g = g.set_index('method').reindex(order)
                a.plot(range(len(order)), g[met].abs() if met == 'pop_drift' else g[met], 'o-', ms=3, lw=0.8,
                       label=ds[-25:])
            a.set_xticks(range(len(order)), order, rotation=90, fontsize=7)
            a.set_title(f'{k}: {"|pop_drift|" if met == "pop_drift" else met}', fontsize=9)
        ax[i, 0].legend(fontsize=6)
    fig.suptitle('Lower is better on GFP controls (all variance is artifact)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f'[benchmark] -> {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--control', nargs='*', default=[], help='GFP-control nd2 paths')
    ap.add_argument('--sensor', nargs='*', default=[], help='GRAB-5HT nd2 paths')
    ap.add_argument('--n-jobs', type=int, default=None)
    a = ap.parse_args()
    run({'gfp_control': a.control, 'sensor': a.sensor}, a.out, a.n_jobs or default_jobs())


if __name__ == '__main__':
    main()
