#!/usr/bin/env python
"""Validated dimensionality reduction of preprocessed g5ht recordings (g5ht_dimred).

Runs the standard recipe (scale sweep -> smoothing/pooling -> per window: SVCA/null/CV rank ->
PCA (union of epoch subspaces) -> ICA -> NMF -> parcels -> DMD -> complex PCA propagation ->
reliability + artifact screens -> dynamics; plus encounter coding directions and the global-signal
residual) and writes <OUT_DIR>/dimred/<run>/ (per-window decompositions, components.h5,
features.csv, features_long.csv, rois.csv, summary.json, report.html).
Needs a compute node (a few GB, ~15-40 min per dataset): use batch/launch_dimred_slurm.py.

Examples:
    uv run --no-sync python run_dimred.py /orcd/data/.../worm001.nd2
    uv run --no-sync python run_dimred.py worm001.nd2 --run pool2 --set pool=[2,2,1] max_rank=30
    uv run --no-sync python run_dimred.py worm001.nd2 --run onfood --set window=post
    uv run --no-sync python run_dimred.py --datasets-file ../g5ht-pipeline/datasets.txt --section PREPROCESS
"""
import argparse
import sys
import traceback

import g5ht_preproc  # noqa: F401  (sys.path for g5ht_common / nir)
from g5ht_dimred.constants import DimRedConfig
from g5ht_preproc.params import parse_value

import utils


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('nd2_path', nargs='?')
    ap.add_argument('--datasets-file')
    ap.add_argument('--section', default='PREPROCESS')
    ap.add_argument('--run', default='default', help='run name (output subfolder)')
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='DimRedConfig overrides')
    ap.add_argument('--methods', default='pca,ica,nmf,parcels,dmd,cpca,coding')
    ap.add_argument('--windows', default=None, help='comma list of all,peri,pre,post (default: config)')
    ap.add_argument('--scale', type=float, default=None, help='smoothing sigma in um (skips the scale sweep; 0 = none)')
    ap.add_argument('--no-sweep', action='store_true', help='use smooth_um=0 instead of the scale sweep')
    ap.add_argument('--no-figures', action='store_true')
    ap.add_argument('--tag', default=None, help='read preprocess_<tag>/ and write dimred_<tag>/ (env G5HT_TAG)')
    a = ap.parse_args()
    if a.tag:
        import os
        os.environ['G5HT_TAG'] = a.tag
    over = {}
    for it in a.set:
        k, v = it.split('=', 1)
        over[k.strip()] = parse_value(v)
    targets = utils.parse_datasets(a.datasets_file, a.section) if a.datasets_file else [a.nd2_path]
    if not targets or targets == [None]:
        ap.error('give an nd2_path or --datasets-file')
    from g5ht_dimred.pipeline import run
    ok = 0
    for t in targets:
        print(f'=== {t} ===', flush=True)
        try:
            cfg = DimRedConfig(run=a.run).update(**over)
            if a.scale is not None:
                cfg.smooth_um = a.scale
            elif a.no_sweep and cfg.smooth_um is None:
                cfg.smooth_um = 0.0
            run(t, cfg, figures=not a.no_figures, methods=tuple(a.methods.split(',')),
                windows=a.windows.split(',') if a.windows else None)
            ok += 1
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print('FAIL')
    print(f'{ok}/{len(targets)} datasets done')
    sys.exit(0 if ok == len(targets) else 1)


if __name__ == '__main__':
    main()
