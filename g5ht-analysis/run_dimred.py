#!/usr/bin/env python
"""Validated dimensionality reduction of preprocessed g5ht recordings (g5ht_dimred).

Runs the standard recipe (SVCA/null/CV rank -> PCA (union of epoch subspaces) -> ICA ->
parcels -> DMD -> complex PCA propagation -> reliability + artifact screens -> dynamics) and
writes <OUT_DIR>/dimred/<run>/ (decompositions, features.csv, summary.json, report.html).
Needs a compute node (a few GB, ~10-30 min per dataset): use batch/launch_dimred_slurm.py.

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
    ap.add_argument('--methods', default='pca,ica,parcels,dmd,cpca')
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args()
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
            run(t, cfg, figures=not a.no_figures, methods=tuple(a.methods.split(',')))
            ok += 1
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print('FAIL')
    print(f'{ok}/{len(targets)} datasets done')
    sys.exit(0 if ok == len(targets) else 1)


if __name__ == '__main__':
    main()
