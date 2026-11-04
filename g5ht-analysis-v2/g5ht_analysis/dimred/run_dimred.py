"""``g5ht-analysis dimred``: the validated dimensionality-reduction recipe on one or more datasets.

    g5ht-analysis dimred --worm worm001                     # registry name
    g5ht-analysis dimred --worm /orcd/data/.../worm.nd2     # nd2 path or dataset dir
    g5ht-analysis dimred --section PREPROCESS               # every dataset of a datasets.txt section
    g5ht-analysis dimred --worm worm001 --run pool2 --set pool=[2,2,1] max_rank=30
    g5ht-analysis slurm dimred --stage run                  # one array task per registry worm (8 CPU, 48 G, 3 h)

Writes <OUT_DIR>/dimred/<run>/ (per-window decompositions, components.h5, features.csv, features_long.csv,
rois.csv, summary.json, report.html). Needs a compute node (a few GB, ~15-40 min per dataset).
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback

from ..common.registry import ALL

SLURM_STAGES = {
    'run': dict(array=True, cpus=8, mem='48G', time='3:00:00', gpus='none', partition='ou_bcs_normal,mit_normal',
                worms='all', blas_threads='all',
                doc='dimred recipe per dataset (scale sweep + 4 windows + residual); extra args go to the CLI'),
}


def slurm_manifest(stage, args):
    worms = args.worms or list(ALL)
    return list(worms)


def resolve_target(token: str) -> str:
    """Registry worm name, nd2 path or dataset directory -> nd2 path / dataset dir the pipeline accepts."""
    if token in ALL:
        return ALL[token].nd2
    if os.path.exists(token) or os.path.exists(token + '.nd2'):
        return token
    from g5ht_processing.common.datasets import Dataset
    return Dataset.from_path(token).nd2


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis dimred', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', default='run', choices=['run'])
    ap.add_argument('--worm', action='append', help='registry name, nd2 path or dataset dir (repeatable)')
    ap.add_argument('--section', help='datasets.txt section (all its datasets)')
    ap.add_argument('--datasets-file', default=None, help='registry file (default g5ht-processing datasets.txt)')
    ap.add_argument('--run', default='default', help='run name (output subfolder)')
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='DimRedConfig overrides')
    ap.add_argument('--methods', default='pca,ica,nmf,parcels,dmd,cpca,coding')
    ap.add_argument('--windows', default=None, help='comma list of all,peri,pre,post (default: config)')
    ap.add_argument('--scale', type=float, default=None, help='smoothing sigma in um (skips the scale sweep; 0 = none)')
    ap.add_argument('--no-sweep', action='store_true', help='use smooth_um=0 instead of the scale sweep')
    ap.add_argument('--no-figures', action='store_true')
    ap.add_argument('--tag', default=None, help='read preprocess_<tag>/ and write dimred_<tag>/ (env G5HT_TAG)')
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.tag:
        os.environ['G5HT_TAG'] = a.tag
    from g5ht_processing.preproc.params import parse_value
    from .constants import DimRedConfig
    over = {}
    for it in a.set:
        k, v = it.split('=', 1)
        over[k.strip()] = parse_value(v)
    if a.section:
        from g5ht_processing.common.datasets import parse_datasets
        from g5ht_processing.common.paths import DATASETS_TXT
        targets = parse_datasets(a.datasets_file or DATASETS_TXT, a.section)
    else:
        targets = [resolve_target(t) for t in (a.worm or [])]
    if not targets:
        ap.error('give --worm (name / nd2 / dir) or --section')
    from .pipeline import run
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
    return 0 if ok == len(targets) else 1


if __name__ == '__main__':
    sys.exit(main())
