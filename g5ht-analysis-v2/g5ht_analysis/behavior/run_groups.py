"""Genotype-group comparisons (notebook 12): ROI traces per group and signal / velocity / P(reversal) vs distance to food.

    g5ht-analysis groups --stage all [--section PREPROCESS] [--roi nerve_ring] [--force]
"""
from __future__ import annotations

import argparse
import os

SLURM_STAGES = {
    'all': dict(array=False, cpus=8, mem='32G', time='2:00:00', doc='build the per-dataset cache (traces + distance) and the summary'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis groups', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('traces', 'distance', 'all'), default='all')
    ap.add_argument('--section', default='PREPROCESS', help='datasets.txt section (g5ht-processing/datasets.txt)')
    ap.add_argument('--nd2', nargs='*', help='explicit datasets instead of the section')
    ap.add_argument('--roi', default='nerve_ring')
    ap.add_argument('--force', action='store_true', help='rebuild the per-dataset cache')
    ap.add_argument('--worm', help='ignored (single job)')
    return ap


def main(argv=None) -> int:
    from . import groups as gp

    args = build_parser().parse_args(argv)
    groups = gp.datasets_by_group(args.nd2 or None, args.section)
    print({g: len(v) for g, v in groups.items()})
    recs = gp.load_group_traces(groups, roi=args.roi, force=args.force)
    tab = gp.summary_table(recs)
    print(tab.to_string())
    tab.to_csv(os.path.join(gp.cache_dir(gp.CACHE), f'summary__{args.roi}.csv'))
    if args.stage in ('distance', 'all'):
        dist = gp.load_distance(recs)
        print(f'{len(dist)} datasets with NIR positions and an encounter')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
