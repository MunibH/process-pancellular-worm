"""Recording quality control (notebook 25): what exists, the QC caches, the figures.

    g5ht-analysis recqc                                   prerequisites + decision of every recording
    g5ht-analysis slurm recqc --stage build               build every missing / stale QC cache (one job, ~5 s each)
    g5ht-analysis recqc --stage build --dataset worm001   the same for some recordings, here (not on a login node)
    g5ht-analysis recqc --stage figures --dataset worm001 every figure of those recordings -> figures/recqc/

``--dataset`` takes dataset names, worm names or nd2 paths (default: the whole ``--section`` of datasets.txt).
The decisions themselves are made by hand in the notebook (``tool.review_tool``).
"""
from __future__ import annotations

import argparse

SLURM_STAGES = {
    'build': dict(array=False, cpus=2, mem='12G', time='1:00:00',
                  doc='QC cache of every recording of the section: cache/recqc/<dataset>.npz'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis recqc', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('status', 'build', 'figures'), default='status')
    ap.add_argument('--dataset', nargs='+', help='dataset names, worm names or nd2 paths (default: the section)')
    ap.add_argument('--worm', nargs='+', help='same as --dataset (worm names)')
    ap.add_argument('--section', help='load.section (default PREPROCESS)')
    ap.add_argument('--cache-dir', help='load.cache_dir (default cache/recqc)')
    ap.add_argument('--decision-dir', help='load.decision_dir (default: each dataset folder)')
    ap.add_argument('--force', action='store_true', help='build: rebuild up-to-date caches too')
    return ap


def build_all(cfg, recs=None, verbose: bool = True) -> dict:
    """Build the QC cache of every recording that needs it. Returns {label: 'built' | 'up to date' | error text}.
    One failing recording does not stop the others."""
    from . import data as QD
    out = {}
    for r in (recs if recs is not None else QD.recordings(cfg)):
        try:
            out[r.label] = 'up to date' if QD.build(r, cfg, verbose=verbose) is None else 'built'
        except Exception as e:  # noqa: BLE001
            out[r.label] = f'{type(e).__name__}: {e}'
            if verbose:
                print(f'[recqc] {r.label}: NOT built ({out[r.label]})')
    return out


def main(argv=None) -> int:
    from . import data as QD
    from .config import Config
    args = build_parser().parse_args(argv)
    load = {k: v for k, v in dict(section=args.section, cache_dir=args.cache_dir, decision_dir=args.decision_dir).items() if v}
    names = tuple((args.dataset or []) + (args.worm or []))
    cfg = Config().with_(load={**load, 'datasets': names, 'recompute': args.force}, style=dict(save=True))
    if args.stage == 'build':
        res = build_all(cfg)
        bad = {k: v for k, v in res.items() if v not in ('built', 'up to date')}
        print(f"[recqc] {sum(v == 'built' for v in res.values())} built, "
              f"{sum(v == 'up to date' for v in res.values())} up to date, {len(bad)} failed")
        return 0
    if args.stage == 'figures':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from . import figures as F
        for r in QD.recordings(cfg):
            try:
                b = QD.load(r, cfg)
            except FileNotFoundError as e:
                print(f'[recqc] {e}')
                continue
            for fn in F.PANELS.values():
                fn(b, cfg)
            plt.close('all')
        print('[recqc] figures in figures/recqc/')
        return 0
    import pandas as pd
    pd.set_option('display.width', 250)
    P = QD.prerequisites(cfg)
    P['decision'] = [QD.decision(r, cfg).state for r in QD.recordings(cfg)]
    print(P.drop(columns='fix').to_string())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
