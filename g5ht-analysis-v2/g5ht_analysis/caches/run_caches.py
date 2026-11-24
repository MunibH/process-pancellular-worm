"""Every cache of notebooks 15-23 and 25 from one place (notebook 24 is the interactive version of this).

    g5ht-analysis caches                          status of every step
    g5ht-analysis caches --stage detail --step sigbeh      one row per worm for a step
    g5ht-analysis caches --stage behaviour        per worm: does the recording have behaviour (and the fix)
    g5ht-analysis caches --stage behaviour --submit      submit the g5ht-processing jobs that make it
    g5ht-analysis caches --stage build            build everything missing or stale, in order (not on a login node)
    g5ht-analysis caches --stage build --step kin basis --worm worm001
    g5ht-analysis slurm caches --stage build      the same as one Slurm job

The behaviour states of notebook 17 (``st_*``) and the exports are optional: built only with ``--optional`` or when
named with ``--step``; the HMM fits (``st_fit``) additionally need ``--heavy``.
"""
from __future__ import annotations

import argparse

SLURM_STAGES = {
    'build': dict(array=False, cpus=4, mem='24G', time='4:00:00',
                  doc='every missing / stale cache of notebooks 15-23 and 25, in dependency order'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis caches', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('status', 'detail', 'behaviour', 'build'), default='status')
    ap.add_argument('--step', nargs='+', help='step keys (default: all)')
    ap.add_argument('--worm', nargs='+', help='worms (default: all of worms.csv)')
    ap.add_argument('--force', action='store_true', help='rebuild up-to-date caches too')
    ap.add_argument('--heavy', action='store_true', help='also run the steps normally left to Slurm (HMM fits)')
    ap.add_argument('--submit', action='store_true', help='with --stage behaviour: submit the Slurm jobs')
    ap.add_argument('--optional', action='store_true', help='also build the optional exports')
    return ap


def main(argv=None) -> int:
    import pandas as pd
    from . import steps as ST
    args = build_parser().parse_args(argv)
    pd.set_option('display.width', 250)
    ctx = ST.Ctx(worms=tuple(args.worm or ()))
    bad = [k for k in (args.step or []) if k not in ST.BY_KEY]
    if bad:
        raise SystemExit(f'unknown step(s) {bad}; steps: {list(ST.BY_KEY)}')
    if args.stage == 'status':
        print(ST.status(ctx, args.step).to_string())
        return 0
    if args.stage == 'behaviour':
        pd.set_option('display.max_colwidth', None)
        print(ST.behaviour(ctx).to_string())
        ST.submit_behaviour(ctx, dry_run=not args.submit)
        return 0
    if args.stage == 'detail':
        for k in (args.step or list(ST.BY_KEY)):
            print(f'\n{k}: {ST.BY_KEY[k].title}')
            print(ST.detail(k, ctx).to_string())
        return 0
    ST.run_all(ctx, force=args.force, heavy=args.heavy, optional=args.optional, keys=args.step)
    print(ST.status(ctx, args.step).to_string())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
