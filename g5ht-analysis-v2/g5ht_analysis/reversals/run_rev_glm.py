"""Per-worm logistic GLMs for P(reverse): level vs kymograph (``reversals.rev_glm``). One short job.

    g5ht-analysis rev-glm --stage all            # every fit worm -> cache/rev_glm/<worm>.npz
    g5ht-analysis rev-glm --stage worm --worm worm001
"""
from __future__ import annotations

import argparse
import os
import time

SLURM_STAGES = {
    'all': dict(array=False, cpus=8, mem='16G', time='2:00:00', doc='all fit worms in one job (a few minutes)'),
    'worm': dict(array=True, cpus=4, mem='8G', time='1:00:00', worms='fits', doc='one worm per task (same outputs)'),
}


def build_parser():
    p = argparse.ArgumentParser(prog='g5ht-analysis rev-glm', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', choices=tuple(SLURM_STAGES), default='all')
    p.add_argument('--worm', help='with --stage worm')
    p.add_argument('--n-shift', type=int, default=None, help='(unused by the GLM; kept for launcher symmetry)')
    p.add_argument('--cache-dir', default=None, help='default cache/rev_glm')
    p.add_argument('--source-cache', default=None, help='worm caches (default cache/worms)')
    p.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from ..common.prepare import load_all
    from ..spatial import spatiotemporal as st
    from . import rev_glm as rg

    t0 = time.time()
    preps = st.prepare(load_all(cache_dir_=args.source_cache))
    if args.stage == 'worm':
        if not args.worm or args.worm not in preps:
            raise SystemExit(f'--worm must be one of {list(preps)}')
        if args.worm in st.EXCLUDE_FIT:
            print(f'[worm] {args.worm} excluded (too short)')
            return 0
        preps = {args.worm: preps[args.worm]}
    seps = {n: st.separability(preps[n]['K_fluc']) for n in preps}
    out = rg.run_all(preps, seps)
    rg.save(out, args.cache_dir)
    print(rg.table(out).round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir or rg.CACHE_DIR}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
