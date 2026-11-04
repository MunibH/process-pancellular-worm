"""Locomotion-state decoding with GLMs + HMM (``reversals.state_glm``; read by ``notebooks/08_state_decoding``).

    g5ht-analysis state-glm --stage worm --worm worm001 --jobs 4     # cache/state_glm/worm_<worm>.npz
    g5ht-analysis state-glm --stage pool                             # pool.csv / pool.npz over every worm cache
    g5ht-analysis slurm state-glm --chain                            # worm array, then the pool job
"""
from __future__ import annotations

import argparse
import os
import time

SLURM_STAGES = {
    'worm': dict(array=True, cpus=4, mem='8G', time='4:00:00', worms='fits', doc='per-worm GLM + HMM, nulls'),
    'pool': dict(array=False, cpus=8, mem='16G', time='1:00:00', after=['worm'], doc='pooled table over the worm caches'),
}


def build_parser():
    p = argparse.ArgumentParser(prog='g5ht-analysis state-glm', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', choices=tuple(SLURM_STAGES), required=True)
    p.add_argument('--worm', help='required for --stage worm')
    p.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    p.add_argument('--n-shift', type=int, default=None)
    p.add_argument('--cache-dir', default=None, help='default cache/state_glm')
    p.add_argument('--source-cache', default=None, help='worm caches (default cache/worms)')
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    import pandas as pd

    from ..common.prepare import load_all
    from ..spatial import spatiotemporal as st
    from . import state_glm as sg

    t0 = time.time()
    cache_dir_ = args.cache_dir or sg.CACHE_DIR
    os.makedirs(cache_dir_, exist_ok=True)
    worms = load_all(cache_dir_=args.source_cache)
    preps = st.prepare(worms)
    if args.stage == 'pool':
        cached = sg.load_worms(list(preps), cache_dir_)
        tab = sg.pool(cached, cache_dir_)
        print(f'[pool] {len(cached)} worms -> {cache_dir_}/pool.csv ({len(tab)} rows)')
        if len(tab):
            with pd.option_context('display.width', 250, 'display.max_rows', 300):
                print(sg.summary_table(tab).to_string())
        return 0
    if not args.worm or args.worm not in preps:
        raise SystemExit(f'--worm must be one of {list(preps)}')
    if args.worm in st.EXCLUDE_FIT:
        print(f'[worm] {args.worm} excluded (too short)')
        return 0
    sep = st.separability(preps[args.worm]['K_fluc'])
    res = sg.worm_run(preps[args.worm], sep, n_shift=args.n_shift or sg.N_SHIFT, jobs=args.jobs)
    sg.save_worm(args.worm, res, cache_dir_)
    with pd.option_context('display.width', 250, 'display.max_rows', 300):
        t = res['table']
        cols = [c for c in ('target', 'window', 'model', 'stage', 'auc_macro', 'pseudo_r2', 'balanced_accuracy', 'f1_macro', 'logloss', 'added_vs_mean', 'null_surrogate95_vs_mean') if c in t]
        if len(t):
            print(t[t.model.isin(['mean', 'proj', 'mean+modes3', 'proj+modes3'])][cols].round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s -> {cache_dir_}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
