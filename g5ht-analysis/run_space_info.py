#!/usr/bin/env python
"""Does the spatiotemporal profile carry behaviour information beyond the level? (helpers in notebooks/space_info.py;
results read by spatial_information_20261027.ipynb). Run under Slurm via batch/launch_space_info_slurm.py.

    python run_space_info.py --stage worm --worm worm001 --jobs 4     # nested models, nulls, GBM, maps, two-stage
    python run_space_info.py --stage pool --jobs 8                    # power curve, toy and synthetic controls
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'notebooks'))
sys.path.insert(0, os.path.join(HERE, 'tests'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import norm_decode as nd  # noqa: E402
import space_info as si  # noqa: E402
import spatiotemporal as st  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('worm', 'pool'), required=True)
    ap.add_argument('--worm')
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    ap.add_argument('--n-shift', type=int, default=si.N_SHIFT)
    ap.add_argument('--no-gbm', action='store_true')
    ap.add_argument('--targets', default=','.join(si.TARGETS), help='comma-separated behaviour columns')
    ap.add_argument('--tag', default='', help='cache tag (worm_<tag>_<name>.npz), e.g. states')
    ap.add_argument('--cache-dir', default=si.CACHE_DIR)
    ap.add_argument('--source-cache', default=nd.CACHE_DIR)
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    worms = nd.load_all(cache_dir=args.source_cache)
    preps = st.prepare(worms)
    seps = {n: st.separability(preps[n]['K_fluc']) for n in preps}
    print(f'[prepare] {len(preps)} worms, {time.time() - t0:.0f}s')

    if args.stage == 'worm':
        if args.worm not in preps:
            ap.error(f'--worm must be one of {list(preps)}')
        if args.worm in st.EXCLUDE_FIT:
            print(f'[worm] {args.worm} excluded (too short)')
            return 0
        res = si.worm_run(preps[args.worm], seps[args.worm], targets=tuple(args.targets.split(',')), n_shift=args.n_shift,
                          gbm=not args.no_gbm, jobs=args.jobs)
        si.save_worm(args.worm, res, args.cache_dir, args.tag)
        with pd.option_context('display.width', 250, 'display.max_rows', 300):
            t = res['table']
            print(t[['target', 'window', 'gbm', 'model', 'value', 'added_vs_mean', 'null_surrogate95_vs_mean', 'p_surrogate_vs_mean',
                     'added_vs_proj', 'null_surrogate95_vs_proj']].round(3).to_string())
        print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
        return 0

    pw = si.inject_power(preps, seps, jobs=args.jobs)
    ps = si.power_summary(pw)
    print(f'[pool] power {time.time() - t0:.0f}s')
    from synthetic_spatiotemporal import build, toy
    syn, toys = {}, {}
    for kind in ('level', 'extra_place', 'moving', 'two_places'):
        P, truth = toy(kind, seed=1)
        W = si.prep_worm(P, st.separability(P['K_fluc']))
        ff = si.fold_features(W, np.ones(len(P['T']), bool), P['T']['vel_lp'].to_numpy(float), si.LAGS['causal'])
        toys[kind] = dict(K=P['K_fluc'], t=P['T']['t'].to_numpy(), x=P['x'], m0=W['m0'], p1=ff['p1'], c1=ff['c'][:, 0], b=truth['b'])
        syn[f'toy: {kind}'] = si.worm_run(P, st.separability(P['K_fluc']), targets=('vel_lp',), windows=('causal',), n_shift=50, gbm=False, jobs=args.jobs, log=print)['table']
    Pg, _ = build(T=2400, front=True, gated=True, p_rev_gate=0.3, seed=9)
    syn['synthetic: front-gated reversals'] = si.worm_run(Pg, st.separability(Pg['K_fluc']), targets=('vel_lp', 'is_reverse', 'vel_fut'), windows=('causal',),
                                                          n_shift=50, gbm=False, jobs=args.jobs, log=print)['table']
    st.save_npz(dict(power=pw, power_summary=ps, synthetic=syn, toys=toys), os.path.join(args.cache_dir, 'pooled.npz'))
    with pd.option_context('display.width', 250, 'display.max_rows', 200):
        print(ps.round(3).to_string())
        for n, t in syn.items():
            print(n); print(t[t.model.isin(['mean', 'proj', 'mean+modes3', 'proj+modes3'])][['target', 'model', 'value', 'added_vs_mean', 'null_surrogate95_vs_mean', 'added_vs_proj']].round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
