#!/usr/bin/env python
"""Locomotion-state decoding with GLMs + HMM (helpers in notebooks/state_glm.py; read by state_decoding_20261027.ipynb).

    python run_state_glm.py --stage worm --worm worm001 --jobs 4
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'notebooks'))

import pandas as pd  # noqa: E402

import norm_decode as nd  # noqa: E402
import spatiotemporal as st  # noqa: E402
import state_glm as sg  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('worm',), required=True)
    ap.add_argument('--worm', required=True)
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    ap.add_argument('--n-shift', type=int, default=sg.N_SHIFT)
    ap.add_argument('--cache-dir', default=sg.CACHE_DIR)
    ap.add_argument('--source-cache', default=nd.CACHE_DIR)
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    worms = nd.load_all(cache_dir=args.source_cache)
    preps = st.prepare(worms)
    if args.worm not in preps:
        ap.error(f'--worm must be one of {list(preps)}')
    if args.worm in st.EXCLUDE_FIT:
        print(f'[worm] {args.worm} excluded (too short)')
        return 0
    sep = st.separability(preps[args.worm]['K_fluc'])
    res = sg.worm_run(preps[args.worm], sep, n_shift=args.n_shift, jobs=args.jobs)
    sg.save_worm(args.worm, res, args.cache_dir)
    with pd.option_context('display.width', 250, 'display.max_rows', 300):
        t = res['table']
        cols = [c for c in ('target', 'window', 'model', 'stage', 'auc_macro', 'pseudo_r2', 'balanced_accuracy', 'f1_macro', 'logloss', 'added_vs_mean', 'null_surrogate95_vs_mean') if c in t]
        if len(t):
            print(t[t.model.isin(['mean', 'proj', 'mean+modes3', 'proj+modes3'])][cols].round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
