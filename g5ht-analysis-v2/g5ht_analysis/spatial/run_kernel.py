"""Spatiotemporal-kernel decoding / encoding of locomotion from the g5HT kymograph (``g5ht-analysis kernel``).
Needs the per-worm tables of ``g5ht-analysis normalization --stage cache``.

    g5ht-analysis kernel --stage worm --worm worm001 --jobs 4   # within-worm L/S/F/PC/controls + shift nulls, encoding rank-1 vs full
    g5ht-analysis kernel --stage pool --jobs 8                  # leave-one-worm-out + transfer, injection power, synthetic controls
Slurm: ``g5ht-analysis slurm kernel --chain`` (worm array over the fit worms, then pool).
"""
from __future__ import annotations

import argparse
import os
import time

import pandas as pd

from . import kernel_decode as kd
from . import spatiotemporal as st
from ..behavior import normalization as nd

SLURM_STAGES = {
    'worm': dict(array=True, worms='fits', cpus=4, mem='8G', time='2:00:00', gpus='none',
                 doc='within-worm decoding models + encoding per worm'),
    'pool': dict(array=False, cpus=8, mem='16G', time='3:00:00', gpus='none', after=['worm'],
                 doc='leave-one-worm-out / transfer, power curve, synthetic positive controls'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis kernel', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('worm', 'pool'), required=True)
    ap.add_argument('--worm')
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    ap.add_argument('--n-shift', type=int, default=100)
    ap.add_argument('--cache-dir', default=kd.CACHE_DIR)
    ap.add_argument('--source-cache', default=None, help='per-worm tables (default cache/worms)')
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    worms = nd.load_all(cache_dir=args.source_cache) if args.source_cache else nd.load_all()
    preps = st.prepare(worms)
    seps = {n: st.separability(preps[n]['K_fluc']) for n in preps}
    print(f'[prepare] {len(preps)} worms, {time.time() - t0:.0f}s')

    if args.stage == 'worm':
        if args.worm not in preps:
            ap.error(f'--worm must be one of {list(preps)}')
        if args.worm in st.EXCLUDE_FIT:
            print(f'[worm] {args.worm} excluded (too short for 60 s gaps and lags)')
            return 0
        P, sep = preps[args.worm], seps[args.worm]
        dec = kd.worm_decode(P, sep, n_shift=args.n_shift, jobs=args.jobs)
        print(f'[worm] decode {time.time() - t0:.0f}s')
        enc = kd.worm_encode(P, sep, n_shift=args.n_shift)
        print(f'[worm] encode {time.time() - t0:.0f}s')
        kd.save_worm(args.worm, dec, enc, args.cache_dir)
        with pd.option_context('display.width', 250, 'display.max_rows', 200):
            print(dec[0][['target', 'model', 'value', 'null95', 'delta_vs_L', 'delta_null95', 'p_delta']].round(3).to_string())
        print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
        return 0

    lt = kd.lowo_transfer(preps, seps)
    print(f'[pool] lowo/transfer {time.time() - t0:.0f}s')
    pw = kd.inject_power(preps, seps, n_shift=max(20, args.n_shift // 2), jobs=args.jobs)
    ps = kd.power_summary(pw)
    print(f'[pool] power {time.time() - t0:.0f}s')
    # synthetic positive controls (known truth): decoding on the gated travelling-front worm, encoding on the
    # evoked-wave vs evoked-fixed worms
    from ..testing.synthetic_spatiotemporal import build
    syn = {}
    Pg, _ = build(T=2400, front=True, gated=True, p_rev_gate=0.3, seed=9)
    for c in ('head_curv_lp', 'head_move'):
        Pg['T'][c] = 0.0
    sg = st.separability(Pg['K_fluc'])
    syn['decode_gated'] = kd.worm_decode(Pg, sg, targets=('vel_lp', 'is_reverse'), n_shift=30, jobs=args.jobs, log=print)[0]
    for kind in ('wave', 'fixed'):
        Pe, _ = build(T=2400, front=False, gated=False, evoked=kind, evoked_amp=2.0, p_rev_base=0.05, seed=11)
        for c in ('head_curv_lp', 'head_move'):
            Pe['T'][c] = 0.0
        syn[f'encode_{kind}'] = kd.worm_encode(Pe, st.separability(Pe['K_fluc']), n_shift=30, log=print)[0]
    st.save_npz(dict(lowo_transfer=lt, power=pw, power_summary=ps, **syn), os.path.join(args.cache_dir, 'pooled.npz'))
    with pd.option_context('display.width', 250, 'display.max_rows', 200):
        print(lt.groupby(['target', 'model', 'group'])[['r', 'sd_expl', 'cov']].mean().round(4).to_string())
        print(ps.round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
