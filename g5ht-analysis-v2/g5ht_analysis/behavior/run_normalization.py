"""Normalisation comparison, cross-group decoding and the amplitude-carrying readouts (notebook 03).

    g5ht-analysis normalization --stage cache --worm worm001     # per-worm table -> cache/worms/<name>.npz
    g5ht-analysis normalization --stage fit --jobs 8             # every (method, target, scheme) + shift nulls + kernel bootstraps
    g5ht-analysis normalization --stage couple --jobs 8          # scale_metrics / velocity_coupling readouts

Slurm: ``g5ht-analysis slurm normalization --chain`` (cache array -> fit -> couple).
"""
from __future__ import annotations

import argparse
import os
import time

from ..common.registry import ALL

SLURM_STAGES = {
    'cache': dict(array=True, worms='all', cpus=4, mem='4G', time='1:00:00',
                  doc='per-worm behaviour tables from preprocessed.zarr (one task per worm)'),
    'fit': dict(array=False, cpus=8, mem='16G', time='2:00:00', after=['cache'],
                doc='decoding: methods x targets x schemes with shift nulls and kernel bootstraps'),
    'couple': dict(array=False, cpus=8, mem='16G', time='2:00:00', after=['fit'],
                   doc='encoding / triggered averages / gains / tau sweeps / group leaky model'),
}


def build_parser():
    ap = argparse.ArgumentParser(prog='g5ht-analysis normalization', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=tuple(SLURM_STAGES), required=True)
    ap.add_argument('--worm', help='worm name (worms.csv) for --stage cache')
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    ap.add_argument('--n-shift', type=int, default=200)
    ap.add_argument('--n-boot', type=int, default=100)
    ap.add_argument('--methods', nargs='*', default=['z_pooled'],
                    help='normalisations to fit (every nd.METHODS entry is available; only the pooled one by default)')
    ap.add_argument('--cache-dir', default=None, help='results directory (default cache/normalization)')
    ap.add_argument('--worms-cache-dir', default=None, help='per-worm tables (default cache/worms)')
    return ap


def main(argv=None) -> int:
    from . import normalization as nd

    ap = build_parser()
    args = ap.parse_args(argv)
    cache = args.cache_dir or nd.CACHE_DIR
    os.makedirs(cache, exist_ok=True)
    if args.stage == 'cache':
        if args.worm not in ALL:
            ap.error(f'--worm must be one of {list(ALL)}')
        nd.build_cache(args.worm, args.worms_cache_dir)
        return 0
    if args.stage == 'couple':
        return couple(args, cache)

    from joblib import Parallel, delayed
    t0 = time.time()
    worms = nd.load_all(cache_dir_=args.worms_cache_dir)
    print(nd.load_check(worms).to_string())
    print(nd.worm_stats(worms).round(4).to_string())
    nd.worm_stats(worms).to_csv(os.path.join(cache, 'worm_stats.csv'))
    # every method for the two main targets; the integration-time sweep with the pooled normalisation only
    jobs = [(m, t) for m in args.methods for t in nd.TARGETS] + [('z_pooled', t) for t in nd.SWEEP_TARGETS] + \
        [('z_pooled', t) for v in nd.DEC_VARS if v != 'vel_lp' for t in nd.DEC_TARGETS[v]]   # other behaviour variables
    out = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(nd.run_method)(worms, m, t, args.n_shift, args.n_boot, seed=i) for i, (m, t) in enumerate(jobs))
    rows, preds, kernels = [], {}, {}
    for r, p, k in out:
        rows += r
        preds.update(p)
        kernels.update(k)
    res = nd.save_results(rows, preds, kernels, cache)
    print(nd.sanity_checks(res).to_string())
    print(nd.summary_table(res).round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s -> {cache}')
    return 0


def couple(args, cache: str) -> int:
    import pandas as pd

    from . import normalization as nd
    from . import scale_metrics as sm
    from . import velocity_coupling as vc
    t0 = time.time()
    worms = nd.load_all(cache_dir_=args.worms_cache_dir)
    print('[couple] rescale check (sd_beh, gain_M1, eta_amp, gain_vel must scale; frac_beh and tau must not):')
    print(sm.rescale_check(worms).to_string())
    print('[couple] M1 recovery check (simulated S = g·LI_tau(v) + noise on real velocity):')
    print(vc.recovery_check(worms).round(3).to_string())
    print('[couple] M4a recovery check (simulated set-point dynamics on a real state sequence):')
    print(vc.setpoint_recovery_check(worms).round(3).to_string())
    print('[couple] null check (S rolled by half the recording: p ~ uniform, excess ~ 0):')
    nc = sm.null_check(worms)
    print(nc.round(4).to_string())
    print(f'  fraction p < 0.05: {(nc.p_sd_beh < 0.05).mean():.2f}')
    enc, preds, nulls, kernels, eta, traces, gain, enc_vars = sm.run_coupling(worms, n_shift_enc=args.n_shift,
                                                                             jobs=args.jobs)
    sm.save_coupling(enc, preds, nulls, kernels, eta, traces, gain, enc_vars, cache)
    # cross-group encoding: M1, M2 and the direction split on velocity; M1 on every other behaviour variable
    sch = pd.concat([sm.run_encoding_schemes(worms, models=('leaky', 'filter', 'split'), n_shift=args.n_shift)] +
                    [sm.run_encoding_schemes(worms, models=('leaky',), n_shift=args.n_shift, var=v)
                     for v in nd.CORE_BEHAVIOUR_VARS if v != 'vel_lp'], ignore_index=True)
    sch.to_csv(os.path.join(cache, 'encoding_schemes.csv'), index=False)
    acc = sm.per_state_accuracy(worms, preds, 'leaky', n_shift=args.n_shift)
    acc.to_csv(os.path.join(cache, 'state_accuracy.csv'), index=False)
    vt = vc.variable_correlations(worms, n_shift=args.n_shift)
    vt.to_csv(os.path.join(cache, 'variable_correlations.csv'), index=False)
    ts = pd.concat([vc.tau_sweep(worms, n_shift=args.n_shift, var=v) for v in nd.CORE_BEHAVIOUR_VARS], ignore_index=True)
    ts.to_csv(os.path.join(cache, 'tau_sweep.csv'), index=False)
    fits, prof, scores = vc.run_group_leaky(worms, n_shift=args.n_shift)
    fits.to_csv(os.path.join(cache, 'group_leaky_fits.csv'))
    prof.to_csv(os.path.join(cache, 'group_leaky_profile.csv'), index=False)
    scores.to_csv(os.path.join(cache, 'group_leaky_scores.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(enc.round(4).to_string())
        print(sm.artifact_bound_table(enc, eta, gain, worms, 'z_pooled').round(3).to_string())
        print(sm.bound_across_methods(enc, worms).round(3).to_string())
        for v in nd.CORE_BEHAVIOUR_VARS:
            print(v)
            print(vc.sign_test_table(ts, v).round(3).to_string())
        print(acc.groupby(['group', 'state'])[['r', 'r2', 'null95_r']].mean().round(3).to_string())
        print(sm.model_comparison(enc).round(3).to_string())
        print(sch.groupby(['model', 'scheme'])[['r', 'null95_r', 'r2', 'sd_beh']].mean().round(3).to_string())
        print(vc.variable_summary(vt).round(3).to_string())
        print(fits.round(3).to_string())
        print(scores.groupby('scheme')[['r2', 'r2_null95', 'sd_beh', 'sd_beh_null95']].mean().round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s -> {cache}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
