#!/usr/bin/env python
"""Normalisation comparison and cross-group decoding (helpers in notebooks/norm_decode.py; results are read by
normalization_decoding_20261022.ipynb). Run under Slurm via batch/launch_norm_decode_slurm.py.

    # one worm: post-encounter traces, kymograph, body angles -> notebooks/norm_decode_cache/<name>.npz
    python run_norm_decode.py --stage cache --worm worm001

    # every (method, target, scheme) with circular-shift nulls and kernel bootstraps -> results.csv, *.npz
    python run_norm_decode.py --stage fit --jobs 8

    # amplitude-carrying readouts (notebooks/scale_metrics.py): encoding, triggered averages, gains
    python run_norm_decode.py --stage couple --jobs 8
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'notebooks'))

import norm_decode as nd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('cache', 'fit', 'couple'), required=True)
    ap.add_argument('--worm', help='worm name (a key of norm_decode.ALL) for --stage cache')
    ap.add_argument('--jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    ap.add_argument('--n-shift', type=int, default=200)
    ap.add_argument('--n-boot', type=int, default=100)
    # every normalisation stays available (--methods raw z_worm ...); only the pooled one is run by default
    ap.add_argument('--methods', nargs='*', default=['z_pooled'])
    ap.add_argument('--cache-dir', default=nd.CACHE_DIR)
    args = ap.parse_args()

    if args.stage == 'cache':
        if args.worm not in nd.ALL:
            ap.error(f'--worm must be one of {list(nd.ALL)}')
        nd.build_cache(args.worm, args.cache_dir)
        return 0

    if args.stage == 'couple':
        return couple(args)

    from joblib import Parallel, delayed
    t0 = time.time()
    worms = nd.load_all(cache_dir=args.cache_dir)
    print(nd.load_check(worms).to_string())
    print(nd.worm_stats(worms).round(4).to_string())
    nd.worm_stats(worms).to_csv(os.path.join(args.cache_dir, 'worm_stats.csv'))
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
    res = nd.save_results(rows, preds, kernels, args.cache_dir)
    print(nd.sanity_checks(res).to_string())
    print(nd.summary_table(res).round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
    return 0


def couple(args):
    import pandas as pd
    import scale_metrics as sm
    import velocity_coupling as vc
    t0 = time.time()
    worms = nd.load_all(cache_dir=args.cache_dir)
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
    sm.save_coupling(enc, preds, nulls, kernels, eta, traces, gain, enc_vars, args.cache_dir)
    # cross-group encoding: M1, M2 and the direction split on velocity; M1 on every other behaviour variable
    sch = pd.concat([sm.run_encoding_schemes(worms, models=('leaky', 'filter', 'split'), n_shift=args.n_shift)] +
                    [sm.run_encoding_schemes(worms, models=('leaky',), n_shift=args.n_shift, var=v)
                     for v in nd.BEHAVIOUR_VARS if v != 'vel_lp'], ignore_index=True)
    sch.to_csv(os.path.join(args.cache_dir, 'encoding_schemes.csv'), index=False)
    acc = sm.per_state_accuracy(worms, preds, 'leaky', n_shift=args.n_shift)
    acc.to_csv(os.path.join(args.cache_dir, 'state_accuracy.csv'), index=False)
    vt = vc.variable_correlations(worms, n_shift=args.n_shift)
    vt.to_csv(os.path.join(args.cache_dir, 'variable_correlations.csv'), index=False)
    ts = pd.concat([vc.tau_sweep(worms, n_shift=args.n_shift, var=v) for v in nd.BEHAVIOUR_VARS], ignore_index=True)
    ts.to_csv(os.path.join(args.cache_dir, 'tau_sweep.csv'), index=False)
    fits, prof, scores = vc.run_group_leaky(worms, n_shift=args.n_shift)
    fits.to_csv(os.path.join(args.cache_dir, 'group_leaky_fits.csv'))
    prof.to_csv(os.path.join(args.cache_dir, 'group_leaky_profile.csv'), index=False)
    scores.to_csv(os.path.join(args.cache_dir, 'group_leaky_scores.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(enc.round(4).to_string())
        print(sm.artifact_bound_table(enc, eta, gain, worms, 'z_pooled').round(3).to_string())
        print(sm.bound_across_methods(enc, worms).round(3).to_string())
        for v in nd.BEHAVIOUR_VARS:
            print(v)
            print(vc.sign_test_table(ts, v).round(3).to_string())
        print(acc.groupby(['group', 'state'])[['r', 'r2', 'null95_r']].mean().round(3).to_string())
        print(sm.model_comparison(enc).round(3).to_string())
        print(sch.groupby(['model', 'scheme'])[['r', 'null95_r', 'r2', 'sd_beh']].mean().round(3).to_string())
        print(vc.variable_summary(vt).round(3).to_string())
        print(fits.round(3).to_string())
        print(scores.groupby('scheme')[['r2', 'r2_null95', 'sd_beh', 'sd_beh_null95']].mean().round(3).to_string())
    print(f'done in {time.time() - t0:.0f}s -> {args.cache_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
