#!/usr/bin/env python
"""Neural reaction-diffusion PDE fits of the z-projected g5HT movie (helpers in notebooks/neural_pde.py; results read
by neural_pde_20261028.ipynb). Run under Slurm via batch/launch_neural_pde_slurm.py (one GPU per fit task).

    # the model-free spectral-rate check (CPU, seconds) on the primary signal and the nulls
    python run_neural_pde.py --stage spectral --worm worm001 --signal dRR0_mean

    # one fit cache: full-data fit + 5 blocked-CV folds with held-out forecasts (D free unless --D-fixed)
    python run_neural_pde.py --stage fit --worm worm001 --signal dRR0_mean --model lowrank
    python run_neural_pde.py --stage fit --worm worm001 --signal dRR0_mean --model lowrank --D-fixed 150
    python run_neural_pde.py --stage fit --worm worm001 --signal rfp --model lowrank          # a null

    # synthetic truths on the worm001 domain through the identical pipeline: free fit + a short D profile per case
    python run_neural_pde.py --stage synth --worm worm001 --signal dRR0_mean --case S2_broad_D0

    # tables over every cache of the worm
    python run_neural_pde.py --stage pool --worm worm001
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'notebooks'))

import numpy as np  # noqa: E402

import neural_pde as npde  # noqa: E402

SYNTH_D_GRID = (0.0, 30.0, 150.0, 500.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=('spectral', 'fit', 'synth', 'pool'), required=True)
    ap.add_argument('--worm', default=npde.PRIMARY_WORM)
    ap.add_argument('--signal', default=npde.PRIMARY_SIGNAL, help='one of ' + ', '.join(npde.SIGNALS))
    ap.add_argument('--model', default='lowrank', choices=npde.MODELS)
    ap.add_argument('--D-fixed', type=float, default=None, help='fix D (µm²/s) for the profile; default free')
    ap.add_argument('--k-fixed', type=float, default=None, help='fix k (1/s) for the k profile; default free')
    ap.add_argument('--k-map', action='store_true', help='smooth uptake map k(x,y) instead of a scalar')
    ap.add_argument('--rank', type=int, default=npde.RANK)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=npde.STEPS)
    ap.add_argument('--bin', type=int, default=None, help='spatial binning (default 1; closure uses 2)')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--no-folds', action='store_true', help='full-data fit only (smoke tests)')
    ap.add_argument('--n-folds', type=int, default=npde.N_FOLDS)
    ap.add_argument('--lam1', type=float, default=None)
    ap.add_argument('--lam-tv', type=float, default=None)
    ap.add_argument('--lam-smooth', type=float, default=None)
    ap.add_argument('--case', action='append', help='synth: case keys (repeatable); default all of ' + ', '.join(npde.SYNTH_CASES))
    ap.add_argument('--synth-D', default=','.join(f'{d:g}' for d in SYNTH_D_GRID), help='synth: fixed-D grid for the recovery profile')
    ap.add_argument('--cache-dir', default=npde.CACHE_DIR)
    ap.add_argument('--flow-cache', default=npde.fl.CACHE_DIR)
    args = ap.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    hyper = {k: v for k, v in (('l1', args.lam1), ('tv', args.lam_tv), ('smooth', args.lam_smooth)) if v is not None}
    bin_ = args.bin or (2 if args.model == 'closure' else 1)
    device = npde.pick_device(args.device)
    print(f'[setup] device {device}  torch {npde._torch().__version__}  cuda {os.environ.get("CUDA_VISIBLE_DEVICES", "-")}')

    if args.stage == 'pool':
        npde.pool(args.worm, args.cache_dir)
        print(f'done in {time.time() - t0:.0f}s -> {npde.pool_path(args.worm, args.cache_dir)}')
        return 0

    inp = npde.load_input(args.worm, args.signal, bin_, args.seed, args.flow_cache)
    print(f'[input] {inp["worm"]} {inp["signal"]} T {inp["T"]} ok {int(inp["ok"].sum())} grid {inp["H"]}x{inp["W"]} domain {int(inp["dom"].sum())} px '
          f'noise {inp["noise"]:.4f} dt {inp["dt"]:.3f} enc {inp["enc"]}  {time.time() - t0:.0f}s')
    ctx = npde.Ctx(inp, device, cache_dir=args.cache_dir)
    print(f'[eig] N {ctx.N}  λ ∈ [{float(ctx.spec.lam.min()):.3f}, {float(ctx.spec.lam.max()):.3f}] 1/µm²  {time.time() - t0:.0f}s')

    if args.stage == 'spectral':
        res = npde.spectral_rates(ctx)
        for h, L in res['lags'].items():
            print(f'[spectral] lag {h}: D̂ {L["D_hat"]:.1f} µm²/s  k̂ {L["k_hat"]:.4f} 1/s  R² {L["r2"]:.2f}  ({L["n_frames"]} frames, window {res["window"]})')
        lag_df = npde.onset_lags(inp)
        res['onset'] = dict(table=lag_df, fit=npde.onset_fit(lag_df))
        res['signal'], res['worm'], res['bin'] = inp['signal'], inp['worm'], inp['bin']
        p = npde.spectral_path(inp['worm'], inp['signal'], inp['bin'], args.cache_dir)
        npde.save_npz(res, p)
        print(f'done in {time.time() - t0:.0f}s -> {p}')
        return 0

    if args.stage == 'fit':
        npde.run_fit_job(inp, args.model, args.D_fixed, args.k_fixed, args.k_map, args.rank, args.seed, args.steps, device, hyper or None,
                         args.n_folds, not args.no_folds, print, args.cache_dir, ctx)
        print(f'done in {time.time() - t0:.0f}s')
        return 0

    # synth: each case = a known truth through the pipeline; free lowrank fit + fixed-D profile (no CV folds for the
    # profile points, 5 folds for the free fit), plus the source-only competitor
    cases = args.case or list(npde.SYNTH_CASES)
    grid = [float(x) for x in args.synth_D.split(',') if x.strip()]
    for case in cases:
        syn = npde.simulate_synthetic(inp, case, ctx, device, args.seed)
        sctx = npde.Ctx(syn, device, eig=ctx.eig, cache_dir=args.cache_dir)
        extra = dict(truth=syn['truth'])
        print(f'[synth {case}] {syn["truth"]["label"]}')
        npde.run_fit_job(syn, 'lowrank', None, None, False, args.rank, args.seed, args.steps, device, hyper or None, args.n_folds, not args.no_folds,
                         print, args.cache_dir, sctx, extra)
        npde.run_fit_job(syn, 'source0', None, None, False, args.rank, args.seed, args.steps, device, hyper or None, args.n_folds, not args.no_folds,
                         print, args.cache_dir, sctx, extra)
        for Dv in grid:
            npde.run_fit_job(syn, 'lowrank', Dv, None, False, args.rank, args.seed, args.steps, device, hyper or None, 2, not args.no_folds,
                             print, args.cache_dir, sctx, extra)
    print(f'done in {time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
