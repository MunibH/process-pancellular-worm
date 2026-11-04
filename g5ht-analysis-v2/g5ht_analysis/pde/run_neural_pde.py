"""Driver of the neural reaction-diffusion study (``g5ht-analysis neural-pde --stage ...``; was run_neural_pde.py +
batch/launch_neural_pde_slurm.py). Every fit needs a GPU; the notebook 11_neural_pde reads the caches.

    g5ht-analysis neural-pde --stage spectral --worm worm001 --signal dRR0_mean       # model-free spectral rates (CPU)
    g5ht-analysis neural-pde --stage fit --worm worm001 --signal dRR0_mean --model lowrank [--D-fixed 150] [--k-fixed 0.01]
    g5ht-analysis neural-pde --stage fit --worm worm001 --signal rfp --model lowrank    # a null
    g5ht-analysis neural-pde --stage synth --worm worm001 --signal dRR0_mean --case S2_broad_D0
    g5ht-analysis neural-pde --stage pool --worm worm001                               # tables over every cache

Slurm: ``g5ht-analysis slurm neural-pde --stage fit -- --kinds ladder,profile,null,secondary`` submits the GPU fit
array whose manifest ``fit_manifest`` expands (default kinds = the minimal run of the old launcher:
ladder, profile, null, secondary); ``--stage spectral`` / ``synth`` / ``pool`` the others; ``--chain`` all four.
"""
from __future__ import annotations

import argparse
import os
import time

from . import neural_pde as npde

SYNTH_D_GRID = (0.0, 30.0, 150.0, 500.0)
LADDER = ('decay', 'source0', 'lowrank', 'neural', 'closure')
FIT_KINDS = ('ladder', 'profile', 'kprofile', 'null', 'secondary', 'fit')
DEFAULT_KINDS = ('ladder', 'profile', 'null', 'secondary')

# ----------------------------------------------------------------------------- Slurm stage table (launch_neural_pde_slurm.py)
SLURM_STAGES = {
    'spectral': dict(array=True, cpus=4, mem='16G', time='0:30:00', gpus='none',
                     doc='CPU array: <worm> --signal S for the primary signal and the nulls (model-free spectral rates)'),
    'fit':      dict(array=True, cpus=4, mem='24G', time='1:30:00', gpus='h100:1', blas_threads='all',
                     doc='GPU array: one fit per line (fit_manifest: ladder / profile / kprofile / null / secondary / fit)'),
    'synth':    dict(array=True, cpus=4, mem='24G', time='3:00:00', gpus='h100:1', blas_threads='all',
                     doc='GPU array: <worm> --case C synthetic truths through the pipeline'),
    'pool':     dict(array=False, cpus=2, mem='16G', time='0:30:00', gpus='none', after=['spectral', 'fit', 'synth'],
                     doc='tables over every cache of the worm'),
}


def fit_manifest(kinds=DEFAULT_KINDS, worm: str = npde.PRIMARY_WORM, seed: int = 0, signals=None, models=None,
                 D_fixed=None) -> list:
    """Manifest lines of the GPU fit array, exactly as the old launcher expanded them:
    ladder = the model ladder on the primary signal; profile = lowrank at every D of D_GRID; kprofile = lowrank at
    every k of K_GRID (D free); null = the five null signals × (lowrank, source0); secondary = the max projection ×
    (lowrank, source0); fit = the explicit signals × models × D values."""
    w, lines = worm, []
    if 'ladder' in kinds:
        lines += [f'{w} --signal {npde.PRIMARY_SIGNAL} --model {m} --seed {seed}' for m in LADDER]
    if 'profile' in kinds:
        lines += [f'{w} --signal {npde.PRIMARY_SIGNAL} --model lowrank --D-fixed {d:g} --seed {seed}' for d in npde.D_GRID]
    if 'kprofile' in kinds:
        lines += [f'{w} --signal {npde.PRIMARY_SIGNAL} --model lowrank --k-fixed {k:g} --seed {seed}' for k in npde.K_GRID]
    if 'null' in kinds:
        lines += [f'{w} --signal {s} --model {m} --seed {seed}' for s in npde.NULL_SIGNALS for m in ('lowrank', 'source0')]
    if 'secondary' in kinds:
        lines += [f'{w} --signal dRR0 --model {m} --seed {seed}' for m in ('lowrank', 'source0')]
    if 'fit' in kinds:
        for s in (signals or [npde.PRIMARY_SIGNAL]):
            for m in (models or ['lowrank']):
                for d in (D_fixed or ['free']):
                    lines.append(f'{w} --signal {s} --model {m} --seed {seed}' + ('' if str(d) == 'free' else f' --D-fixed {d}'))
    return lines


def slurm_manifest(stage: str, args) -> list:
    """Array lines per stage. Options read from the forwarded args (after ``--``): ``--kinds a,b`` (fit),
    ``--signal S`` (repeatable, fit kind 'fit'), ``--model M``, ``--D-fixed D``, ``--seed N``, ``--case C`` (synth);
    the worm = the first of ``--worms`` or the primary worm."""
    extra = list(getattr(args, 'extra', []) or [])

    def picks(flag):
        return [extra[i + 1] for i, a in enumerate(extra[:-1]) if a == flag]

    worm = (list(args.worms) if getattr(args, 'worms', None) else [npde.PRIMARY_WORM])[0]
    seed = int(picks('--seed')[0]) if picks('--seed') else 0
    if stage == 'fit':
        kinds = tuple(k for k in picks('--kinds')[0].split(',') if k) if picks('--kinds') else DEFAULT_KINDS
        bad = [k for k in kinds if k not in FIT_KINDS]
        if bad:
            raise SystemExit(f'unknown fit kinds {bad}; choose from {FIT_KINDS}')
        return fit_manifest(kinds, worm, seed, picks('--signal') or None, picks('--model') or None, picks('--D-fixed') or None)
    if stage == 'spectral':
        return [f'{worm} --signal {s} --device cpu' for s in (npde.PRIMARY_SIGNAL, 'dRR0', 'rfp', 'gfp', 'noise', 'shuffle')]
    if stage == 'synth':
        return [f'{worm} --case {c}' for c in (picks('--case') or list(npde.SYNTH_CASES))]
    return [worm]


# ----------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='g5ht-analysis neural-pde', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    ap.add_argument('--kinds', help='(Slurm manifest only) comma list of ' + ','.join(FIT_KINDS))
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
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
