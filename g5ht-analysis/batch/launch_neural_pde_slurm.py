#!/usr/bin/env python
"""Submit run_neural_pde.py: a GPU array of fits (one task per manifest line "worm signal model D_fixed k_fixed seed"),
the CPU spectral check, the synthetic recovery job and a pool job that waits for everything.

Run from a login node in g5ht-analysis/ (the flow caches of the worm must exist):

    uv run --no-sync python batch/launch_neural_pde_slurm.py                     # minimal run on worm001 (see below)
    uv run --no-sync python batch/launch_neural_pde_slurm.py --stages fit --model lowrank --signal dRR0_mean   # one fit
    uv run --no-sync python batch/launch_neural_pde_slurm.py --stages profile    # the D profile only (lowrank)
    uv run --no-sync python batch/launch_neural_pde_slurm.py --stages null       # rfp / gfp / noise / shuffle / reverse
    uv run --no-sync python batch/launch_neural_pde_slurm.py --stages pool --after 123456
    uv run --no-sync python batch/launch_neural_pde_slurm.py --stages kprofile   # the k profile (lowrank, D free, K_GRID)
    uv run --no-sync python batch/launch_neural_pde_slurm.py --gpus none          # CPU partitions (slow; decay / lowrank only)
    uv run --no-sync python batch/launch_neural_pde_slurm.py --dry-run

Minimal run (default stages spectral,ladder,profile,null,secondary,synth,pool): the model ladder on the primary signal
(decay, source0, lowrank, neural, closure), the D profile for lowrank, the five nulls × (lowrank, source0), the max
projection × (lowrank, source0), three synthetic cases, then the pool. Extra arguments are forwarded to run_neural_pde.py
(e.g. --steps 2000).
"""
import argparse
import os
import re
import subprocess
import sys
from datetime import datetime

BATCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BATCH_DIR)
SUBMIT_SCRIPT = os.path.join(BATCH_DIR, 'submit_neural_pde.sh')
MANIFEST_DIR = os.path.join(BATCH_DIR, 'manifests')
LOG_DIR = os.path.join(BATCH_DIR, 'logs')
sys.path.insert(0, os.path.join(REPO_DIR, 'notebooks'))
import neural_pde as npde  # noqa: E402

STAGES = ('spectral', 'ladder', 'profile', 'kprofile', 'null', 'secondary', 'synth', 'fit', 'pool')
LADDER = ('decay', 'source0', 'lowrank', 'neural', 'closure')


def _sbatch(cmd, dry):
    print('sbatch command:\n  ' + ' '.join(cmd))
    if dry:
        print('[dry-run] not submitted')
        return 'DRYRUN'
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    print(out.strip())
    return re.search(r'(\d+)', out).group(1)


def _manifest(tag, lines):
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    p = os.path.join(MANIFEST_DIR, f'npde_{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt')
    with open(p, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--worm', default=npde.PRIMARY_WORM)
    ap.add_argument('--signal', action='append', help='signal(s) for --stages fit (default: the primary signal)')
    ap.add_argument('--model', action='append', help='model(s) for --stages fit (default: lowrank)')
    ap.add_argument('--D-fixed', action='append', help='fixed D value(s) for --stages fit (default: free)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stages', default='spectral,ladder,profile,null,secondary,synth,pool', help='comma-separated subset of ' + ','.join(STAGES))
    ap.add_argument('--k-profile', action='store_true', help='also the k profile (lowrank, D free, K_GRID)')
    ap.add_argument('--partition', default='ou_bcs_normal')
    ap.add_argument('--cpu-partition', default='ou_bcs_normal,mit_normal')
    ap.add_argument('--gpus', default='h100:1', help='sbatch --gpus value for the fit tasks; "none" for CPU')
    ap.add_argument('--fit-cpus', type=int, default=4)
    ap.add_argument('--fit-mem', default='24G')
    ap.add_argument('--fit-time', default='1:30:00')
    ap.add_argument('--synth-time', default='3:00:00')
    ap.add_argument('--cpu-mem', default='16G')
    ap.add_argument('--cpu-time', default='0:30:00')
    ap.add_argument('--after', help='job id the dependent stages must wait for')
    ap.add_argument('--dry-run', action='store_true')
    args, fwd = ap.parse_known_args()
    stages = [s.strip() for s in args.stages.split(',') if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        ap.error(f'unknown stages {bad}')
    os.makedirs(LOG_DIR, exist_ok=True)
    gpu = [] if args.gpus.lower() == 'none' else [f'--gpus={args.gpus}']
    part = args.partition if gpu else args.cpu_partition
    common = ['--job-name=g5ht_npde', f'--output={LOG_DIR}/%x_%A_%a.out', f'--error={LOG_DIR}/%x_%A_%a.err']
    export = f'REPO_DIR={REPO_DIR}'
    deps = [args.after] if args.after else []
    w = args.worm

    def array(stage, lines, time, dep=None, gpu_=True):
        man = _manifest(stage, lines)
        cmd = ['sbatch', f'--array=0-{len(lines) - 1}', f'--partition={part if gpu_ else args.cpu_partition}', f'--cpus-per-task={args.fit_cpus}',
               f'--mem={args.fit_mem if gpu_ else args.cpu_mem}', f'--time={time}', *(gpu if gpu_ else []), *common,
               f'--export=ALL,STAGE={stage},MANIFEST={man},{export}']
        if dep and dep != 'DRYRUN':
            cmd.append(f'--dependency=afterok:{dep}')
        return _sbatch(cmd + [SUBMIT_SCRIPT] + fwd, args.dry_run)

    lines = []
    if 'ladder' in stages:
        lines += [f'{w} {npde.PRIMARY_SIGNAL} {m} free none {args.seed}' for m in LADDER]
    if 'profile' in stages:
        lines += [f'{w} {npde.PRIMARY_SIGNAL} lowrank {d:g} none {args.seed}' for d in npde.D_GRID]
    if 'kprofile' in stages or args.k_profile:
        lines += [f'{w} {npde.PRIMARY_SIGNAL} lowrank free {k:g} {args.seed}' for k in npde.K_GRID]
    if 'null' in stages:
        lines += [f'{w} {s} {m} free none {args.seed}' for s in npde.NULL_SIGNALS for m in ('lowrank', 'source0')]
    if 'secondary' in stages:
        lines += [f'{w} dRR0 {m} free none {args.seed}' for m in ('lowrank', 'source0')]
    if 'fit' in stages:
        lines += [f'{w} {s} {m} {d} none {args.seed}' for s in (args.signal or [npde.PRIMARY_SIGNAL]) for m in (args.model or ['lowrank'])
                  for d in (args.D_fixed or ['free'])]
    if lines:
        print(f'{len(lines)} fit tasks:')
        for i, l in enumerate(lines):
            print(f'  [{i}] {l}')
        deps.append(array('fit', lines, args.fit_time))
    if 'spectral' in stages:
        deps.append(array('spectral', [f'{w} {s}' for s in (npde.PRIMARY_SIGNAL, 'dRR0', 'rfp', 'gfp', 'noise', 'shuffle')], args.cpu_time, gpu_=False))
    if 'synth' in stages:
        deps.append(array('synth', [f'{w} {c}' for c in npde.SYNTH_CASES], args.synth_time))
    if 'pool' in stages:
        cmd = ['sbatch', f'--partition={args.cpu_partition}', '--cpus-per-task=2', f'--mem={args.cpu_mem}', f'--time={args.cpu_time}', *common,
               f'--export=ALL,STAGE=pool,{export}']
        d = ':'.join(x for x in deps if x and x != 'DRYRUN')
        if d:
            cmd.append(f'--dependency=afterok:{d}')
        _sbatch(cmd + [SUBMIT_SCRIPT, '--worm', w] + fwd, args.dry_run)
    print(f'logs: {LOG_DIR}/g5ht_npde_<jobid>_<task>.out')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
