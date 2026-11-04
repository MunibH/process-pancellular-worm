#!/usr/bin/env python
"""Submit run_flow.py: a (worm × signal) flow array, then per-worm events / movie arrays and a pool job that wait
for it.

Run from a login node in g5ht-analysis/ (the preprocess outputs and validation-cache projections must exist):

    uv run --no-sync python batch/launch_flow_slurm.py                          # worm001, worm002, worm004: flow -> events -> pool + movies
    uv run --no-sync python batch/launch_flow_slurm.py --worm worm003           # one (or more) worm(s)
    uv run --no-sync python batch/launch_flow_slurm.py --signal dRR0 --signal rfp   # a subset of the signals
    uv run --no-sync python batch/launch_flow_slurm.py --stages events,pool     # from the existing flow caches
    uv run --no-sync python batch/launch_flow_slurm.py --stages movie           # movies from the existing caches
    uv run --no-sync python batch/launch_flow_slurm.py --stages events,pool,movie --after 123456   # chain behind a running flow array
    uv run --no-sync python batch/launch_flow_slurm.py --sweep                  # also the lag × integration sweep
    uv run --no-sync python batch/launch_flow_slurm.py --stages bench            # flow-method bench on worm001: one task per
                                                                                #   estimator, then bench-pool and bench-movie
    uv run --no-sync python batch/launch_flow_slurm.py --stages bench-pool,bench-movie --worm worm001   # from the bench caches
    uv run --no-sync python batch/launch_flow_slurm.py --stages bench,bench-pool,bench-group --worm worm001 --worm worm002 --worm worm004 --bench-method stlk_bc
    uv run --no-sync python batch/launch_flow_slurm.py --dry-run

Extra arguments are forwarded to every stage (e.g. --n-shift 500).
"""
import argparse
import os
import re
import subprocess
import sys
from datetime import datetime

BATCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BATCH_DIR)
SUBMIT_SCRIPT = os.path.join(BATCH_DIR, 'submit_flow.sh')
MANIFEST_DIR = os.path.join(BATCH_DIR, 'manifests')
LOG_DIR = os.path.join(BATCH_DIR, 'logs')
sys.path.insert(0, os.path.join(REPO_DIR, 'notebooks'))
from norm_decode import ALL  # noqa: E402
from flow import DEFAULT_WORMS, SIGNALS  # noqa: E402
from flow_methods import METHODS, BENCH_WORM  # noqa: E402

STAGES = ('flow', 'events', 'sweep', 'pool', 'movie', 'bench', 'bench-pool', 'bench-movie', 'bench-group')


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
    p = os.path.join(MANIFEST_DIR, f'flow_{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt')
    with open(p, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--worm', action='append', help='worm name (repeatable); default: ' + ', '.join(DEFAULT_WORMS))
    ap.add_argument('--signal', action='append', help='signal (repeatable); default: all of ' + ', '.join(SIGNALS))
    ap.add_argument('--stages', default='flow,events,pool,movie', help='comma-separated subset of ' + ','.join(STAGES))
    ap.add_argument('--sweep', action='store_true', help='also submit the smoothing-scale sweep array')
    ap.add_argument('--partition', default='ou_bcs_normal,mit_normal')
    ap.add_argument('--flow-cpus', type=int, default=4)
    ap.add_argument('--flow-mem', default='10G')
    ap.add_argument('--flow-time', default='2:30:00')
    ap.add_argument('--events-cpus', type=int, default=2)
    ap.add_argument('--events-mem', default='16G')
    ap.add_argument('--events-time', default='2:00:00')
    ap.add_argument('--movie-cpus', type=int, default=2)
    ap.add_argument('--movie-mem', default='10G')
    ap.add_argument('--movie-time', default='2:30:00')
    ap.add_argument('--pool-cpus', type=int, default=4)
    ap.add_argument('--pool-mem', default='16G')
    ap.add_argument('--pool-time', default='1:00:00')
    ap.add_argument('--after', help='job id of an already submitted flow array the events / pool / movie stages must wait for')
    ap.add_argument('--bench-method', action='append', help='bench: estimator keys (repeatable); default: all of ' + ', '.join(METHODS))
    ap.add_argument('--bench-cpus', type=int, default=4)
    ap.add_argument('--bench-mem', default='24G')
    ap.add_argument('--bench-time', default='2:30:00')
    ap.add_argument('--dry-run', action='store_true')
    args, fwd = ap.parse_known_args()
    stages = [s.strip() for s in args.stages.split(',') if s.strip()]
    if args.sweep:
        stages.append('sweep')
    bad = [s for s in stages if s not in STAGES]
    if bad:
        ap.error(f'unknown stages {bad}')
    bench_only = all(s.startswith('bench') for s in stages)
    names = args.worm or ([BENCH_WORM] if bench_only else list(DEFAULT_WORMS))
    unknown = [n for n in names if n not in ALL]
    if unknown:
        ap.error(f'unknown worms {unknown}; choose from {list(ALL)}')
    signals = args.signal or list(SIGNALS)
    os.makedirs(LOG_DIR, exist_ok=True)
    common = [f'--partition={args.partition}', '--job-name=g5ht_flow',
              f'--output={LOG_DIR}/%x_%A_%a.out', f'--error={LOG_DIR}/%x_%A_%a.err']
    export = f'REPO_DIR={REPO_DIR}'
    dep_flow, dep_events = args.after, None
    for i, n in enumerate(names):
        print(f'  [{i}] {n}  {ALL[n][1]}')

    def array(stage, lines, cpus, mem, time, dep):
        man = _manifest(stage, lines)
        cmd = ['sbatch', f'--array=0-{len(lines) - 1}', f'--cpus-per-task={cpus}', f'--mem={mem}', f'--time={time}', *common,
               f'--export=ALL,STAGE={stage},MANIFEST={man},{export}']
        if dep and dep != 'DRYRUN':
            cmd.append(f'--dependency=afterok:{dep}')
        return _sbatch(cmd + [SUBMIT_SCRIPT] + fwd, args.dry_run)

    if 'flow' in stages:
        dep_flow = array('flow', [f'{n} {s}' for n in names for s in signals], args.flow_cpus, args.flow_mem, args.flow_time, None)
    if 'sweep' in stages:
        array('sweep', names, args.flow_cpus, args.flow_mem, args.flow_time, None)
    if 'events' in stages:
        dep_events = array('events', names, args.events_cpus, args.events_mem, args.events_time, dep_flow)
    if 'pool' in stages:
        cmd = ['sbatch', f'--cpus-per-task={args.pool_cpus}', f'--mem={args.pool_mem}', f'--time={args.pool_time}', *common,
               f'--export=ALL,STAGE=pool,{export}']
        d = dep_events or dep_flow
        if d and d != 'DRYRUN':
            cmd.append(f'--dependency=afterok:{d}')
        _sbatch(cmd + [SUBMIT_SCRIPT] + fwd, args.dry_run)
    if 'movie' in stages:
        array('movie', names, args.movie_cpus, args.movie_mem, args.movie_time, dep_events or dep_flow)
    dep_bench = None
    if 'bench' in stages:
        bnames = args.worm or [BENCH_WORM]
        methods = args.bench_method or list(METHODS)
        bad = [m for m in methods if m not in METHODS]
        if bad:
            ap.error(f'unknown bench methods {bad}; choose from {list(METHODS)}')
        dep_bench = array('bench', [f'{n} {m}' for n in bnames for m in methods], args.bench_cpus, args.bench_mem, args.bench_time,
                          dep_events or dep_flow)
    if 'bench-pool' in stages:
        dep_bench = array('bench-pool', args.worm or [BENCH_WORM], args.pool_cpus, args.pool_mem, args.pool_time, dep_bench or args.after)
    if 'bench-movie' in stages:
        array('bench-movie', args.worm or [BENCH_WORM], args.movie_cpus, args.movie_mem, args.movie_time, dep_bench or args.after)
    if 'bench-group' in stages:
        cmd = ['sbatch', f'--cpus-per-task={args.pool_cpus}', f'--mem={args.pool_mem}', f'--time={args.pool_time}', *common,
               f'--export=ALL,STAGE=bench-group,{export}']
        d = dep_bench or args.after
        if d and d != 'DRYRUN':
            cmd.append(f'--dependency=afterok:{d}')
        _sbatch(cmd + [SUBMIT_SCRIPT] + fwd + (['--worms', *(args.worm or list(DEFAULT_WORMS))]), args.dry_run)
    print(f'logs: {LOG_DIR}/g5ht_flow_<jobid>_<task>.out')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
