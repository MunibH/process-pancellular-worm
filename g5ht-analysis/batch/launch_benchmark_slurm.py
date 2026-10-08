#!/usr/bin/env python
"""Submit the correction-mode benchmark (g5ht_preproc.benchmark) as one Slurm job.

    uv run --no-sync python batch/launch_benchmark_slurm.py --out benchmarks/motion_20261006 \
        --control /orcd/data/.../gfprfp_worm003.nd2 --sensor /orcd/data/.../worm001.nd2

Rebuilds stale extract caches inside the job (needs ~32 GB per extract), then runs every
correction mode x patch-flag setting through stage B on each dataset. Defaults: 8 CPUs, 64G, 3 h.
"""
import argparse
import os
import subprocess
from datetime import datetime

BATCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BATCH_DIR)
SUBMIT_SCRIPT = os.path.join(BATCH_DIR, 'submit_benchmark.sh')
LOG_DIR = os.path.join(BATCH_DIR, 'logs')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None, help='output dir (default benchmarks/motion_<date>)')
    ap.add_argument('--control', nargs='*', default=[])
    ap.add_argument('--sensor', nargs='*', default=[])
    ap.add_argument('--partition', default='ou_bcs_normal,mit_normal')
    ap.add_argument('--time', default='3:00:00')
    ap.add_argument('--cpus', type=int, default=8)
    ap.add_argument('--mem', default='64G')
    ap.add_argument('--dry-run', action='store_true')
    a, extra = ap.parse_known_args()      # unknown args (e.g. --modes ... --patch 1) go to g5ht_preproc.benchmark
    out = a.out or os.path.join(REPO_DIR, 'benchmarks', f'motion_{datetime.now():%Y%m%d_%H%M}')
    os.makedirs(LOG_DIR, exist_ok=True)
    args = ['--out', os.path.abspath(out)]
    if a.control:
        args += ['--control'] + [os.path.abspath(c) for c in a.control]
    if a.sensor:
        args += ['--sensor'] + [os.path.abspath(s) for s in a.sensor]
    args += extra
    cmd = ['sbatch', f'--partition={a.partition}', f'--time={a.time}', f'--cpus-per-task={a.cpus}', f'--mem={a.mem}',
           '--job-name=g5ht_bench', f'--output={LOG_DIR}/%x_%j.out', f'--error={LOG_DIR}/%x_%j.err',
           f'--export=ALL,REPO_DIR={REPO_DIR}', SUBMIT_SCRIPT] + args
    print('sbatch command:\n  ' + ' '.join(cmd))
    if a.dry_run:
        return 0
    subprocess.run(cmd, check=True)
    print(f'logs: {LOG_DIR}/g5ht_bench_<jobid>.out ; results: {out}/benchmark.csv')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
