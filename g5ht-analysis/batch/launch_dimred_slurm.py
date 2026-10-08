#!/usr/bin/env python
"""Submit g5ht_dimred runs (run_dimred.py) as a Slurm array: one task per dataset.

Run from a login node in g5ht-analysis/ (the login node only parses + submits):

    # one dataset
    uv run --no-sync python batch/launch_dimred_slurm.py --nd2 /orcd/data/.../worm001.nd2

    # every dataset under '# PREPROCESS' in datasets.txt
    uv run --no-sync python batch/launch_dimred_slurm.py

    # forward run_dimred.py options (anything the launcher doesn't know), e.g. a named variant
    uv run --no-sync python batch/launch_dimred_slurm.py --nd2 worm.nd2 --run onfood --set window=post

    # preview without submitting
    uv run --no-sync python batch/launch_dimred_slurm.py --dry-run

Defaults: 8 CPUs, 48G, 3:00:00 (scale sweep + 4 windows + residual: ~15-40 min; cold Lustre reads add minutes).
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime

BATCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BATCH_DIR)
SUBMIT_SCRIPT = os.path.join(BATCH_DIR, 'submit_dimred.sh')
MANIFEST_DIR = os.path.join(BATCH_DIR, 'manifests')
LOG_DIR = os.path.join(BATCH_DIR, 'logs')
REPO_ROOT = os.path.dirname(REPO_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from g5ht_common.datasets import parse_datasets as parse_section  # noqa: E402
from g5ht_common.paths import DATASETS_TXT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nd2', action='append', help='dataset nd2 path (repeatable); overrides --section')
    ap.add_argument('--datasets', default=str(DATASETS_TXT))
    ap.add_argument('--section', default='PREPROCESS')
    ap.add_argument('--max-concurrent', type=int, default=0)
    ap.add_argument('--partition', default='ou_bcs_normal,mit_normal')
    ap.add_argument('--time', default='3:00:00')
    ap.add_argument('--cpus', type=int, default=8)
    ap.add_argument('--mem', default='48G')
    ap.add_argument('--after', default=None, help='Slurm job id to wait for (afterok dependency)')
    ap.add_argument('--dry-run', action='store_true')
    args, fwd = ap.parse_known_args()
    datasets = [os.path.abspath(p) for p in args.nd2] if args.nd2 else parse_section(args.datasets, args.section)
    if not datasets:
        print('no datasets')
        return 1
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    manifest = os.path.join(MANIFEST_DIR, f'dimred_{"nd2" if args.nd2 else args.section}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt')
    with open(manifest, 'w') as f:
        f.write('\n'.join(datasets) + '\n')
    n = len(datasets)
    array = f'0-{n - 1}' + (f'%{args.max_concurrent}' if args.max_concurrent > 0 else '')
    for i, d in enumerate(datasets):
        print(f'  [{i}] {d}')
    cmd = ['sbatch', f'--array={array}', f'--partition={args.partition}', f'--time={args.time}',
           f'--cpus-per-task={args.cpus}', f'--mem={args.mem}', '--job-name=g5ht_dimred',
           f'--output={LOG_DIR}/%x_%A_%a.out', f'--error={LOG_DIR}/%x_%A_%a.err',
           f'--export=ALL,MANIFEST={manifest},REPO_DIR={REPO_DIR}'] + \
        ([f'--dependency=afterok:{args.after}'] if args.after else []) + [SUBMIT_SCRIPT] + fwd
    print('sbatch command:\n  ' + ' '.join(cmd))
    if args.dry_run:
        print('[dry-run] not submitted')
        return 0
    subprocess.run(cmd, check=True)
    print(f'logs: {LOG_DIR}/g5ht_dimred_<jobid>_<task>.out')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
