#!/usr/bin/env python
"""Submit run_space_info.py: a per-worm array (nested models, nulls, maps) and a pooled job that waits for it.

    uv run --no-sync python batch/launch_space_info_slurm.py                 # every fit worm, then pool
    uv run --no-sync python batch/launch_space_info_slurm.py --worm worm001   # one worm (no pool)
    uv run --no-sync python batch/launch_space_info_slurm.py --pool-only
    uv run --no-sync python batch/launch_space_info_slurm.py --dry-run
Extra arguments are forwarded (e.g. --n-shift 200, or --targets is_reverse2,is_forward2,is_pause2,rev_onset10 --tag states
for the persistent-state targets; use --no-pool with those).
"""
import argparse
import os
import re
import subprocess
import sys
from datetime import datetime

BATCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BATCH_DIR)
SUBMIT = os.path.join(BATCH_DIR, 'submit_space_info.sh')
MANIFEST_DIR = os.path.join(BATCH_DIR, 'manifests')
LOG_DIR = os.path.join(BATCH_DIR, 'logs')
sys.path.insert(0, os.path.join(REPO_DIR, 'notebooks'))
from norm_decode import ALL  # noqa: E402
from spatiotemporal import EXCLUDE_FIT  # noqa: E402


def _sbatch(cmd, dry):
    print('sbatch command:\n  ' + ' '.join(cmd))
    if dry:
        print('[dry-run] not submitted')
        return 'DRYRUN'
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    print(out.strip())
    return re.search(r'(\d+)', out).group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--worm', action='append')
    ap.add_argument('--pool-only', action='store_true')
    ap.add_argument('--no-pool', action='store_true')
    ap.add_argument('--partition', default='ou_bcs_normal,mit_normal')
    ap.add_argument('--worm-cpus', type=int, default=4)
    ap.add_argument('--worm-mem', default='8G')
    ap.add_argument('--worm-time', default='4:00:00')
    ap.add_argument('--pool-cpus', type=int, default=8)
    ap.add_argument('--pool-mem', default='16G')
    ap.add_argument('--pool-time', default='3:00:00')
    ap.add_argument('--dry-run', action='store_true')
    args, fwd = ap.parse_known_args()
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    common = [f'--partition={args.partition}', '--job-name=g5ht_spaceinfo', f'--output={LOG_DIR}/%x_%A_%a.out', f'--error={LOG_DIR}/%x_%A_%a.err']
    dep = None
    if not args.pool_only:
        names = args.worm or [n for n in ALL if n not in EXCLUDE_FIT]
        manifest = os.path.join(MANIFEST_DIR, f'spaceinfo_{datetime.now():%Y%m%d_%H%M%S_%f}.txt')
        with open(manifest, 'w') as f:
            f.write('\n'.join(names) + '\n')
        for i, n in enumerate(names):
            print(f'  [{i}] {n}  {ALL[n][1]}')
        dep = _sbatch(['sbatch', f'--array=0-{len(names) - 1}', f'--cpus-per-task={args.worm_cpus}', f'--mem={args.worm_mem}',
                       f'--time={args.worm_time}', *common, f'--export=ALL,STAGE=worm,MANIFEST={manifest},REPO_DIR={REPO_DIR}', SUBMIT] + fwd, args.dry_run)
        if args.worm or args.no_pool:
            return 0
    _sbatch(['sbatch', f'--cpus-per-task={args.pool_cpus}', f'--mem={args.pool_mem}', f'--time={args.pool_time}', *common,
             f'--export=ALL,STAGE=pool,REPO_DIR={REPO_DIR}'] + ([f'--dependency=afterok:{dep}'] if dep and dep != 'DRYRUN' else []) + [SUBMIT] + fwd, args.dry_run)
    print(f'logs: {LOG_DIR}/g5ht_spaceinfo_<jobid>_<task>.out')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
