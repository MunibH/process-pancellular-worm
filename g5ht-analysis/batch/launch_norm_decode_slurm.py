#!/usr/bin/env python
"""Submit run_norm_decode.py: a cache array (one task per worm) and a fit job that waits for it.

Run from a login node in g5ht-analysis/:

    uv run --no-sync python batch/launch_norm_decode_slurm.py                  # cache every worm, then fit
    uv run --no-sync python batch/launch_norm_decode_slurm.py --worm worm001   # cache one worm only (no fit)
    uv run --no-sync python batch/launch_norm_decode_slurm.py --fit-only       # refit from the existing cache
    uv run --no-sync python batch/launch_norm_decode_slurm.py --couple-only    # only the scale_metrics readouts
    uv run --no-sync python batch/launch_norm_decode_slurm.py --dry-run

Extra arguments are forwarded to the fit stage (e.g. --n-shift 500 --n-boot 200).
"""
import argparse
import os
import re
import subprocess
import sys
from datetime import datetime

BATCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BATCH_DIR)
SUBMIT_SCRIPT = os.path.join(BATCH_DIR, 'submit_norm_decode.sh')
MANIFEST_DIR = os.path.join(BATCH_DIR, 'manifests')
LOG_DIR = os.path.join(BATCH_DIR, 'logs')
sys.path.insert(0, os.path.join(REPO_DIR, 'notebooks'))
from norm_decode import ALL  # noqa: E402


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
    ap.add_argument('--worm', action='append', help='worm name (repeatable); cache only these, no fit')
    ap.add_argument('--fit-only', action='store_true')
    ap.add_argument('--couple-only', action='store_true', help='only --stage couple, from the existing cache')
    ap.add_argument('--partition', default='ou_bcs_normal,mit_normal')
    ap.add_argument('--cache-mem', default='4G')
    ap.add_argument('--fit-cpus', type=int, default=8)
    ap.add_argument('--fit-mem', default='16G')
    ap.add_argument('--fit-time', default='2:00:00')
    ap.add_argument('--dry-run', action='store_true')
    args, fwd = ap.parse_known_args()
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    common = [f'--partition={args.partition}', '--job-name=g5ht_normdec',
              f'--output={LOG_DIR}/%x_%A_%a.out', f'--error={LOG_DIR}/%x_%A_%a.err']
    dep = None
    if not (args.fit_only or args.couple_only):
        names = args.worm or list(ALL)
        manifest = os.path.join(MANIFEST_DIR, f'norm_decode_{datetime.now():%Y%m%d_%H%M%S_%f}.txt')
        with open(manifest, 'w') as f:
            f.write('\n'.join(names) + '\n')
        for i, n in enumerate(names):
            print(f'  [{i}] {n}  {ALL[n][1]}  {ALL[n][0]}')
        dep = _sbatch(['sbatch', f'--array=0-{len(names) - 1}', '--cpus-per-task=4', f'--mem={args.cache_mem}',
                       '--time=1:00:00', *common, f'--export=ALL,STAGE=cache,MANIFEST={manifest},REPO_DIR={REPO_DIR}',
                       SUBMIT_SCRIPT], args.dry_run)
        if args.worm:
            return 0
    _sbatch(['sbatch', f'--cpus-per-task={args.fit_cpus}', f'--mem={args.fit_mem}', f'--time={args.fit_time}', *common,
             f'--export=ALL,STAGE={"couple" if args.couple_only else "fit"},REPO_DIR={REPO_DIR}'] +
            ([f'--dependency=afterok:{dep}'] if dep and dep != 'DRYRUN' else []) + [SUBMIT_SCRIPT] + fwd, args.dry_run)
    print(f'logs: {LOG_DIR}/g5ht_normdec_<jobid>_<task>.out')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
