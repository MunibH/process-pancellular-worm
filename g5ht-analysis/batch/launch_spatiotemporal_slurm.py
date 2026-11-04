#!/usr/bin/env python
"""Submit run_spatiotemporal.py: a per-worm array (features + per-bin encoding) and a decode job that waits for it.

Run from a login node in g5ht-analysis/ (the norm_decode per-worm caches must exist):

    uv run --no-sync python batch/launch_spatiotemporal_slurm.py                    # every worm, then decode
    uv run --no-sync python batch/launch_spatiotemporal_slurm.py --worm worm001      # one worm only (no decode)
    uv run --no-sync python batch/launch_spatiotemporal_slurm.py --features-only     # array without the encoding
    uv run --no-sync python batch/launch_spatiotemporal_slurm.py --decode-only       # decode from the existing caches
    uv run --no-sync python batch/launch_spatiotemporal_slurm.py --level          # K_fluc-vs-level: encode_level array, then decode_level
    uv run --no-sync python batch/launch_spatiotemporal_slurm.py --dry-run

Extra arguments are forwarded to every stage (e.g. --n-shift 500 --n-perm 1000).
"""
import argparse
import os
import re
import subprocess
import sys
from datetime import datetime

BATCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BATCH_DIR)
SUBMIT_SCRIPT = os.path.join(BATCH_DIR, 'submit_spatiotemporal.sh')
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
    ap.add_argument('--worm', action='append', help='worm name (repeatable); only these, no decode')
    ap.add_argument('--features-only', action='store_true', help='skip the per-bin encoding in the array')
    ap.add_argument('--decode-only', action='store_true')
    ap.add_argument('--level', action='store_true', help='the K_fluc-vs-level comparison instead (encode_level array + decode_level)')
    ap.add_argument('--partition', default='ou_bcs_normal,mit_normal')
    ap.add_argument('--worm-cpus', type=int, default=4)
    ap.add_argument('--worm-mem', default='6G')
    ap.add_argument('--worm-time', default='2:00:00')
    ap.add_argument('--decode-cpus', type=int, default=8)
    ap.add_argument('--decode-mem', default='16G')
    ap.add_argument('--decode-time', default='2:00:00')
    ap.add_argument('--dry-run', action='store_true')
    args, fwd = ap.parse_known_args()
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    common = [f'--partition={args.partition}', '--job-name=g5ht_spatiotemporal',
              f'--output={LOG_DIR}/%x_%A_%a.out', f'--error={LOG_DIR}/%x_%A_%a.err']
    dep = None
    if not args.decode_only:
        names = args.worm or list(ALL)
        manifest = os.path.join(MANIFEST_DIR, f'spatiotemporal_{datetime.now():%Y%m%d_%H%M%S_%f}.txt')
        with open(manifest, 'w') as f:
            f.write('\n'.join(names) + '\n')
        for i, n in enumerate(names):
            print(f'  [{i}] {n}  {ALL[n][1]}')
        stage = 'encode_level' if args.level else ('features' if args.features_only else 'worm')
        dep = _sbatch(['sbatch', f'--array=0-{len(names) - 1}', f'--cpus-per-task={args.worm_cpus}', f'--mem={args.worm_mem}',
                       f'--time={args.worm_time}', *common,
                       f'--export=ALL,STAGE={stage},MANIFEST={manifest},REPO_DIR={REPO_DIR}', SUBMIT_SCRIPT] + fwd, args.dry_run)
        if args.worm:
            return 0
    _sbatch(['sbatch', f'--cpus-per-task={args.decode_cpus}', f'--mem={args.decode_mem}', f'--time={args.decode_time}', *common,
             f'--export=ALL,STAGE={"decode_level" if args.level else "decode"},REPO_DIR={REPO_DIR}'] +
            ([f'--dependency=afterok:{dep}'] if dep and dep != 'DRYRUN' else []) + [SUBMIT_SCRIPT] + fwd, args.dry_run)
    print(f'logs: {LOG_DIR}/g5ht_spatiotemporal_<jobid>_<task>.out')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
