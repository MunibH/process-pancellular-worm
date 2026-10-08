#!/usr/bin/env python
"""Submit g5ht_preproc runs (run_preprocess.py) as a Slurm array: one task per dataset.

Run from a login node in g5ht-analysis/ (the login node only parses + submits):

    # every dataset under '# PREPROCESS' in datasets.txt (extract + signal)
    uv run --no-sync python batch/launch_preprocess_slurm.py

    # one dataset
    uv run --no-sync python batch/launch_preprocess_slurm.py --nd2 /orcd/data/.../worm001.nd2

    # only re-run stage B (after labelling encounters / editing params.json): small + fast
    uv run --no-sync python batch/launch_preprocess_slurm.py --stages signal

    # forward run_preprocess.py options (anything the launcher doesn't know)
    uv run --no-sync python batch/launch_preprocess_slurm.py --nd2 worm.nd2 --set correction=regress --save-params

    # preview the manifest + sbatch command without submitting
    uv run --no-sync python batch/launch_preprocess_slurm.py --dry-run

Resources default by stage: extract+signal 64G / 2:00:00, signal only 24G / 1:00:00
(uint16 movie ~19 GB for 1200x39x200x500 + per-thread working sets). Override with --mem/--time.
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime

BATCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BATCH_DIR)
SUBMIT_SCRIPT = os.path.join(BATCH_DIR, 'submit_preprocess.sh')
MANIFEST_DIR = os.path.join(BATCH_DIR, 'manifests')
LOG_DIR = os.path.join(BATCH_DIR, 'logs')

REPO_ROOT = os.path.dirname(REPO_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from g5ht_common.datasets import parse_datasets as parse_section  # noqa: E402
from g5ht_common.paths import DATASETS_TXT  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nd2', action='append', help='dataset nd2 path (repeatable); overrides --section')
    parser.add_argument('--datasets', default=str(DATASETS_TXT), help='datasets.txt path')
    parser.add_argument('--section', default='PREPROCESS', help='datasets.txt section (default PREPROCESS)')
    parser.add_argument('--stages', default='extract,signal', help="'extract,signal' (default) or 'signal'")
    parser.add_argument('--max-concurrent', type=int, default=0, help='throttle running array tasks (0 = no limit)')
    parser.add_argument('--partition', default='ou_bcs_normal,mit_normal')
    parser.add_argument('--time', default=None, help='walltime per task (default by stage)')
    parser.add_argument('--cpus', type=int, default=8)
    parser.add_argument('--mem', default=None, help='memory per task (default by stage)')
    parser.add_argument('--account', default=None)
    parser.add_argument('--qos', default=None)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--after', default=None, help='Slurm job id(s) to wait for (afterok; colon-separated)')
    args, pipeline_args = parser.parse_known_args()

    datasets = [os.path.abspath(p) for p in args.nd2] if args.nd2 else parse_section(args.datasets, args.section)
    if not datasets:
        print(f"No datasets (section '{args.section}' in {args.datasets})")
        return 1
    extract = 'extract' in args.stages
    mem = args.mem or ('64G' if extract else '24G')
    walltime = args.time or ('2:00:00' if extract else '1:00:00')   # generous: shared FS can be slow

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    tag = 'nd2' if args.nd2 else args.section
    manifest = os.path.join(MANIFEST_DIR, f'{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt')
    with open(manifest, 'w') as f:
        f.write('\n'.join(datasets) + '\n')

    n = len(datasets)
    array = f'0-{n - 1}' + (f'%{args.max_concurrent}' if args.max_concurrent > 0 else '')
    print(f'{n} dataset(s), stages={args.stages}, mem={mem}, time={walltime}')
    for i, d in enumerate(datasets):
        print(f'  [{i}] {d}')
    print(f'manifest: {manifest}')

    cmd = ['sbatch', f'--array={array}', f'--partition={args.partition}', f'--time={walltime}',
           f'--cpus-per-task={args.cpus}', f'--mem={mem}',
           f'--job-name=g5ht_pre_{"AB" if extract else "B"}',
           f'--output={LOG_DIR}/%x_%A_%a.out', f'--error={LOG_DIR}/%x_%A_%a.err',
           f'--export=ALL,MANIFEST={manifest},REPO_DIR={REPO_DIR}']
    if args.account:
        cmd.append(f'--account={args.account}')
    if args.qos:
        cmd.append(f'--qos={args.qos}')
    if args.after:
        cmd.append(f'--dependency=afterok:{args.after}')
    cmd += [SUBMIT_SCRIPT, '--stages', args.stages] + pipeline_args
    print('\nsbatch command:\n  ' + ' '.join(cmd))
    if args.dry_run:
        print('\n[dry-run] manifest written; job NOT submitted.')
        return 0
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        print("ERROR: 'sbatch' not found (run on a Slurm node).", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:
        print(f'ERROR: sbatch failed with exit code {e.returncode}.', file=sys.stderr)
        return e.returncode
    print(f'logs: {LOG_DIR}/g5ht_pre_*_<jobid>_<task>.out')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
