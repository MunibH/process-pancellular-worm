#!/usr/bin/env python
"""launcher for g5ht validation. submits slurm array jobs.

  1. Parses datasets.txt for the VALIDATE_REGISTRATION section (or any custom
     section via --section), keeping only paths that exist on disk.
  2. Writes a timestamped manifest (one nd2 path per line) into parbatch/manifests/.
  3. Submits parbatch/submit_validation.sh as a Slurm ARRAY job — one task per
     dataset — wiring everything up via --export.

Run from the g5ht-pipeline directory on a Slurm login node:

    cd ~/code/g5ht/g5ht-pipeline

    # Validate all datasets in the VALIDATE_REGISTRATION section:
    uv run --no-sync python parbatch/launch_validation.py

    # Preview — write the manifest and print the sbatch command, but don't submit:
    uv run --no-sync python parbatch/launch_validation.py --dry-run

    # Use a custom section heading in datasets.txt:
    uv run --no-sync python parbatch/launch_validation.py --section MAKE_METADATA

    # Throttle to at most 4 jobs running simultaneously:
    uv run --no-sync python parbatch/launch_validation.py --max-concurrent 4

    # Override walltime:
    uv run --no-sync python parbatch/launch_validation.py --time 4:00:00

    # Only make the full-length registered_*.mp4 / registered_*_overlay.mp4 movies
    # (no metrics/figures; written to the same <dataset>/validation/ subfolders):
    uv run --no-sync python parbatch/launch_validation.py --movies-only

Defaults:
  * section   : VALIDATE_REGISTRATION
  * partition : ou_bcs_normal,mit_normal
  * time      : 2:00:00  (per dataset; 1:00:00 with --movies-only)
  * cpus      : 32       (parallel volume readers for the full-length registration pass)
  * mem       : 32G      (16G with --movies-only)
  * gpus      : none  (validation is CPU-only)
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.dirname(PARBATCH_DIR)
SUBMIT_SCRIPT = os.path.join(PARBATCH_DIR, 'submit_validation.sh')
MANIFEST_DIR = os.path.join(PARBATCH_DIR, 'manifests')
LOG_DIR = os.path.join(PARBATCH_DIR, 'logs')

# Shared, stdlib-only helpers (datasets.txt parsing, canonical repo paths).
REPO_ROOT = os.path.dirname(PIPELINE_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from g5ht_common.datasets import parse_datasets as parse_section  # noqa: E402
from g5ht_common.paths import DATASETS_TXT, NOISE_TIF  # noqa: E402


def main():
    """Parse args, write the dataset manifest and submit the validation Slurm array.

    Returns:
        int: process exit code (0 on success or dry run).
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--datasets', default=str(DATASETS_TXT),
                        help='Path to datasets.txt (default: pipeline datasets.txt).')
    parser.add_argument('--section', default='VALIDATE_REGISTRATION',
                        help='Section heading in datasets.txt to read (default: VALIDATE_REGISTRATION).')
    parser.add_argument('--max-concurrent', type=int, default=0,
                        help='Throttle simultaneously running array tasks (0 = no limit).')
    parser.add_argument('--partition', default='ou_bcs_normal,mit_normal',
                        help='Slurm partition (default: ou_bcs_normal,mit_normal).')
    parser.add_argument('--time', default=None,
                        help='Walltime per task in HH:MM:SS (default: 2:00:00; 1:00:00 with --movies-only).')
    parser.add_argument('--cpus', type=int, default=None,
                        help='CPUs per task = parallel volume readers (default: 32).')
    parser.add_argument('--mem', default=None,
                        help='Memory per task (default: 32G; 16G with --movies-only).')
    parser.add_argument('--movies-only', action='store_true',
                        help='Only write the full-length registered_*.mp4 and registered_*_overlay.mp4 movies.')
    parser.add_argument('--stack-length', type=int, default=41,
                        help='Number of z-slices per volume passed to the validator (default: 41).')
    parser.add_argument('--noise-path',
                        default=str(NOISE_TIF),
                        help='Path to the noise reference tif.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Write the manifest and print the sbatch command without submitting.')
    args = parser.parse_args()

    mode = 'movies' if args.movies_only else 'validation'
    args.time = args.time or ('1:00:00' if args.movies_only else '2:00:00')
    args.cpus = args.cpus or 32
    args.mem = args.mem or ('16G' if args.movies_only else '32G')

    section = args.section
    datasets = parse_section(args.datasets, section)

    if not datasets:
        print(f"No existing datasets found under section '{section}' in {args.datasets}")
        return 1

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    manifest = os.path.join(MANIFEST_DIR, f'{mode}_{section}_{ts}.txt')
    with open(manifest, 'w') as f:
        f.write('\n'.join(datasets) + '\n')

    n = len(datasets)
    array = f'0-{n - 1}'
    if args.max_concurrent and args.max_concurrent > 0:
        array += f'%{args.max_concurrent}'

    print(f"Mode: {mode}   Section '{section}': {n} dataset(s)")
    for i, d in enumerate(datasets):
        print(f'  [{i}] {d}')
    print(f'\nManifest: {manifest}')

    exports = [
        f'MANIFEST={manifest}',
        f'PIPELINE_DIR={PIPELINE_DIR}',
        f'STACK_LENGTH={args.stack_length}',
        f'NOISE_PATH={args.noise_path}',
        f'MOVIES_ONLY={int(args.movies_only)}',
    ]

    cmd = [
        'sbatch',
        '--job-name=' + ('g5ht_movies' if args.movies_only else 'g5ht_validate'),
        f'--array={array}',
        f'--partition={args.partition}',
        f'--time={args.time}',
        f'--cpus-per-task={args.cpus}',
        f'--mem={args.mem}',
        f'--output={LOG_DIR}/%x_%A_%a.out',
        f'--error={LOG_DIR}/%x_%A_%a.err',
        '--export=ALL,' + ','.join(exports),
        SUBMIT_SCRIPT,
    ]

    print('\nsbatch command:\n  ' + ' '.join(cmd))

    if args.dry_run:
        print('\n[dry-run] Manifest written; job NOT submitted.')
        return 0

    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        print("\nERROR: 'sbatch' not found. Run this on a Slurm login node.", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:
        print(f'\nERROR: sbatch failed with exit code {e.returncode}.', file=sys.stderr)
        return e.returncode

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
