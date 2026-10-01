#!/usr/bin/env python
"""Orchestrator / launcher for the WHOLISTIC Slurm array job.

What it does:
  1. Parses the #WHOLISTIC section of the g5ht datasets.txt, keeping only
     entries whose dataset directory exists (the nd2 path with '.nd2' stripped).
  2. Writes a timestamped manifest (one dataset directory per line) into
     parbatch/manifests/.
  3. Submits parbatch/submit_wholistic.sh as a Slurm ARRAY job with one GPU task
     per dataset (--array=0-(N-1)), wiring everything up via --export.

Run this from a Slurm login node at the wholistic_registration directory:

    cd ~/code/g5ht/wholistic_registration

    # Fine-tune every #WHOLISTIC dataset:
    # uv run python parbatch/launch_wholistic.py
    uv run --no-sync python parbatch/launch_wholistic.py
    uv run --no-sync python parbatch/launch_wholistic.py --time 10:00:00 -- --overwrite

    # At most 4 GPU tasks running at once:
    uv run python parbatch/launch_wholistic.py --max-concurrent 4

    # Use a different section heading in datasets.txt:
    uv run python parbatch/launch_wholistic.py --section REGISTERED

    # Forward extra args to wholistic_g5ht.py (everything after --):
    uv run python parbatch/launch_wholistic.py -- --limit 10 --dual-channel --overwrite

    # Preview only (write manifest + print sbatch command, do not submit):
    uv run python parbatch/launch_wholistic.py --dry-run
    
TODO:
# inside an interactive job or at the top of a run:
nvidia-smi                      # check "CUDA Version" (driver-reported) and driver >= 525
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run python -c "import cupy; cupy.zeros(3).sum(); print('cupy OK', cupy.cuda.runtime.runtimeGetVersion())"
If torch.cuda.is_available() returns True and CuPy runs without an nvrtc/driver error, you're fully set.
if your setup passes these checks, you can proceed with running the wholistic registration.
if your setup does not pass these checks, you need to resolve the CUDA / driver / CuPy issues before proceeding.
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
WHOLISTIC_DIR = os.path.dirname(PARBATCH_DIR)
SUBMIT_SCRIPT = os.path.join(PARBATCH_DIR, "submit_wholistic.sh")
MANIFEST_DIR = os.path.join(PARBATCH_DIR, "manifests")
LOG_DIR = os.path.join(PARBATCH_DIR, "logs")

# Shared, stdlib-only helpers (datasets.txt parsing, canonical repo paths).
REPO_ROOT = os.path.dirname(WHOLISTIC_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from g5ht_common.datasets import dataset_dir, read_section  # noqa: E402
from g5ht_common.paths import DATASETS_TXT  # noqa: E402


def parse_section(datasets_path, section):
    """Return existing dataset directories under '# <section>' in datasets.txt.

    Each nd2 path is converted to its dataset directory (the path with '.nd2'
    stripped), which is what wholistic_g5ht.py expects as --dataset.
    """
    return [
        dataset_dir(p)
        for p in read_section(datasets_path, section)
        if "nd2" in p and os.path.isdir(dataset_dir(p))
    ]


def main():
    """Parse args, write the dataset-directory manifest and submit the WHOLISTIC GPU Slurm array.

    Returns:
        int: process exit code (0 on success or dry run).
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--datasets", default=str(DATASETS_TXT),
                        help="Path to datasets.txt (default: g5ht-pipeline datasets.txt).")
    parser.add_argument("--section", default="WHOLISTIC",
                        help="Section heading in datasets.txt (default: WHOLISTIC).")
    parser.add_argument("--max-concurrent", type=int, default=0,
                        help="Throttle simultaneously running array tasks (0 = no limit).")
    # ---- Slurm resource knobs (override the #SBATCH defaults in submit_wholistic.sh) ----
    parser.add_argument("--partition", default="ou_bcs_normal",
                        help="Slurm partition (default: ou_bcs_normal).")
    parser.add_argument("--time", default="2:00:00", help="Walltime per task (HH:MM:SS).")
    parser.add_argument("--cpus", type=int, default=16, help="CPUs per task.")
    parser.add_argument("--mem", default="32G", help="Memory per task.")
    parser.add_argument("--gpus", default="h100:1",
                        help="Slurm --gpus spec per task (WHOLISTIC needs a GPU).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write the manifest and print the sbatch command without submitting.")
    # Everything after `--` is forwarded verbatim to wholistic_g5ht.py.
    parser.add_argument("extra", nargs=argparse.REMAINDER,
                        help="Extra args forwarded to wholistic_g5ht.py (after --).")
    args = parser.parse_args()

    datasets = parse_section(args.datasets, args.section)

    if not datasets:
        print(f"No existing dataset directories found under section "
              f"'{args.section}' in {args.datasets}")
        return 1

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = os.path.join(MANIFEST_DIR, f"wholistic_{args.section}_{ts}.txt")
    with open(manifest, "w") as f:
        f.write("\n".join(datasets) + "\n")

    n = len(datasets)
    array = f"0-{n - 1}"
    if args.max_concurrent and args.max_concurrent > 0:
        array += f"%{args.max_concurrent}"

    print(f"Section '{args.section}': {n} dataset(s)")
    for i, d in enumerate(datasets):
        print(f"  [{i}] {d}")
    print(f"\nManifest: {manifest}")

    # strip a leading '--' that argparse.REMAINDER keeps.
    extra = args.extra
    if extra and extra[0] == "--":
        extra = extra[1:]
    extra_args = " ".join(extra)

    exports = [
        f"MANIFEST={manifest}",
        f"WHOLISTIC_DIR={WHOLISTIC_DIR}",
        f"EXTRA_ARGS={extra_args}",
    ]

    cmd = [
        "sbatch",
        "--job-name=g5ht_wholistic",
        f"--array={array}",
        f"--partition={args.partition}",
        f"--time={args.time}",
        f"--cpus-per-task={args.cpus}",
        f"--mem={args.mem}",
        f"--gpus={args.gpus}",
        f"--output={LOG_DIR}/%x_%A_%a.out",
        f"--error={LOG_DIR}/%x_%A_%a.err",
        "--export=ALL," + ",".join(exports),
        SUBMIT_SCRIPT,
    ]

    print("\nsbatch command:\n  " + " ".join(cmd))

    if args.dry_run:
        print("\n[dry-run] Manifest written; job NOT submitted.")
        return 0

    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        print("\nERROR: 'sbatch' not found. Run this on a Slurm login node.",
              file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: sbatch failed with exit code {e.returncode}.", file=sys.stderr)
        return e.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
