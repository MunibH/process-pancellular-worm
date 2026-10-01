#!/usr/bin/env python
"""Orchestrator / launcher for the TIFF→Zarr Slurm array job.

Reads datasets from the # MAKE_ZARR section of datasets.txt (or a custom
--section), writes a timestamped manifest, and submits submit_zarr.sh as a
Slurm array job — one task per dataset.

Run from the g5ht-pipeline directory on a Slurm login node:

    # all datasets in the MAKE_ZARR section, finetuned registration:
    uv run --no-sync python parbatch/launch_zarr.py

    # use elastix registration outputs instead:
    uv run --no-sync python parbatch/launch_zarr.py --reg-type registered_elastix

    # force overwrite of existing zarrs:
    uv run --no-sync python parbatch/launch_zarr.py --force

    # preview only (write manifest but do not submit):
    uv run --no-sync python parbatch/launch_zarr.py --dry-run

    # use a custom section heading in datasets.txt:
    uv run --no-sync python parbatch/launch_zarr.py --section MY_SECTION
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.dirname(PARBATCH_DIR)
SUBMIT_SCRIPT = os.path.join(PARBATCH_DIR, "submit_zarr.sh")
MANIFEST_DIR = os.path.join(PARBATCH_DIR, "manifests")
LOG_DIR = os.path.join(PARBATCH_DIR, "logs")

# Shared, stdlib-only helpers (datasets.txt parsing, canonical repo paths).
REPO_ROOT = os.path.dirname(PIPELINE_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from g5ht_common.datasets import parse_datasets as parse_section  # noqa: E402
from g5ht_common.paths import DATASETS_TXT  # noqa: E402


def main():
    """Parse args, write the dataset manifest and submit the TIFF->Zarr Slurm array.

    Returns:
        int: process exit code (0 on success or dry run).
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--datasets", default=str(DATASETS_TXT),
                        help="Path to datasets.txt (default: pipeline datasets.txt).")
    parser.add_argument("--section", default="MAKE_ZARR",
                        help="Section heading in datasets.txt (default: MAKE_ZARR).")
    parser.add_argument("--reg-type", default="registered_finetuned",
                        help="Registration type directory to convert (default: registered_finetuned).")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing Zarr stores.")
    parser.add_argument("--max-concurrent", type=int, default=0,
                        help="Max simultaneously running array tasks (0 = no limit).")
    # Slurm resource knobs
    parser.add_argument("--partition", default="ou_bcs_normal,mit_normal",
                        help="Slurm partition (default: ou_bcs_normal,mit_normal).")
    parser.add_argument("--time", default="00:30:00",
                        help="Walltime per task (default: 00:30:00).")
    parser.add_argument("--cpus", type=int, default=4,
                        help="CPUs per task (default: 4).")
    parser.add_argument("--mem", default="10G",
                        help="Memory per task (default: 10G).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write the manifest and print sbatch command without submitting.")
    args = parser.parse_args()

    datasets = parse_section(args.datasets, args.section)
    if not datasets:
        print(f"No existing datasets found under section '{args.section}' in {args.datasets}")
        return 1

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = os.path.join(MANIFEST_DIR, f"zarr_{args.section}_{ts}.txt")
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

    exports = [
        f"MANIFEST={manifest}",
        f"REG_TYPE={args.reg_type}",
        f"FORCE={1 if args.force else 0}",
        f"PIPELINE_DIR={PIPELINE_DIR}",
    ]

    cmd = [
        "sbatch",
        f"--job-name=g5ht_zarr",
        f"--array={array}",
        f"--partition={args.partition}",
        f"--time={args.time}",
        f"--cpus-per-task={args.cpus}",
        f"--mem={args.mem}",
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
        print("\nERROR: 'sbatch' not found. Run this on a Slurm login node.", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: sbatch failed with exit code {e.returncode}.", file=sys.stderr)
        return e.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
