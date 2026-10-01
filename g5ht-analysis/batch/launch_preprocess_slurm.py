#!/usr/bin/env python
"""Launcher for Slurm array preprocessing jobs (preprocess_steps / run_preprocess.py).

What it does:
  1. Parses datasets.txt for the requested section, keeping only paths that exist.
  2. Writes a timestamped manifest (one nd2 path per line) into batch/manifests/.
  3. Submits batch/submit_preprocess.sh as a Slurm ARRAY job with one task per
     dataset (--array=0-(N-1)), wiring everything up via --export.

Run this from a Slurm login node at the g5ht-analysis directory:

    cd ~/code/g5ht/g5ht-analysis

    # preprocess everything under '# PREPROCESS' in datasets.txt
    uv run --no-sync python batch/launch_preprocess_slurm.py

    # a different section, throttled to 8 concurrent tasks
    uv run --no-sync python batch/launch_preprocess_slurm.py --section RETRY --max-concurrent 8

    # forward extra run_preprocess.py args (anything after the launcher's own flags)
    uv run --no-sync python batch/launch_preprocess_slurm.py --reg-type registered_finetuned --no-figures

    # preview: write the manifest and print the sbatch command, but don't submit
    uv run --no-sync python batch/launch_preprocess_slurm.py --dry-run

Default Slurm params (see submit_preprocess.sh for the #SBATCH defaults these override):
    --partition: ou_bcs_normal (this pipeline is CPU-only, never requests a GPU)
    --time: 1:00:00 per dataset
    --cpus: 8
    --mem: 256G (observed peak on a 1200-frame/39-z/200x500 dataset was ~40GB after the
        step4 memory fixes; bump this for larger recordings)
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime

BATCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(BATCH_DIR)
SUBMIT_SCRIPT = os.path.join(BATCH_DIR, "submit_preprocess.sh")
MANIFEST_DIR = os.path.join(BATCH_DIR, "manifests")
LOG_DIR = os.path.join(BATCH_DIR, "logs")

# Shared, stdlib-only helpers (datasets.txt parsing, canonical repo paths).
REPO_ROOT = os.path.dirname(REPO_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from g5ht_common.datasets import parse_datasets as parse_section  # noqa: E402
from g5ht_common.paths import DATASETS_TXT  # noqa: E402


def main():
    """Parse launcher args, write the manifest and submit the preprocessing Slurm array.

    Unrecognised arguments are forwarded to ``run_preprocess.py``.

    Returns:
        int: process exit code (0 on success or dry run).
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Parse ONLY Slurm-related arguments here.
    # All other arguments are captured by parse_known_args() and forwarded to run_preprocess.py.
    parser.add_argument("--datasets", default=str(DATASETS_TXT),
                        help="Path to datasets.txt (default: g5ht-pipeline/datasets.txt).")
    parser.add_argument("--section", default="PREPROCESS",
                        help="Section heading in datasets.txt (default: PREPROCESS).")
    parser.add_argument("--max-concurrent", type=int, default=0,
                        help="Throttle simultaneously running array tasks (0 = no limit).")
    parser.add_argument("--partition", default="ou_bcs_normal",
                        help="Slurm partition (default: ou_bcs_normal).")
    parser.add_argument("--time", default="1:00:00", help="Walltime per task (HH:MM:SS).")
    parser.add_argument("--cpus", type=int, default=8, help="CPUs per task.")
    parser.add_argument("--mem", default="256G", help="Memory per task.")
    parser.add_argument("--account", default=None, help="Slurm account (optional).")
    parser.add_argument("--qos", default=None, help="Slurm QOS (optional).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write the manifest and print the sbatch command without submitting.")

    # args = Slurm config; pipeline_args = forwarded straight to run_preprocess.py
    args, pipeline_args = parser.parse_known_args()

    datasets = parse_section(args.datasets, args.section)
    if not datasets:
        print(f"No existing datasets found under section '{args.section}' in {args.datasets}")
        return 1

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = os.path.join(MANIFEST_DIR, f"{args.section}_{ts}.txt")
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
        f"REPO_DIR={REPO_DIR}",
    ]

    cmd = [
        "sbatch",
        "--job-name=g5ht_preprocess",
        f"--array={array}",
        f"--partition={args.partition}",
        f"--time={args.time}",
        f"--cpus-per-task={args.cpus}",
        f"--mem={args.mem}",
        f"--output={LOG_DIR}/%x_%A_%a.out",
        f"--error={LOG_DIR}/%x_%A_%a.err",
    ]
    if args.account:
        cmd.append(f"--account={args.account}")
    if args.qos:
        cmd.append(f"--qos={args.qos}")

    cmd.append("--export=ALL," + ",".join(exports))
    cmd.append(SUBMIT_SCRIPT)

    # Append the unparsed pipeline args directly to the shell script invocation
    cmd.extend(pipeline_args)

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
