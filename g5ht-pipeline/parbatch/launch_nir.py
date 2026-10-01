#!/usr/bin/env python
"""Orchestrator / launcher for the NIR behaviour Slurm array pipeline.

What it does:
  1. Parses datasets.txt for the '# NIR' section (or a custom --section),
     keeping only paths that exist (same rule as the other launchers).
  2. Writes a timestamped manifest (one nd2 path per line) into parbatch/manifests/.
  3. Submits parbatch/submit_nir.sh as a Slurm ARRAY job with one task per
     dataset (--array=0-(N-1)), wiring everything up via --export.

The NIR pipeline (nir.nir_pipeline.analyze_dataset) runs, per dataset:
  sync -> segmentation -> spline/skeleton -> orientation -> locomotion ->
  posture, then saves the full result bundle ('rez') to <exp_dir>/nir/nir_rez.h5.

Run from the g5ht-pipeline directory on a Slurm login node:

    cd ~/code/g5ht/g5ht-pipeline

    # All datasets in the '# NIR' section (segmentation on a GPU):
    uv run --no-sync python parbatch/launch_nir.py --time 3:00:00 --gpus h100:1
    uv run --no-sync python parbatch/launch_nir.py --time 1:00:00 --gpus h100:1 --force

    # CPU-only (segmentation falls back to CPU, slower but no GPU queue wait):
    uv run --no-sync python parbatch/launch_nir.py --time 5:00:00 --gpus none

    # Force re-processing of everything:
    uv run --no-sync python parbatch/launch_nir.py --force

    # Quick smoke test — only the first 500 frames per dataset:
    uv run --no-sync python parbatch/launch_nir.py --max-frames 500 --time 0:30:00

    # At most 8 tasks running at once:
    uv run --no-sync python parbatch/launch_nir.py --max-concurrent 8

    # Preview: write the manifest and print the sbatch command, but don't submit:
    uv run --no-sync python parbatch/launch_nir.py --dry-run

    # Use a different section heading in datasets.txt:
    uv run --no-sync python parbatch/launch_nir.py --section MY_NIR_SECTION

Alternative gpus you can request:
    h100:1, h100:2, a100:1, a100:2, v100:1, v100:2  (or 'none' for CPU-only)
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.dirname(PARBATCH_DIR)
SUBMIT_SCRIPT = os.path.join(PARBATCH_DIR, "submit_nir.sh")
MANIFEST_DIR = os.path.join(PARBATCH_DIR, "manifests")
LOG_DIR = os.path.join(PARBATCH_DIR, "logs")

# Shared, stdlib-only helpers (datasets.txt parsing, canonical repo paths).
REPO_ROOT = os.path.dirname(PIPELINE_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from g5ht_common.datasets import parse_datasets as parse_section  # noqa: E402
from g5ht_common.paths import DATASETS_TXT  # noqa: E402


def main():
    """Parse args, write the dataset manifest and submit the NIR Slurm array.

    Returns:
        int: process exit code (0 on success or dry run).
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--datasets", default=str(DATASETS_TXT),
                        help="Path to datasets.txt (default: pipeline datasets.txt).")
    parser.add_argument("--section", default="NIR",
                        help="Section heading in datasets.txt (default: NIR).")
    parser.add_argument("--force", action="store_true",
                        help="Re-process datasets even if outputs already exist.")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Process only the first N NIR frames per dataset (default: all).")
    parser.add_argument("--max-concurrent", type=int, default=0,
                        help="Throttle simultaneously running array tasks (0 = no limit).")
    # ---- Slurm resource knobs ----
    parser.add_argument("--partition", default="ou_bcs_normal",
                        help="Slurm partition (default: ou_bcs_normal).")
    parser.add_argument("--time", default="3:00:00",
                        help="Walltime per task in HH:MM:SS (default: 3:00:00).")
    parser.add_argument("--cpus", type=int, default=16, help="CPUs per task.")
    parser.add_argument("--mem", default="64G", help="Memory per task.")
    parser.add_argument("--gpus", default="h100:1",
                        help="Slurm --gpus spec per task; 'none' to request no GPU "
                             "(segmentation then runs on CPU). Default: h100:1.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write the manifest and print the sbatch command without submitting.")
    args = parser.parse_args()

    section = args.section
    datasets = parse_section(args.datasets, section)

    if not datasets:
        print(f"No existing datasets found under section '{section}' in {args.datasets}")
        return 1

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = os.path.join(MANIFEST_DIR, f"nir_{section}_{ts}.txt")
    with open(manifest, "w") as f:
        f.write("\n".join(datasets) + "\n")

    n = len(datasets)
    array = f"0-{n - 1}"
    if args.max_concurrent and args.max_concurrent > 0:
        array += f"%{args.max_concurrent}"

    print(f"Section '{section}': {n} dataset(s)")
    for i, d in enumerate(datasets):
        print(f"  [{i}] {d}")
    print(f"\nManifest: {manifest}")

    exports = [
        f"MANIFEST={manifest}",
        f"PIPELINE_DIR={PIPELINE_DIR}",
        f"FORCE={1 if args.force else 0}",
        f"MAX_FRAMES={args.max_frames if args.max_frames is not None else ''}",
    ]

    cmd = [
        "sbatch",
        "--job-name=g5ht_nir",
        f"--array={array}",
        f"--partition={args.partition}",
        f"--time={args.time}",
        f"--cpus-per-task={args.cpus}",
        f"--mem={args.mem}",
        f"--output={LOG_DIR}/%x_%A_%a.out",
        f"--error={LOG_DIR}/%x_%A_%a.err",
    ]
    if args.gpus and args.gpus.lower() != "none":
        cmd.append(f"--gpus={args.gpus}")
    cmd.append("--export=ALL," + ",".join(exports))
    cmd.append(SUBMIT_SCRIPT)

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