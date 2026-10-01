#!/usr/bin/env python
"""Orchestrator / launcher for the g5ht Slurm array pipeline.

What it does:
  1. Parses datasets.txt for the requested section (STAGE1 / STAGE2 / custom),
     keeping only paths that exist (same rule as utils.parse_datasets).
  2. Writes a timestamped manifest (one nd2 path per line) into parbatch/manifests/.
  3. Submits parbatch/submit_pipeline.sh as a Slurm ARRAY job with one task per
     dataset (--array=0-(N-1)), wiring everything up via --export.

Run this from a Slurm login node at the g5ht-pipeline directory:

    cd ~/code/g5ht/g5ht-pipeline
    
    # for stage 1, want ~4 hours with a gpu, added --frozen to avoid reloading the virtualenv on each array task:
    # uv run --frozen python parbatch/launch.py --stage 1 --time 4:00:00 --gpus=h100:1
    # ./.venv/bin/python parbatch/launch.py --stage 1 --time 4:00:00 --gpus=h100:1
    uv run --no-sync python parbatch/launch.py --stage 1 --time 4:00:00 --gpus=h100:1
    # generally, it's faster without gpu since it takes a while to get compute time with a gpu, and the segmentation step is only a small fraction of the total runtime. So for stage 1, you can also run without a gpu:
    uv run --no-sync python parbatch/launch.py --stage 1 --time 5:00:00 --gpus=None
    uv run --no-sync python parbatch/launch.py --stage 1 --time 5:00:00 --gpus=None --steps 3 4 5 6 7 --force
    
    # for stage 2, want ~12 hours, no gpu, added --frozen to avoid reloading the virtualenv on each array task:
    # uv run --no-sync python parbatch/launch.py --stage 2 --time 20:00:00
    # ./.venv/bin/python parbatch/launch.py --stage 2 --time 20:00:00
    uv run --no-sync python parbatch/launch.py --stage 2 --time 20:00:00
    uv run --no-sync python parbatch/launch.py --stage 2 --time 20:00:00 --force
    uv run --no-sync python parbatch/launch.py --stage 2 --steps 11 --time 20:00:00 --force
    

    # Stage 1 — all STAGE1 datasets in datasets.txt:
    uv run python parbatch/launch.py --stage 1

    # Stage 2 — force re-processing, at most 8 datasets running at once:
    uv run python parbatch/launch.py --stage 2 --force --max-concurrent 8

    # Only run specific steps:
    uv run python parbatch/launch.py --stage 1 --steps 6 7

    # Use a different section heading in datasets.txt:
    uv run python parbatch/launch.py --stage 2 --section REGISTERED

    # Preview: write the manifest and print the sbatch command, but don't submit:
    uv run python parbatch/launch.py --stage 1 --dry-run

    # Stage 1 without a GPU (e.g. skipping the segmentation step):
    uv run python parbatch/launch.py --stage 1 --steps 1 2 3 4 5 --gpus none
    
    # force re-processing:
    uv run python parbatch/launch.py --stage 1 --force
    

    

Defaults:
  * partition: ou_bcs_normal (3h walltime, BCS production)
  * stage 1  : --gpus=h100:1   (segmentation needs a GPU)
  * stage 2  : --gpus=none     (CPU-only; orient + warp + register)

Alternative gpus that you can request:
    * h100:1 (1 H100 GPU)
    * h100:2 (2 H100 GPUs)
    * a100:1 (1 A100 GPU)
    * a100:2 (2 A100 GPUs)
    * v100:1 (1 V100 GPU)
    * v100:2 (2 V100 GPUs)

"""

import argparse
import os
import subprocess
import sys
from datetime import datetime

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.dirname(PARBATCH_DIR)
SUBMIT_SCRIPT = os.path.join(PARBATCH_DIR, "submit_pipeline.sh")
MANIFEST_DIR = os.path.join(PARBATCH_DIR, "manifests")
LOG_DIR = os.path.join(PARBATCH_DIR, "logs")

# Shared, stdlib-only helpers (datasets.txt parsing, canonical repo paths).
REPO_ROOT = os.path.dirname(PIPELINE_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from g5ht_common.datasets import parse_datasets as parse_section  # noqa: E402
from g5ht_common.paths import DATASETS_TXT  # noqa: E402


def main():
    """Parse args, write the dataset manifest and submit the stage 1/2 Slurm array.

    Returns:
        int: process exit code (0 on success or dry run).
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True,
                        help="Pipeline stage to run.")
    parser.add_argument("--datasets", default=str(DATASETS_TXT),
                        help="Path to datasets.txt (default: pipeline datasets.txt).")
    parser.add_argument("--section",
                        help="Section heading in datasets.txt (default: STAGE<stage>).")
    parser.add_argument("--steps", nargs="+", type=int,
                        help="Subset of steps to run (default: all steps for the stage).")
    parser.add_argument("--force", action="store_true",
                        help="Re-process datasets even if outputs already exist.")
    parser.add_argument("--max-concurrent", type=int, default=0,
                        help="Throttle simultaneously running array tasks (0 = no limit).")
    # ---- Slurm resource knobs (override the #SBATCH defaults in submit_pipeline.sh) ----
    parser.add_argument("--partition", default="ou_bcs_normal",
                        help="Slurm partition (default: ou_bcs_normal).")
    parser.add_argument("--time", default="3:00:00", help="Walltime per task (HH:MM:SS).")
    # --time sets the walltime per task (so per dataset in the array job)
    parser.add_argument("--cpus", type=int, default=32, help="CPUs per task.")
    parser.add_argument("--mem", default="32G", help="Memory per task.")
    parser.add_argument("--gpus", default=None,
                        help="Slurm --gpus spec per task; 'none' to request no GPU. "
                             "Default: 'h100:1' for stage 1, 'none' for stage 2.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write the manifest and print the sbatch command without submitting.")
    args = parser.parse_args()

    # Stage-aware GPU default: stage 1 (segmentation) needs a GPU; stage 2 does not.
    if args.gpus is None:
        args.gpus = "h100:1" if args.stage == 1 else "none"

    section = args.section or f"STAGE{args.stage}"
    datasets = parse_section(args.datasets, section)

    if not datasets:
        print(f"No existing datasets found under section '{section}' in {args.datasets}")
        return 1

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = os.path.join(MANIFEST_DIR, f"stage{args.stage}_{section}_{ts}.txt")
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

    # ':' separated steps avoids clashing with the comma-delimited --export list.
    steps_env = ":".join(str(s) for s in args.steps) if args.steps else ""
    exports = [
        f"STAGE={args.stage}",
        f"MANIFEST={manifest}",
        f"STEPS={steps_env}",
        f"FORCE={1 if args.force else 0}",
        f"PIPELINE_DIR={PIPELINE_DIR}",
    ]

    cmd = [
        "sbatch",
        f"--job-name=g5ht_s{args.stage}",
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
