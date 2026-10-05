#!/usr/bin/env python
"""Orchestrator / launcher for the WHOLISTIC Slurm array job.

What it does:
  1. Parses the #WHOLISTIC section of the g5ht datasets.txt, keeping only
     entries whose dataset directory exists (the nd2 path with '.nd2' stripped).
  2. Writes a timestamped manifest (one dataset directory per line) into
     parbatch/manifests/.
  3. Submits parbatch/submit_wholistic.sh as a Slurm ARRAY job with one GPU task
     per dataset (--array=0-(N-1)), wiring everything up via --export.

Run this from a Slurm login node at the wholistic_registration directory, after setting up the
GPU environment once with ``uv sync`` (see docs/gpu_setup.md):

    cd ~/code/g5ht/wholistic_registration

    # Fine-tune every #WHOLISTIC dataset with its own benchmark selection (--preset auto, the
    # default; 'recommended' for datasets never benchmarked). Datasets whose benchmark verdict is
    # "none" (WHOLISTIC adds nothing beyond blur) are skipped: use registered_elastix. Datasets whose
    # WHOLISTIC selection was benchmarked on a different elastix method than the benchmark's
    # elastix selection (stale benchmark) are skipped with an error: re-run the benchmark.
    uv run --no-sync python parbatch/launch_wholistic.py
    uv run --no-sync python parbatch/launch_wholistic.py --time 10:00:00 -- --overwrite

    # The fixed benchmarked settings for every dataset:
    uv run --no-sync python parbatch/launch_wholistic.py --preset recommended
    # moving mask carried through elastix's transform (needs registered_elastix_masks/ from reg.py):
    uv run --no-sync python parbatch/launch_wholistic.py --preset warped-mask
    uv run --no-sync python parbatch/launch_wholistic.py --preset legacy

    # At most 4 GPU tasks running at once:
    uv run python parbatch/launch_wholistic.py --max-concurrent 4

    # Use a different section heading in datasets.txt:
    uv run python parbatch/launch_wholistic.py --section REGISTERED

    # Forward extra args to wholistic_g5ht.py (everything after --):
    uv run python parbatch/launch_wholistic.py -- --limit 10 --dual-channel --overwrite

    # Preview only (write manifest + print sbatch command, do not submit):
    uv run python parbatch/launch_wholistic.py --dry-run
    
Each task requests one GPU; wholistic_g5ht.py exits with an error instead of silently running
on the CPU if CuPy cannot use it. To check the GPU stack from an interactive GPU job:

    srun -p ou_bcs_normal --gpus=1 --time=0:15:00 --pty bash
    nvidia-smi
    uv run --no-sync python -c "from wholistic_registration.utils import CUPY_AVAILABLE; print(CUPY_AVAILABLE)"
"""

import argparse
import glob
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


def auto_status(dataset):
    """``(status, reason)`` of ``--preset auto`` for a dataset: ``"none"`` (benchmark verdict: no
    WHOLISTIC), ``"stale"`` (WHOLISTIC benchmarked on another elastix method than the elastix
    selection) or ``(None, None)`` (run it). Mirrors ``wholistic_g5ht._auto_preset``."""
    import json

    from g5ht_common.imaging import VOXEL_SIZE_XYZ_UM

    sel = os.path.join(REPO_ROOT, "registration_evaluation_outputs", os.path.basename(dataset.rstrip("/")),
                       "selected_wholistic.json")
    if not os.path.isfile(sel):
        return None, None
    d = json.load(open(sel))
    vox = d.get("voxel_size_xyz_um")
    if vox is None or any(abs(a - b) > 1e-3 for a, b in zip(vox, VOXEL_SIZE_XYZ_UM)):
        return None, None
    el_sel = os.path.join(os.path.dirname(sel), "selected_preset.json")
    elastix = json.load(open(el_sel))["best_preset"] if os.path.isfile(el_sel) else None
    if d.get("refines") is None or d["refines"] != elastix:
        return "stale", (f"WHOLISTIC was benchmarked on elastix output {d.get('refines')!r} but the elastix "
                         f"selection is {elastix!r}; re-run g5ht-pipeline/registration/launch_benchmark.py")
    if d.get("best_preset") == "none":
        return "none", d.get("reason", "no variant improves on elastix")
    return None, None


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
    parser.add_argument("--preset", choices=["recommended", "warped-mask", "legacy", "auto"], default="auto",
                        help="wholistic_g5ht.py --preset (explicit flags after -- still override it).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write the manifest and print the sbatch command without submitting.")
    # Everything after `--` is forwarded verbatim to wholistic_g5ht.py.
    parser.add_argument("extra", nargs=argparse.REMAINDER,
                        help="Extra args forwarded to wholistic_g5ht.py (after --).")
    args = parser.parse_args()

    if not glob.glob(os.path.join(WHOLISTIC_DIR, ".venv", "lib", "python*", "site-packages", "cupy")):
        print(f"ERROR: {WHOLISTIC_DIR}/.venv has no CuPy, so every task would fail without a GPU "
              f"backend. Run once on a login node:\n    cd {WHOLISTIC_DIR} && uv sync", file=sys.stderr)
        if not args.dry_run:
            return 1

    datasets = parse_section(args.datasets, args.section)

    if not datasets:
        print(f"No existing dataset directories found under section "
              f"'{args.section}' in {args.datasets}")
        return 1

    if args.preset == "auto":
        keep = []
        for d in datasets:
            status, reason = auto_status(d)
            if status == "none":
                print(f"SKIP {os.path.basename(d)}: benchmark verdict is no WHOLISTIC ({reason}). "
                      "Use --reg-type registered_elastix downstream.")
            elif status == "stale":
                print(f"ERROR, SKIPPED {os.path.basename(d)}: stale benchmark: {reason}.", file=sys.stderr)
            else:
                keep.append(d)
        datasets = keep
        if not datasets:
            print("Nothing to submit: every dataset was skipped (verdict 'no WHOLISTIC' or a stale benchmark).")
            return 0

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
    extra_args = " ".join(["--preset", args.preset, *extra])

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
