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

    # post reformat for stage2:
    uv run --no-sync python parbatch/launch.py --stage 2 --steps 8 9 10 --time 20:00:00 --force
    uv run --no-sync python parbatch/launch_register.py --reg-preset auto
    uv run --no-sync python wholsitic...
    downstream, use --reg-type registered_finetuned (if wholistic was used)

    # stage 2 with a benchmarked elastix preset for step 11 (register); see
    # registration/README.md. 'auto' = each dataset's benchmark selection (falls back to baseline):
    uv run --no-sync python parbatch/launch.py --stage 2 --reg-preset auto --time 20:00:00
    uv run --no-sync python parbatch/launch.py --stage 2 --steps 11 --force --reg-preset 'ncc_g6_be3>ncc_g6_be10'
    # list presets, fallback chains and each STAGE2 dataset's benchmark selection / WHOLISTIC verdict:
    uv run --no-sync python parbatch/launch.py --stage 2 --list-reg-presets
    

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
from g5ht_common.imaging import VOXEL_SIZE_XYZ_UM  # noqa: E402

if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)
from registration.elastix_presets import validate_preset  # noqa: E402  (stdlib-only parse, no itk)


def _dataset_dir(nd2_path):
    return nd2_path[:-4] if nd2_path.endswith(".nd2") else nd2_path


def _selection(nd2_path, kind):
    """Human-readable benchmark selection of one dataset ('preset' or 'wholistic')."""
    import json

    sel = os.path.join(REPO_ROOT, "registration_evaluation_outputs", os.path.basename(_dataset_dir(nd2_path)),
                       f"selected_{kind}.json")
    fallback = "baseline" if kind == "preset" else "recommended"
    if not os.path.isfile(sel):
        return f"(no benchmark) -> {fallback}", None
    d = json.load(open(sel))
    vox = d.get("voxel_size_xyz_um")
    if vox is None or any(abs(a - b) > 1e-3 for a, b in zip(vox, VOXEL_SIZE_XYZ_UM)):
        return f"(stale: voxel size {vox}) -> {fallback}", d
    best = d.get("best_preset")
    if kind == "wholistic":
        el = os.path.join(os.path.dirname(sel), "selected_preset.json")
        elastix = json.load(open(el))["best_preset"] if os.path.isfile(el) else None
        if d.get("refines") is None or d["refines"] != elastix:
            return f"(stale: benchmarked on {d.get('refines')!r}, elastix selection {elastix!r}) -> re-run benchmark", d
    if kind == "wholistic" and best == "none":
        return f"none: skip WHOLISTIC ({d.get('reason', '')})", d
    ranking = {r["method"]: r for r in d.get("ranking", [])}
    if best in ranking and not ranking[best].get("eligible", True):
        return f"(nothing eligible) -> {fallback}", d
    return (best[3:] if str(best).startswith("fb:") else best), d


def list_reg_presets(datasets):
    """Print the elastix preset grammar, SWEEP, FALLBACK_CHAINS and per-dataset selections."""
    from registration.elastix_presets import FALLBACK_CHAINS, SWEEP

    print("""elastix presets (reg.py / --reg-preset), voxel size (x, y, z) = %s um:
  baseline            reg.register's recipe (MI, rigid/affine/3x B-spline 128-64-32 x 0.36 um), physical spacing
  baseline_unit       the original unit-spacing reg.register (legacy reference only)
  affine_only         rigid + affine (NCC)
  <m>_g<um>_be<w>     rigid -> affine -> one multi-level B-spline; m in ncc|mi|msd, final grid in um,
                      bending-energy weight w (e.g. ncc_g6_be3)
  ..._fast/_nonlin    fewer iterations / B-spline stage only
  ..._iso             estimate on z-upsampled (0.36 um isotropic) volumes, apply at original resolution
  ..._mask            stage 0 aligns the worm masks (signed-distance maps) first
  p1>p2>...           per-volume fallback chain (next preset if a result folds / does not improve)
  auto                the dataset's benchmark selection (below)""" % (VOXEL_SIZE_XYZ_UM,))
    print("\nbenchmark sweep (registration/elastix_presets.SWEEP):\n  " + " ".join(SWEEP))
    print("fallback chains (FALLBACK_CHAINS):\n  " + "\n  ".join(FALLBACK_CHAINS))
    print("\nper-dataset selections (registration_evaluation_outputs/<dataset>/):")
    for d in datasets:
        print(f"  {os.path.basename(_dataset_dir(d))}\n    elastix  : {_selection(d, 'preset')[0]}"
              f"\n    WHOLISTIC: {_selection(d, 'wholistic')[0]}")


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
    parser.add_argument("--reg-preset", default=None,
                        help="Stage 2 step 11 elastix preset, exported as G5HT_REG_PRESET: 'baseline' "
                             "(reg.register's recipe at the 0.36x0.36x1.08 um voxel size), a preset from "
                             "registration/elastix_presets.py (incl. _iso / _mask flavors), a fallback chain "
                             "'p1>p2', or 'auto' (the dataset's benchmark selection). Validated before "
                             "submitting. Default: $G5HT_REG_PRESET if set, else 'auto' ('baseline' for datasets "
                             "without a benchmark).")
    parser.add_argument("--list-reg-presets", action="store_true",
                        help="Print the preset grammar, the benchmark sweep, the fallback chains and each "
                             "dataset's benchmark selection + WHOLISTIC verdict, then exit.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write the manifest and print the sbatch command without submitting.")
    args = parser.parse_args()

    # Stage-aware GPU default: stage 1 (segmentation) needs a GPU; stage 2 does not.
    if args.gpus is None:
        args.gpus = "h100:1" if args.stage == 1 else "none"

    section = args.section or f"STAGE{args.stage}"
    datasets = parse_section(args.datasets, section)

    if args.list_reg_presets:
        list_reg_presets(datasets)
        return 0
    reg_preset = args.reg_preset or os.environ.get("G5HT_REG_PRESET")
    if reg_preset:
        try:
            validate_preset(reg_preset)
        except KeyError as e:
            print(f"ERROR: --reg-preset {reg_preset!r}: {e}. See --list-reg-presets.", file=sys.stderr)
            return 2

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
    if reg_preset:
        exports.append(f"G5HT_REG_PRESET={reg_preset}")
    if args.stage == 2:
        print(f"Registration (step 11) preset: {reg_preset or 'auto'}")
        if (reg_preset or "auto") == "auto":
            for d in datasets:
                elx, _ = _selection(d, "preset")
                print(f"  {os.path.basename(_dataset_dir(d))}: {elx}")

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
