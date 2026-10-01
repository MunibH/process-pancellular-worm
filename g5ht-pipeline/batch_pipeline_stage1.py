#!/usr/bin/env python
"""Batch pipeline script that processes all STAGE1 datasets from datasets.txt.

Only performs up until spline (step 7). If output of step 7 (spline.json) already exists, it will skip that dataset unless --force is used.

If running step 6 (segment) on a GPU, make sure to set CUDA_DEVICE to the correct GPU number (0-3) based on the flv-gpu reservation sheet.

Usage:
    uv run python batch_pipeline_stage1.py                        # process all unprocessed datasets
    uv run python batch_pipeline_stage1.py --force                # re-process even if outputs exist
    uv run python batch_pipeline_stage1.py --steps 1 2 3 4 5 6 7  # run only specific steps
    uv run python batch_pipeline_stage1.py --steps 7 --force      # force run a single step
    uv run python batch_pipeline_stage1.py --dry-run              # list datasets without processing
    uv run python batch_pipeline_stage1.py | tee "processing_logs/stage1_$(date +'%Y%m%d_%H%M%S').log"  # save output log with timestamp
    
Running with tmux:

tmux (Terminal Multiplexer) creates a persistent session on the server. 
You can "detach" from it, go home, and "re-attach" later to see the exact same screen.
Start a session:
    tmux new -s pipeline
Run your code:
    uv run python batch_pipeline_stage1.py
Detach: Press Ctrl+B, then let go and press D. 
You can now safely close your terminal or turn off your computer.
Re-attach later:
    tmux attach -t pipeline
Once done running:
    Press Ctrl+B, then let go and press D to detach again.
    To kill the session:
        tmux kill-session -t pipeline
        
After stage1 is done, run stage2 on the datasets that were just processed, which finds spline orientation:
    uv run python batch_pipeline_stage2.py


If you want to force re-processing of a specific step, use the --force flag along with --steps.
e.g.
    uv run python batch_pipeline_stage1.py --steps 1 --force
This will run shear correction for a dataset even if the spline output already exists.
        
Hardware requirements:
- CPU: 8 cores (or more)
- RAM: 32 GB (or more)
- GPU: Optional, but recommended for step 6 (segment). 
    If you have a GPU, make sure to set CUDA_DEVICE to the correct GPU number (0-3) 
    based on the flv-gpu reservation sheet. If you don't have a GPU, step 6 will run on
    CPU, but it will be slower.
        
Software requirements:
- Python 3.10 (or higher)
- Required Python packages: numpy, h5py, tifffile, torch, torchvision,
  scikit-image, opencv-python, matplotlib, pandas, tqdm, and any other dependencies
  specified in requirements.txt.
- use uv and pyproject.toml to replicate the environment on a new machine, or use conda to create a virtual environment with the required packages.
"""

import argparse
import importlib
import os
import sys
import traceback
from datetime import datetime

import utils

# pipeline modules
import shear_correct             # 1
import get_channel_alignment     # 2a
import median_channel_alignment  # 2b
import apply_channel_alignment   # 2c
import bleach_correct            # 3
import mip                       # 4
import drift_estimation          # 5
import segment_torch             # 6
import spline                    # 7

NOISE_PTH = str(utils.NOISE_TIF)
DATASETS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets.txt')

# this should be "cuda:CUDA_DEVICE", nvidia-smi provides differnet gpu numbers
# see flv-gpu reservation sheet; on flv-c2, 
# CUDA_DEVICE = 1 # one of 0, 1, 2, 3 (1 is general gpu on flv-c2)
# CUDA_DEVICE for the engaging server should just default to 0 since it has only one GPU
CUDA_DEVICE = 0


def _count_tifs(directory):
    """Return the number of *.tif files in `directory` (0 if missing)."""
    if not os.path.isdir(directory):
        return 0
    return sum(1 for n in os.listdir(directory) if n.endswith('.tif'))


# Fraction of expected per-frame outputs required to call a step "done".
# Some frames legitimately fail (e.g. registration), so we don't require 100%.
PERCENT_COMPLETE = 0.95


def _step_done(step, pth, num_frames):
    """Return True if `step`'s outputs already exist on disk.

    Mirrors the per-step output layout of the pipeline:
      1 -> shear_corrected/*.tif
      2 -> chan_align_params.csv + channel_aligned/*.tif
      3 -> bleach_corrected/*.tif
      4 -> mip_bleach_corrected.tif
      5 -> sharpness.csv + z_selection.csv
      6 -> label.tif
      7 -> spline.json + dilated.tif
    """
    threshold = int(PERCENT_COMPLETE * num_frames)
    if step == 1:
        return _count_tifs(os.path.join(pth, 'shear_corrected')) >= threshold
    if step == 2:
        return (os.path.exists(os.path.join(pth, 'chan_align_params.csv'))
                and _count_tifs(os.path.join(pth, 'channel_aligned')) >= threshold)
    if step == 3:
        return _count_tifs(os.path.join(pth, 'bleach_corrected')) >= threshold
    if step == 4:
        return os.path.exists(os.path.join(pth, 'mip_bleach_corrected.tif'))
    if step == 5:
        return (os.path.exists(os.path.join(pth, 'sharpness.csv'))
                and os.path.exists(os.path.join(pth, 'z_selection.csv')))
    if step == 6:
        return os.path.exists(os.path.join(pth, 'label.tif'))
    if step == 7:
        return (os.path.exists(os.path.join(pth, 'spline.json'))
                and os.path.exists(os.path.join(pth, 'dilated.tif')))
    return False


def is_already_processed(nd2_path):
    """Check if a dataset has already been fully processed (spline output exists)."""
    pth = os.path.splitext(nd2_path)[0]
    return os.path.exists(os.path.join(pth, 'spline.json'))


def process_dataset(nd2_path, steps, force=False):
    """Run stage 1 of the pipeline on a single nd2 file.

    Args:
        nd2_path: Path to the .nd2 file.
        steps: Set of step numbers to run (1-7).
        force: If True, run even if outputs already exist.
    """
    print(f"\n{'='*80}")
    print(f"Processing: {nd2_path}")
    print(f"{'='*80}\n")

    if not os.path.exists(nd2_path):
        print(f"Skipping (not found): {nd2_path}")
        return False

    INPUT_ND2_PTH = nd2_path
    INPUT_ND2 = os.path.basename(nd2_path)
    date_str = INPUT_ND2.split('_')[0].split('-')[1]

    OUT_DIR = utils.get_output_dir(INPUT_ND2_PTH)

    STACK_LENGTH = 41 # standard
    # STACK_LENGTH = 11 # gfp worms from 20240502

    # z-slice range depends on recording date
    date_obj = datetime.strptime(date_str, '%Y%m%d')
    if date_obj < datetime(2025, 12, 1):
        z2keep = (0, STACK_LENGTH - 2)
    else:
        z2keep = (2, STACK_LENGTH)

    # get noise stack and metadata from nd2
    noise_stack = utils.get_noise_stack(NOISE_PTH, STACK_LENGTH)
    num_frames, height, width, num_channels = utils.get_range_from_nd2(INPUT_ND2_PTH, stack_length=STACK_LENGTH)
    beads_alignment_file = utils.get_beads_alignment_file(INPUT_ND2_PTH)

    pth = os.path.splitext(INPUT_ND2_PTH)[0]

    # Decide which of the requested steps actually need to run.
    # A step is skipped when its outputs already exist on disk, unless --force was passed.
    steps_to_run = set()
    for s in sorted(steps):
        if not force and _step_done(s, pth, num_frames):
            print(f"  SKIP step {s} (outputs already exist; use --force to re-run)")
        else:
            steps_to_run.add(s)

    if not steps_to_run:
        print(f"All requested steps are already complete for {nd2_path}")
        return True

    steps = steps_to_run

    start_index = "0"
    end_index = str(num_frames - 1)
    # If running within a slurm job, use the allocated CPUs; otherwise fall back to
    # all available cores. SLURM_CPUS_PER_TASK is unset outside slurm, which would
    # otherwise put None into sys.argv and crash the per-step main() parsers.
    ncpu = os.environ.get("SLURM_CPUS_PER_TASK") or str(os.cpu_count() or 1)

    # ---- Step 1: Shear Correction ----
    if 1 in steps:
        print("\n--- Step 1: Shear Correction ---")
        importlib.reload(shear_correct)
        skip_shear_correction = False
        sys.argv = ["", INPUT_ND2_PTH, start_index, end_index, NOISE_PTH, STACK_LENGTH, ncpu,
                    num_frames, height, width, num_channels, z2keep, skip_shear_correction, force]
        shear_correct.main()

    # ---- Step 2a: Get Channel Alignment ----
    if 2 in steps:
        print("\n--- Step 2a: Get Channel Alignment ---")
        importlib.reload(get_channel_alignment)
        importlib.reload(median_channel_alignment)

        # get_channel_alignment.main() argv positions:
        #   [11]=every_other  [12]=align_with_beads  [13]=force
        every_other = False
        if beads_alignment_file is not None:
            align_with_beads = True
            every_other = False
            num_frames_beads, _, _, _ = utils.get_range_from_nd2(beads_alignment_file, stack_length=STACK_LENGTH)
            sys.argv = ["", beads_alignment_file, start_index, end_index, NOISE_PTH, STACK_LENGTH, ncpu,
                        num_frames_beads, height, width, num_channels, every_other, align_with_beads, int(force)]
        else:
            align_with_beads = False
            sys.argv = ["", INPUT_ND2_PTH, start_index, end_index, NOISE_PTH, STACK_LENGTH, ncpu,
                        num_frames, height, width, num_channels, every_other, align_with_beads, int(force)]

        get_channel_alignment.main()
        median_channel_alignment.main()

        # ---- Step 2b: Apply Channel Alignment ----
        print("\n--- Step 2b: Apply Channel Alignment ---")
        importlib.reload(apply_channel_alignment)

        # apply_channel_alignment.main() argv positions:
        #   [11]=force  [12]=align_with_beads  [13]=beads_alignment_file
        if beads_alignment_file is not None:
            align_with_beads = True
            num_frames_beads, _, _, _ = utils.get_range_from_nd2(beads_alignment_file, stack_length=STACK_LENGTH)
            sys.argv = ["", INPUT_ND2_PTH, start_index, end_index, NOISE_PTH, STACK_LENGTH, ncpu,
                        num_frames, height, width, num_channels, int(force), align_with_beads, beads_alignment_file]
        else:
            align_with_beads = False
            sys.argv = ["", INPUT_ND2_PTH, start_index, end_index, NOISE_PTH, STACK_LENGTH, ncpu,
                        num_frames, height, width, num_channels, int(force), align_with_beads]

        apply_channel_alignment.main()

    # ---- Step 3: Bleach Correction ----
    if 3 in steps:
        print("\n--- Step 3: Bleach Correction ---")
        importlib.reload(bleach_correct)

        PTH = os.path.splitext(INPUT_ND2_PTH)[0]
        REG_DIR = 'channel_aligned'
        
        channels = 1  # 0-gfp, 1-rfp
        # if filename contains 'gfprfp'
        if 'gfprfp' in os.path.basename(INPUT_ND2_PTH).lower():
            channels = [0, 1]  # both GFP and RFP channels
        method = 'block'
        mode = 'total'
        output_dir = os.path.join(PTH, 'bleach_corrected')

        bleach_correct.correct_bleaching(os.path.join(PTH, REG_DIR), output_dir=output_dir,
                                         channels=channels, method=method, fbc=0.04, intensity_mode=mode)

    # ---- Step 4: MIP ----
    if 4 in steps:
        print("\n--- Step 4: MIP ---")
        importlib.reload(mip)

        framerate = 8
        tif_dir = 'bleach_corrected'
        if 'isg5ht' in INPUT_ND2.lower():
            rmax = 850
            gmax = 150
        elif 'gfp' in INPUT_ND2.lower():
            rmax = 1000
            gmax = 400
        elif 'exg5ht' in INPUT_ND2.lower():
            rmax = 500
            gmax = 100
        else:
            rmax = 850
            gmax = 150
        mp4_quality = 10
        sys.argv = ["", INPUT_ND2_PTH, tif_dir, STACK_LENGTH, num_frames, framerate, rmax, gmax, mp4_quality]
        mip.main()

    # ---- Step 5: Drift Estimation ----
    if 5 in steps:
        print("\n--- Step 5: Drift Estimation ---")
        importlib.reload(drift_estimation)

        tif_dir = 'bleach_corrected'
        sys.argv = ["", INPUT_ND2_PTH, tif_dir, STACK_LENGTH, num_frames]
        drift_estimation.main()
        
    # ---- Step 6: Segment ----
    if 6 in steps:
        print("\n--- Step 6: Segment ---")
        importlib.reload(segment_torch)

        mip_tif = 'mip_bleach_corrected'
        MIP_PTH = os.path.join(os.path.splitext(INPUT_ND2_PTH)[0], f'{mip_tif}.tif')
        sys.argv = ["", MIP_PTH, CUDA_DEVICE]
        segment_torch.main()
        
    # ---- Step 7: Spline ----
    if 7 in steps:
        print("\n--- Step 7: Spline ---")
        importlib.reload(spline)

        label_tif = os.path.join(utils.get_output_dir(INPUT_ND2_PTH), 'label.tif')
        sys.argv = ["", label_tif]
        spline.main()

    print(f"\nFinished stage1: {nd2_path}")
    return True


def main():
    """CLI: run stage 1 (steps 1-7) serially for every dataset in ``# STAGE1`` of datasets.txt.

    For Slurm array execution use ``parbatch/launch.py --stage 1`` instead.
    """
    parser = argparse.ArgumentParser(description='Batch processing pipeline for g5ht datasets.')
    parser.add_argument('--force', action='store_true',
                        help='Re-process datasets even if outputs already exist.')
    parser.add_argument('--steps', nargs='+', type=int, default=[1, 2, 3, 4, 5, 6, 7],
                        help='Pipeline steps to run (1=shear, 2=channel_align, 3=bleach, 4=mip, 5=drift, 6=segment, 7=spline). Default: all.')
    parser.add_argument('--dry-run', action='store_true',
                        help='List datasets without processing.')
    parser.add_argument('--datasets', default=DATASETS_PATH,
                        help='Path to datasets.txt file.')
    args = parser.parse_args()

    steps = set(args.steps)
    nd2_paths = utils.parse_datasets(args.datasets, section='STAGE1')

    if not nd2_paths:
        print("No STAGE1 datasets found in datasets.txt")
        return

    print(f"Found {len(nd2_paths)} STAGE1 dataset(s):")
    for p in nd2_paths:
        status = ""
        if not os.path.exists(p):
            status = " [NOT FOUND]"
        elif is_already_processed(p):
            status = " [STAGE1 COMPLETE]"
        print(f"  {p}{status}")

    if args.dry_run:
        return

    print(f"\nRunning steps: {sorted(steps)}")
    print(f"Force re-processing: {args.force}\n")

    succeeded = []
    failed = []
    skipped = []

    for i, nd2_path in enumerate(nd2_paths):
        print(f"\n[{i+1}/{len(nd2_paths)}]")
        try:
            result = process_dataset(nd2_path, steps, force=args.force)
            if result:
                succeeded.append(nd2_path)
            else:
                skipped.append(nd2_path)
        except Exception as e:
            print(f"\nERROR processing {nd2_path}: {e}")
            traceback.print_exc()
            failed.append(nd2_path)
            continue

    # summary
    print(f"\n{'='*80}")
    print("BATCH SUMMARY")
    print(f"{'='*80}")
    print(f"  Succeeded: {len(succeeded)}")
    print(f"  Skipped:   {len(skipped)}")
    print(f"  Failed:    {len(failed)}")
    if failed:
        print("\nFailed datasets:")
        for p in failed:
            print(f"  {p}")


if __name__ == '__main__':
    main()
