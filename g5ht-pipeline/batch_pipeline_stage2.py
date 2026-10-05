#!/usr/bin/env python
"""Batch pipeline stage 2: orient + warp + register for all STAGE2 datasets.

Requires stage 1 to be completed (spline.json, dilated.tif, bleach_corrected/ must exist)
and orient_nose.csv to be created (via the interactive nose annotator in the pipeline.ipynb or annotate_nose.ipynb).

When batch processing using this script, the reference/fixed frame will be automatically selected based on the following criteria:
- Straightness (how straight the worm is)
- Sharpness (how sharp the image is)
- RFP representativeness (how well the frame represents the temporal mean RFP)
- Temporal bias (preference for frames near the middle of the recording)
Might have to adjust the weights in pipeline.ipynb if the selected frame is not ideal, or just hand pick a frame and run reg.py through pipeline.ipynb


Usage:
    uv run python batch_pipeline_stage2.py                        # process all unprocessed datasets
    uv run python batch_pipeline_stage2.py --force                # re-process even if outputs exist
    uv run python batch_pipeline_stage2.py --steps 8 9 10 11         # run only specific steps
    uv run python batch_pipeline_stage2.py --steps 10 --force     # force run a single step
    uv run python batch_pipeline_stage2.py --dry-run              # list datasets without processing
    uv run python batch_pipeline_stage2.py | tee "processing_logs/stage2_$(date +'%Y%m%d_%H%M%S').log"
    
Running with tmux:

tmux (Terminal Multiplexer) creates a persistent session on the server. 
You can "detach" from it, go home, and "re-attach" later to see the exact same screen.
Start a session:
    tmux new -s pipeline
Run your code:
    uv run python batch_pipeline_stage2.py
Detach: Press Ctrl+B, then let go and press D. 
You can now safely close your terminal or turn off your computer.
Re-attach later:
    tmux attach -t pipeline
Once done running:
    Press Ctrl+B, then let go and press D to detach again.
    To kill the session:
        tmux kill-session -t pipeline
    
    
Hardware requirements:
- CPU: 8 cores (or more)
- RAM: 32 GB (or more)
- no GPU is required/used

Software requirements:
- Python 3.10 (or higher)
- All dependencies listed in requirements.txt (install via pip install -r requirements.txt)

    
"""

import argparse
import importlib
import os
import sys
import traceback
import pandas as pd
from tqdm import tqdm

import utils

import orient       # 8
import warp         # 9
import select_fixed # 10
import reg          # 11


DATASETS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets.txt')

# stage 1 outputs that must exist before stage 2 can run
STAGE1_REQUIRED = {
    'spline.json': 'Step 7 (spline)',
    'dilated.tif': 'Step 7 (spline)',
    'bleach_corrected': 'Step 3 (bleach correction)',
}

# reference frame auto-selection weights (straightness, sharpness, zncc, z_coverage, temporal)
DEFAULT_WEIGHTS = {
    "straightness": 0.35,
    "sharpness": 0.2,
    "zncc": 0.35,
    "z_coverage": 0.0,
    "temporal": 0.1,
}

ZOOM = 1 # zoom factor for z-axis during registration


def check_stage1(pth):
    """Return list of missing stage 1 outputs."""
    missing = []
    for name, step in STAGE1_REQUIRED.items():
        full = os.path.join(pth, name)
        if not os.path.exists(full):
            missing.append(f'{name} ({step})')
    return missing


def _list_tif_indices(directory):
    """Return the set of 4-digit indices (as ints) for *.tif files in `directory`."""
    if not os.path.isdir(directory):
        return set()
    indices = set()
    for name in os.listdir(directory):
        if not name.endswith('.tif'):
            continue
        stem = os.path.splitext(name)[0]
        if len(stem) >= 4 and stem[:4].isdigit():
            indices.add(int(stem[:4]))
    return indices


def is_already_processed(pth):
    """Check if stage 2 is already complete (warped/ and registered_elastix/ populated).

    In the registered_elastix directory, there should be roughly the same number of .tifs as in
    the bleach_corrected directory. However, this isn't a precise equality, because some frames
    cannot be registered, so we skip those frames. Thus the check is only approximate.

    Returns (warp_complete, registration_complete).
    """
    PERCENT_COMPLETE = 0.95
    bleach_dir = os.path.join(pth, 'bleach_corrected')
    warp_dir = os.path.join(pth, 'warped')
    registered_dir = os.path.join(pth, 'registered_elastix')

    if not os.path.isdir(bleach_dir):
        return False, False

    nBleachCorrected = len(_list_tif_indices(bleach_dir)) or len(os.listdir(bleach_dir))
    nWarped = len(_list_tif_indices(warp_dir))
    nRegistered = len(_list_tif_indices(registered_dir))

    warp_complete = nBleachCorrected > 0 and nWarped >= (PERCENT_COMPLETE * nBleachCorrected)
    registration_complete = nBleachCorrected > 0 and nRegistered >= (PERCENT_COMPLETE * nBleachCorrected)
    return warp_complete, registration_complete
    


def process_dataset(nd2_path, steps, force=False):
    """Run stage 2 (orient + warp) on a single dataset.

    Returns True if processing succeeded or was skipped (already done),
    False if skipped due to missing prerequisites.
    """
    print(f"\n{'='*80}")
    print(f"Processing: {nd2_path}")
    print(f"{'='*80}\n")

    if not os.path.exists(nd2_path):
        print(f"  SKIP — nd2 file not found: {nd2_path}")
        return False

    INPUT_ND2 = os.path.basename(nd2_path)
    pth = os.path.splitext(nd2_path)[0]
    STACK_LENGTH = 41 if 'immo' not in INPUT_ND2 else 122

    warp_complete, registration_complete = is_already_processed(pth)

    if not force and warp_complete and registration_complete:
        print(f"  SKIP — already processed (warp complete: {warp_complete}, registration complete: {registration_complete}): {nd2_path}")
        return True

    # verify stage 1 completion
    missing = check_stage1(pth)
    if missing:
        print(f"  SKIP — stage 1 incomplete. Missing outputs:")
        for m in missing:
            print(f"    - {m}")
        return False

    # verify orient_nose.csv exists
    orient_csv = os.path.join(pth, 'orient_nose.csv')
    if not os.path.exists(orient_csv):
        print(f"  SKIP — orient_nose.csv not found at {orient_csv}")
        print(f"         Run the nose annotator in pipeline.ipynb first.")
        return False

    num_frames, _, _, _ = utils.get_range_from_nd2(nd2_path, stack_length=STACK_LENGTH)

    # ---- Step 8: Orient ----
    if 8 in steps: # runs regardless of force
        print("\n--- Step 8: Orient ---")
        importlib.reload(orient)
        spline_pth = os.path.join(pth, 'spline.json')
        orient_csv = os.path.join(pth, 'orient_nose.csv')
        orient_df = pd.read_csv(orient_csv)
        # frame 0 row gives the primary nose position
        nose_row = orient_df[orient_df['frame'] == 0].iloc[0]
        nose_y = int(nose_row['nose_y'])
        nose_x = int(nose_row['nose_x'])

        # remaining rows are constraint frames
        constraint_rows = orient_df[orient_df['frame'] != 0].sort_values('frame')

        write_checks = True # if True, will perform quality checks and generate visualizations

        sys.argv = ["", spline_pth, str(nose_y), str(nose_x), write_checks]
        if len(constraint_rows) > 0:
            print('Adding constraint frames to orient.py command-line arguments...')
            for _, row in constraint_rows.iterrows():
                sys.argv.extend([str(int(row['frame'])), str(int(row['nose_y'])), str(int(row['nose_x']))])
        orient.main()

    # ---- Step 9: Warp ----
    if 9 in steps and (not warp_complete or force):
        print("\n--- Step 9: Warp ---")
        importlib.reload(warp)
        warp_dir = os.path.join(pth, 'warped')
        mask_dir = os.path.join(pth, 'masks')
        existing_warped = set() if force else _list_tif_indices(warp_dir)
        existing_masks = set() if force else _list_tif_indices(mask_dir)
        existing = existing_warped & existing_masks
        skipped_warp = 0
        for i in tqdm(range(num_frames), desc='Warping'):
            if not force and i in existing:
                skipped_warp += 1
                continue
            sys.argv = ["", pth, i]
            warp.main()
        if skipped_warp:
            print(f"  Skipped {skipped_warp} already-warped frame(s).")
            
    # ---- Step 10: Select fixed frame ----
    if 10 in steps:
        print("\n--- Step 10: Select fixed frame ---")
        importlib.reload(select_fixed)

        pinned = select_fixed.read_pinned_frame(pth)
        existing = select_fixed.existing_fixed_frame(pth)

        if pinned is not None:
            # A manual fixed_frame.txt always wins (honored even without --force).
            print(f"  Using pinned fixed frame from fixed_frame.txt: {pinned}")
            select_fixed.set_fixed_frame(pth, pinned)
        elif existing is not None and not force:
            # Don't clobber a previously-chosen fixed frame on a plain re-run.
            print(f"  Keeping existing fixed frame {existing} (use --force to reselect).")
        else:
            candidates_df = select_fixed.main(pth, weights=DEFAULT_WEIGHTS)
            # Registration-based rerank of the top candidates, falling back to top score.
            fixed_frame = select_fixed.choose_fixed_frame(pth, candidates_df, rerank=True)
            select_fixed.set_fixed_frame(pth, fixed_frame)

    # ---- Step 11: Register ----
    # run registration if 11 in steps and registration is not already complete (or if force is True)
    print("\n--- Step 11: Register ---")
    print('Registration complete: ', registration_complete)
    print('Force: ', force)
    if 11 in steps and (not registration_complete or force):
        # 11, register
        importlib.reload(reg)
        start_index = 0
        end_index = num_frames
        print(f'num_frames: {num_frames}')

        registered_dir = os.path.join(pth, 'registered_elastix')
        existing_registered = set() if force else _list_tif_indices(registered_dir)
        skipped_reg = 0

        todo = [i for i in range(start_index, end_index) if force or i not in existing_registered]
        skipped_reg = (end_index - start_index) - len(todo)
        # Several volumes in parallel, each with a few threads ($G5HT_REG_THREADS, default 4): much
        # higher throughput than one volume at a time on all cores. For a whole STAGE2 section,
        # parbatch/launch_register.py spreads the volumes over a Slurm array instead.
        failed = reg.register_many(pth, todo, ZOOM)
        if failed:
            print(f"  {len(failed)} volume(s) failed to register: {failed[:20]}{' ...' if len(failed) > 20 else ''}")

        if skipped_reg:
            print(f"  Skipped {skipped_reg} already-registered frame(s).")
        print(f"\nCompleted: {nd2_path}")

    print(f"\nFinished stage2: {nd2_path}")
    return True

def main():
    """CLI: run stage 2 (steps 8-11) serially for every dataset in ``# STAGE2`` of datasets.txt.

    For Slurm array execution use ``parbatch/launch.py --stage 2`` instead.
    """
    parser = argparse.ArgumentParser(description='Batch pipeline stage 2: orient + warp + register.')
    parser.add_argument('--force', action='store_true',
                        help='Re-process datasets even if outputs already exist.')
    parser.add_argument('--steps', nargs='+', type=int, default=[8, 9, 10, 11],
                        help='Steps to run (8=orient, 9=warp, 10=select fixed frame, 11=register). Default: all.')
    parser.add_argument('--dry-run', action='store_true',
                        help='List datasets and readiness without processing.')
    parser.add_argument('--datasets', default=DATASETS_PATH,
                        help='Path to datasets.txt file.')
    args = parser.parse_args()

    steps = set(args.steps)
    nd2_paths = utils.parse_datasets(args.datasets, section='STAGE2')

    if not nd2_paths:
        print("No STAGE2 datasets found in datasets.txt")
        return

    print(f"Found {len(nd2_paths)} STAGE2 dataset(s):\n")
    for p in nd2_paths:
        pth = os.path.splitext(p)[0]
        status_parts = []
        if not os.path.exists(p):
            status_parts.append("NOT FOUND")
        else:
            missing = check_stage1(pth)
            if missing:
                status_parts.append("STAGE1 INCOMPLETE")
            if not os.path.exists(os.path.join(pth, 'orient_nose.csv')):
                status_parts.append("NO NOSE CSV")
            warp_complete, registration_complete = is_already_processed(pth)
            if warp_complete and registration_complete:
                status_parts.append("ALREADY DONE")
            if not status_parts:
                status_parts.append("READY")
        status = ", ".join(status_parts)
        print(f"  [{status}] {p}")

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

    print(f"\n{'='*80}")
    print("BATCH STAGE 2 SUMMARY")
    print(f"{'='*80}")
    print(f"  Succeeded: {len(succeeded)}")
    print(f"  Skipped:   {len(skipped)}")
    print(f"  Failed:    {len(failed)}")
    if failed:
        print("\nFailed datasets:")
        for p in failed:
            print(f"  {p}")
    if skipped:
        print("\nSkipped datasets:")
        for p in skipped:
            print(f"  {p}")


if __name__ == '__main__':
    main()
