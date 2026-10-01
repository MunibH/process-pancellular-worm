#!/usr/bin/env python
"""Run a SINGLE dataset through stage 1 or stage 2 of the g5ht pipeline.

This is the per-task entrypoint for the Slurm array job. Each array task
processes exactly one dataset (selected by its index into a manifest file).

Selecting the dataset:
    --manifest <file> --index <N>   read line N (0-based) from the manifest, or
    --nd2 <path>                     process one explicit .nd2 path

Examples (normally invoked by submit_pipeline.sh, not by hand):
    uv run python parbatch/run_stage.py --stage 1 --manifest m.txt --index 0
    uv run python parbatch/run_stage.py --stage 2 --nd2 /data/foo.nd2 --force
    uv run python parbatch/run_stage.py --stage 1 --nd2 /data/foo.nd2 --steps 1 2 3
    uv run --no-sync python -u parbatch/run_stage.py --stage 1 --nd2 /orcd/data/flavell/001/g5ht/DATA/20260714/date-20260714_strain-EXg5HT-NSMT_condition_starvedpatch_worm005.nd2 --force & watch -n1 'ps -o rss,vsz,cmd -p $(pgrep -f run_stage.py)'
"""

import argparse
import os
import sys

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.environ.get("PIPELINE_DIR") or os.path.dirname(PARBATCH_DIR)

# the original pipeline modules (utils, shear_correct, batch_pipeline_stage1, ...)
# live in PIPELINE_DIR; make them importable.
if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)


def resolve_nd2(args):
    """Return the single nd2 path this task should process."""
    if args.nd2:
        return args.nd2

    if args.manifest is None or args.index is None:
        raise SystemExit("Provide either --nd2, or both --manifest and --index.")

    with open(args.manifest) as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if args.index < 0 or args.index >= len(lines):
        raise SystemExit(
            f"--index {args.index} is out of range; manifest has {len(lines)} entries."
        )
    return lines[args.index]


def main():
    """Process one dataset through pipeline stage 1 or 2 (one Slurm array task)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True,
                        help="Pipeline stage to run for this dataset.")
    parser.add_argument("--manifest",
                        help="Path to a manifest file (one nd2 path per line).")
    parser.add_argument("--index", type=int,
                        help="0-based line index into the manifest (e.g. $SLURM_ARRAY_TASK_ID).")
    parser.add_argument("--nd2",
                        help="Explicit nd2 path (overrides --manifest/--index).")
    parser.add_argument("--steps", nargs="+", type=int,
                        help="Subset of pipeline steps to run (default: all steps for the stage).")
    parser.add_argument("--force", action="store_true",
                        help="Re-process even if outputs already exist.")
    args = parser.parse_args()

    nd2_path = resolve_nd2(args)

    # run from the pipeline directory so any relative paths / cwd assumptions in
    # the original modules behave exactly as in a manual run.
    os.chdir(PIPELINE_DIR)

    if args.stage == 1:
        import batch_pipeline_stage1 as batch
        default_steps = [1, 2, 3, 4, 5, 6, 7]
    else:
        import batch_pipeline_stage2 as batch
        default_steps = [8, 9, 10, 11]

    steps = set(args.steps) if args.steps else set(default_steps)

    print("=" * 80)
    print(f"[run_stage] stage              = {args.stage}")
    print(f"[run_stage] dataset            = {nd2_path}")
    print(f"[run_stage] index              = {args.index}")
    print(f"[run_stage] steps              = {sorted(steps)}")
    print(f"[run_stage] force              = {args.force}")
    print(f"[run_stage] SLURM_ARRAY_TASK_ID= {os.environ.get('SLURM_ARRAY_TASK_ID')}")
    print(f"[run_stage] SLURM_CPUS_PER_TASK= {os.environ.get('SLURM_CPUS_PER_TASK')}")
    print(f"[run_stage] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print("=" * 80, flush=True)

    # process_dataset returns True on success/already-done, False on skip
    # (not found / missing prerequisites). Real errors raise, which exits
    # non-zero and lets Slurm mark the task FAILED.
    ok = batch.process_dataset(nd2_path, steps, force=args.force)

    if not ok:
        print(f"[run_stage] SKIPPED (not found or missing prerequisites): {nd2_path}")
    else:
        print(f"[run_stage] DONE: {nd2_path}")


if __name__ == "__main__":
    main()
