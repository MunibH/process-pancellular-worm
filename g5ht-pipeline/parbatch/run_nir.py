#!/usr/bin/env python
"""Run a SINGLE dataset through the NIR behaviour pipeline.

This is the per-task entrypoint for the NIR Slurm array job. Each array task
processes exactly one dataset (selected by its index into a manifest file).

Selecting the dataset:
    --manifest <file> --index <N>   read line N (0-based) from the manifest, or
    --nd2 <path>                     process one explicit .nd2 path

The nd2 path is passed straight to ``nir.nir_pipeline.analyze_dataset`` which
derives the experiment directory (nd2 with the ``.nd2`` suffix stripped), the
NIR ``.h5`` sibling, and the ``<exp_dir>/nir`` output directory.

Examples (normally invoked by submit_nir.sh, not by hand):
    uv run --no-sync python parbatch/run_nir.py --manifest m.txt --index 0
    uv run --no-sync python parbatch/run_nir.py --nd2 /data/foo.nd2 --force
    uv run --no-sync python parbatch/run_nir.py --nd2 /data/foo.nd2 --max-frames 2000
"""

import argparse
import os
import sys

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.environ.get("PIPELINE_DIR") or os.path.dirname(PARBATCH_DIR)

# the pipeline modules (nir.*, utils, ...) live in PIPELINE_DIR; make importable.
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
    """Process one dataset through the NIR behavior pipeline (one Slurm array task)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest",
                        help="Path to a manifest file (one nd2 path per line).")
    parser.add_argument("--index", type=int,
                        help="0-based line index into the manifest (e.g. $SLURM_ARRAY_TASK_ID).")
    parser.add_argument("--nd2",
                        help="Explicit nd2 path (overrides --manifest/--index).")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Process only the first N NIR frames (default: all).")
    parser.add_argument("--output-dir", default=None,
                        help="Override output directory (default: <exp_dir>/nir).")
    parser.add_argument("--force", action="store_true",
                        help="Re-process even if the saved rez already exists.")
    args = parser.parse_args()

    nd2_path = resolve_nd2(args)

    # run from the pipeline directory so any relative paths / cwd assumptions in
    # the original modules behave exactly as in a manual run.
    os.chdir(PIPELINE_DIR)

    from nir.nir_pipeline import analyze_dataset

    print("=" * 80)
    print(f"[run_nir] dataset            = {nd2_path}")
    print(f"[run_nir] index              = {args.index}")
    print(f"[run_nir] max_frames         = {args.max_frames}")
    print(f"[run_nir] force              = {args.force}")
    print(f"[run_nir] SLURM_ARRAY_TASK_ID= {os.environ.get('SLURM_ARRAY_TASK_ID')}")
    print(f"[run_nir] SLURM_CPUS_PER_TASK= {os.environ.get('SLURM_CPUS_PER_TASK')}")
    print(f"[run_nir] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print("=" * 80, flush=True)

    rez = analyze_dataset(exp_dir=nd2_path,
                          max_frames=args.max_frames,
                          output_dir=args.output_dir,
                          force=args.force,
                          verbose=True)

    # analyze_dataset returns:
    #   Warning  -> prerequisites missing (e.g. no .h5)  -> skip
    #   None     -> already processed and --force not set -> skip
    #   dict     -> processed successfully
    if isinstance(rez, Warning):
        print(f"[run_nir] SKIPPED (missing prerequisites): {rez}")
    elif rez is None:
        print(f"[run_nir] SKIPPED (already processed; use --force to redo): {nd2_path}")
    else:
        print(f"[run_nir] DONE: {nd2_path}")


if __name__ == "__main__":
    main()