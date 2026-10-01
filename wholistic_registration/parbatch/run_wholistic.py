#!/usr/bin/env python
"""Run WHOLISTIC fine-tuning registration for a SINGLE dataset.

Per-task entrypoint for the Slurm array job. Each array task fine-tunes exactly
one dataset (selected by its index into a manifest file).

It does NOT re-implement anything: it imports the unmodified `main()` from
wholistic_g5ht.py (one directory up) and calls it with a constructed argv, so
behavior matches a manual `uv run python wholistic_g5ht.py --dataset ...` run.

Dataset resolution:
    The manifest holds one DATASET DIRECTORY per line (an nd2 path with the
    '.nd2' extension stripped, e.g. /.../worm001). Select with:
        --manifest <file> --index <N>     (N = $SLURM_ARRAY_TASK_ID), or
        --dataset <dir>                   one explicit dataset directory.

Examples (normally invoked by submit_wholistic.sh):
    uv run python parbatch/run_wholistic.py --manifest m.txt --index 0 --gpu 0
    uv run python parbatch/run_wholistic.py --dataset /data/worm001 --gpu 0 --limit 10
"""

import argparse
import os
import sys

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
WHOLISTIC_DIR = os.environ.get("WHOLISTIC_DIR") or os.path.dirname(PARBATCH_DIR)

# wholistic_g5ht.py lives in WHOLISTIC_DIR; make it importable.
if WHOLISTIC_DIR not in sys.path:
    sys.path.insert(0, WHOLISTIC_DIR)


def resolve_dataset(args):
    """Return the single dataset directory this task should process."""
    if args.dataset:
        return args.dataset

    if args.manifest is None or args.index is None:
        raise SystemExit("Provide either --dataset, or both --manifest and --index.")

    with open(args.manifest) as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if args.index < 0 or args.index >= len(lines):
        raise SystemExit(
            f"--index {args.index} is out of range; manifest has {len(lines)} entries."
        )
    return lines[args.index]


def main():
    """Fine-tune one dataset with ``wholistic_g5ht.main`` (one Slurm array task)."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest",
                        help="Path to a manifest file (one dataset directory per line).")
    parser.add_argument("--index", type=int,
                        help="0-based line index into the manifest (e.g. $SLURM_ARRAY_TASK_ID).")
    parser.add_argument("--dataset",
                        help="Explicit dataset directory (overrides --manifest/--index).")
    parser.add_argument("--gpu", type=int, default=0,
                        help="CUDA device id passed through to wholistic_g5ht "
                             "(Slurm reindexes the allocated GPU to 0).")
    # Everything after `--` (or any unrecognised flag) is forwarded verbatim to
    # wholistic_g5ht, e.g. --limit, --dual-channel, --overwrite, --verbose.
    args, passthrough = parser.parse_known_args()

    dataset = resolve_dataset(args)

    # run from the wholistic_registration directory so relative paths / package
    # imports behave exactly as in a manual run.
    os.chdir(WHOLISTIC_DIR)

    import wholistic_g5ht

    argv = ["--dataset", dataset, "--gpu", str(args.gpu)] + passthrough

    print("=" * 80)
    print(f"[run_wholistic] dataset             = {dataset}")
    print(f"[run_wholistic] index               = {args.index}")
    print(f"[run_wholistic] forwarded argv       = {argv}")
    print(f"[run_wholistic] SLURM_ARRAY_TASK_ID = {os.environ.get('SLURM_ARRAY_TASK_ID')}")
    print(f"[run_wholistic] SLURM_CPUS_PER_TASK = {os.environ.get('SLURM_CPUS_PER_TASK')}")
    print(f"[run_wholistic] CUDA_VISIBLE_DEVICES= {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print("=" * 80, flush=True)

    rc = wholistic_g5ht.main(argv)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
