#!/usr/bin/env python
"""Per-task entry-point for the TIFF→Zarr Slurm array job.

Selected by the Slurm array index:
    --manifest <file>  --index <N>   read line N (0-based) from manifest, or
    --nd2 <path>                      process one explicit ND2 path

Invoked by parbatch/submit_zarr.sh; not normally run by hand.
"""

import argparse
import os
import sys

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.environ.get("PIPELINE_DIR") or os.path.dirname(PARBATCH_DIR)

if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)


def resolve_nd2(args):
    """Return the nd2 path for this task, from ``--nd2`` or ``--manifest``/``--index``.

    Args:
        args (argparse.Namespace): parsed CLI arguments.

    Returns:
        str: the nd2 path to convert.
    """
    if args.nd2:
        return args.nd2
    if args.manifest is None or args.index is None:
        raise SystemExit("Provide either --nd2, or both --manifest and --index.")
    with open(args.manifest) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if args.index < 0 or args.index >= len(lines):
        raise SystemExit(
            f"--index {args.index} out of range; manifest has {len(lines)} entries."
        )
    return lines[args.index]


def main():
    """Convert one dataset's registered TIFFs to Zarr (one Slurm array task)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", help="Path to manifest file (one nd2 per line).")
    parser.add_argument("--index", type=int,
                        help="0-based index into manifest ($SLURM_ARRAY_TASK_ID).")
    parser.add_argument("--nd2", help="Explicit ND2 path (overrides --manifest/--index).")
    parser.add_argument("--reg-type", default="registered_finetuned",
                        help="Registration type (default: registered_finetuned).")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing Zarr stores.")
    args = parser.parse_args()

    nd2_path = resolve_nd2(args)
    os.chdir(PIPELINE_DIR)

    from tiff_to_zarr import tiff_to_zarr  # noqa: E402

    print("=" * 80)
    print(f"nd2   : {nd2_path}")
    print(f"reg   : {args.reg_type}")
    print(f"force : {args.force}")
    print("=" * 80)

    result = tiff_to_zarr(nd2_path, reg_type=args.reg_type, force=args.force)
    if result is None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
