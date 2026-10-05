#!/usr/bin/env python
"""One Slurm array task of ``launch_register.py``: register one chunk of volumes of one dataset.

The manifest has one line per task: ``<dataset_dir> <index> <index> ...``. The volumes are
registered in parallel by ``reg.register_many`` (``$SLURM_CPUS_PER_TASK`` split into workers of
``$G5HT_REG_THREADS`` threads). The preset comes from ``$G5HT_REG_PRESET`` (or ``--preset``).

    uv run --no-sync python -u parbatch/run_register.py --manifest m.txt --index $SLURM_ARRAY_TASK_ID
"""
import argparse
import os
import sys

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.environ.get("PIPELINE_DIR") or os.path.dirname(PARBATCH_DIR)
if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)


def main():
    """Register the volumes on manifest line ``--index``; exit 1 if any volume failed."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--preset", default=None, help="default: $G5HT_REG_PRESET or baseline")
    ap.add_argument("--force", action="store_true", help="re-register volumes that already have output")
    a = ap.parse_args()
    with open(a.manifest) as f:
        lines = [ln.split() for ln in f if ln.strip()]
    dataset, indices = lines[a.index][0], [int(i) for i in lines[a.index][1:]]
    os.chdir(PIPELINE_DIR)
    import reg

    if not a.force:
        out = os.path.join(dataset, "registered_elastix")
        indices = [i for i in indices if not os.path.isfile(os.path.join(out, f"{i:04d}.tif"))]
    print(f"[run_register] {dataset}: {len(indices)} volume(s) to register "
          f"({lines[a.index][1]}..{lines[a.index][-1]})", flush=True)
    failed = reg.register_many(dataset, indices)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
