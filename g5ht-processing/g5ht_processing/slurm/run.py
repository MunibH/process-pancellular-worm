"""Per-task entry point of the Slurm array: run one ``g5ht`` command on one manifest line.

    python -m g5ht_processing.slurm.run --manifest M --index I -- nir run --force

Manifest line ``I`` is ``<nd2 path> [extra per-task args]``; the command executed is
``g5ht <command tokens> --nd2 <nd2> <extra per-task args>``.
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="g5ht command tokens (after --)")
    a = p.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    with open(a.manifest) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not 0 <= a.index < len(lines):
        raise SystemExit(f"--index {a.index} out of range; manifest has {len(lines)} lines")
    tokens = shlex.split(lines[a.index])
    nd2, per_task = tokens[0], tokens[1:]
    full = list(cmd) + ["--nd2", nd2] + per_task
    print("=" * 80)
    print(f"[slurm.run] task {os.environ.get('SLURM_ARRAY_TASK_ID')} of job {os.environ.get('SLURM_ARRAY_JOB_ID')}")
    print(f"[slurm.run] g5ht {' '.join(full)}")
    print(f"[slurm.run] cpus={os.environ.get('SLURM_CPUS_PER_TASK')} cuda={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print("=" * 80, flush=True)
    from ..cli import main as cli_main

    return cli_main(full)


if __name__ == "__main__":
    sys.exit(main())
