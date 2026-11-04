"""Per-task entry point: run one stage of one study on one manifest line.

    python -m g5ht_analysis.slurm.run --study flow --stage flow --manifest M --index I -- <extra args>
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--study", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("extra", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    extra = a.extra[1:] if a.extra and a.extra[0] == "--" else a.extra
    lines = [ln.strip() for ln in open(a.manifest) if ln.strip()]
    if not 0 <= a.index < len(lines):
        raise SystemExit(f"--index {a.index} out of range ({len(lines)} lines)")
    tokens = shlex.split(lines[a.index])
    argv_study = ["--stage", a.stage]
    if tokens and tokens[0] != "-":
        argv_study += ["--worm", tokens[0]]
    argv_study += tokens[1:] + list(extra)
    print(f"[slurm.run] task {os.environ.get('SLURM_ARRAY_TASK_ID')} of {os.environ.get('SLURM_ARRAY_JOB_ID')}: "
          f"g5ht-analysis {a.study} {' '.join(argv_study)}", flush=True)
    from ..cli import main as cli_main

    return cli_main([a.study] + argv_study)


if __name__ == "__main__":
    sys.exit(main())
