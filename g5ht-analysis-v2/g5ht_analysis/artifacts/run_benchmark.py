"""``g5ht-analysis motion-benchmark``: correction-mode benchmark (artifacts.motion_benchmark) — one job.

    g5ht-analysis motion-benchmark --control /path/gfp_ctrl.nd2 --sensor /path/worm001.nd2 [--out DIR] [--modes ...] [--patch 1 0]
    g5ht-analysis slurm motion-benchmark --stage run -- --control ... --sensor ...     (8 CPU, 64 G, 3 h)
"""
from __future__ import annotations

from .motion_benchmark import build_parser as _bp, main as _main

SLURM_STAGES = {
    'run': dict(array=False, cpus=8, mem='64G', time='3:00:00', gpus='none', partition='ou_bcs_normal,mit_normal',
                doc='correction-mode benchmark on the given --control / --sensor datasets (rebuilds stale extract caches)'),
}


def build_parser():
    ap = _bp()
    ap.add_argument('--stage', default='run', choices=['run'], help=argparse_suppress())
    return ap


def argparse_suppress():
    import argparse
    return argparse.SUPPRESS


def main(argv=None) -> int:
    argv = list(argv or [])
    # the Slurm runner passes --stage run; motion_benchmark's own parser does not know it
    if '--stage' in argv:
        i = argv.index('--stage')
        del argv[i:i + 2]
    return int(_main(argv) or 0)
