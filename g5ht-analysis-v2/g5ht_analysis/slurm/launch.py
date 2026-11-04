"""Submit a study stage as a Slurm array.

    g5ht-analysis slurm <study> --stage S [--worms w1 w2 | --all-worms] [--after JOBID] [--time --cpus --mem --gpus
                        --partition --max-concurrent --dry-run] [-- <args forwarded to the study>]
    g5ht-analysis slurm <study> --chain                 submit the study's default chain (stages with dependencies)
    g5ht-analysis slurm list

Resources and chains come from each study's ``SLURM_STAGES``: ``{stage: dict(array=True|False, cpus, mem, time,
gpus='none'|'h100:1', partition=None, after=[stages], worms='fits'|'all'|'flow', doc)}``. Array stages get one task
per worm (``registry.ALL`` minus ``EXCLUDE_FIT`` for ``worms='fits'``) unless the study defines
``slurm_manifest(stage, args) -> [line, ...]``; each manifest line is ``<worm-or-dash> [per-task args]``.
Each task runs ``g5ht-analysis <study> --stage S --worm <worm> <per-task args> <forwarded args>``
(``--worm`` omitted when the line starts with ``-``). Logs: ``slurm/logs/<job>_<array>_<task>.{out,err}``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime

from ..common.paths import PROJECT_DIR, SLURM_DIR
from ..common.registry import ALL, EXCLUDE_FIT, FLOW_WORMS

SUBMIT = SLURM_DIR / "submit.sh"
LOG_DIR = SLURM_DIR / "logs"
MANIFEST_DIR = SLURM_DIR / "manifests"
DEFAULT_PARTITION = "ou_bcs_normal,mit_normal"
GPU_PARTITION = "ou_bcs_normal"


def worms_for(spec: str) -> list:
    if spec == "all":
        return list(ALL)
    if spec == "flow":
        return list(FLOW_WORMS)
    return [n for n in ALL if n not in EXCLUDE_FIT]


def build_parser():
    p = argparse.ArgumentParser(prog="g5ht-analysis slurm", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study")
    p.add_argument("--stage", help="stage to submit")
    p.add_argument("--chain", action="store_true", help="submit every stage of the study's default chain")
    p.add_argument("--worms", nargs="+")
    p.add_argument("--all-worms", action="store_true")
    p.add_argument("--after", help="job id(s) this submission waits for")
    p.add_argument("--partition")
    p.add_argument("--time")
    p.add_argument("--cpus", type=int)
    p.add_argument("--mem")
    p.add_argument("--gpus")
    p.add_argument("--max-concurrent", type=int, default=0)
    p.add_argument("--job-name")
    p.add_argument("--dry-run", action="store_true")
    return p


def list_studies():
    from ..cli import STUDIES, study_module

    for name in STUDIES:
        try:
            mod = study_module(name)
        except Exception as e:  # noqa: BLE001
            print(f"{name}: (not importable: {e})")
            continue
        stages = getattr(mod, "SLURM_STAGES", None)
        if not stages:
            continue
        print(f"\n{name}")
        for s, d in stages.items():
            kind = "array" if d.get("array", True) else "single"
            print(f"  {s:14s} {kind:6s} {d.get('time', '1:00:00'):9s} {d.get('cpus', 4)}cpu {d.get('mem', '8G'):5s} "
                  f"gpus={d.get('gpus', 'none'):7s} after={','.join(d.get('after', [])) or '-':15s} {d.get('doc', '')}")


def submit_stage(study, mod, stage, args, extra, after=None):
    spec = dict(mod.SLURM_STAGES[stage])
    is_array = spec.get("array", True)
    if is_array:
        if hasattr(mod, "slurm_manifest"):
            lines = mod.slurm_manifest(stage, argparse.Namespace(worms=args.worms, all_worms=args.all_worms, extra=extra))
        else:
            worms = args.worms or (worms_for("all") if args.all_worms else worms_for(spec.get("worms", "fits")))
            lines = list(worms)
    else:
        lines = ["-"]
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = MANIFEST_DIR / f"{study}_{stage}_{ts}.txt"
    manifest.write_text("\n".join(lines) + "\n")
    n = len(lines)
    array = f"0-{n - 1}" + (f"%{args.max_concurrent}" if args.max_concurrent else "")
    gpus = args.gpus or spec.get("gpus", "none")
    partition = args.partition or spec.get("partition") or (GPU_PARTITION if gpus != "none" else DEFAULT_PARTITION)
    exports = [f"MANIFEST={manifest}", f"PROJECT_DIR={PROJECT_DIR}", f"STUDY={study}", f"STAGE={stage}",
               "EXTRA=" + " ".join(extra).replace(",", "\\,"), f"BLAS_THREADS={spec.get('blas_threads', 1)}"]
    cmd = ["sbatch", f"--job-name={args.job_name or f'{study}_{stage}'}", f"--array={array}",
           f"--partition={partition}", f"--time={args.time or spec.get('time', '1:00:00')}",
           f"--cpus-per-task={args.cpus or spec.get('cpus', 4)}", f"--mem={args.mem or spec.get('mem', '8G')}",
           f"--output={LOG_DIR}/%x_%A_%a.out", f"--error={LOG_DIR}/%x_%A_%a.err"]
    if gpus and gpus != "none":
        cmd.append(f"--gpus={gpus}")
    if after:
        cmd.append(f"--dependency=afterok:{after}")
    cmd.append("--export=ALL," + ",".join(exports))
    cmd.append(str(SUBMIT))
    print(f"[{study}:{stage}] {n} task(s); manifest {manifest}")
    for i, l in enumerate(lines[:12]):
        print(f"   [{i}] {l}")
    if n > 12:
        print(f"   ... {n - 12} more")
    print("   " + " ".join(cmd))
    if args.dry_run:
        return "DRYRUN"
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    job = out.strip().split()[-1]
    print(f"   -> job {job}")
    return job


def main(argv, extra=()):
    args = build_parser().parse_args(argv)
    if args.study == "list":
        list_studies()
        return 0
    from ..cli import study_module

    mod = study_module(args.study)
    stages = getattr(mod, "SLURM_STAGES", None)
    if not stages:
        print(f"{args.study} has no Slurm stages", file=sys.stderr)
        return 1
    extra = list(extra)
    if args.chain:
        order = list(stages)
        jobs = {}
        for s in order:
            deps = [jobs[d] for d in stages[s].get("after", []) if d in jobs]
            after = ":".join(deps) if deps else args.after
            jobs[s] = submit_stage(args.study, mod, s, args, extra, after=after if after != "DRYRUN" else None)
        return 0
    if not args.stage:
        print("give --stage or --chain", file=sys.stderr)
        return 2
    if args.stage not in stages:
        print(f"unknown stage {args.stage!r}; stages: {', '.join(stages)}", file=sys.stderr)
        return 2
    submit_stage(args.study, mod, args.stage, args, extra, after=args.after)
    return 0
