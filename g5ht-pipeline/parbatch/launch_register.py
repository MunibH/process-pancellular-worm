#!/usr/bin/env python
"""Fast elastix registration (stage 2 step 11 only) as a Slurm array over chunks of volumes.

Stage 2 (``launch.py --stage 2``) runs one array task per dataset, so a 1200-volume recording is
registered by a single node. This launcher instead splits every dataset's volumes into chunks of
``--chunk-size`` and submits one array task per chunk; inside a task, ``reg.register_many`` runs
``--cpus / --threads`` volumes in parallel with ``--threads`` ITK threads each. Example: 1200
volumes, chunks of 50, 16 CPUs, 4 threads -> 24 tasks x 4 volumes in parallel.

Prerequisites: steps 8-10 done (``warped/``, ``masks/``, ``fixed_*.tif``). Volumes that already
have ``registered_elastix/<i>.tif`` are skipped unless ``--force``.

Run from ``g5ht-pipeline/`` on a login node:

    uv run --no-sync python parbatch/launch_register.py --reg-preset auto                 # '# STAGE2' datasets
    uv run --no-sync python parbatch/launch_register.py --dataset <dataset_dir> --reg-preset 'ncc_g6_be3>ncc_g6_be10'
    uv run --no-sync python parbatch/launch_register.py --reg-preset auto --force --dry-run
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime

PARBATCH_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.dirname(PARBATCH_DIR)
REPO_ROOT = os.path.dirname(PIPELINE_DIR)
for p in (REPO_ROOT, PIPELINE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)
from g5ht_common.datasets import parse_datasets  # noqa: E402
from g5ht_common.paths import DATASETS_TXT  # noqa: E402
from registration.elastix_presets import validate_preset  # noqa: E402

SUBMIT_SCRIPT = os.path.join(PARBATCH_DIR, "submit_register.sh")
MANIFEST_DIR = os.path.join(PARBATCH_DIR, "manifests")
LOG_DIR = os.path.join(PARBATCH_DIR, "logs")


def _indices(d, sub):
    p = os.path.join(d, sub)
    if not os.path.isdir(p):
        return []
    return sorted(int(n[:-4]) for n in os.listdir(p) if n.endswith(".tif") and n[:-4].isdigit())


def main():
    """Build the chunk manifest and submit the registration array; returns an exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", help="dataset dir(s) or .nd2 path(s) (default: the --section)")
    ap.add_argument("--datasets", default=str(DATASETS_TXT), help="datasets.txt")
    ap.add_argument("--section", default="STAGE2")
    ap.add_argument("--reg-preset", default=None,
                    help="elastix preset, chain 'p1>p2' or 'auto' = the dataset's benchmark selection, 'baseline' "
                         "without one (default: $G5HT_REG_PRESET or auto)")
    ap.add_argument("--chunk-size", type=int, default=50, help="volumes per array task")
    ap.add_argument("--threads", type=int, default=4, help="ITK threads per volume")
    ap.add_argument("--cpus", type=int, default=16, help="CPUs per task (cpus/threads volumes run in parallel)")
    ap.add_argument("--mem", default="32G")
    ap.add_argument("--time", default="4:00:00")
    ap.add_argument("--partition", default="ou_bcs_normal")
    ap.add_argument("--max-concurrent", type=int, default=0, help="limit running array tasks (0 = no limit)")
    ap.add_argument("--force", action="store_true", help="re-register volumes that already have output")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    preset = a.reg_preset or os.environ.get("G5HT_REG_PRESET") or "auto"
    try:
        validate_preset(preset)
    except KeyError as e:
        print(f"ERROR: --reg-preset {preset!r}: {e}", file=sys.stderr)
        return 2
    paths = a.dataset or parse_datasets(a.datasets, a.section)
    print(paths)
    lines = []
    for p in paths:
        d = p[:-4] if p.endswith(".nd2") else p.rstrip("/")
        todo = _indices(d, "warped")
        if not todo:
            print(f"SKIP {os.path.basename(d)}: no warped/ volumes (run stage 2 steps 8-10 first)")
            continue
        if not any(n.startswith("fixed_") for n in os.listdir(d)):
            print(f"SKIP {os.path.basename(d)}: no fixed_NNNN.tif (run step 10 first)")
            continue
        n_all = len(todo)
        if not a.force:
            done = set(_indices(d, "registered_elastix"))
            todo = [i for i in todo if i not in done]
        chunks = [todo[k:k + a.chunk_size] for k in range(0, len(todo), a.chunk_size)]
        print(f"{os.path.basename(d)}: {len(todo)}/{n_all} volume(s) to register -> {len(chunks)} task(s)")
        lines += [" ".join([d] + [str(i) for i in c]) for c in chunks]
    if not lines:
        print("Nothing to register.")
        return 0

    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    manifest = os.path.join(MANIFEST_DIR, f"register_{datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(manifest, "w") as f:
        f.write("\n".join(lines) + "\n")
    array = f"0-{len(lines) - 1}" + (f"%{a.max_concurrent}" if a.max_concurrent > 0 else "")
    workers = max(1, a.cpus // a.threads)
    print(f"preset {preset!r}; {len(lines)} task(s), each {workers} volume(s) in parallel x {a.threads} threads")
    exports = [f"MANIFEST={manifest}", f"PIPELINE_DIR={PIPELINE_DIR}", f"G5HT_REG_PRESET={preset}",
               f"G5HT_REG_THREADS={a.threads}", f"FORCE={1 if a.force else 0}"]
    cmd = ["sbatch", "--job-name=g5ht_reg", f"--array={array}", f"--partition={a.partition}",
           f"--time={a.time}", f"--cpus-per-task={a.cpus}", f"--mem={a.mem}",
           f"--output={LOG_DIR}/%x_%A_%a.out", f"--error={LOG_DIR}/%x_%A_%a.err",
           "--export=ALL," + ",".join(exports), SUBMIT_SCRIPT]
    print("\nsbatch command:\n  " + " ".join(cmd))
    if a.dry_run:
        print(f"\n[dry-run] manifest {manifest}; job NOT submitted.")
        return 0
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
