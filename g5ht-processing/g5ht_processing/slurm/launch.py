"""Submit any pipeline step as a Slurm array: one task per dataset (or per volume chunk).

    g5ht slurm <step> [--section S | --nd2 PATH ...] [--time H:MM:SS --cpus N --mem XG --gpus SPEC
                      --partition P --max-concurrent N --after JOBID --dry-run] [-- <step args>]

Every step maps to a ``g5ht`` CLI command (``STEPS`` below). The launcher writes a manifest
(``slurm/manifests/<step>_<section>_<ts>.txt``, one dataset per line plus any per-task args),
then runs ``sbatch --array`` on ``slurm/submit.sh``; each array task runs
``python -m g5ht_processing.slurm.run --manifest M --index I -- <cli command>``, which executes
``g5ht <cli command> --nd2 <line I>``. Logs: ``slurm/logs/<job>_<array>_<task>.{out,err}``.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime

from ..common.datasets import Dataset, parse_datasets
from ..common.paths import DATASETS_TXT, PROJECT_DIR, SLURM_DIR, SLURM_LOG_DIR, SLURM_MANIFEST_DIR, WHOLISTIC_DIR

SUBMIT_SCRIPT = SLURM_DIR / "submit.sh"
DEFAULT_PARTITION = "ou_bcs_normal"
CPU_PARTITIONS = "ou_bcs_normal,mit_normal"

# step -> cli command tokens + Slurm defaults (+ which datasets.txt section it reads by default)
STEPS = {
    # 64G: one channel-alignment worker peaks at ~1.9 GB, so 32 of them need ~60 GB (32G got them OOM-killed)
    "stage1":        dict(cmd=["stage1"], section="STAGE1", time="5:00:00", cpus=32, mem="64G", gpus="none",
                          doc="confocal steps 1-7 (shear, channel, bleach, MIP, z-select, segment, spline); add --gpus h100:1 to segment on a GPU"),
    "stage2":        dict(cmd=["stage2"], section="STAGE2", time="20:00:00", cpus=32, mem="32G", gpus="none",
                          doc="confocal steps 8-11 (orient, warp, fixed frame, elastix) serially per dataset"),
    "register":      dict(cmd=["register"], section="STAGE2", time="4:00:00", cpus=16, mem="32G", gpus="none", chunk=50,
                          doc="step 11 only, as an array over chunks of 50 volumes per dataset (fast path after stage2 --steps 8 9 10)"),
    "landmark-pilot": dict(cmd=["landmarks", "pilot"], section="LANDMARKS", time="6:00:00", cpus=16, mem="32G", gpus="none", chunk=50,
                          doc="landmark-registration pilot on labelled volumes, chunks of 50 volumes (use --nd2; needs landmarks/landmarks.csv)"),
    "wholistic":     dict(cmd=["wholistic"], section="WHOLISTIC", time="2:00:00", cpus=16, mem="32G", gpus="h100:1",
                          doc="WHOLISTIC fine-tuning of registered_elastix/ (external env, GPU)"),
    "zarr":          dict(cmd=["zarr"], section="MAKE_ZARR", time="0:30:00", cpus=4, mem="10G", gpus="none", partition=CPU_PARTITIONS,
                          doc="registered TIFF series -> <reg_type>.zarr (+ metadata attrs)"),
    "nir":           dict(cmd=["nir", "run"], section="NIR", time="3:00:00", cpus=16, mem="64G", gpus="h100:1",
                          doc="NIR behaviour pipeline -> nir/nir_rez.h5"),
    "nir-locomotion": dict(cmd=["nir", "recompute-locomotion"], section="PREPROCESS", time="0:20:00", cpus=4, mem="8G", gpus="none", partition=CPU_PARTITIONS,
                          doc="backfill: recompute locomotion/* (velocity fix) in existing nir_rez.h5"),
    "validate":      dict(cmd=["validate"], section="VALIDATE_REGISTRATION", time="2:00:00", cpus=32, mem="32G", gpus="none",
                          doc="per-dataset QC figures/metrics/movies -> validation/"),
    "preprocess":    dict(cmd=["preprocess"], section="PREPROCESS", time="2:00:00", cpus=8, mem="64G", gpus="none", partition=CPU_PARTITIONS,
                          doc="extract + signal -> preprocess/preprocessed.zarr (use -- --stages signal for stage B only: 1h/24G)"),
    "review":        dict(cmd=["review"], section="PREPROCESS", time="0:20:00", cpus=2, mem="16G", gpus="none", partition=CPU_PARTITIONS,
                          doc="recording review figures + scorecard -> review/ (after preprocess)"),
    "review-movies": dict(cmd=["review-movies"], section="PREPROCESS", time="1:00:00", cpus=8, mem="24G", gpus="none", partition=CPU_PARTITIONS,
                          doc="confocal MIP movies (z / y / x / all) + synced NIR movie -> review/ (after preprocess)"),
    "audit":         dict(cmd=["audit", "run"], section="AUDIT", time="0:40:00", cpus=8, mem="80G", gpus="none", partition=CPU_PARTITIONS,
                          doc="preprocessing audit: one task per variant (use --nd2; `-- --steps a b` to limit) -> preprocess_audit/"),
    "audit-custom":  dict(cmd=["audit", "custom"], section="AUDIT", time="0:40:00", cpus=8, mem="80G", gpus="none", partition=CPU_PARTITIONS,
                          doc="audit: your own combination of options as variant 'custom' (use --nd2 and `-- --set k=v ...`)"),
    "audit-report":  dict(cmd=["audit", "report"], section="AUDIT", time="0:40:00", cpus=8, mem="32G", gpus="none", partition=CPU_PARTITIONS,
                          doc="audit comparison figures + snippet movies (after `audit`; use --nd2 and --after JOBID)"),
    "roi-quantify":  dict(cmd=["roi", "quantify"], section="PREPROCESS", time="0:30:00", cpus=4, mem="16G", gpus="none", partition=CPU_PARTITIONS,
                          doc="ROI traces from preprocessed.zarr -> quantified_roi.csv"),
}


def _chunks(ds: Dataset, size: int):
    """Volume ranges ``(start, end)`` for chunked registration of one dataset."""
    from ..common.tifs import tif_indices

    idx = tif_indices(ds.path("warped"))
    if not idx:
        from ..common.nd2 import nd2_info
        from ..config import load_config

        cfg = load_config(ds)
        n = nd2_info(ds.nd2, cfg.stack_length_for(ds))[0]
        idx = set(range(n))
    n = max(idx) + 1
    return [(s, min(s + size, n)) for s in range(0, n, size)]


def build_parser(sub=None):
    p = sub.add_parser("slurm", help="submit a pipeline step as a Slurm array") if sub else argparse.ArgumentParser()
    p.add_argument("step", choices=sorted(STEPS) + ["list"], help="pipeline step, or 'list' to show all")
    p.add_argument("--nd2", action="append", help="dataset(s); default: the step's datasets.txt section")
    p.add_argument("--section", help="datasets.txt section (default per step)")
    p.add_argument("--datasets", default=str(DATASETS_TXT))
    p.add_argument("--partition")
    p.add_argument("--time")
    p.add_argument("--cpus", type=int)
    p.add_argument("--mem")
    p.add_argument("--gpus", help="e.g. h100:1, a100:1, or none")
    p.add_argument("--max-concurrent", type=int, default=0)
    p.add_argument("--after", help="job id(s) this array waits for (afterok)")
    p.add_argument("--job-name")
    p.add_argument("--dry-run", action="store_true")
    p.epilog = "arguments after a standalone -- are forwarded to the step's g5ht command"
    return p


def list_steps():
    for k, v in STEPS.items():
        print(f"{k:15s} {' '.join(v['cmd']):26s} [{v['section']}] {v['time']} {v['cpus']}cpu {v['mem']} gpus={v['gpus']}\n{'':15s} {v['doc']}")


def main(args):
    spec = STEPS[args.step]
    extra = list(getattr(args, "extra", []))
    section = args.section or spec["section"]
    if args.nd2:
        datasets = [Dataset.from_path(p).nd2 for p in args.nd2]
    else:
        datasets = parse_datasets(args.datasets, section)
    if not datasets:
        print(f"No existing datasets under section '{section}' in {args.datasets}", file=sys.stderr)
        return 1

    if args.step == "wholistic":
        from ..wholistic import filter_auto, check_env

        check_env(strict=not args.dry_run)
        if "--preset" not in extra or extra[extra.index("--preset") + 1] == "auto":
            datasets = filter_auto(datasets)
            if not datasets:
                print("Nothing to submit (every dataset skipped: verdict 'none' or stale benchmark).")
                return 0

    audit_tasks = None
    if args.step == "audit" and "--variant" not in extra:      # one array task per variant
        from ..audit.run import task_names

        steps = None
        if "--steps" in extra:
            i = extra.index("--steps")
            j = next((k for k in range(i + 1, len(extra)) if extra[k].startswith("--")), len(extra))
            steps, extra = extra[i + 1:j], extra[:i] + extra[j:]
        audit_tasks = task_names(steps)

    lines = []
    for d in datasets:
        if audit_tasks:
            lines += [f"{d} --variant {n}" for n in audit_tasks]
        elif spec.get("chunk"):
            for s, e in _chunks(Dataset(d), spec["chunk"]):
                lines.append(f"{d} --start {s} --end {e}")
        else:
            lines.append(d)

    os.makedirs(SLURM_MANIFEST_DIR, exist_ok=True)
    os.makedirs(SLURM_LOG_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = SLURM_MANIFEST_DIR / f"{args.step}_{section}_{ts}.txt"
    manifest.write_text("\n".join(lines) + "\n")

    n = len(lines)
    array = f"0-{n - 1}" + (f"%{args.max_concurrent}" if args.max_concurrent else "")
    print(f"step {args.step}: {n} task(s) from section '{section}'")
    for i, l in enumerate(lines[:20]):
        print(f"  [{i}] {l}")
    if n > 20:
        print(f"  ... ({n - 20} more)")
    print(f"manifest: {manifest}")

    cmd_tokens = spec["cmd"] + extra
    exports = [f"MANIFEST={manifest}", f"PROJECT_DIR={PROJECT_DIR}", f"WHOLISTIC_DIR={WHOLISTIC_DIR}",
               "CMD=" + " ".join(cmd_tokens).replace(",", "\\,")]
    gpus = args.gpus or spec["gpus"]
    cmd = ["sbatch", f"--job-name={args.job_name or 'g5ht_' + args.step}", f"--array={array}",
           f"--partition={args.partition or spec.get('partition', DEFAULT_PARTITION)}",
           f"--time={args.time or spec['time']}", f"--cpus-per-task={args.cpus or spec['cpus']}",
           f"--mem={args.mem or spec['mem']}", f"--output={SLURM_LOG_DIR}/%x_%A_%a.out",
           f"--error={SLURM_LOG_DIR}/%x_%A_%a.err"]
    if gpus and gpus.lower() != "none":
        cmd.append(f"--gpus={gpus}")
    if args.after:
        cmd.append(f"--dependency=afterok:{args.after}")
    cmd.append("--export=ALL," + ",".join(exports))
    cmd.append(str(SUBMIT_SCRIPT))
    print("\nsbatch command:\n  " + " ".join(cmd))
    if args.dry_run:
        print("\n[dry-run] manifest written; job NOT submitted.")
        return 0
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        print("ERROR: 'sbatch' not found; run on a Slurm login node.", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:
        return e.returncode
    return 0
