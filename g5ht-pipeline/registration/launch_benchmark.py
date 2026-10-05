#!/usr/bin/env python
"""Submit the full registration benchmark for one dataset as dependent Slurm jobs.

    prepare (frames + on-disk scores, CPU)
      +-> elastix preset sweep + blur controls on registered_elastix (CPU array, g5ht-pipeline venv)
      |     +-> strategies on @best (best single preset): hier/tmpl, @best_iso, @best_mask (CPU array)
      |           +-> select: production elastix method, preset or fallback chain -> selected_preset.json
      |                 +-> blur:@selected:<sigma> controls (CPU array)
      |                 +-> WHOLISTIC option sweep on @selected (GPU array, wholistic_registration venv)
      +-> short WHOLISTIC sweep on the on-disk registered_elastix (GPU array; report only)
    -> aggregate (ranking, selected_preset.json, selected_wholistic.json, figures, report.md)

WHOLISTIC only ever refines an elastix result. Its sweep runs on ``@selected``: the exact elastix
method (``selected_preset.json``) that ``reg.py`` with ``auto`` runs in production, fallback chains
included, and ``aggregate`` can only select a WHOLISTIC variant run on it. So after the benchmark,
production is just::

    parbatch/launch_register.py   (elastix, preset 'auto' = the benchmark selection)
    wholistic_registration/parbatch/launch_wholistic.py   (preset 'auto'; skipped if the verdict is "none")

``blur:<source>:<sigma>`` controls let ``aggregate`` tell real alignment gains from the lncc that
linear-resampling blur alone gives.

WHOLISTIC (``wh:``) tasks need CuPy + CUDA, so they run with the ``wholistic_registration`` venv
(``uv sync`` there once on a login node) and request a GPU. Elastix tasks run with the
``g5ht-pipeline`` venv on CPUs.

Run from ``g5ht-pipeline/`` on a login node::

    uv run --no-sync python registration/launch_benchmark.py --dataset /orcd/.../worm001
    uv run --no-sync python registration/launch_benchmark.py --dataset ... --presets baseline ncc_g6_be3 --dry-run
    # only (re)select the elastix method from the existing rows and re-run WHOLISTIC on it:
    uv run --no-sync python registration/launch_benchmark.py --dataset ... --skip-prepare --presets --no-strategies --wh-opts-ondisk

Outputs: ``<repo>/registration_evaluation_outputs/<dataset>/`` (logs in ``logs/`` there).
"""
import argparse
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.dirname(HERE)
WHOLISTIC_DIR = os.path.join(os.path.dirname(PIPELINE_DIR), "wholistic_registration")
sys.path.insert(0, PIPELINE_DIR)
from registration.elastix_presets import SWEEP  # noqa: E402

# WHOLISTIC variants (z ratio is always 1.08 / 0.36 = 3.0). '' = legacy production settings;
# mfixed = fixed-frame mask (legacy uses the pre-elastix warped-frame mask); mwarp = the moving
# mask carried through elastix's transform; sp = smoothness penalty; fix = fold-repair rounds;
# L = pyramid layers. WH_OPTS run on @selected; WH_OPTS_ONDISK on the on-disk registered_elastix.
WH_OPTS = ["", "mfixed", "mfixed,fix40", "mwarp", "mwarp,fix40", "mfixed,sp0.2,fix40", "mwarp,sp0.2,fix40",
           "mfixed,L3,fix40"]
WH_OPTS_ONDISK = ["", "mfixed,fix40", "mwarp,fix40"]
# blur-only controls (Gaussian sigma in px in-plane, same um in z) for every WHOLISTIC source
BLUR_SIGMAS = ["0.5", "0.75", "1.0"]


def wholistic_venv_has_cupy():
    """True if ``wholistic_registration/.venv`` has CuPy installed (``uv sync`` was run)."""
    return bool(glob.glob(os.path.join(WHOLISTIC_DIR, ".venv", "lib", "python*", "site-packages", "cupy")))


def main():
    """Parse args and submit the dependent job chain; returns a process exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--presets", nargs="*", default=SWEEP, help="elastix presets to sweep")
    ap.add_argument("--strategy-base", default="@best",
                    help="preset for the hier:/tmpl:/_iso/_mask strategies; '@best' = best single elastix preset")
    ap.add_argument("--wh-base", default="@selected",
                    help="elastix method WHOLISTIC (and its blur controls) refine; '@selected' = the production "
                         "selection made by the `select` job (keep this unless you know why)")
    ap.add_argument("--runtime-budget", type=float, default=None,
                    help="max mean elastix s/volume for the selection (forwarded to select/aggregate)")
    ap.add_argument("--no-strategies", action="store_true")
    ap.add_argument("--skip-prepare", action="store_true", help="frames/on-disk scores already exist")
    ap.add_argument("--wait-for", default=None, help="extra job id the strategies must wait for (afterany)")
    ap.add_argument("--after", default=None,
                    help="job id the first submitted jobs wait for (afterany), e.g. a running prepare job")
    ap.add_argument("--wh-opts", nargs="*", default=WH_OPTS,
                    help="WHOLISTIC option strings to sweep on --wh-base (@selected)")
    ap.add_argument("--wh-opts-ondisk", nargs="*", default=WH_OPTS_ONDISK,
                    help="WHOLISTIC option strings to sweep on the on-disk registered_elastix")
    ap.add_argument("--blur-sigmas", nargs="*", default=BLUR_SIGMAS,
                    help="blur-control sigmas (px) for each WHOLISTIC source")
    ap.add_argument("--partition", default="ou_bcs_normal,mit_normal", help="CPU partition(s)")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--mem", default="16G")
    ap.add_argument("--time", default="10:00:00")
    ap.add_argument("--gpu-partition", default="ou_bcs_normal", help="partition for WHOLISTIC tasks")
    ap.add_argument("--gpus", default="h100:1", help="Slurm --gpus spec for WHOLISTIC tasks")
    ap.add_argument("--gpu-time", default="4:00:00")
    ap.add_argument("--out", default=None, help="forwarded --out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if (a.wh_opts or a.wh_opts_ondisk) and not wholistic_venv_has_cupy():
        msg = (f"{WHOLISTIC_DIR}/.venv has no CuPy, so WHOLISTIC tasks would fail. Run once on a login "
               f"node:\n    cd {WHOLISTIC_DIR} && uv sync\n(or pass --wh-opts --wh-opts-ondisk with no values to skip WHOLISTIC)")
        if not a.dry_run:
            print("ERROR: " + msg, file=sys.stderr)
            return 1
        print("WARNING: " + msg)

    name = os.path.basename(a.dataset.rstrip("/")).replace(".nd2", "")
    out = a.out or os.path.join(os.path.dirname(PIPELINE_DIR), "registration_evaluation_outputs", name)
    logs = os.path.join(out, "logs")
    os.makedirs(logs, exist_ok=True)
    extra = " ".join(([f"--out {out}"] if a.out else []) +
                     ([f"--runtime-budget {a.runtime_budget}"] if a.runtime_budget is not None else []))
    stamp = time.strftime("%Y%m%d_%H%M%S")

    def submit(cmd, job, after=None, methods=None, kind="afterok", gpu=False):
        """Submit one job (an array if ``methods``); ``gpu`` = WHOLISTIC venv + GPU request."""
        res = ([f"--partition={a.gpu_partition}", f"--gpus={a.gpus}", f"--time={a.gpu_time}"] if gpu
               else [f"--partition={a.partition}", f"--time={a.time}"])
        c = ["sbatch", "--parsable", *res, f"--cpus-per-task={a.cpus}", f"--mem={a.mem}",
             f"--output={logs}/%x_%A_%a.out", f"--error={logs}/%x_%A_%a.err", f"--job-name={job}"]
        exp = (f"--export=ALL,DATASET={a.dataset},BENCH_CMD={cmd},PIPELINE_DIR={PIPELINE_DIR},"
               f"WHOLISTIC_DIR={WHOLISTIC_DIR},BENCH_ENV={'wholistic' if gpu else 'pipeline'},EXTRA_ARGS={extra}")
        if methods:
            # method names contain ':' and ',', so pass them via a manifest (one per line)
            mf = os.path.join(logs, f"{job}_{stamp}_methods.txt")  # unique per submission
            with open(mf, "w") as fh:
                fh.write("\n".join(methods) + "\n")
            c += [f"--array=0-{len(methods) - 1}"]
            exp += f",METHODS_FILE={mf}"
        deps = [j for j in (after or []) if j]
        if deps:
            c += [f"--dependency={kind}:{':'.join(deps)}"]
        c += [exp, os.path.join(HERE, "submit_benchmark.sh")]
        print(" ".join(c))
        if a.dry_run:
            return f"DRYRUN_{job}"
        return subprocess.run(c, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]

    rb = os.path.join(out, "resolved_best.json")
    if a.presets and not a.no_strategies and os.path.exists(rb) and not a.dry_run:
        os.remove(rb)  # a new sweep: let the strategies re-resolve @best
    j0 = a.after if a.skip_prepare else submit("prepare", "regbench_prep", after=[a.after], kind="afterany")
    blur_ondisk = [f"blur:registered_elastix:{s}" for s in a.blur_sigmas] if a.wh_opts_ondisk else []
    sweep = list(a.presets) + blur_ondisk
    j_el = submit("run", "regbench_sweep", after=[j0], methods=sweep) if sweep else None
    j_wh = (submit("run", "regbench_wh", after=[j0], gpu=True,
                   methods=[f"wh:registered_elastix:{o}" for o in a.wh_opts_ondisk]) if a.wh_opts_ondisk else None)
    last = [j_el, j_wh]
    j_strat = j_sel = None
    post = []  # blur controls + WHOLISTIC on the selection
    if not a.no_strategies and j_el:
        b = a.strategy_base
        j_strat = submit("run", "regbench_strat", after=[j_el, a.wait_for], kind="afterany",
                         methods=[f"hier:{b}", f"tmpl:{b}", f"{b}_iso", f"{b}_mask"])
        last.append(j_strat)
    if j_el or a.wh_opts:
        # The production elastix choice must be final before WHOLISTIC runs on its output. Without a
        # sweep (--presets with no values) it is made from the existing rows.
        j_sel = submit("select", "regbench_select", after=[j_el or j0, j_strat, a.wait_for], kind="afterany")
        last.append(j_sel)
        w = a.wh_base
        if a.wh_opts:
            post = [submit("run", "regbench_blur", after=[j_sel], methods=[f"blur:{w}:{s}" for s in a.blur_sigmas]),
                    submit("run", "regbench_whsel", after=[j_sel], gpu=True, methods=[f"wh:{w}:{o}" for o in a.wh_opts])]
            last += post
    j_agg = submit("aggregate", "regbench_agg", after=last, kind="afterany")
    print(f"jobs: prepare={j0} elastix={j_el} wholistic(on-disk)={j_wh} strategies={j_strat} select={j_sel} "
          f"blur+wholistic(on selection)={post} aggregate={j_agg}\n"
          f"logs: {logs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
