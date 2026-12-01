"""``g5ht-analysis``: one command line for every study.

    g5ht-analysis <study> --stage <stage> [--worm W] [...]      run a study stage (see each study's --help)
    g5ht-analysis slurm <study> --stage <stage> [...]           submit it as a Slurm array (slurm/launch.py)
    g5ht-analysis slurm list                                    stages, resources and dependency chains
    g5ht-analysis figures [--which presentation|story|all]      regenerate the saved figure sets
    g5ht-analysis import-caches [--dry-run]                     copy the old g5ht-analysis caches / figures / movies

Each study lives in ``g5ht_analysis.<pkg>.run_<study>`` (module ``STUDIES`` below) and exposes
``build_parser() -> ArgumentParser`` and ``main(argv) -> int``, plus ``SLURM_STAGES`` (resources + chain) and,
when its array tasks are not simply one worm per task, ``slurm_manifest(stage, args) -> list[str]``.
"""
from __future__ import annotations

import argparse
import importlib
import sys

STUDIES = {
    "normalization": "g5ht_analysis.behavior.run_normalization",   # cache -> fit (+ couple): norm_decode / scale_metrics / velocity_coupling
    "groups": "g5ht_analysis.behavior.run_groups",                 # genotype-group ROI comparisons, signal vs distance to food
    "spatiotemporal": "g5ht_analysis.spatial.run_spatiotemporal",  # features / encode / decode (+ _level)
    "kernel": "g5ht_analysis.spatial.run_kernel",                  # worm -> pool
    "space-info": "g5ht_analysis.spatial.run_space_info",          # worm -> pool
    "state-glm": "g5ht_analysis.reversals.run_state_glm",          # worm -> pool
    "rev-glm": "g5ht_analysis.reversals.run_rev_glm",              # all worms in one job
    "flow": "g5ht_analysis.flow.run_flow",                         # flow -> events -> pool / movie; sweep; bench chain
    "neural-pde": "g5ht_analysis.pde.run_neural_pde",              # spectral / fit / synth (GPU) -> pool
    "dimred": "g5ht_analysis.dimred.run_dimred",                   # one dataset per task
    "motion-benchmark": "g5ht_analysis.artifacts.run_benchmark",   # correction-mode benchmark
    "snr": "g5ht_analysis.artifacts.run_snr",                       # what the preprocess snr_map measures (notebook 14)
    "global1d": "g5ht_analysis.global1d.run_global1d",              # 1-D global signal: rise / fall tables (notebook 15)
    "kinematics": "g5ht_analysis.kinematics.run_kinematics",        # 20 Hz posture caches + pooled eigenworms (notebook 16)
    "states": "g5ht_analysis.states.run_states",                    # behaviour states (HMM) + nose/head bending (notebook 17)
    "sigbeh": "g5ht_analysis.sigbeh.run_sigbeh",                    # signal vs behaviour summaries (notebook 19)
    "nose": "g5ht_analysis.nose.run_nose",                          # nose bending angle / amplitude / frequency, movies (notebook 18)
    "flowdyn": "g5ht_analysis.flowdyn.run_flowdyn",                 # flow release / sink / kinetics of one recording (notebook 20)
    "apalign": "g5ht_analysis.apalign.run_apalign",                 # common A-P axis across worms from landmarks (notebook 22)
    "nralign": "g5ht_analysis.nralign.run_nralign",                 # nerve-ring cross-section on a common frame (notebook 23)
    "xworm": "g5ht_analysis.xworm.run_xworm",                       # results across worms on the common frames (notebook 26)
    "caches": "g5ht_analysis.caches.run_caches",                    # every cache of notebooks 15-23 and 25 (notebook 24)
    "recqc": "g5ht_analysis.recqc.run_recqc",                       # recording QC + the saved "usable" decision (notebook 25)
    "figures": "g5ht_analysis.make_figures",                       # presentation + story figure sets
    "import-caches": "g5ht_analysis.import_caches",
}


def study_module(name: str):
    if name not in STUDIES:
        raise SystemExit(f"unknown study {name!r}; one of {', '.join(STUDIES)}")
    return importlib.import_module(STUDIES[name])


def split_extra(argv):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def main(argv=None) -> int:
    argv, extra = split_extra(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        print("studies: " + ", ".join(STUDIES))
        return 0
    name, rest = argv[0], argv[1:]
    if name == "slurm":
        from .slurm import launch

        return launch.main(rest, extra)
    mod = study_module(name)
    return int(mod.main(rest + extra) or 0)


if __name__ == "__main__":
    sys.exit(main())
