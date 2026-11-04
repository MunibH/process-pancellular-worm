"""Project locations. Caches, figures and movies are gitignored outputs under the project directory.

Environment overrides: ``G5HT_ANALYSIS_CACHE`` (cache root), ``G5HT_ANALYSIS_FIGURES``, ``G5HT_ANALYSIS_MOVIES``;
the per-study variables of the old code (``FLOW_CACHE_DIR``, ``KD_CACHE_DIR``, ``NPDE_CACHE_DIR``, ``ST_CACHE_DIR``,
``SI_CACHE_DIR``, ``SG_CACHE_DIR``) still override that study's cache directory.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = PACKAGE_DIR.parent
REPO_ROOT = PROJECT_DIR.parent
WORMS_CSV = PROJECT_DIR / "worms.csv"

CACHE_ROOT = Path(os.environ.get("G5HT_ANALYSIS_CACHE", PROJECT_DIR / "cache"))
FIG_ROOT = Path(os.environ.get("G5HT_ANALYSIS_FIGURES", PROJECT_DIR / "figures"))
MOVIE_ROOT = Path(os.environ.get("G5HT_ANALYSIS_MOVIES", PROJECT_DIR / "movies"))
SLURM_DIR = PROJECT_DIR / "slurm"

# study -> legacy env var (kept for compatibility with the old launchers)
_LEGACY_ENV = {"flow": "FLOW_CACHE_DIR", "kernel": "KD_CACHE_DIR", "neural_pde": "NPDE_CACHE_DIR",
               "spatiotemporal": "ST_CACHE_DIR", "space_info": "SI_CACHE_DIR", "state_glm": "SG_CACHE_DIR"}


def cache_dir(study: str, create: bool = True) -> str:
    """``cache/<study>`` (or the study's env override). Studies: worms, normalization, spatiotemporal, kernel,
    space_info, state_glm, rev_glm, flow, neural_pde, story, groups, artifacts, dimred."""
    env = _LEGACY_ENV.get(study)
    p = Path(os.environ[env]) if env and os.environ.get(env) else CACHE_ROOT / study
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return str(p)


def fig_dir(study: str, create: bool = True) -> str:
    p = FIG_ROOT / study
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return str(p)


def movie_dir(study: str = "flow", create: bool = True) -> str:
    p = Path(os.environ.get("FLOW_MOVIE_DIR", MOVIE_ROOT / study)) if study == "flow" else MOVIE_ROOT / study
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return str(p)
