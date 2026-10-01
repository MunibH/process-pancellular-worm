"""Shared, dependency-free helpers for the g5ht sub-projects.

``g5ht-pipeline``, ``wholistic_registration`` and ``g5ht-analysis`` each have their own
virtualenv, so this package deliberately uses only the Python standard library: it can be
imported from any of them (and from the lightweight Slurm launchers) without installing
anything.

Sub-project entry points make it importable by putting the repository root on ``sys.path``::

    REPO_ROOT = Path(__file__).resolve().parents[N]   # N = depth below the repo root
    sys.path.insert(0, str(REPO_ROOT))
    from g5ht_common import paths, datasets
"""
