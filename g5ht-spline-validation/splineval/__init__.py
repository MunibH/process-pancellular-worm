"""splineval: assess worm-centerline ("spline") estimators for g5ht confocal masks (stage-1 step 7).

Importing this package pins BLAS to one thread (login-node slice: 4 CPUs / 10 GB) *before* numpy
is imported. Methods live in :mod:`splineval.methods`, no-ground-truth metrics in
:mod:`splineval.metrics`, synthetic ground truth in :mod:`splineval.synthetic`.
"""
import os as _os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

from .io import DATA_ROOT, DEFAULT_DATASETS, PROCESSING_DIR, PROJECT_DIR, SplineDataset, find_datasets  # noqa: E402
from .methods import DEFAULTS, METHODS, CenterlineResult, list_methods, run_method, run_methods  # noqa: E402

__all__ = ["DATA_ROOT", "DEFAULT_DATASETS", "PROCESSING_DIR", "PROJECT_DIR", "SplineDataset", "find_datasets",
           "DEFAULTS", "METHODS", "CenterlineResult", "list_methods", "run_method", "run_methods"]
