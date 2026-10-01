"""Dataset-registry helpers for g5ht-analysis.

Thin re-export of :mod:`g5ht_common` (shared with g5ht-pipeline / wholistic_registration) so
existing ``utils.parse_datasets(...)`` / ``utils.get_output_dir(...)`` calls keep working.
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from g5ht_common.datasets import get_output_dir, parse_datasets  # noqa: E402,F401
from g5ht_common.paths import DATASETS_TXT  # noqa: E402,F401
