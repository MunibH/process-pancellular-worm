"""Canonical locations inside the g5ht repository.

Everything is resolved relative to this file, so the repository can be cloned/moved anywhere
(local workstation or cluster) without editing hard-coded ``/home/<user>/...`` paths.

Environment overrides:
    G5HT_DATASETS   path to an alternative datasets.txt registry
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PIPELINE_DIR = REPO_ROOT / "g5ht-pipeline"
ANALYSIS_DIR = REPO_ROOT / "g5ht-analysis"
WHOLISTIC_DIR = REPO_ROOT / "wholistic_registration"

# Single dataset registry shared by every stage (pipeline, WHOLISTIC, preprocessing).
DATASETS_TXT = Path(os.environ.get("G5HT_DATASETS", PIPELINE_DIR / "datasets.txt"))

# Camera noise reference stack used for denoising in shear correction / validation.
NOISE_TIF = PIPELINE_DIR / "noise" / "noise_111125.tif"

# Model weights for confocal-MIP (DeepLab) and NIR (U-Net) worm segmentation.
SEGMENT_DIR = PIPELINE_DIR / "segment"
