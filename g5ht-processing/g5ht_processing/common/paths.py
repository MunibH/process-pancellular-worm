"""Canonical locations of the g5ht-processing project and its resources.

Everything is resolved relative to this file, so the checkout can live anywhere.

Environment overrides:
    G5HT_DATASETS       alternative datasets.txt registry
    G5HT_DATA_ROOT      root of the recordings (default /orcd/data/flavell/001/g5ht/DATA)
    WHOLISTIC_DIR       checkout of wholistic_registration (default <repo>/wholistic_registration)
    G5HT_REG_EVAL_DIR   registration benchmark outputs (default <repo>/registration_evaluation_outputs,
                        shared with the old g5ht-pipeline so existing selected_preset.json files are found)
"""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]      # .../g5ht_processing
PROJECT_DIR = PACKAGE_DIR.parent                       # .../g5ht-processing
REPO_ROOT = PROJECT_DIR.parent                         # .../g5ht  (sibling checkouts live here)

DATASETS_TXT = Path(os.environ.get("G5HT_DATASETS", PROJECT_DIR / "datasets.txt"))
DATA_ROOT = Path(os.environ.get("G5HT_DATA_ROOT", "/orcd/data/flavell/001/g5ht/DATA"))

RESOURCES_DIR = PROJECT_DIR / "resources"
MODELS_DIR = PROJECT_DIR / "models"
NOISE_TIF = RESOURCES_DIR / "noise_111125.tif"                 # camera noise reference (denoising)
ELASTIX_TEMPLATE_3D = RESOURCES_DIR / "template_3d.txt"        # channel-alignment parameter template
DEEPLAB_WEIGHTS = MODELS_DIR / "deeplab_v3p_resnet50_20251109.pth"          # confocal MIP segmentation
NIR_UNET_WEIGHTS = MODELS_DIR / "worm_segmentation_best_weights_FINETUNED.pt"  # NIR worm segmentation

WHOLISTIC_DIR = Path(os.environ.get("WHOLISTIC_DIR", REPO_ROOT / "wholistic_registration"))
REG_EVAL_DIR = Path(os.environ.get("G5HT_REG_EVAL_DIR", REPO_ROOT / "registration_evaluation_outputs"))

SLURM_DIR = PROJECT_DIR / "slurm"
SLURM_LOG_DIR = SLURM_DIR / "logs"
SLURM_MANIFEST_DIR = SLURM_DIR / "manifests"
