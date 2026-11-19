"""Default locations. Every CLI command takes flags that override these."""
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent

# raw recordings: <DATA_DIR>/<yyyymmdd>/<dataset>.h5 (dataset 'img_nir', uint8 (T, 732, 968))
DATA_DIR = Path("/orcd/data/flavell/001/g5ht/DATA")

# Label root: one sub-directory per recording holding <frame>.png + <frame>.json
# (labelme polygons, cleaned by hand). Dirs starting with '_' or 'unlabeled_' are skipped.
LABEL_ROOT = Path("/orcd/data/flavell/001/munib/nir_seg_training_data/nir_seg_training_data")

# raw frames extracted for SAM (step 1 output / step 2 input)
RAW_FRAMES_DIR = Path("/orcd/data/flavell/001/munib/nir_seg_training_data/raw_frames")

# curated dataset written by `nirseg build`: images/, masks/, manifest.csv, qc/
CURATED_DIR = Path("/orcd/data/flavell/001/munib/nir_seg_training_data/curated")

# weights used by g5ht-pipeline (nir/params.py -> segmentation_weights)
PIPELINE_SEGMENT_DIR = Path("/home/munib/code/g5ht/g5ht-pipeline/segment")
PRETRAINED_WEIGHTS = PIPELINE_SEGMENT_DIR / "worm_segmentation_best_weights_0310.pt"
FINETUNED_WEIGHTS = PIPELINE_SEGMENT_DIR / "worm_segmentation_best_weights_FINETUNED.pt"

SAM_CHECKPOINT = Path("/home/munib/code/SegElegan/network/sam_vit_h_4b8939.pth")
# interpreter that has `segment_anything`; used when the current one does not
SAM_PYTHON = Path("/home/munib/code/SegElegan/.venv/bin/python")

# bookkeeping that lives next to the labels (dirs starting with '_' are not datasets):
#   _sam_raw/<ds>/<frame>.json   untouched SAM output (to tell hand edits apart)
#   _handoff/outbox|inbox|backups, _handoff/reviewed.csv   labelme round trips
#   _splits.json                 recording -> train | val | test
SAM_RAW_DIR = LABEL_ROOT / "_sam_raw"
HANDOFF_DIR = LABEL_ROOT / "_handoff"
SPLITS_FILE = LABEL_ROOT / "_splits.json"

RUNS_DIR = PKG_ROOT / "runs"


def list_recordings(data_dir=DATA_DIR):
    """Every <data_dir>/<yyyymmdd>/<dataset>.h5 (two directory levels, nothing deeper)."""
    out = []
    for d in sorted(Path(data_dir).iterdir()):
        if d.is_dir() and d.name.isdigit():
            out += [p.stem for p in sorted(d.glob("*.h5")) if p.stem.startswith("date-")]
    return out


def h5_for_dataset(dataset, data_dir=DATA_DIR):
    """<data_dir>/<yyyymmdd>/<dataset>.h5 from a 'date-YYYYMMDD_...' dataset name."""
    date = dataset.split("_")[0].split("-")[1]
    return Path(data_dir) / date / f"{dataset}.h5"
