"""Step 2 - SAM automatic masks -> one worm polygon per frame -> labelme JSON for cleanup.

Ported from SegElegan/SAM.ipynb. Needs the `segment_anything` package (installed in
SegElegan's venv, not in g5ht-pipeline's), so run this stage with:

    /home/munib/code/SegElegan/.venv/bin/python -m nirseg sam --dataset <name>

Input : <raw_root>/<dataset>/*.png         (from `nirseg extract`)
Output: <label_root>/<dataset>/<frame>.png + <frame>.json   (open this dir in labelme)
        <label_root>/_sam_previews/<dataset>/<frame>.png      (overlay, optional)

After this, fix the polygons by hand in labelme, then run `nirseg build`.
"""
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .labelme_io import masks_to_labelme
from .worm_filter import WORM_PARAMS, select_worm_masks

SAM_GENERATOR_KW = dict(
    points_per_side=16,          # 256 prompts; plenty for one worm per frame
    pred_iou_thresh=0.85,
    stability_score_thresh=0.85,  # below SAM's 0.95 default to keep faint worms
)


def preprocess_for_sam(image):
    """Grayscale + mild CLAHE -> 3-channel RGB (what SAM expects)."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def build_mask_generator(checkpoint, device=None, model_type="vit_h", params=WORM_PARAMS):
    import torch
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    if not Path(checkpoint).exists():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint)).to(device)
    return SamAutomaticMaskGenerator(model=sam, min_mask_region_area=int(params["min_area"] / 3),
                                     **SAM_GENERATOR_KW)


def _save_preview(path, rgb, raw_masks, worm_masks):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(rgb); ax[0].set_title("SAM input (CLAHE)")
    lab = np.zeros(rgb.shape[:2], np.int32)
    for k, m in enumerate(raw_masks, 1):
        lab[m["segmentation"]] = k
    ax[1].imshow(rgb); ax[1].imshow(np.ma.masked_equal(lab, 0), cmap="tab20", alpha=0.5)
    ax[1].set_title(f"raw SAM masks ({len(raw_masks)})")
    ax[2].imshow(rgb)
    for m in worm_masks:
        ax[2].contour(m["segmentation"], levels=[0.5], colors=["#eb6834"], linewidths=1.5)
    ax[2].set_title("kept worm" if worm_masks else "NO WORM KEPT")
    for a in ax:
        a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def label_dataset(dataset, raw_root, label_root, checkpoint, params=WORM_PARAMS,
                  frames=None, overwrite=False, previews=True, generator=None):
    """Run SAM + worm filtering over <raw_root>/<dataset>/*.png and write labelme files.

    Frames that already have a JSON in <label_root>/<dataset>/ are skipped unless
    `overwrite` (which would discard hand edits). A copy of every SAM JSON goes to
    <label_root>/_sam_raw/<dataset>/ so hand edits can be told apart later.
    """
    src = Path(raw_root) / dataset
    dst = Path(label_root) / dataset
    raw_dir = Path(label_root) / "_sam_raw" / dataset
    prev = Path(label_root) / "_sam_previews" / dataset
    pngs = sorted(src.glob("*.png"), key=lambda p: (len(p.stem), p.stem))
    if frames is not None:
        keep = {f"{int(f)}" for f in frames}
        pngs = [p for p in pngs if p.stem in keep]
    todo = [p for p in pngs if overwrite or not (dst / f"{p.stem}.json").exists()]
    print(f"{dataset}: {len(pngs)} raw frames, {len(todo)} need SAM")
    if not todo:
        return dst
    for d in (dst, raw_dir) + ((prev,) if previews else ()):
        d.mkdir(parents=True, exist_ok=True)
    gen = generator or build_mask_generator(checkpoint, params=params)

    n_empty = 0
    from tqdm.auto import tqdm
    for p in tqdm(todo, desc=dataset, unit="img"):
        out_json = dst / f"{p.stem}.json"
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        rgb = preprocess_for_sam(img)
        raw = gen.generate(rgb)
        worms = select_worm_masks(raw, params)
        n_empty += not worms
        cv2.imwrite(str(dst / p.name), img)
        masks_to_labelme([w["segmentation"] for w in worms], p.name, img.shape, out_json)
        shutil.copy2(out_json, raw_dir / out_json.name)
        if previews:
            _save_preview(prev / p.name, rgb, raw, worms)
    print(f"{dataset}: {len(todo)} frames labelled, {n_empty} with no worm kept -> {dst}")
    return dst


def sam_available():
    import importlib.util
    return importlib.util.find_spec("segment_anything") is not None


def run_sam(datasets, raw_root, label_root, checkpoint, overwrite=False, previews=True,
            sam_python=None):
    """SAM-label several recordings, loading the model once.

    If this interpreter lacks `segment_anything` (g5ht-pipeline's venv does), the work
    is handed to `sam_python -m nirseg sam` per dataset, streaming its output.
    """
    datasets = [datasets] if isinstance(datasets, str) else list(datasets)
    if sam_available():
        gen = None
        for ds in datasets:
            todo = [p for p in (Path(raw_root) / ds).glob("*.png")
                    if overwrite or not (Path(label_root) / ds / f"{p.stem}.json").exists()]
            if todo and gen is None:
                gen = build_mask_generator(checkpoint)
            label_dataset(ds, raw_root, label_root, checkpoint, overwrite=overwrite,
                          previews=previews, generator=gen)
        return
    if sam_python is None or not Path(sam_python).exists():
        raise RuntimeError("segment_anything is not importable here and no sam_python given")
    pkg_root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "PYTHONPATH": str(pkg_root), "MPLBACKEND": "Agg",
           "PYTHONUNBUFFERED": "1"}
    for ds in datasets:
        cmd = [str(sam_python), "-m", "nirseg", "sam", "--dataset", ds, "--raw-root", str(raw_root),
               "--label-root", str(label_root), "--checkpoint", str(checkpoint)]
        cmd += ["--overwrite"] * overwrite + ["--no-previews"] * (not previews)
        print("$", " ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd, cwd=pkg_root, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise RuntimeError(f"SAM failed for {ds} (exit {proc.returncode})")
