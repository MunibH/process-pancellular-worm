"""Step 3 - curate hand-cleaned labelme folders into one training dataset.

Replaces combine_data.ps1 + the mask-making cells of segment/finetune_nir_segment.ipynb.
Unlike the old `image_000123.png` renaming, every sample keeps its recording and frame,
so splits can be done by recording (no near-duplicate frames leaking into validation).

Input : <label_root>/<dataset>/<frame>.png + <frame>.json  (dirs starting with '_' or
        'unlabeled_' are ignored)
Output: <out>/images/<dataset>__<frame>.png       grayscale uint8
        <out>/masks/<dataset>__<frame>_mask.png   uint8 {0,255}
        <out>/manifest.csv                        one row per sample + QC columns
        <out>/qc/<dataset>.png                    contact sheet of every label overlay
        <out>/qc/summary.csv                      per-recording counts / flags
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .handoff import reviewed_frames
from .labelme_io import labelme_to_mask
from .metrics import n_components

# fg-fraction bounds for a single adult worm in a 732x968 frame (flag only, not excluded)
FG_FRAC_RANGE = (0.005, 0.10)
EXCLUDE_FLAGS = ("missing_json", "empty_mask", "size_mismatch", "unreadable")


def list_label_dirs(label_root, datasets=None):
    dirs = [d for d in sorted(Path(label_root).iterdir())
            if d.is_dir() and not d.name.startswith(("_", "unlabeled_", "combined"))
            and d.name not in ("images", "masks")]
    if datasets:
        want = set(datasets)
        dirs = [d for d in dirs if d.name in want]
        missing = want - {d.name for d in dirs}
        if missing:
            raise FileNotFoundError(f"no label dir for: {sorted(missing)}")
    return dirs


def _frame_key(p):
    return (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem)


def build_dataset(label_root, out_dir, datasets=None, keep_flagged=False, sheets=True,
                  require_review=True):
    """require_review: exclude SAM labels that were never reviewed (flag `not_reviewed`)."""
    out = Path(out_dir)
    exclude = EXCLUDE_FLAGS + (("not_reviewed",) if require_review else ())
    reviewed = reviewed_frames(label_root)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "qc").mkdir(exist_ok=True)

    rows = []
    for d in list_label_dirs(label_root, datasets):
        thumbs = []
        for png in sorted(d.glob("*.png"), key=_frame_key):
            sid = f"{d.name}__{png.stem}"
            row = {"sample_id": sid, "dataset": d.name, "frame": png.stem,
                   "image": f"images/{sid}.png", "mask": f"masks/{sid}_mask.png",
                   "source_png": str(png)}
            flags = []
            img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
            js = png.with_suffix(".json")
            if (Path(label_root) / "_sam_raw" / d.name / f"{png.stem}.json").exists() and \
                    png.stem not in reviewed.get(d.name, set()):
                flags.append("not_reviewed")
            if img is None:
                flags.append("unreadable")
            elif not js.exists():
                flags.append("missing_json")
            else:
                mask, info = labelme_to_mask(js)
                row.update(height=img.shape[0], width=img.shape[1],
                           n_polygons=info["n_polygons"])
                if info["n_skipped_shapes"]:
                    flags.append("non_polygon_shapes")
                if info["json_hw"] != img.shape[:2]:
                    flags.append("size_mismatch")
                fg = float(mask.mean())
                ncomp = n_components(mask)
                row.update(fg_frac=fg, n_components=ncomp,
                           touches_border=bool(mask[[0, -1]].any() or mask[:, [0, -1]].any()))
                if fg == 0:
                    flags.append("empty_mask")
                elif not FG_FRAC_RANGE[0] <= fg <= FG_FRAC_RANGE[1]:
                    flags.append("fg_frac_outlier")
                if ncomp > 1:
                    flags.append("multi_component")
                if "size_mismatch" not in flags:
                    dst_img = out / row["image"]
                    if not dst_img.exists() or dst_img.stat().st_mtime < png.stat().st_mtime:
                        cv2.imwrite(str(dst_img), img)
                    cv2.imwrite(str(out / row["mask"]), mask * 255)
                    if sheets:
                        thumbs.append((png.stem, img, mask, flags))
            row["flags"] = ";".join(flags)
            row["excluded"] = (not keep_flagged) and any(f in exclude for f in flags)
            rows.append(row)
        if sheets and thumbs:
            _contact_sheet(thumbs, out / "qc" / f"{d.name}.png", d.name)
        n_d = sum(r["dataset"] == d.name for r in rows)
        print(f"  {d.name}: {n_d} frames")

    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False)
    summ = (man.assign(flagged=man["flags"].astype(bool))
            .groupby("dataset").agg(n=("sample_id", "size"), excluded=("excluded", "sum"),
                                    flagged=("flagged", "sum"), fg_frac_median=("fg_frac", "median")))
    summ.to_csv(out / "qc" / "summary.csv")
    print(summ.to_string())
    print(f"{len(man)} samples ({int(man['excluded'].sum())} excluded) -> {out/'manifest.csv'}")
    flagged = man[man["flags"].astype(bool)]
    if len(flagged):
        print(f"{len(flagged)} flagged samples (see manifest 'flags'): "
              f"{flagged['flags'].str.split(';').explode().value_counts().to_dict()}")
    return man


def _contact_sheet(thumbs, path, title, ncol=10, scale=0.2):
    """Downsampled image grid with the label outline; flagged frames get a red title."""
    import matplotlib.pyplot as plt
    n = len(thumbs)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.9, nrow * 1.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (frame, img, mask, flags) in zip(axes.flat, thumbs):
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        msmall = cv2.resize(mask, small.shape[::-1], interpolation=cv2.INTER_NEAREST)
        ax.imshow(small, cmap="gray")
        if msmall.any():
            ax.contour(msmall, levels=[0.5], colors=["#eb6834"], linewidths=0.8)
        ax.set_title(frame + (" !" if flags else ""), fontsize=7,
                     color="#c0392b" if flags else "#333333")
    fig.suptitle(f"{title}  (n={n}; '!' = QC flag, see manifest.csv)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def load_manifest(curated_dir, include_excluded=False):
    man = pd.read_csv(Path(curated_dir) / "manifest.csv", dtype={"frame": str})
    man["flags"] = man["flags"].fillna("")
    if not include_excluded:
        man = man[~man["excluded"].astype(bool)].reset_index(drop=True)
    man["image_path"] = [str(Path(curated_dir) / p) for p in man["image"]]
    man["mask_path"] = [str(Path(curated_dir) / p) for p in man["mask"]]
    return man
