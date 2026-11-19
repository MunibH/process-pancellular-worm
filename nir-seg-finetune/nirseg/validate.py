"""Validation against labelled frames, comparing one or more weight files.

Inference runs the way the pipeline runs it (per-frame z-score of the full unpadded
frame, sigmoid, threshold), so the numbers carry over to g5ht-pipeline.

Outputs (in out_dir):
  per_frame.csv            one row per (model, frame): metrics.frame_metrics + failure flag
  by_recording.csv         per (model, recording) means / failure rate
  overall.csv              per model, frames pooled and recording-averaged
  paired.csv               per recording: model - reference deltas (if >1 model)
  thresholds.csv           Dice vs threshold per model (pooled over frames)
  by_recording.png, thresholds.png, paired.png, worst_<model>.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import read_gray
from .metrics import dice_vs_threshold, frame_metrics, is_failure
from .model import load_unet, pick_device, predict_proba

THRESHOLDS = np.round(np.arange(0.1, 0.91, 0.05), 2)
KEY_METRICS = ["dice", "dice_clean", "boundary_f1", "hd95_px", "centerline_dist_px",
               "skel_len_rel_err", "n_components", "failure"]


def evaluate_model(model, rows, device, preprocess="zscore", threshold=0.5, progress=True):
    """Per-frame metrics + per-frame Dice-vs-threshold curve for one model."""
    recs, curves = [], []
    it = rows.itertuples(index=False)
    if progress:
        from tqdm import tqdm
        it = tqdm(it, total=len(rows), unit="frame", leave=False)
    for r in it:
        img = read_gray(r.image_path)
        gt = read_gray(r.mask_path) > 127
        prob = predict_proba(model, img, device, preprocess)
        m = frame_metrics(prob > threshold, gt)
        m["failure"] = is_failure(m)
        m["mean_prob_fg"] = float(prob[prob > threshold].mean()) if (prob > threshold).any() else np.nan
        recs.append({"sample_id": r.sample_id, "dataset": r.dataset, "frame": r.frame, **m})
        curves.append(dice_vs_threshold(prob, gt, THRESHOLDS))
    return pd.DataFrame(recs), np.asarray(curves)


def _summaries(pf):
    by_rec = pf.groupby(["model", "dataset"]).agg(n=("sample_id", "size"), **{
        k: (k, "mean") for k in KEY_METRICS}).reset_index()
    pooled = pf.groupby("model").agg(n=("sample_id", "size"),
                                     dice_p05=("dice_clean", lambda x: np.nanpercentile(x, 5)),
                                     centerline_median_px=("centerline_dist_px", "median"),
                                     **{k: (k, "mean") for k in KEY_METRICS})
    rec_avg = by_rec.groupby("model")[KEY_METRICS].mean().add_suffix("_recavg")
    return by_rec, pooled.join(rec_avg)


def _paired(by_rec, reference):
    piv = by_rec.pivot(index="dataset", columns="model")
    rows = []
    for model in by_rec["model"].unique():
        if model == reference:
            continue
        for metric in ("dice_clean", "boundary_f1", "centerline_dist_px", "failure"):
            d = piv[(metric, model)] - piv[(metric, reference)]
            better = (d < 0) if metric in ("centerline_dist_px", "failure") else (d > 0)
            rows.append({"model": model, "reference": reference, "metric": metric,
                         "mean_delta": d.mean(), "n_recordings": int(d.notna().sum()),
                         "n_improved": int(better.sum()),
                         "n_worse": int(((~better) & (d != 0) & d.notna()).sum()),
                         **{f"delta:{k}": v for k, v in d.items()}})
    return pd.DataFrame(rows)


def run_validation(weights, rows, out_dir, device=None, preprocess="zscore", threshold=0.5,
                   reference=None, gallery_k=12):
    """weights: {name: path}. rows: manifest rows (needs image_path/mask_path/dataset)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(device) if not isinstance(device, torch.device) else device
    reference = reference or next(iter(weights))
    rows = rows.reset_index(drop=True)

    frames, curves = [], {}
    for name, path in weights.items():
        print(f"[{name}] {path}  ({len(rows)} frames)")
        model = load_unet(path, device)
        pf, cv = evaluate_model(model, rows, device, preprocess, threshold)
        frames.append(pf.assign(model=name, weights=str(path)))
        curves[name] = cv
        del model
    pf = pd.concat(frames, ignore_index=True)
    pf.to_csv(out / "per_frame.csv", index=False)
    by_rec, overall = _summaries(pf)
    by_rec.to_csv(out / "by_recording.csv", index=False)
    overall.to_csv(out / "overall.csv")
    th = pd.DataFrame({name: c.mean(axis=0) for name, c in curves.items()}, index=THRESHOLDS)
    th.index.name = "threshold"
    th.to_csv(out / "thresholds.csv")
    paired = _paired(by_rec, reference) if len(weights) > 1 else pd.DataFrame()
    if len(paired):
        paired.to_csv(out / "paired.csv", index=False)

    from . import figures
    figures.plot_by_recording(by_rec, out / "by_recording.png")
    figures.plot_thresholds(th, threshold, out / "thresholds.png")
    if len(weights) > 1:
        figures.plot_paired(pf, reference, out / "paired.png")
    for name, path in weights.items():
        worst = pf[pf["model"] == name].nsmallest(gallery_k, "dice_clean")
        figures.prediction_gallery(worst, rows, path, device, preprocess, threshold,
                                   out / f"worst_{name}.png", title=f"{name}: lowest dice_clean")

    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 4):
        print(overall[["n", "dice", "dice_clean", "dice_p05", "boundary_f1", "centerline_dist_px",
                       "centerline_median_px", "failure", "dice_clean_recavg"]].to_string())
        if len(paired):
            print(paired[["model", "reference", "metric", "mean_delta", "n_recordings",
                          "n_improved", "n_worse"]].to_string(index=False))
        best_t = th.idxmax()
        print("best threshold (pooled Dice): " + ", ".join(f"{k}={v}" for k, v in best_t.items()))
    print(f"-> {out}")
    return {"per_frame": pf, "by_recording": by_rec, "overall": overall,
            "paired": paired, "thresholds": th}
