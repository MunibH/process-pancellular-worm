"""Label-free QC of one or more weight files on a whole (or part of a) recording.

Labelled frames are few; failures in the pipeline show up as frames where the mask is
empty, fragmented, jumps in size, or flickers between frames. This streams frames from
the .h5 (chunked, never the whole stack) and, per frame and model, records:

  area_raw, n_components, largest_frac (largest component / all fg pixels),
  area_clean, skel_px, iou_prev (clean mask vs previous sampled frame),
  mean_prob (confidence inside the mask), uncertain_frac (0.2<p<0.8 pixels / area)

Flags: empty, fragmented (largest_frac < 0.95), area_jump (|area - rolling median| >
5 MAD), skel_jump (same on skel_px), flicker (iou_prev < 0.6, only meaningful for
step <= ~3). When 2+ models are given, `disagree` = IoU between models' clean masks < 0.8.

Outputs: qc_frames.csv, qc_summary.csv, qc_traces.png and hard_frames.csv (flagged
frames, one per `min_gap` frames) -> feed to `nirseg extract --frames-csv` to label them.
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from .metrics import clean_mask, iou, n_components, skeleton
from .model import load_unet, pick_device
from .preprocess import preprocess_nir


@torch.no_grad()
def _probs(model, frames_u8, device, preprocess, batch=8):
    out = []
    for i in range(0, len(frames_u8), batch):
        x = np.stack([preprocess_nir(f, preprocess) for f in frames_u8[i:i + batch]])
        t = torch.from_numpy(x.astype(np.float32))[:, None].to(device)
        out.append(torch.sigmoid(model(t))[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def _robust_jump(x, win=51, k=5.0):
    s = pd.Series(x, dtype=float)
    med = s.rolling(win, center=True, min_periods=5).median()
    mad = (s - med).abs().rolling(win, center=True, min_periods=5).median()
    return ((s - med).abs() > k * 1.4826 * mad.clip(lower=1e-6)).to_numpy()


def video_qc(h5_path, weights, out_dir, start=0, stop=None, step=1, n=None, chunk=64,
             device=None, preprocess="zscore", threshold=0.5, min_gap=50):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(device)
    models = {k: load_unet(p, device) for k, p in weights.items()}
    with h5py.File(h5_path, "r") as f:
        ds = f["img_nir"]
        stop = ds.shape[0] if stop is None else min(stop, ds.shape[0])
        idx = (np.unique(np.linspace(start, stop - 1, n).astype(int)) if n
               else np.arange(start, stop, step))
        print(f"{Path(h5_path).name}: {len(idx)} frames ({idx[0]}..{idx[-1]})")
        rows, prev = [], {k: None for k in models}
        between = {}
        from tqdm import tqdm
        for c0 in tqdm(range(0, len(idx), chunk), unit="chunk"):
            ii = idx[c0:c0 + chunk]
            # one slab read when the sampled frames are dense, point reads when sparse
            span = ii[-1] - ii[0] + 1
            frames = ds[ii[0]:ii[-1] + 1][ii - ii[0]] if span <= 4 * len(ii) else ds[ii.tolist()]
            probs = {k: _probs(m, frames, device, preprocess) for k, m in models.items()}
            for j, fi in enumerate(ii):
                cleans = {}
                for k in models:
                    p = probs[k][j]
                    raw = p > threshold
                    cm = clean_mask(raw)
                    cleans[k] = cm
                    a = int(raw.sum())
                    rows.append({
                        "model": k, "frame": int(fi), "area_raw": a,
                        "n_components": n_components(raw),
                        "largest_frac": cm.sum() / a if a else np.nan,
                        "area_clean": int(cm.sum()), "skel_px": int(skeleton(cm).sum()),
                        "iou_prev": iou(cm, prev[k]) if prev[k] is not None else np.nan,
                        "mean_prob": float(p[raw].mean()) if a else np.nan,
                        "uncertain_frac": float(((p > 0.2) & (p < 0.8)).sum() / max(a, 1)),
                    })
                    prev[k] = cm
                if len(models) > 1:
                    ks = list(models)
                    between[int(fi)] = min(iou(cleans[ks[0]], cleans[b]) for b in ks[1:])

    df = pd.DataFrame(rows)
    parts = []
    for k, g in df.groupby("model", sort=False):
        g = g.sort_values("frame").copy()
        g["flag_empty"] = g["area_raw"] == 0
        g["flag_fragmented"] = g["largest_frac"] < 0.95
        g["flag_area_jump"] = _robust_jump(g["area_clean"].to_numpy())
        g["flag_skel_jump"] = _robust_jump(g["skel_px"].to_numpy())
        g["flag_flicker"] = g["iou_prev"] < 0.6
        parts.append(g)
    df = pd.concat(parts, ignore_index=True)
    flag_cols = [c for c in df if c.startswith("flag_")]
    df["any_flag"] = df[flag_cols].any(axis=1)
    if between:
        df["iou_between_models"] = df["frame"].map(between)
        df["flag_disagree"] = df["iou_between_models"] < 0.8
        df["any_flag"] |= df["flag_disagree"]
        flag_cols.append("flag_disagree")
    df.to_csv(out / "qc_frames.csv", index=False)

    summ = df.groupby("model", sort=False).agg(
        n=("frame", "size"), **{c: (c, "mean") for c in flag_cols + ["any_flag"]},
        area_clean_cv=("area_clean", lambda x: x.std() / max(x.mean(), 1)),
        skel_px_median=("skel_px", "median"), iou_prev_median=("iou_prev", "median"))
    summ.to_csv(out / "qc_summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 4):
        print("fraction of frames flagged:\n" + summ.to_string())

    hard = df[df["any_flag"]].groupby("frame")[flag_cols].any().reset_index()
    keep, last = [], -10 ** 9
    for f in hard["frame"]:
        if f - last >= min_gap:
            keep.append(f); last = f
    hard = hard[hard["frame"].isin(keep)]
    hard.to_csv(out / "hard_frames.csv", index=False)
    print(f"{len(hard)} hard frames (>= {min_gap} apart) -> {out/'hard_frames.csv'}")

    from .figures import plot_video_qc
    plot_video_qc(df, out / "qc_traces.png", title=Path(h5_path).stem)
    return df, summ
