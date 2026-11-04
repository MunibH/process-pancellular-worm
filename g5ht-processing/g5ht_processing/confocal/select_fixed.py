"""Step 10 (fixed frame): choose the reference volume everything is registered to.

All warped frames are ranked by a composite of straightness (end-to-end / arc length of the
spline), sharpness (``sharpness.csv`` from z selection), RFP representativeness (ZNCC of the
frame's RFP MIP vs the temporal-mean MIP), z coverage (``z_selection.csv`` ``n_usable``; weight 0 by
default) and a temporal prior centred on the middle of the recording. The top candidates are
copied to ``potential_fixed/`` with a z-slice montage, the top-3 are re-ranked by how well a
sample of frames registers to them (rigid+affine ZNCC), and the winner becomes
``fixed_NNNN.tif`` / ``fixed_mask_NNNN.tif``.

Manual control: a ``fixed_frame.txt`` containing one volume number pins the choice; an existing
``fixed_NNNN.tif`` is kept on re-runs unless ``force``.
"""
from __future__ import annotations

import glob
import json
import os
import shutil

import numpy as np
import pandas as pd
import tifffile
from tqdm import tqdm

from ..common.datasets import Dataset
from ..common.tifs import tif_indices, tif_path

DEFAULT_WEIGHTS = {"straightness": 0.35, "sharpness": 0.2, "zncc": 0.35, "z_coverage": 0.0, "temporal": 0.1}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def compute_straightness(oriented_path):
    """{volume: end-to-end / arc-length} of each oriented spline (0 for empty splines)."""
    with open(oriented_path) as f:
        oriented = json.load(f)
    out = {}
    for k, pts in oriented.items():
        arr = np.asarray(pts, np.float64)
        if arr.ndim != 2 or len(arr) < 2:
            out[int(k)] = 0.0
            continue
        arc = np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1))
        out[int(k)] = float(np.linalg.norm(arr[-1] - arr[0]) / arc) if arc > 0 else 0.0
    return out


def compute_mean_rfp_mip(warped_dir, frames, subsample=10):
    """Temporal-mean RFP MIP over every ``subsample``-th warped volume."""
    total, count = None, 0
    for idx in tqdm(list(frames)[::subsample], desc="Computing mean RFP MIP"):
        p = tif_path(warped_dir, idx)
        if not os.path.exists(p):
            continue
        mip = tifffile.imread(p)[:, 1].astype(np.float64).max(axis=0)
        total = mip if total is None else total + mip
        count += 1
    if count == 0:
        raise RuntimeError(f"No warped TIFs found in {warped_dir}")
    return total / count


def compute_zncc(a, b):
    """Zero-normalized cross-correlation of two arrays."""
    a = a.ravel().astype(np.float64) - a.mean()
    b = b.ravel().astype(np.float64) - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0


def compute_rfp_zncc(warped_dir, frames, mean_mip):
    out = {}
    for idx in tqdm(frames, desc="Computing RFP ZNCC"):
        p = tif_path(warped_dir, idx)
        out[idx] = compute_zncc(tifffile.imread(p)[:, 1].astype(np.float64).max(axis=0), mean_mip) if os.path.exists(p) else 0.0
    return out


def load_sharpness(csv):
    df = pd.read_csv(csv, index_col="frame")
    return {int(f): float(v) for f, v in df.mean(axis=1).items()}


def load_z_coverage(csv):
    df = pd.read_csv(csv, index_col="frame")
    return {int(f): int(r["n_usable"]) for f, r in df.iterrows()}


def compute_temporal_bias(frames):
    """Gaussian prior (sigma = N/6) on each frame's *position* in the recording, in [0, 1]."""
    n = len(frames)
    center, sigma = (n - 1) / 2.0, (n / 6.0 if n else 1.0)
    return {int(v): float(np.exp(-0.5 * ((pos - center) / sigma) ** 2)) for pos, v in enumerate(frames)}


def minmax_normalize(values):
    arr = np.asarray(values, np.float64)
    lo, hi = arr.min(), arr.max()
    return np.ones_like(arr) if hi - lo < 1e-12 else (arr - lo) / (hi - lo)


def rank_frames(dataset_dir, *, n_candidates=10, subsample_mean=10, weights=None, sharpness_floor_pct=10):
    """Score and rank all warped frames; returns the top ``n_candidates`` as a DataFrame."""
    weights = weights or DEFAULT_WEIGHTS
    oriented, sharp_csv, z_csv = (os.path.join(dataset_dir, n) for n in ("oriented.json", "sharpness.csv", "z_selection.csv"))
    warped_dir = os.path.join(dataset_dir, "warped")
    for p in (oriented, sharp_csv, z_csv, warped_dir):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file/directory not found: {p}")
    print("Computing straightness...")
    straightness = compute_straightness(oriented)
    frames = sorted(straightness)
    print(f"  {len(frames)} frames")
    sharpness = load_sharpness(sharp_csv)
    z_cov = load_z_coverage(z_csv)
    print("Computing mean RFP MIP (subsampled)...")
    mean_mip = compute_mean_rfp_mip(warped_dir, frames, subsample=subsample_mean)
    zncc = compute_rfp_zncc(warped_dir, frames, mean_mip)
    temporal = compute_temporal_bias(frames)
    df = pd.DataFrame({"frame": frames,
                       "straightness": [straightness.get(f, 0.0) for f in frames],
                       "sharpness": [sharpness.get(f, 0.0) for f in frames],
                       "zncc": [zncc.get(f, 0.0) for f in frames],
                       "n_usable": [z_cov.get(f, 0) for f in frames],
                       "temporal_weight": [temporal.get(f, 0.0) for f in frames]})
    keep = (df["sharpness"].values >= np.percentile(df["sharpness"].values, sharpness_floor_pct)) & (df["straightness"].values > 0)
    df = df[keep].copy()
    if len(df) == 0:
        raise RuntimeError("All frames were filtered out. Try lowering sharpness_floor_pct.")
    for col in ["straightness", "sharpness", "zncc", "n_usable", "temporal_weight"]:
        df[f"{col}_norm"] = minmax_normalize(df[col].values)
    df["composite_score"] = (weights["straightness"] * df["straightness_norm"] + weights["sharpness"] * df["sharpness_norm"]
                             + weights["zncc"] * df["zncc_norm"] + weights["z_coverage"] * df["n_usable_norm"]
                             + weights["temporal"] * df["temporal_weight_norm"])
    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df.head(n_candidates)


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
def make_montage(dataset_dir, candidates_df, n_zslices=9, output_name="fixed_frame_montage.png"):
    """One row per candidate, evenly spaced RFP z-slices as columns."""
    import matplotlib.pyplot as plt

    warped_dir = os.path.join(dataset_dir, "warped")
    fig, axes = plt.subplots(len(candidates_df), n_zslices, figsize=(n_zslices * 3, len(candidates_df) * 1.8), squeeze=False)
    for r, (_, row) in enumerate(candidates_df.iterrows()):
        frame = int(row["frame"])
        rfp = tifffile.imread(tif_path(warped_dir, frame))[:, 1]
        for c, z in enumerate(np.linspace(0, rfp.shape[0] - 1, n_zslices, dtype=int)):
            ax = axes[r, c]
            ax.imshow(rfp[z], cmap="gray", vmin=0, vmax=np.percentile(rfp, 99.5))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"#{row['rank']}: f{frame}\n({row['composite_score']:.3f})", fontsize=8)
            if r == 0:
                ax.set_title(f"z={z}", fontsize=8)
    plt.tight_layout()
    out = os.path.join(dataset_dir, output_name)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Montage saved: {out}")
    return out


def copy_candidates(dataset_dir, candidates_df):
    """Copy candidate volumes + masks to ``potential_fixed/fixed_NNNN.tif`` / ``fixed_mask_NNNN.tif``."""
    out = os.path.join(dataset_dir, "potential_fixed")
    os.makedirs(out, exist_ok=True)
    for _, row in candidates_df.iterrows():
        fn = f"{int(row['frame']):04d}.tif"
        for src, dst in ((os.path.join(dataset_dir, "warped", fn), f"fixed_{fn}"),
                         (os.path.join(dataset_dir, "masks", fn), f"fixed_mask_{fn}")):
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(out, dst))
    print(f"Copied {len(candidates_df)} candidates to: {out}")
    return out


def read_pinned_frame(dataset_dir):
    """Volume number in ``fixed_frame.txt`` (manual pin), or None."""
    p = os.path.join(dataset_dir, "fixed_frame.txt")
    if not os.path.exists(p):
        return None
    try:
        text = open(p).read().strip()
        return int(text.split()[0]) if text else None
    except (ValueError, IndexError):
        print(f"  Warning: could not parse an integer from {p}; ignoring.")
        return None


def existing_fixed_frame(dataset_dir):
    """Volume number of an already-set ``fixed_NNNN.tif``, or None."""
    for m in sorted(glob.glob(os.path.join(dataset_dir, "fixed_[0-9][0-9][0-9][0-9].tif"))):
        digits = os.path.splitext(os.path.basename(m))[0].split("_")[-1]
        if digits.isdigit():
            return int(digits)
    return None


# ---------------------------------------------------------------------------
# registration-based re-ranking
# ---------------------------------------------------------------------------
def _rigid_affine_zncc(fixed_rfp, moving_rfp):
    """Rigid+affine register moving to fixed and return the post-registration MIP ZNCC (None on failure)."""
    import itk

    from ..registration.data import DEFAULT_SPACING_XYZ

    imgs = [itk.image_from_array(np.ascontiguousarray(v.astype(np.float32))) for v in (fixed_rfp, moving_rfp)]
    for img in imgs:
        img.SetSpacing([float(v) for v in DEFAULT_SPACING_XYZ])
    po = itk.ParameterObject.New()
    po.AddParameterMap(po.GetDefaultParameterMap("rigid", 2))
    po.AddParameterMap(po.GetDefaultParameterMap("affine", 2))
    try:
        reg, _ = itk.elastix_registration_method(imgs[0], imgs[1], po, log_to_console=False)
        return compute_zncc(itk.GetArrayFromImage(reg).max(axis=0), fixed_rfp.max(axis=0))
    except Exception:
        return None


def rerank_candidates_by_registration(dataset_dir, candidates_df, *, top_k=3, n_sample=10):
    """Re-rank the top-K candidates by the mean ZNCC of ``n_sample`` frames registered to each."""
    try:
        import itk  # noqa: F401
    except Exception:
        print("  itk unavailable; skipping registration-based rerank.")
        return int(candidates_df.iloc[0]["frame"]), {}
    warped_dir = os.path.join(dataset_dir, "warped")
    pool = sorted(tif_indices(warped_dir))
    if not pool:
        return int(candidates_df.iloc[0]["frame"]), {}
    sample = pool[:: max(1, len(pool) // n_sample)][:n_sample]
    scores = {}
    for _, row in candidates_df.head(top_k).iterrows():
        cand = int(row["frame"])
        cp = tif_path(warped_dir, cand)
        if not os.path.exists(cp):
            continue
        fixed = tifffile.imread(cp)[:, 1].astype(np.float32)
        zs = []
        for s in sample:
            mp = tif_path(warped_dir, s)
            if s == cand or not os.path.exists(mp):
                continue
            z = _rigid_affine_zncc(fixed, tifffile.imread(mp)[:, 1].astype(np.float32))
            if z is not None:
                zs.append(z)
        if zs:
            scores[cand] = float(np.mean(zs))
            print(f"    candidate {cand}: mean sample ZNCC = {scores[cand]:.4f} (n={len(zs)})")
    if not scores:
        return int(candidates_df.iloc[0]["frame"]), {}
    return max(scores, key=scores.get), scores


def choose_fixed_frame(dataset_dir, candidates_df, *, rerank=True, top_k=3, n_sample=10):
    if rerank:
        best, scores = rerank_candidates_by_registration(dataset_dir, candidates_df, top_k=top_k, n_sample=n_sample)
        if scores:
            print(f"  Registration-based rerank chose frame {best}.")
            return best
    return int(candidates_df.iloc[0]["frame"])


def set_fixed_frame(dataset_dir, frame_index):
    """Copy the chosen volume + mask to ``fixed_NNNN.tif`` / ``fixed_mask_NNNN.tif`` (from potential_fixed/ or warped/)."""
    fn = f"{int(frame_index):04d}.tif"
    pot = os.path.join(dataset_dir, "potential_fixed")
    vol_src, mask_src = os.path.join(pot, f"fixed_{fn}"), os.path.join(pot, f"fixed_mask_{fn}")
    if not os.path.exists(vol_src):
        vol_src = os.path.join(dataset_dir, "warped", fn)
    if not os.path.exists(mask_src):
        mask_src = os.path.join(dataset_dir, "masks", fn)
    for old in glob.glob(os.path.join(dataset_dir, "fixed_[0-9][0-9][0-9][0-9].tif")) + \
            glob.glob(os.path.join(dataset_dir, "fixed_mask_[0-9][0-9][0-9][0-9].tif")):
        if os.path.basename(old) not in (f"fixed_{fn}", f"fixed_mask_{fn}"):
            os.remove(old)  # one fixed frame per dataset
    shutil.copy2(vol_src, os.path.join(dataset_dir, f"fixed_{fn}"))
    shutil.copy2(mask_src, os.path.join(dataset_dir, f"fixed_mask_{fn}"))
    print(f"Fixed frame set: {os.path.join(dataset_dir, f'fixed_{fn}')}")


def select(dataset_dir, *, n_candidates=10, subsample_mean=10, weights=None, sharpness_floor_pct=10):
    """Rank, write ``fixed_frame_candidates.csv``, montage and ``potential_fixed/``; returns the ranking."""
    df = rank_frames(dataset_dir, n_candidates=n_candidates, subsample_mean=subsample_mean, weights=weights,
                     sharpness_floor_pct=sharpness_floor_pct)
    df.to_csv(os.path.join(dataset_dir, "fixed_frame_candidates.csv"), index=False)
    cols = ["rank", "frame", "composite_score", "straightness", "sharpness", "zncc", "n_usable", "temporal_weight"]
    print(f"\nTop {n_candidates} candidates:\n" + df[cols].to_string(index=False))
    make_montage(dataset_dir, df)
    copy_candidates(dataset_dir, df)
    print(f"\n>> Recommended fixed frame: {int(df.iloc[0]['frame'])}")
    return df


def run(ds: Dataset, cfg=None, *, force=False, rerank=True) -> int:
    """Step 10 for one dataset. Pin > existing (unless force) > automatic selection. Returns the fixed volume."""
    weights = dict(cfg.fixed_weights) if cfg is not None else DEFAULT_WEIGHTS
    pinned, existing = read_pinned_frame(ds.dir), existing_fixed_frame(ds.dir)
    if pinned is not None:
        print(f"  Using pinned fixed frame from fixed_frame.txt: {pinned}")
        set_fixed_frame(ds.dir, pinned)
        return pinned
    if existing is not None and not force:
        print(f"  Keeping existing fixed frame {existing} (use --force to reselect).")
        return existing
    df = select(ds.dir, weights=weights)
    frame = choose_fixed_frame(ds.dir, df, rerank=rerank)
    set_fixed_frame(ds.dir, frame)
    return frame
