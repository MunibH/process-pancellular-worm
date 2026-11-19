"""Anatomical landmarks on the straightened RFP channel, and the landmark-constrained registration pilot.

Question: do a few hand-placed (later: detected) anatomical landmarks improve elastix when they are
added as a soft correspondence term (``<preset>_lm<w>``, see :mod:`registration.elastix_presets`)?
Answer it with hand labels before training any keypoint model ("oracle" test).

Flow (``GUIDE.md`` §5b)::

    g5ht landmarks select  --nd2 X   # ~60 volumes: worst anterior patch ZNCC + evenly spaced + the fixed frame
    g5ht landmarks export  --nd2 X   # straightened RFP MIPs -> <ds>/landmarks/png/fNNNN.png (+ README.txt)
    # click points in labelme (labels: LANDMARKS), save fNNNN.json next to each png, copy them back
    g5ht landmarks build   --nd2 X   # labelme json -> <ds>/landmarks/landmarks.csv (x, y from the MIP; z lifted)
    g5ht slurm landmark-pilot --nd2 X        # register labelled volumes: preset vs preset_lm<w> (chunks of 50)
    g5ht landmarks summarize --nd2 X # pilot/rows_*.csv -> pilot/summary.csv + pilot/summary.png

Coordinates: landmarks are stored in voxels of the straightened volume (x = column 0-499,
y = row 0-199, z = slice), and passed to elastix in um (voxel x :data:`DEFAULT_SPACING_XYZ`).
Elastix transforms map fixed -> moving, so the target registration error (TRE) of a landmark is
``|T(p_fixed) - p_moving|`` in um, read from the transform's displacement field.

The landmarks are split into **constraints** (fed to elastix) and **held-out** points (only scored),
so an improvement on the held-out set is not just the optimiser satisfying its own penalty.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
import tifffile

from ..common.datasets import Dataset
from .data import DEFAULT_SPACING_XYZ

RFP = 1

# label -> description (shown in the labelme README). Order = column order of the outputs.
LANDMARKS = {
    "nose": "nose tip (anterior end of the tissue on the head midline)",
    "pc_mc": "procorpus-metacorpus junction (posterior end of the thin procorpus)",
    "mc": "metacorpus (anterior bulb) centre",
    "isthmus": "isthmus midpoint (the nerve ring surrounds it)",
    "grinder": "terminal bulb / grinder centre",
    "phx_int": "pharynx-intestine junction (posterior end of the terminal bulb)",
    "bw_d": "body wall, upper edge (row < midline) at the grinder's column",
    "bw_v": "body wall, lower edge (row > midline) at the grinder's column",
}
ALIASES = {"nose_tip": "nose", "procorpus": "pc_mc", "metacorpus": "mc", "nr": "isthmus", "nerve_ring": "isthmus",
           "tb": "grinder", "terminal_bulb": "grinder", "pi": "phx_int", "dorsal": "bw_d", "ventral": "bw_v"}
# Fed to elastix by default; the rest are held out for scoring. Spread along the A-P axis.
DEFAULT_CONSTRAINTS = ("nose", "mc", "grinder", "phx_int")

README = """Landmarks on straightened RFP max projections (head on the LEFT), for the landmark-registration pilot.

    pip install labelme ; labelme <this folder> --nodata --autosave

Use "Create Point" (one point per label per image) with exactly these labels:

{labels}

Skip a landmark when you cannot place it confidently (that is better than a guess). Label f{fixed:04d}.png
(the fixed / reference frame) completely: a landmark missing there cannot be used anywhere.
labelme writes fNNNN.json next to each fNNNN.png. Copy the .json files back into this folder and run
    g5ht landmarks build --nd2 <dataset>
"""


def _dir(ds: Dataset, *parts) -> str:
    return ds.path("landmarks", *parts)


def canonical(label: str) -> str:
    """Label as typed in labelme -> canonical landmark name (KeyError if unknown)."""
    k = label.strip().lower().replace(" ", "_").replace("-", "_")
    k = ALIASES.get(k, k)
    if k not in LANDMARKS:
        raise KeyError(f"unknown landmark label {label!r}; use one of {list(LANDMARKS)}")
    return k


# --------------------------------------------------------------------------------------------
# frame selection + export
# --------------------------------------------------------------------------------------------
def anterior_quality(ds: Dataset, anterior_px: int = 300, pct: float = 10.0, min_plane_zncc: float = 0.8):
    """Per-volume registration quality of the head, relative to its usual level.

    Uses the patch ZNCC of preprocessing (each frame vs the temporal-median RFP reference), only for
    patches whose centre lies in the first ``anterior_px`` straightened columns and only for planes
    whose median patch ZNCC is >= ``min_plane_zncc`` (deep planes hold little tissue and are noisy).
    Each (plane, patch) is centred on its own median over time, and the score of a volume is the
    ``pct``-th percentile of those deviations: ~0 = as usual, strongly negative = some head patches
    are much worse registered than usual.

    Reads ``preprocess_elastix/extract.zarr`` (else ``preprocess/extract.zarr``).

    Returns:
        pd.Series indexed by volume index (NaN-free), name ``zncc_ant``.
    """
    import zarr

    for sub in ("preprocess_elastix", "preprocess"):
        p = ds.path(sub, "extract.zarr")
        if os.path.isdir(p):
            break
    else:
        raise FileNotFoundError(f"no preprocess*/extract.zarr in {ds.dir} (run g5ht preprocess first)")
    g = zarr.open(p, mode="r")
    ant = np.asarray(g["patch_centers"])[:, 1] < anterior_px
    zp = np.asarray(g["zncc_patch_tz"])[:, :, ant]                # (T, Z, nP_ant)
    with np.errstate(all="ignore"):
        plane_med = np.nanmedian(zp, axis=(0, 2))
        planes = plane_med >= min_plane_zncc
        if planes.sum() < 3:
            planes = plane_med >= np.nanpercentile(plane_med, 50)
        zp = zp[:, planes]
        dev = zp - np.nanmedian(zp, axis=0, keepdims=True)
        q = np.nanpercentile(dev.reshape(dev.shape[0], -1), pct, axis=1)
    idx = list(g.attrs.get("frame_indices", range(len(q))))
    s = pd.Series(q, index=pd.Index(idx, name="frame"), name="zncc_ant").dropna()
    s.attrs["source"] = f"{p} ({int(planes.sum())} planes, {int(ant.sum())} head patches)"
    return s


def _encounter_volume(ds: Dataset):
    try:
        with open(ds.path("qc", "encounter.json")) as f:
            v = json.load(f).get("confocal_volume")
        return int(v) if v is not None else None
    except (OSError, ValueError):
        return None


def select_frames(ds: Dataset, n: int = 60, frac_hard: float = 1 / 3, n_pre: int = 10, min_gap: int = 5,
                  skip_start: int = 6, force: bool = False) -> pd.DataFrame:
    """Pick volumes to label, in three strata (plus the fixed frame):

    * ``hard``: the worst head registrations (:func:`anterior_quality`), >= ``min_gap`` apart;
    * ``pre``: ``n_pre`` volumes evenly spaced before the food encounter (``qc/encounter.json``),
      the period of fast movement where the nose is known to be misregistered (skipped without a label);
    * ``even``: evenly spaced over the rest of the recording.

    Writes ``<ds>/landmarks/frames.csv`` (frame, kind, zncc_ant).
    """
    out = _dir(ds, "frames.csv")
    if os.path.exists(out) and not force:
        print(f"[landmarks] {out} exists (use --force to re-select)")
        return pd.read_csv(out)
    q = anterior_quality(ds)
    fixed = ds.fixed_index
    cand = q[(q.index >= skip_start) & (np.abs(q.index - fixed) > min_gap)]
    picked, kind = [], {}

    def far(i):
        return all(abs(i - j) >= min_gap for j in picked)

    def take(idx, k, label):
        idx = [int(i) for i in idx if far(i)]
        if not idx or k <= 0:
            return
        for i in np.asarray(idx)[np.unique(np.linspace(0, len(idx) - 1, min(k, len(idx))).round().astype(int))]:
            if far(i):
                picked.append(int(i))
                kind[int(i)] = label

    n_hard = int(round(n * frac_hard))
    for i in cand.sort_values().index:
        if sum(v == "hard" for v in kind.values()) >= n_hard:
            break
        if far(i):
            picked.append(int(i))
            kind[int(i)] = "hard"
    enc = _encounter_volume(ds)
    if enc is not None and n_pre:
        take([i for i in cand.index if i < enc], n_pre, "pre")
    take(list(cand.index), n - len(picked), "even")
    rows = [{"frame": fixed, "kind": "fixed", "zncc_ant": float(q.get(fixed, np.nan))}]
    rows += [{"frame": i, "kind": kind[i], "zncc_ant": float(q[i])} for i in sorted(picked)]
    df = pd.DataFrame(rows)
    os.makedirs(_dir(ds), exist_ok=True)
    df.to_csv(out, index=False)
    counts = ", ".join(f"{(df.kind == k).sum()} {k}" for k in ("hard", "pre", "even"))
    print(f"[landmarks] {len(df)} frames ({counts}, fixed {fixed}; encounter at {enc}) -> {out}\n"
          f"            head ZNCC from {q.attrs['source']}")
    return df


def load_volume(ds: Dataset, frame: int) -> np.ndarray:
    """Straightened (Z, 2, 200, 500) float32 volume; the fixed frame comes from ``fixed_NNNN.tif``."""
    p = ds.fixed_tif if frame == ds.fixed_index else ds.path("warped", f"{frame:04d}.tif")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing (warped/ deleted? re-run stage2 --steps 9 for this dataset)")
    return tifffile.imread(p).astype(np.float32)


def load_mask(ds: Dataset, frame: int) -> np.ndarray:
    p = ds.fixed_mask_tif if frame == ds.fixed_index else ds.path("masks", f"{frame:04d}.tif")
    return np.squeeze(tifffile.imread(p)).astype(bool)


def mip_png(rfp_zyx: np.ndarray, pct=(1.0, 99.7), gamma: float = 0.6) -> np.ndarray:
    """8-bit max projection with percentile contrast and a gamma that lifts dim tissue."""
    mip = rfp_zyx.max(0).astype(np.float32)
    lo, hi = np.percentile(mip, pct)
    return (np.clip((mip - lo) / max(hi - lo, 1e-6), 0, 1) ** gamma * 255).astype(np.uint8)


def export_pngs(ds: Dataset, force: bool = False) -> str:
    """Write ``<ds>/landmarks/png/fNNNN.png`` (straightened RFP MIP) for every frame in frames.csv."""
    import imageio.v3 as iio

    frames = pd.read_csv(_dir(ds, "frames.csv"))
    out = _dir(ds, "png")
    os.makedirs(out, exist_ok=True)
    n = 0
    for f in frames.frame:
        p = os.path.join(out, f"f{int(f):04d}.png")
        if os.path.exists(p) and not force:
            continue
        iio.imwrite(p, mip_png(load_volume(ds, int(f))[:, RFP]))
        n += 1
    labels = "\n".join(f"    {k:8s} {v}" for k, v in LANDMARKS.items())
    with open(os.path.join(out, "README.txt"), "w") as fh:
        fh.write(README.format(labels=labels, fixed=ds.fixed_index))
    print(f"[landmarks] wrote {n} png(s) -> {out}")
    return out


# --------------------------------------------------------------------------------------------
# labels -> 3-D landmarks
# --------------------------------------------------------------------------------------------
def read_labelme(ds: Dataset) -> pd.DataFrame:
    """All labelme point annotations: columns frame, name, x, y (straightened pixels)."""
    rows = []
    for path in sorted(glob.glob(_dir(ds, "png", "f[0-9][0-9][0-9][0-9].json"))):
        frame = int(os.path.basename(path)[1:5])
        seen = set()
        for sh in json.load(open(path)).get("shapes", []):
            if sh.get("shape_type", "point") != "point":
                continue
            name = canonical(sh["label"])
            if name in seen:
                raise ValueError(f"{path}: landmark {name!r} placed twice")
            seen.add(name)
            x, y = sh["points"][0]
            rows.append({"frame": frame, "name": name, "x": float(x), "y": float(y)})
    return pd.DataFrame(rows, columns=["frame", "name", "x", "y"])


def lift_z(rfp_zyx: np.ndarray, x: float, y: float, r: int = 3, smooth: float = 1.0) -> float:
    """z (slice, sub-voxel) of a landmark placed on the MIP: half-maximum-weighted centroid of
    the (2r+1)^2-pixel column profile through (x, y)."""
    from scipy.ndimage import gaussian_filter1d

    Z, H, W = rfp_zyx.shape
    xi, yi = int(round(x)), int(round(y))
    col = rfp_zyx[:, max(yi - r, 0):min(yi + r + 1, H), max(xi - r, 0):min(xi + r + 1, W)].mean((1, 2))
    col = gaussian_filter1d(col.astype(np.float64), smooth) if smooth else col
    lo, hi = np.percentile(col, 10), col.max()
    w = np.clip(col - (lo + hi) / 2, 0, None)
    if w.sum() <= 0:
        return float(np.argmax(col))
    return float((w * np.arange(Z)).sum() / w.sum())


def build(ds: Dataset, force: bool = False) -> pd.DataFrame:
    """labelme jsons -> ``<ds>/landmarks/landmarks.csv`` (frame, name, x, y, z in voxels)."""
    out = _dir(ds, "landmarks.csv")
    if os.path.exists(out) and not force and os.path.getmtime(out) >= max(
            [os.path.getmtime(p) for p in glob.glob(_dir(ds, "png", "*.json"))] or [0]):
        print(f"[landmarks] {out} is up to date (use --force)")
        return pd.read_csv(out)
    df = read_labelme(ds)
    if df.empty:
        raise SystemExit(f"no labelme points in {_dir(ds, 'png')}")
    zs = []
    for frame, g in df.groupby("frame", sort=False):
        rfp = load_volume(ds, int(frame))[:, RFP]
        zs += [(i, lift_z(rfp, r.x, r.y)) for i, r in g.iterrows()]
    df["z"] = pd.Series(dict(zs))
    df = df.sort_values(["frame", "name"]).reset_index(drop=True)
    df.to_csv(out, index=False)
    fx = ds.fixed_index
    have = df[df.frame == fx].name.tolist()
    print(f"[landmarks] {len(df)} points on {df.frame.nunique()} frames -> {out}")
    print(df.pivot_table(index="name", values="frame", aggfunc="count").rename(columns={"frame": "n_frames"}))
    missing = [k for k in LANDMARKS if k not in have]
    if fx not in df.frame.values:
        print(f"[landmarks] WARNING: the fixed frame {fx} is not labelled; nothing can be registered")
    elif missing:
        print(f"[landmarks] fixed frame {fx} lacks {missing}: those landmarks are unusable")
    return df


def load_points(ds: Dataset) -> dict[int, pd.DataFrame]:
    """``landmarks.csv`` as {frame: DataFrame indexed by name with x, y, z (voxels)}."""
    df = pd.read_csv(_dir(ds, "landmarks.csv"))
    return {int(f): g.set_index("name")[["x", "y", "z"]] for f, g in df.groupby("frame")}


def to_um(xyz_vox) -> np.ndarray:
    return np.asarray(xyz_vox, float) * np.asarray(DEFAULT_SPACING_XYZ, float)


# --------------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------------
def map_points(displacement_zyx3: np.ndarray | None, fixed_xyz_vox: np.ndarray) -> np.ndarray:
    """T(p) for fixed-frame points (voxels) from a (Z, Y, X, 3) displacement field in voxels
    (``RegResult.displacement``); identity when the field is None."""
    from scipy.ndimage import map_coordinates

    p = np.atleast_2d(np.asarray(fixed_xyz_vox, float))
    if displacement_zyx3 is None:
        return p
    coords = p[:, ::-1].T                                       # (3, N) as (z, y, x)
    d = np.stack([map_coordinates(displacement_zyx3[..., c], coords, order=1, mode="nearest") for c in range(3)], 1)
    return p + d


def tre_um(displacement, fixed_xyz_vox, moving_xyz_vox) -> np.ndarray:
    """Per-landmark target registration error |T(p_fixed) - p_moving| in um."""
    diff = map_points(displacement, fixed_xyz_vox) - np.asarray(moving_xyz_vox, float)
    return np.linalg.norm(diff * np.asarray(DEFAULT_SPACING_XYZ, float), axis=1)


def head_zncc(reg_rfp, fixed_rfp, fixed_mask, anterior_px: int = 300, min_plane_frac: float = 0.5):
    """Patch ZNCC (48 px patches, as in preprocessing) vs the fixed frame in the first ``anterior_px``
    columns, over the planes where the fixed head is bright (mean >= ``min_plane_frac`` x the
    brightest plane's; deep planes hold little tissue and only add noise)."""
    from ..preproc.frames import patch_grid, zncc_patches

    bounds, centers = patch_grid(fixed_mask)
    bounds = bounds[centers[:, 1] < anterior_px]
    head = fixed_mask.copy()
    head[:, anterior_px:] = False
    level = np.array([fixed_rfp[k][head].mean() for k in range(fixed_rfp.shape[0])])
    planes = np.flatnonzero(level >= min_plane_frac * level.max())
    z = np.concatenate([zncc_patches(reg_rfp[k][None], fixed_rfp[k], fixed_mask, bounds)[0] for k in planes])
    z = z[np.isfinite(z)]
    return {"zncc_head_mean": float(z.mean()) if z.size else np.nan,
            "zncc_head_p10": float(np.percentile(z, 10)) if z.size else np.nan}


# --------------------------------------------------------------------------------------------
# pilot
# --------------------------------------------------------------------------------------------
def _variants(base: str, weights):
    """[(variant name, preset or chain)] -- the preset as is, then each landmark weight."""
    lm = lambda w: ">".join(f"{p}_lm{w:g}" for p in base.split(">"))
    return [("preset", base)] + [(f"lm{w:g}", lm(w)) for w in weights]


def _register(fixed, moving, fmask, mmask, preset, threads, **kw):
    from .adaptive import register_with_fallback
    from .elastix_register import register_volume

    if ">" in preset:
        res, attempts = register_with_fallback(fixed, moving, fmask, mmask, preset.split(">"),
                                               spacing_xyz=DEFAULT_SPACING_XYZ, threads=threads, **kw)
        res.info["accepted"] = next((a["preset"] for a in attempts if a["accepted"]), "none")
        return res
    return register_volume(fixed, moving, fmask, mmask, preset, spacing_xyz=DEFAULT_SPACING_XYZ,
                           threads=threads, **kw)


def run_pilot(ds: Dataset, preset: str | None = None, weights=(0.01, 0.1, 1.0), constraints=DEFAULT_CONSTRAINTS,
              start: int = 0, end: int | None = None, warm_k: int = 0, threads: int | None = None,
              force: bool = False) -> str | None:
    """Register every labelled volume in ``[start, end)`` with the preset and with ``_lm<w>``
    variants (constraint landmarks only), and score held-out TRE, head patch ZNCC and folding.

    ``warm_k > 0`` adds a ``warm<k>`` variant: volumes ``f-k .. f-1`` are registered in sequence
    (each warm-started from the previous transform) and ``f`` starts from that chain -- the
    "temporal warm start" alternative that needs no labels.

    Writes ``<ds>/landmarks/pilot/rows_<start>_<end>.csv`` (one row per volume x variant).
    """
    from ..common import metrics as M
    from ..confocal.register import resolve_preset

    pts = load_points(ds)
    fx = ds.fixed_index
    if fx not in pts:
        raise SystemExit(f"fixed frame {fx} has no landmarks; label it and run `g5ht landmarks build`")
    end = end if end is not None else 10 ** 9
    frames = [f for f in sorted(pts) if start <= f < end and f != fx]
    out_dir = _dir(ds, "pilot")
    out = os.path.join(out_dir, f"rows_{start:04d}_{min(end, 9999):04d}.csv")
    if not frames:
        print(f"[pilot] no labelled volumes in [{start}, {end})")
        return None
    if os.path.exists(out) and not force:
        print(f"[pilot] {out} exists (use --force)")
        return out
    base = resolve_preset(ds.dir, preset)
    variants = _variants(base, weights)
    fixed = load_volume(ds, fx)
    fmask = load_mask(ds, fx)
    nz = fixed.shape[0]
    emask = M.eval_mask(fmask, nz)
    kinds = pd.read_csv(_dir(ds, "frames.csv")).set_index("frame").kind.to_dict() \
        if os.path.exists(_dir(ds, "frames.csv")) else {}
    print(f"[pilot] {ds.name}: {len(frames)} volume(s), preset {base!r}, variants {[v for v, _ in variants]}"
          + (f" + warm{warm_k}" if warm_k else ""), flush=True)

    rows = []
    for f in frames:
        common = [k for k in LANDMARKS if k in pts[f].index and k in pts[fx].index]
        con = [k for k in common if k in constraints]
        held = [k for k in common if k not in constraints]
        P_f, P_m = pts[fx].loc[common].to_numpy(), pts[f].loc[common].to_numpy()
        moving = load_volume(ds, f)
        mmask = load_mask(ds, f)
        runs = [("identity", None, None)]
        runs += [(v, p, None) for v, p in variants if v == "preset" or len(con) >= 1]
        if warm_k and f - warm_k >= 0:
            runs.append((f"warm{warm_k}", base.split(">")[0], "warm"))
        for vname, p, mode in runs:
            row = {"frame": f, "kind": kinds.get(f, ""), "variant": vname, "preset": p or "",
                   "n_constraint": len(con), "n_heldout": len(held)}
            if p is None:
                disp, reg, det, rt = None, moving, None, 0.0
            else:
                kw = {}
                if "_lm" in p:
                    kw = dict(fixed_points_xyz=to_um(pts[fx].loc[con].to_numpy()),
                              moving_points_xyz=to_um(pts[f].loc[con].to_numpy()))
                if mode == "warm":
                    init = None
                    for g in range(f - warm_k, f):
                        mv = load_volume(ds, g)
                        init = _register(fixed, mv, fmask, load_mask(ds, g), p, threads, initial_transform=init,
                                         diagnostics=False, warp_mask=False).transform
                    kw["initial_transform"] = init
                res = _register(fixed, moving, fmask, mmask, p, threads, **kw)
                disp, reg, det, rt = res.displacement, res.registered, res.det_jacobian, res.runtime_s
                row["accepted"] = res.info.get("accepted", p)
            err = dict(zip(common, tre_um(disp, P_f, P_m)))
            row.update({f"tre_{k}": err.get(k, np.nan) for k in LANDMARKS})
            row["tre_constraint"] = float(np.mean([err[k] for k in con])) if con else np.nan
            row["tre_heldout"] = float(np.mean([err[k] for k in held])) if held else np.nan
            row.update(head_zncc(reg[:, RFP], fixed[:, RFP], fmask))
            row["ncc"] = M.ncc(reg[:, RFP], fixed[:, RFP], emask)
            if det is not None:
                row.update({k: v for k, v in M.jacobian_stats(det, emask).items() if k in ("fold_frac", "jac_min")})
            row["runtime_s"] = rt
            rows.append(row)
            print(f"  vol {f:4d} {vname:9s} TRE held-out {row['tre_heldout']:5.2f} um, constraint "
                  f"{row['tre_constraint']:5.2f} um, head ZNCC p10 {row['zncc_head_p10']:.3f}, {rt:5.0f} s", flush=True)
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)        # rewrite after every volume (partial results survive)
    print(f"[pilot] -> {out}")
    return out


def summarize(ds: Dataset) -> pd.DataFrame:
    """Concatenate the pilot rows; per variant x frame kind: median held-out / constraint TRE,
    head ZNCC, folding, and the paired held-out TRE change vs the plain preset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(glob.glob(_dir(ds, "pilot", "rows_*.csv")))
    if not files:
        raise SystemExit(f"no pilot results in {_dir(ds, 'pilot')}")
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    ref = df[df.variant == "preset"].set_index("frame").tre_heldout
    df["d_heldout_vs_preset"] = df.tre_heldout - df.frame.map(ref)
    agg = dict(n=("frame", "nunique"), tre_heldout_med=("tre_heldout", "median"),
               tre_heldout_p90=("tre_heldout", lambda s: s.quantile(0.9)),
               tre_constraint_med=("tre_constraint", "median"),
               d_heldout_med=("d_heldout_vs_preset", "median"),
               frac_better=("d_heldout_vs_preset", lambda s: float((s < 0).mean())),
               zncc_head_p10=("zncc_head_p10", "median"))
    if "fold_frac" in df:
        agg["fold_frac_max"] = ("fold_frac", "max")
    order = ["identity", "preset"] + sorted(v for v in df.variant.unique() if v not in ("identity", "preset"))
    tabs = [df.groupby("variant").agg(**agg).assign(kind="all")]
    tabs += [g.groupby("variant").agg(**agg).assign(kind=k) for k, g in df.groupby("kind") if isinstance(k, str) and k]
    summ = pd.concat(tabs).reset_index()
    summ["variant"] = pd.Categorical(summ.variant, order)
    summ = summ.sort_values(["kind", "variant"]).reset_index(drop=True)
    out = _dir(ds, "pilot", "summary.csv")
    summ.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # figure: held-out TRE per variant (left) and paired change vs the preset per frame kind (right)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    vs = [v for v in order if v in df.variant.values]
    ax[0].boxplot([df[df.variant == v].tre_heldout.dropna() for v in vs], tick_labels=vs, showfliers=True)
    ax[0].set_ylabel("held-out landmark error (um)")
    ax[0].set_title("Target registration error on landmarks elastix never saw")
    for i, k in enumerate(["hard", "pre", "even"]):
        for j, v in enumerate([v for v in vs if v not in ("identity", "preset")]):
            d = df[(df.variant == v) & (df.kind == k)].d_heldout_vs_preset.dropna()
            ax[1].scatter(np.full(len(d), j + 0.2 * (i - 1)), d, s=12, alpha=0.7,
                          color=("tab:red", "tab:orange", "tab:blue")[i], label=k if j == 0 else None)
    ax[1].axhline(0, color="k", lw=0.8)
    others = [v for v in vs if v not in ("identity", "preset")]
    ax[1].set_xticks(range(len(others)), others)
    ax[1].set_ylabel("held-out error change vs preset (um; < 0 = better)")
    ax[1].set_title("Per volume: hard = worst head ZNCC, pre = before encounter, even = spread")
    ax[1].legend(title="volume set")
    fig.suptitle(f"{ds.name}: landmark-constrained registration pilot")
    fig.tight_layout()
    fig.savefig(_dir(ds, "pilot", "summary.png"), dpi=130)
    print(f"[pilot] -> {out}, summary.png")
    return summ
