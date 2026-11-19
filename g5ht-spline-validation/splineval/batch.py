"""Run every method on every frame of a dataset, evaluate, and cache the results under ``cache/``.

``run_dataset`` splits the frames into chunks; each loky worker opens the TIFFs itself and reads one
page at a time (``label.tif`` is 315 MB as bool, the MIP 1.3 GB; nothing is loaded whole). Results are
cached per (dataset, method): ``cache/<dataset>__<method>.parquet`` (one row per frame: metrics,
diagnostics, runtime) and ``cache/<dataset>__<method>.npz`` (the curves, ragged, as ``pts`` +
``offsets`` + ``frames``). Nothing is ever written into a dataset directory.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .io import CACHE_DIR, SplineDataset
from .metrics import evaluate_frame, evaluate_temporal, mask_geodesic_length
from .methods import run_method
from .stages import largest_component


def _open(ds):
    return SplineDataset(ds) if isinstance(ds, str) else ds


def _head_end(pts, head_pt):
    if head_pt is None or len(pts) < 2:
        return None
    return 0 if np.linalg.norm(pts[0] - head_pt) <= np.linalg.norm(pts[-1] - head_pt) else 1


def evaluate_one(ds, i, methods, method_kw=None, mask_len=None):
    """All methods on frame ``i`` -> (rows, {method: pts})."""
    ds = _open(ds)
    method_kw = method_kw or {}
    label = ds.label(i)
    nose = ds.nose_click(i)
    head_pt = ds.oriented_head(i)
    if mask_len is None:
        M = largest_component(label)
        mask_len = mask_geodesic_length(M) if M.any() else float("nan")
    rows, curves = [], {}
    for name in methods:
        r = run_method(name, label, **method_kw.get(name, {}))
        row = evaluate_frame(r.pts, label, head_end=_head_end(r.pts, head_pt), nose=nose, mask_len=mask_len)
        row.update({f"diag_{k}": v for k, v in r.diag.items()})
        row.update(dataset=ds.name, method=name, frame=int(i), vol=int(ds.pos_to_vol(i)), runtime_s=r.runtime_s)
        rows.append(row)
        curves[name] = r.pts
    return rows, curves


def _chunk(ds, frames, methods, method_kw):
    ds = _open(ds)
    rows, curves = [], {}
    for i in frames:
        r, c = evaluate_one(ds, i, methods, method_kw)
        rows.extend(r)
        for name, pts in c.items():
            curves[(name, int(i))] = pts
    return rows, curves


def _paths(cache_dir, ds_name, method):
    base = Path(cache_dir) / f"{ds_name}__{method}"
    return base.with_suffix(".parquet"), base.with_suffix(".npz")


def save_curves(path, curves: dict[int, np.ndarray]):
    frames = np.array(sorted(curves), int)
    lens = np.array([len(curves[f]) for f in frames], int)
    pts = np.concatenate([np.asarray(curves[f], float).reshape(-1, 2) for f in frames]) if len(frames) else np.zeros((0, 2))
    np.savez_compressed(path, frames=frames, offsets=np.concatenate([[0], np.cumsum(lens)]), pts=pts)


def load_curves(ds_name, method, cache_dir=CACHE_DIR) -> dict[int, np.ndarray]:
    _, npz = _paths(cache_dir, ds_name, method)
    if not npz.exists():
        return {}
    z = np.load(npz)
    off = z["offsets"]
    return {int(f): z["pts"][off[k]:off[k + 1]] for k, f in enumerate(z["frames"])}


def run_dataset(ds, methods, frames=None, n_jobs=4, chunk=40, method_kw=None, cache_dir=CACHE_DIR, force=False,
                progress=True) -> pd.DataFrame:
    """Evaluate ``methods`` on ``frames`` (default: all) of ``ds``; cached per method (frames missing
    from the cache are computed and merged). Returns the per-frame table for the requested frames."""
    ds = _open(ds)
    os.makedirs(cache_dir, exist_ok=True)
    frames = list(range(ds.n_frames)) if frames is None else [int(f) for f in frames]
    cached_df, cached_curves, todo = {}, {}, {}
    for name in methods:
        pq, _ = _paths(cache_dir, ds.name, name)
        df = pd.read_parquet(pq) if (pq.exists() and not force) else pd.DataFrame()
        have = set(df["frame"].tolist()) if len(df) else set()
        cached_df[name] = df
        cached_curves[name] = load_curves(ds.name, name, cache_dir) if (have and not force) else {}
        todo[name] = [f for f in frames if f not in have]
    need = sorted({f for fs in todo.values() for f in fs})
    if need:
        meths = [m for m in methods if todo[m]]
        arg = ds.dir if ds.dir is not None else ds
        chunks = [need[k:k + chunk] for k in range(0, len(need), chunk)]
        it = Parallel(n_jobs=n_jobs, backend="loky", verbose=0, return_as="generator")(
            delayed(_chunk)(arg, c, meths, method_kw) for c in chunks)
        if progress:
            from tqdm.auto import tqdm
            it = tqdm(it, total=len(chunks), desc=f"{ds.name[:30]} ({len(need)} frames)")
        for rows, curves in it:
            new = pd.DataFrame(rows)
            for name in meths:
                part = new[new["method"] == name]
                cached_df[name] = pd.concat([cached_df[name], part], ignore_index=True)
                cached_curves[name].update({f: p for (m, f), p in curves.items() if m == name})
        for name in meths:
            df = cached_df[name].drop_duplicates("frame", keep="last").sort_values("frame").reset_index(drop=True)
            pq, npz = _paths(cache_dir, ds.name, name)
            df.to_parquet(pq)
            save_curves(npz, cached_curves[name])
            cached_df[name] = df
    out = pd.concat([cached_df[n][cached_df[n]["frame"].isin(frames)] for n in methods], ignore_index=True)
    return add_temporal(out, {n: cached_curves[n] for n in methods})


def add_temporal(df: pd.DataFrame, curves_by_method: dict[str, dict[int, np.ndarray]]) -> pd.DataFrame:
    """Join frame-to-frame ``temporal_rms`` / ``endpoint_jump`` (consecutive frames only) onto ``df``."""
    parts = []
    for name, curves in curves_by_method.items():
        if not curves:
            continue
        frames = sorted(curves)
        seq = [curves.get(f, np.zeros((0, 2))) for f in range(frames[0], frames[-1] + 1)]
        t = evaluate_temporal(seq)
        if len(t):
            t["frame"] = t["frame"] + frames[0]
            t["method"] = name
            parts.append(t)
    if not parts:
        df["temporal_rms"] = np.nan
        df["endpoint_jump"] = np.nan
        return df
    t = pd.concat(parts, ignore_index=True)[["method", "frame", "temporal_rms", "endpoint_jump"]]
    return df.drop(columns=[c for c in ("temporal_rms", "endpoint_jump") if c in df.columns]).merge(
        t, on=["method", "frame"], how="left")


def run_datasets(datasets, methods, frames=None, **kw) -> pd.DataFrame:
    """``run_dataset`` over several datasets (``frames`` may be a dict name -> frames)."""
    out = []
    for ds in datasets:
        ds = _open(ds)
        fr = frames.get(ds.name) if isinstance(frames, dict) else frames
        out.append(run_dataset(ds, methods, frames=fr, **kw))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def load_results(ds_names, methods, cache_dir=CACHE_DIR) -> pd.DataFrame:
    """Cached per-frame tables (with temporal metrics) for the given datasets and methods."""
    out = []
    for name in ds_names:
        dfs, curves = [], {}
        for m in methods:
            pq, _ = _paths(cache_dir, name, m)
            if pq.exists():
                dfs.append(pd.read_parquet(pq))
                curves[m] = load_curves(name, m, cache_dir)
        if dfs:
            out.append(add_temporal(pd.concat(dfs, ignore_index=True), curves))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
