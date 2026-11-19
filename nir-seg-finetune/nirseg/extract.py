"""Step 1 - pull NIR frames out of a recording's .h5 as PNGs for SAM / labelme.

Replaces the 'SAVE FRAME PNGs for SegElegan' cells of g5ht-pipeline/nir_v2.ipynb.
Output: <out_root>/<dataset>/<frame_index>.png (grayscale uint8, original 732x968)
        <out_root>/<dataset>/selection.csv  (frame, source, added) - why each frame is there

Frame choice (`select_frames`):
  * uniform : n frames evenly spaced over [start, stop) (the original recipe)
  * random  : n frames drawn at random, at least `min_gap` apart
  * frames  : an explicit list (typed in, or from `picker.FramePicker`)
  * csv     : a CSV with a 'frame' column, e.g. hard_frames.csv from `video-qc`,
              which is how failure cases of the current model get labelled next
Frames already extracted or labelled for that recording are skipped by default.
"""
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

from .paths import h5_for_dataset


def n_frames(dataset=None, h5_path=None):
    with h5py.File(Path(h5_path) if h5_path else h5_for_dataset(dataset), "r") as f:
        return int(f["img_nir"].shape[0])


def read_frame(dataset=None, i=0, h5_path=None):
    with h5py.File(Path(h5_path) if h5_path else h5_for_dataset(dataset), "r") as f:
        return np.asarray(f["img_nir"][int(i)], dtype=np.uint8)


def uniform_frames(n_total, n, start=0, stop=None):
    stop = n_total if stop is None else min(stop, n_total)
    return sorted(set(np.round(np.linspace(start, stop - 1, n)).astype(int).tolist()))


def random_frames(n_total, n, start=0, stop=None, min_gap=10, exclude=(), seed=0):
    """n random frames in [start, stop), >= min_gap from each other and from `exclude`."""
    stop = n_total if stop is None else min(stop, n_total)
    rng = np.random.default_rng(seed)
    taken = sorted(int(e) for e in exclude)
    out = []
    for c in rng.permutation(np.arange(start, stop)):
        if len(out) == n:
            break
        if all(abs(int(c) - t) >= min_gap for t in taken):
            out.append(int(c)); taken.append(int(c))
    return sorted(out)


def frames_from_csv(csv_path, column="frame", max_frames=None, seed=0):
    df = pd.read_csv(csv_path)
    frames = sorted(set(int(f) for f in df[column].dropna()))
    if max_frames is not None and len(frames) > max_frames:
        rng = np.random.default_rng(seed)
        frames = sorted(rng.choice(frames, size=max_frames, replace=False).tolist())
    return frames


def existing_frames(dataset, *roots):
    """Frame indices that already have a PNG under any of <root>/<dataset>/."""
    out = set()
    for r in roots:
        d = Path(r) / dataset
        if d.is_dir():
            out |= {int(p.stem) for p in d.glob("*.png") if p.stem.isdigit()}
    return out


def select_frames(dataset, mode="uniform", n=50, frames=None, csv=None, start=0, stop=None,
                  min_gap=10, seed=0, skip=(), h5_path=None):
    """Frame indices for one recording. `skip` = frames to leave out (already labelled)."""
    total = n_frames(dataset, h5_path)
    skip = set(int(s) for s in skip)
    if mode == "uniform":
        sel = [f for f in uniform_frames(total, n, start, stop) if f not in skip]
    elif mode == "random":
        sel = random_frames(total, n, start, stop, min_gap, skip, seed)
    elif mode == "frames":
        sel = sorted(set(int(f) for f in frames or []))
    elif mode == "csv":
        sel = frames_from_csv(csv, max_frames=None)
        sel = [f for f in sel if f not in skip]
        if n and len(sel) > n:
            sel = sorted(np.random.default_rng(seed).choice(sel, n, replace=False).tolist())
    else:
        raise ValueError(f"unknown mode {mode!r} (uniform | random | frames | csv)")
    return [f for f in sel if 0 <= f < total]


def extract_frames(dataset, out_root, frames=None, n=100, h5_path=None, overwrite=False,
                   source="uniform"):
    """Write the requested frames of `dataset` to <out_root>/<dataset>/<frame>.png."""
    h5_path = Path(h5_path) if h5_path else h5_for_dataset(dataset)
    out_dir = Path(out_root) / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with h5py.File(h5_path, "r") as f:
        ds = f["img_nir"]
        if frames is None:
            frames = uniform_frames(ds.shape[0], n)
        frames = [int(i) for i in frames if 0 <= int(i) < ds.shape[0]]
        for i in frames:
            p = out_dir / f"{i}.png"
            if p.exists() and not overwrite:
                continue
            cv2.imwrite(str(p), np.asarray(ds[i], dtype=np.uint8))
            written.append(i)
    if written:
        log = out_dir / "selection.csv"
        pd.DataFrame({"frame": written, "source": source,
                      "added": time.strftime("%Y-%m-%d %H:%M")}).to_csv(
            log, mode="a", header=not log.exists(), index=False)
    print(f"{dataset}: {len(written)} new / {len(frames)} requested frames -> {out_dir}")
    return out_dir, frames
