"""Paths and per-dataset access to the stage-1 files that step 7 reads and writes.

A dataset directory ``<ds>`` (the ``.nd2`` path without extension) holds ``label.tif`` ((T, 512, 512)
bool DeepLab mask of the RFP MIP), ``frames.json`` (label frame -> volume number), ``spline.json``
({volume: [[y, x], ...]} written by step 7), ``dilated.tif`` (the dilated mask step 7 skeletonised),
``mip_bleach_corrected.tif`` ((T, 2, 512, 512) uint16, channel 1 = RFP, 1.3 GB -> read per page),
``orient_nose.csv`` (hand clicks ``frame,nose_y,nose_x``, *positional* frame index; coarse orientation
hints, not tip positions) and, after step 8, ``oriented.json`` (nose-first, truncated to 350 points).

Everything is read lazily and per frame; nothing here writes into a dataset directory.
"""
from __future__ import annotations

import json
import os
import re
import sys
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import tifffile

GFP, RFP = 0, 1
XY_PIXEL_UM = 0.36          # never the ND2 metadata pixel size (0.77, wrong for these recordings)
IMAGE_SHAPE = (512, 512)

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent                 # .../g5ht-spline-validation
REPO_ROOT = PROJECT_DIR.parent                   # .../g5ht
PROCESSING_DIR = Path(os.environ.get("G5HT_PROCESSING_DIR", REPO_ROOT / "g5ht-processing"))
DATA_ROOT = Path(os.environ.get("G5HT_DATA_ROOT", "/orcd/data/flavell/001/g5ht/DATA"))
DATASETS_TXT = Path(os.environ.get("G5HT_DATASETS", PROCESSING_DIR / "datasets.txt"))
CACHE_DIR = PROJECT_DIR / "cache"

DEFAULT_DATASETS = [
    "date-20260617_strain-ISg5HT_condition-starvedpatch_worm012",   # IS strain, starved, 27 nose clicks
    "date-20251112_strain-ISg5HT_condition-fedpatch_worm002",       # IS strain, fed, ~100 nose clicks
    "date-20250220_strain-EXg5HT_41z_starved_worm004",              # older EX-strain era
]


def import_pipeline():
    """Import the real stage-1/2 modules from ``PROCESSING_DIR`` (``spline``, ``warp``, ``orient``)."""
    if str(PROCESSING_DIR) not in sys.path:
        sys.path.insert(0, str(PROCESSING_DIR))
    from g5ht_processing.confocal import orient, spline, warp
    return SimpleNamespace(spline=spline, warp=warp, orient=orient)


def resolve_dir(path) -> str:
    """Accept a dataset output directory, its ``.nd2`` path, or a bare ``date-YYYYMMDD_...`` name."""
    p = str(path).rstrip("/")
    if p.endswith(".nd2"):
        p = p[:-4]
    if os.path.isdir(p):
        return p
    m = re.match(r"date-(\d{8})_", os.path.basename(p))
    if m:
        cand = DATA_ROOT / m.group(1) / os.path.basename(p)
        if cand.is_dir():
            return str(cand)
    raise FileNotFoundError(f"cannot resolve dataset {path!r}")


def _strip_note(line: str) -> str:
    return re.sub(r"\s*\(.*\)\s*$", "", line.strip())


def find_datasets(require=("spline.json", "orient_nose.csv"), datasets_txt=DATASETS_TXT) -> list[str]:
    """Dataset directories listed anywhere in ``datasets.txt`` that have every file in ``require``."""
    out, seen = [], set()
    if not Path(datasets_txt).exists():
        return out
    with open(datasets_txt) as f:
        for line in f:
            line = _strip_note(line)
            if not line or line.startswith("#") or not line.endswith(".nd2"):
                continue
            d = line[:-4]
            if d in seen or not os.path.isdir(d):
                continue
            seen.add(d)
            if all(os.path.exists(os.path.join(d, r)) for r in require):
                out.append(d)
    return out


class SplineDataset:
    """Per-frame access to one dataset's stage-1 files (positional frame index ``i`` everywhere)."""

    def __init__(self, path):
        self.dir = resolve_dir(path)
        self.name = os.path.basename(self.dir)

    def __repr__(self):
        return f"SplineDataset({self.name!r}, n_frames={self.n_frames})"

    def path(self, *parts) -> str:
        return os.path.join(self.dir, *parts)

    def has(self, *parts) -> bool:
        return os.path.exists(self.path(*parts))

    # --- frame <-> volume ------------------------------------------------------------------
    @cached_property
    def n_frames(self) -> int:
        with tifffile.TiffFile(self.path("label.tif")) as t:
            return len(t.pages)

    @cached_property
    def volume_numbers(self) -> list[int]:
        if self.has("frames.json"):
            with open(self.path("frames.json")) as f:
                vols = [int(v) for v in json.load(f)]
            if len(vols) == self.n_frames:
                return vols
        return list(range(self.n_frames))

    def pos_to_vol(self, i: int) -> int:
        return self.volume_numbers[i]

    @cached_property
    def _vol_to_pos(self) -> dict[int, int]:
        return {v: i for i, v in enumerate(self.volume_numbers)}

    def vol_to_pos(self, vol: int) -> int:
        return self._vol_to_pos[int(vol)]

    # --- images ----------------------------------------------------------------------------
    def label(self, i: int) -> np.ndarray:
        return np.asarray(tifffile.imread(self.path("label.tif"), key=int(i))).astype(bool)

    def dilated(self, i: int) -> np.ndarray | None:
        if not self.has("dilated.tif"):
            return None
        return np.asarray(tifffile.imread(self.path("dilated.tif"), key=int(i))).astype(bool)

    def rfp(self, i: int, channel: int = RFP) -> np.ndarray | None:
        """One MIP page ((512, 512) uint16); pages are stored (T, C) interleaved."""
        if not self.has("mip_bleach_corrected.tif"):
            return None
        return np.asarray(tifffile.imread(self.path("mip_bleach_corrected.tif"), key=2 * int(i) + channel))

    # --- stored centerlines -----------------------------------------------------------------
    @cached_property
    def stored_splines(self) -> dict[int, np.ndarray]:
        """``spline.json`` as {volume: (N, 2) int (y, x)} (empty frames -> (0, 2))."""
        with open(self.path("spline.json")) as f:
            d = json.load(f)
        return {int(k): np.asarray(v, dtype=int).reshape(-1, 2) for k, v in d.items()}

    def stored_spline(self, i: int) -> np.ndarray:
        return self.stored_splines.get(self.pos_to_vol(i), np.zeros((0, 2), int))

    @cached_property
    def oriented_splines(self) -> dict[int, np.ndarray] | None:
        if not self.has("oriented.json"):
            return None
        with open(self.path("oriented.json")) as f:
            d = json.load(f)
        return {int(k): np.asarray(v, dtype=float).reshape(-1, 2) for k, v in d.items()}

    def oriented_head(self, i: int) -> np.ndarray | None:
        """Nose position of the oriented step-8 spline (first point), or None."""
        o = self.oriented_splines
        if o is None:
            return None
        arr = o.get(self.pos_to_vol(i))
        return None if arr is None or len(arr) == 0 else arr[0]

    @cached_property
    def _nose_df(self) -> pd.DataFrame:
        if not self.has("orient_nose.csv"):
            return pd.DataFrame(columns=["frame", "nose_y", "nose_x"])
        df = pd.read_csv(self.path("orient_nose.csv"))
        df = df[df["frame"] < self.n_frames].astype(int)
        return df.sort_values("frame").reset_index(drop=True)

    def nose_clicks(self) -> pd.DataFrame:
        """``orient_nose.csv`` (columns frame, nose_y, nose_x; positional frame) or an empty frame."""
        return self._nose_df

    def nose_click(self, i: int) -> np.ndarray | None:
        df = self.nose_clicks()
        r = df[df["frame"] == int(i)]
        return None if len(r) == 0 else np.array([r.iloc[0]["nose_y"], r.iloc[0]["nose_x"]], float)

    def nonempty_frames(self) -> list[int]:
        return [i for i in range(self.n_frames) if len(self.stored_spline(i)) > 0]

    def summary(self) -> dict:
        n_pts = [len(self.stored_spline(i)) for i in range(self.n_frames)]
        return dict(name=self.name, n_frames=self.n_frames, n_empty=int(sum(n == 0 for n in n_pts)),
                    median_pts=int(np.median([n for n in n_pts if n] or [0])),
                    n_nose_clicks=int(len(self.nose_clicks())), oriented=self.has("oriented.json"))
