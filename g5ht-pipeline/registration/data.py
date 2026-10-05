"""Dataset access for registration experiments.

Volumes are (Z, C, Y, X) with C = (GFP, RFP); straightened (``warped``) volumes are (39, 2, 200, 500).
"""
from __future__ import annotations

import glob
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from g5ht_common.imaging import VOXEL_SIZE_XYZ_UM  # noqa: E402

GFP, RFP = 0, 1
# Straightened-frame voxel size (um), (x, y, z) = (0.36, 0.36, 1.08): warp.py maps 1 px -> 1 px
# in-plane, so it equals the raw voxel size. See g5ht_common/imaging.py.
DEFAULT_SPACING_XYZ = VOXEL_SIZE_XYZ_UM


@dataclass
class Dataset:
    """Paths of one processed recording (the nd2 path without its extension)."""

    root: Path

    @classmethod
    def from_path(cls, path):
        """Build from a dataset directory or its ``.nd2`` path."""
        p = Path(path)
        return cls(p.with_suffix("") if p.suffix == ".nd2" else p)

    @property
    def name(self) -> str:
        return self.root.name

    def _one(self, pattern):
        hits = sorted(glob.glob(str(self.root / pattern)))
        if not hits:
            raise FileNotFoundError(f"no {pattern} in {self.root}")
        return Path(hits[0])

    @property
    def fixed_path(self) -> Path:
        return self._one("fixed_[0-9][0-9][0-9][0-9].tif")

    @property
    def fixed_mask_path(self) -> Path:
        return self._one("fixed_mask_[0-9][0-9][0-9][0-9].tif")

    @property
    def fixed_index(self) -> int:
        return int(self.fixed_path.stem.split("_")[1])

    def method_dir(self, method: str) -> Path:
        """Directory of per-volume outputs for an on-disk method (e.g. ``registered_elastix``)."""
        return self.root / method

    def spacing_xyz(self):
        """Voxel size (x, y, z) in um: always :data:`DEFAULT_SPACING_XYZ` = (0.36, 0.36, 1.08).

        ``nd2meta.json`` is deliberately not used: its ``pixel_microns`` (0.7715) is wrong for
        these recordings.
        """
        return tuple(DEFAULT_SPACING_XYZ)


def load_fixed(ds: Dataset):
    """Return ``(fixed (Z,2,Y,X) float32, fixed_mask (Y,X) bool)``."""
    fixed = tifffile.imread(ds.fixed_path).astype(np.float32)
    mask = np.squeeze(tifffile.imread(ds.fixed_mask_path)).astype(bool)
    return fixed, mask


def load_method_volume(ds: Dataset, method: str, index: int):
    """Load ``<method>/<index>.tif`` as (Z,2,Y,X) float32, or None if missing."""
    p = ds.method_dir(method) / f"{index:04d}.tif"
    return tifffile.imread(p).astype(np.float32) if p.exists() else None


def load_moving_mask(ds: Dataset, index: int):
    """Load the warped worm mask ``masks/<index>.tif`` as (Y,X) bool."""
    return np.squeeze(tifffile.imread(ds.root / "masks" / f"{index:04d}.tif")).astype(bool)


def regenerate_warped(ds: Dataset, index: int, cache_dir, n_jobs: int = 4):
    """Return the straightened volume + mask for ``index``, recreating them if ``warped/`` was deleted.

    Uses exactly the transform of ``warp.py`` (``initialize_tform`` on ``oriented.json``, order-3
    slice warps of ``bleach_corrected/<index>.tif``). Results are cached as
    ``<cache_dir>/<dataset>/warped/<index>.tif`` (+ ``masks/``), never inside the dataset.

    Returns:
        tuple[np.ndarray, np.ndarray]: ((Z,2,200,500) float32 volume, (200,500) bool mask).
    """
    on_disk = ds.root / "warped" / f"{index:04d}.tif"
    if on_disk.exists():
        return tifffile.imread(on_disk).astype(np.float32), load_moving_mask(ds, index)

    cdir = Path(cache_dir) / ds.name
    vol_p, mask_p = cdir / "warped" / f"{index:04d}.tif", cdir / "masks" / f"{index:04d}.tif"
    if vol_p.exists() and mask_p.exists():
        return tifffile.imread(vol_p).astype(np.float32), tifffile.imread(mask_p).astype(bool)

    from joblib import Parallel, delayed
    from skimage import transform

    import warp  # g5ht-pipeline/warp.py

    spline_dict = {int(k): v for k, v in json.loads((ds.root / "oriented.json").read_text()).items()}
    if index not in spline_dict:
        raise KeyError(f"volume {index} has no oriented spline")
    tform = warp.initialize_tform(np.array(spline_dict[index]))
    stack = tifffile.imread(ds.root / "bleach_corrected" / f"{index:04d}.tif").astype(np.float32)

    def slice_warp(z):
        out = [transform.warp(stack[z, c], tform, output_shape=(200, 500), preserve_range=True, order=3)
               for c in range(stack.shape[1])]
        return np.clip(np.array(out), 0, 4095).astype(np.uint16)

    warped = np.array(Parallel(n_jobs=n_jobs)(delayed(slice_warp)(z) for z in range(len(stack))))
    pos = sorted(spline_dict).index(index)
    dilated = tifffile.imread(ds.root / "dilated.tif", key=pos)
    wmask = transform.warp(dilated, tform, output_shape=(200, 500), order=0).astype(bool)

    os.makedirs(vol_p.parent, exist_ok=True)
    os.makedirs(mask_p.parent, exist_ok=True)
    tifffile.imwrite(vol_p, warped, imagej=True)
    tifffile.imwrite(mask_p, wmask)
    return warped.astype(np.float32), wmask


def _tangent_angles(spline, n=50):
    """Resample a (N,2) centerline to ``n`` points by arc length; return mean-removed tangent angles."""
    pts = np.asarray(spline, float)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if seg[-1] <= 0:
        return np.zeros(n - 1)
    s = np.linspace(0, seg[-1], n)
    res = np.c_[np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])]
    ang = np.unwrap(np.arctan2(*np.diff(res, axis=0).T))
    return ang - ang.mean()


def posture_features(ds: Dataset, head_px: int = 400):
    """Tangent-angle posture descriptor of the first ``head_px`` spline points for every volume.

    Only the anterior part is used because ``warp.py`` straightens 100 px anterior / 400 px
    posterior of the first spline point.

    Returns:
        tuple[np.ndarray, np.ndarray]: (volume indices (N,), features (N, 49)).
    """
    spline_dict = json.loads((ds.root / "oriented.json").read_text())
    idx, feats = [], []
    for k in sorted(spline_dict, key=int):
        pts = np.asarray(spline_dict[k], float)
        if pts.ndim != 2 or len(pts) < 10:
            continue
        idx.append(int(k))
        feats.append(_tangent_angles(pts[:head_px]))
    return np.array(idx), np.array(feats)


def posture_difficulty(ds: Dataset):
    """RMS tangent-angle difference (rad) of each volume's posture from the fixed frame's posture.

    Returns:
        dict[int, float]: volume index -> difficulty (0 for the fixed frame).
    """
    idx, feats = posture_features(ds)
    ref = feats[np.where(idx == ds.fixed_index)[0][0]]
    d = np.sqrt(np.mean((feats - ref) ** 2, axis=1))
    return dict(zip(idx.tolist(), d.tolist()))


def sample_frames(ds: Dataset, n_even: int = 12, n_hard: int = 6, exclude_radius: int = 5, seed: int = 0):
    """Pick benchmark frames: ``n_even`` spread over the recording + the ``n_hard`` hardest postures.

    Frames within ``exclude_radius`` volumes of the fixed frame are skipped (they are trivially easy).

    Returns:
        list[int]: sorted unique volume indices.
    """
    diff = posture_difficulty(ds)
    valid = np.array(sorted(i for i in diff if abs(i - ds.fixed_index) > exclude_radius))
    even = valid[np.linspace(0, len(valid) - 1, n_even).round().astype(int)].tolist()
    hard = sorted((i for i in valid if i not in even), key=lambda i: -diff[i])[:n_hard]
    return sorted(set(even) | set(hard))
