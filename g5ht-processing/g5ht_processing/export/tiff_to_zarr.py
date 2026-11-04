"""Convert a registered TIFF series to one Zarr array: ``<ds>/<reg_type>/NNNN.tif`` -> ``<ds>/<reg_type>.zarr``.

Each TIFF is (Z, C, H, W) uint16; the store is (N, C, Z, H, W) with one chunk per volume. Attributes
(``.zattrs``): provenance (nd2 path, reg_type, created_at, pipeline_version), dimensions, imaging
parameters (volume rate, voxel size, channel names), ``frame_indices`` (acquisition volume number of
each stored frame; gaps where registration failed), the fixed frame (``fixed_frame_index``,
``fixed_mask_path``), ``reg_preset`` (the elastix preset recorded in the first registered TIFF),
``encounter`` (``qc/encounter.json``), ``bad_frames`` (``preprocess/annotations.json``) and
``metadata`` (``metadata.json``) when present. The raw ND2 metadata is written next to it as
``nd2meta.json``. Its ``pixel_microns`` is wrong for these recordings: the attrs carry the true
0.36 x 0.36 x 1.08 um voxel.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone

import numpy as np
import tifffile
from tqdm import tqdm

from ..common.datasets import Dataset
from ..common.imaging import FPS, NUM_Z_STEP, XY_PIXEL_UM, Z_STEP_UM
from ..common.paths import PROJECT_DIR
from ..common.tifs import frame_index, list_tifs


def _nd2_metadata(nd2_path):
    from nd2reader import ND2Reader

    meta = {"volume_rate_hz": FPS, "z_step_um": Z_STEP_UM, "xy_pixel_um": XY_PIXEL_UM,
            "channel_names": ["gfp", "rfp"], "channel_power_percent": [20, 20],
            "n_z_nd2": NUM_Z_STEP, "n_volumes_nd2": None, "nd2meta": None}
    try:
        with ND2Reader(nd2_path) as f:
            meta["nd2meta"] = f.metadata
            meta["n_volumes_nd2"] = int(f.metadata["num_frames"] / NUM_Z_STEP)
    except Exception as e:  # keep converting; the attrs say what is missing
        print(f"  WARNING: could not read ND2 metadata ({type(e).__name__}: {e})")
    return meta


def _git_describe(repo_dir):
    try:
        return subprocess.check_output(["git", "-C", str(repo_dir), "describe", "--always", "--dirty"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _json_fallback(obj):
    if isinstance(obj, range):
        return list(obj)
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def _optional_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def run(ds: Dataset, reg_type="registered_finetuned", force=False):
    """Convert one dataset; returns the zarr path, or None if skipped."""
    import zarr

    from ..confocal.register import read_registered_preset

    reg_dir, zarr_path = ds.path(reg_type), ds.zarr(reg_type)
    if not os.path.isdir(reg_dir):
        print(f"  [skip] registration directory not found: {reg_dir}")
        return None
    if os.path.exists(zarr_path) and not force:
        print(f"  [skip] zarr already exists (use --force to overwrite): {zarr_path}")
        return zarr_path
    tifs = list_tifs(reg_dir)
    if not tifs:
        print(f"  [skip] no .tif files in {reg_dir}")
        return None
    frame_indices = [frame_index(p) for p in tifs]
    N = len(tifs)
    Z, C, H, W = np.asarray(tifffile.imread(tifs[0])).shape
    print(f"  Dataset : {ds.name}\n  Reg type: {reg_type}\n  Frames  : {N} | Z={Z} C={C} H={H} W={W}\n  Output  : {zarr_path}")

    nd2meta = _nd2_metadata(ds.nd2)
    fixed_index, mask_path = ds.fixed_index, ds.fixed_mask_tif
    print(f"  Fixed frame {fixed_index}, mask {mask_path}")
    try:
        reg_preset = read_registered_preset(tifs[0])
    except Exception:
        reg_preset = None

    store = zarr.open(zarr_path, mode="w", shape=(N, C, Z, H, W), chunks=(1, C, Z, H, W), dtype="uint16")
    for i, p in tqdm(list(enumerate(tifs)), desc="TIFF->Zarr"):
        store[i] = np.transpose(np.asarray(tifffile.imread(p), dtype=np.uint16), (1, 0, 2, 3))  # (C, Z, H, W)

    enc = _optional_json(ds.path("qc", "encounter.json"))
    ann = _optional_json(ds.path("preprocess", "annotations.json"))
    bad = None
    if ann:
        bad = ann.get("bad_frames")
        bad = bad.get("add", []) if isinstance(bad, dict) else bad
    store.attrs.update({
        "nd2_path": ds.nd2, "out_dir": ds.dir, "reg_type": reg_type,
        "created_at": datetime.now(timezone.utc).isoformat(), "pipeline_version": _git_describe(PROJECT_DIR),
        "n_frames": N, "n_channels": C, "n_z": Z, "height": H, "width": W, "dtype": "uint16", "dim_order": "T C Z H W",
        "frame_indices": frame_indices,
        "volume_rate_hz": nd2meta["volume_rate_hz"], "z_step_um": nd2meta["z_step_um"], "xy_pixel_um": nd2meta["xy_pixel_um"],
        "channel_names": nd2meta["channel_names"], "channel_power_percent": nd2meta["channel_power_percent"],
        "n_volumes_nd2": nd2meta["n_volumes_nd2"],
        "fixed_frame_index": fixed_index, "fixed_mask_path": mask_path,
        "reg_preset": reg_preset,
        "encounter": enc.get("confocal_volume") if enc else None,
        "bad_frames": [int(b) for b in bad] if bad else [],
        "metadata": _optional_json(ds.path("metadata.json")),
    })
    with open(ds.path("nd2meta.json"), "w") as f:
        json.dump(nd2meta["nd2meta"], f, indent=2, default=_json_fallback)
    print(f"  Done -> {zarr_path}")
    return zarr_path
