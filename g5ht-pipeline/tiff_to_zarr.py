#!/usr/bin/env python
"""Convert a directory of registered TIFF frames to a single Zarr array.

The TIFFs are expected to be the output of the g5ht registration pipeline,
stored under:
    <output_dir>/<reg_type>/<frame_index>.tif

Each TIFF has shape (Z, C, H, W) with dtype uint16.

The output Zarr is written to:
    <output_dir>/<reg_type>.zarr

with shape (N, C, Z, H, W) and one chunk per frame.

Metadata stored as Zarr attributes (.zattrs):
  - nd2_path         : absolute path of the source ND2 file
  - reg_type         : registration type string (e.g. 'registered_finetuned')
  - n_frames         : number of volumes (T)
  - n_channels       : number of fluorescence channels (C)
  - n_z              : number of z-slices
  - height / width   : spatial dimensions
  - dtype            : array dtype string
  - volume_rate_hz   : estimated volumes/second (derived from ND2 metadata)
  - z_step_um        : z step size in micrometres
  - xy_pixel_um      : lateral pixel size in micrometres
  - channel_names    : list of channel name strings
  - frame_indices    : array of original TIFF filename indices (int), in order
  - created_at       : ISO-8601 timestamp
  - pipeline_version : git describe of g5ht-pipeline at conversion time

Usage:
    # single dataset (typical):
    uv run --no-sync python tiff_to_zarr.py --nd2 /path/to/worm.nd2

    # choose a different registration flavour:
    uv run --no-sync python tiff_to_zarr.py --nd2 /path/to/worm.nd2 --reg-type registered_elastix

    # overwrite an existing zarr:
    uv run --no-sync python tiff_to_zarr.py --nd2 /path/to/worm.nd2 --force
"""

import argparse
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import json
import glob
import numpy as np
import tifffile
import zarr
from tqdm import tqdm

# ── pipeline imports ──────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import utils  # noqa: E402 (must follow sys.path fixup)


# ─────────────────────────────────────────────────────────────────────────────
# ND2 metadata helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_nd2_metadata(nd2_path: str) -> dict:
    """Extract imaging parameters from the ND2 file."""
    from nd2reader import ND2Reader

    # default metadata, change per dataset after processing if needed
    meta = {
        "volume_rate_hz": 1/0.533,
        "z_step_um": 1.08,
        "xy_pixel_um": 0.36,
        "channel_names": ['gfp','rfp'],
        "channel_power_percent": [20, 20], 
        "n_z_nd2": 41,
        "n_volumes_nd2": None, # set below
        "nd2meta": None,  # raw metadata dict from nd2reader
    }
    with ND2Reader(nd2_path) as f:
        nd2meta = f.metadata
        meta["nd2meta"] = nd2meta
        nframes = nd2meta['num_frames']
        meta["n_volumes_nd2"] = int(nframes / 41)
            
    return meta


def _git_describe(repo_dir: str) -> str:
    '''
    Return the output of `git describe --always --dirty` for the given repo_dir. This is used to record the version of the g5ht-pipeline at conversion time.
    '''
    try:
        return subprocess.check_output(
            ["git", "-C", repo_dir, "describe", "--always", "--dirty"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"
    
def _json_fallback(obj):
    """``json.dump`` default hook: serialize ``range`` objects as lists."""
    if isinstance(obj, range):
        return list(obj)
    raise TypeError(f"Type {type(obj)} not serializable")




# ─────────────────────────────────────────────────────────────────────────────
# Core conversion
# ─────────────────────────────────────────────────────────────────────────────

def tiff_to_zarr(nd2_path: str, reg_type: str = "registered_finetuned", force: bool = False):
    """Convert TIFF frames in <out_dir>/<reg_type>/ to a Zarr array.

    Returns the path of the written Zarr store, or None if skipped.
    """
    nd2_path = os.path.abspath(nd2_path)
    out_dir = utils.get_output_dir(nd2_path)
    reg_dir = os.path.join(out_dir, reg_type)
    zarr_path = os.path.join(out_dir, f"{reg_type}.zarr")

    if not os.path.isdir(reg_dir):
        print(f"  [skip] Registration directory not found: {reg_dir}")
        return None

    if os.path.exists(zarr_path) and not force:
        print(f"  [skip] Zarr already exists (use --force to overwrite): {zarr_path}")
        return zarr_path

    # ── discover TIFFs ────────────────────────────────────────────────────────
    tif_files = sorted(
        glob.glob(os.path.join(reg_dir, "*.tif")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
    )
    if not tif_files:
        print(f"  [skip] No .tif files found in {reg_dir}")
        return None

    # record the original TIFF filename indices (may have gaps if frames were
    # dropped during registration)
    frame_indices = [int(os.path.splitext(os.path.basename(p))[0]) for p in tif_files]

    N = len(tif_files)
    first = np.array(tifffile.imread(tif_files[0]))  # (Z, C, H, W)
    Z, C, H, W = first.shape

    print(f"  Dataset  : {os.path.basename(nd2_path)}")
    print(f"  Reg type : {reg_type}")
    print(f"  Frames   : {N}  |  shape per frame: Z={Z} C={C} H={H} W={W}")
    print(f"  Output   : {zarr_path}")

    # ── ND2 metadata ──────────────────────────────────────────────────────────
    nd2meta = _get_nd2_metadata(nd2_path)
    print(f"  Volume rate : {nd2meta['volume_rate_hz']} Hz")
    print(f"  z-step      : {nd2meta['z_step_um']} µm")
    print(f"  xy pixel    : {nd2meta['xy_pixel_um']} µm/px")
    
    # ── Fixed frame and mask ──────────────────────────────────────────────────────────
    fixed_fn = glob.glob(os.path.join(out_dir, 'fixed_[0-9][0-9][0-9][0-9]*.tif'))[0]
    # extract the 4 digits and convert to int
    fixed_index = int(re.search(r'fixed_(\d{4})', fixed_fn).group(1))
    print(f"  Fixed frame index: {fixed_index}")
    mask_pth = glob.glob(os.path.join(out_dir, 'fixed_mask_[0-9][0-9][0-9][0-9]*.tif'))[0]
    print(f"  Fixed mask path: {mask_pth}")

    # ── create / overwrite Zarr ───────────────────────────────────────────────
    #  chunking by frame (T) means each chunk is one frame, which is efficient for reading/writing frames, but can be inefficient for operations across frames
    store = zarr.open(
        zarr_path,
        mode="w",
        shape=(N, C, Z, H, W),
        chunks=(1, C, Z, H, W),
        dtype="uint16",
    )

    for i, tif_path in tqdm(enumerate(tif_files), total=N, desc="TIFF→Zarr"):
        img = np.array(tifffile.imread(tif_path), dtype=np.uint16)  # (Z, C, H, W)
        store[i] = np.transpose(img, (1, 0, 2, 3))  # → (C, Z, H, W)

    # ── write attributes ──────────────────────────────────────────────────────
    
    store.attrs.update(
        {
            # provenance
            "nd2_path": nd2_path,
            "out_dir": out_dir,
            "reg_type": reg_type,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pipeline_version": _git_describe(SCRIPT_DIR),
            # array dimensions
            "n_frames": N,
            "n_channels": C,
            "n_z": Z,
            "height": H,
            "width": W,
            "dtype": "uint16",
            "dim_order": "T C Z H W",
            # per-frame bookkeeping
            "frame_indices": frame_indices,  # original TIFF filename indices, stores the actual volume number at acquisition time (may have gaps if frames were dropped during registration)
            # imaging parameters (may be None if ND2 read failed)
            "volume_rate_hz": nd2meta["volume_rate_hz"],
            "z_step_um": nd2meta["z_step_um"],
            "xy_pixel_um": nd2meta["xy_pixel_um"],
            "channel_names": nd2meta["channel_names"],
            "channel_power_percent": nd2meta["channel_power_percent"],
            "n_volumes_nd2": nd2meta["n_volumes_nd2"],
            "fixed_frame_index": fixed_index,
            "fixed_mask_path": mask_pth
        }
    )
    
    # save nd2meta['nd2meta'] as a separate JSON file for easier access (the raw ND2 metadata can be large and may contain non-JSON-serializable values)
    nd2meta_path = os.path.join(out_dir, "nd2meta.json")
    with open(nd2meta_path, "w") as f:
        json.dump(nd2meta["nd2meta"], f, indent=2, default=_json_fallback)
    
    print(f"  Done → {zarr_path}")
    return zarr_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """CLI entry point: convert one dataset's registered TIFF series to a Zarr store."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--nd2", required=True, help="Path to the source ND2 file.")
    parser.add_argument(
        "--reg-type",
        default="registered_finetuned",
        help="Registration sub-directory name (default: registered_finetuned).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing Zarr store.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.nd2):
        print(f"ERROR: ND2 file not found: {args.nd2}", file=sys.stderr)
        return 1

    tiff_to_zarr(args.nd2, reg_type=args.reg_type, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
