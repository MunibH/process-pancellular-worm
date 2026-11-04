"""Step 4: maximum-intensity projections of every volume + an RGB movie.

Outputs ``<ds>/mip_<tif_dir>.tif`` (T, 2, H, W) uint16, ``mip_<tif_dir>_frames.json`` (positional
frame -> source volume number; volumes that failed upstream are absent), ``mip_<tif_dir>.mp4``
and ``means.png`` (per-frame channel means).
"""
from __future__ import annotations

import json
import os

import imageio
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from ..common.datasets import Dataset
from ..common.images import rgb_from_channels
from ..common.tifs import frame_index, list_tifs
from ..config import PipelineConfig

TIF_DIR = "bleach_corrected"


def write_mip(out_dir, tif_dir):
    """Stack the z-max projection of every ``<out_dir>/<tif_dir>/NNNN.tif`` into one MIP tif."""
    mip_path = os.path.join(out_dir, "mip_" + tif_dir + ".tif")
    tif_files = list_tifs(os.path.join(out_dir, tif_dir))
    if not tif_files:
        raise FileNotFoundError(f"no volumes in {os.path.join(out_dir, tif_dir)}")
    with open(os.path.splitext(mip_path)[0] + "_frames.json", "w") as f:
        json.dump([frame_index(p) for p in tif_files], f)
    with tifffile.TiffWriter(mip_path, bigtiff=True, imagej=True) as tif:
        for tif_file in tif_files:
            stack = tifffile.imread(tif_file)
            if stack.ndim == 3:
                stack = stack[np.newaxis]
            gfp, rfp = np.max(stack, axis=0).astype(np.float32)
            tif.write(np.stack([gfp, rfp], axis=0).clip(0, 4095).astype(np.uint16), contiguous=True)
            print(f"{os.path.basename(tif_file)} written to {os.path.basename(mip_path)}")
    mip = tifffile.imread(mip_path)
    if mip.ndim == 4:
        gfp_means, rfp_means = np.mean(mip, axis=(2, 3)).T
        plt.subplot(211); plt.plot(gfp_means, c="C2"); plt.xlim(0, len(mip))
        plt.title(f"Max GFP mean: index {np.argmax(gfp_means)}")
        plt.subplot(212); plt.plot(rfp_means, c="C3"); plt.xlim(0, len(mip))
        plt.title(f"Max RFP mean: index {np.argmax(rfp_means)}")
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, "means.png")); plt.close()
    return mip_path


def make_rgb(frame, rmax, gmax):
    """(2, H, W) MIP frame -> uint8 RGB (RFP red, GFP green)."""
    gfp, rfp = frame
    return rgb_from_channels(gfp, rfp, gmax, rmax)


def write_mp4(out_dir, tif_dir, rmax, gmax, fps, quality):
    mip = tifffile.imread(os.path.join(out_dir, "mip_" + tif_dir + ".tif"))
    with imageio.get_writer(os.path.join(out_dir, "mip_" + tif_dir + ".mp4"), fps=fps, codec="mjpeg",
                            quality=quality, pixelformat="yuvj444p") as mp4:
        for frame in mip:
            mp4.append_data(make_rgb(frame, rmax, gmax))


def run(ds: Dataset, cfg: PipelineConfig, *, force=False, n_jobs=None, tif_dir=TIF_DIR, only_mp4=False):
    rmax, gmax = cfg.display_ranges_for(ds)
    if not only_mp4:
        write_mip(ds.dir, tif_dir)
    write_mp4(ds.dir, tif_dir, rmax, gmax, cfg.mip_framerate, cfg.mip_mp4_quality)
