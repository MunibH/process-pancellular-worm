"""Step 9 (warp): straighten each volume along its oriented spline.

A smooth B-spline is fitted to the oriented centerline; "ribs" perpendicular to it at regular
intervals are paired with the rows of a straight (200, 500) grid, and a piecewise-affine transform
maps the straight grid back to the curved image (100 px anterior to the nose, 400 px posterior).

Inputs: ``oriented.json``, ``bleach_corrected/NNNN.tif`` (Z, 2, H, W), ``dilated.tif`` (positional
mask stack). Outputs: ``warped/NNNN.tif`` (Z, 2, 200, 500) uint16 and ``masks/NNNN.tif`` (200, 500).
"""
from __future__ import annotations

import json
import os

import numpy as np
import tifffile
from joblib import Parallel, delayed
from scipy.interpolate import splev, splprep
from skimage import transform

from ..common.datasets import Dataset
from ..common.tifs import tif_indices, tif_path

OUTPUT_SHAPE = (200, 500)


def get_length(tck):
    """Arc length (px) of a parametric spline, sampled at 100 points over u in [0, 1]."""
    x, y = splev(np.linspace(0, 1, 100), tck)
    return np.sum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2))


def get_pts(tck, ts, interval=10, r=100):
    """Points on lines perpendicular to the spline at parameters ``ts`` ((row, col), the warp grid)."""
    dxdt, dydt = splev(ts, tck, der=1)
    x, y = splev(ts, tck, der=0)
    out = []
    for i in range(len(ts)):
        norm = np.sqrt(dydt[i] ** 2 + dxdt[i] ** 2)
        dx, dy = dxdt[i] / norm, dydt[i] / norm
        for j in np.arange(-r, r + interval, interval):
            out.append((y[i] - dx * j, x[i] + dy * j))
    return np.array(out)


def initialize_tform(spline_data, nose_len=100, body_len=400, output_shape=OUTPUT_SHAPE):
    """Piecewise-affine transform mapping the straightened frame to the original image.

    ``spline_data``: (N, 2) oriented centerline points, nose first (an empty spline gives a
    horizontal line through the image centre).
    """
    if len(spline_data) == 0:
        spline_data = np.array([[250 + i, 250] for i in range(-nose_len, body_len + 1)])
    tck, _ = splprep(np.asarray(spline_data).T)
    length = get_length(tck)
    u = np.linspace(-nose_len / length, body_len / length, 51)
    pts = get_pts(tck, u)
    src_rows, src_cols = np.meshgrid(np.linspace(0, output_shape[0], 21), np.linspace(0, output_shape[1], 51))
    src = np.dstack([src_cols.flat, src_rows.flat])[0]
    tform = transform.PiecewiseAffineTransform()
    tform.estimate(src, pts)
    return tform


def mask_warp(mask, tform, output_shape=OUTPUT_SHAPE):
    """Nearest-neighbour warp of a 2-D mask into the straightened frame."""
    return transform.warp(mask, tform, output_shape=output_shape, order=0)


def warp_stack(stack, tform, n_jobs=-1, output_shape=OUTPUT_SHAPE):
    """Warp a (Z, C, H, W) float stack slice by slice (cubic) -> (Z, C, *output_shape) uint16."""
    def one(z):
        out = [transform.warp(stack[z, c], tform, output_shape=output_shape, preserve_range=True, order=3)
               for c in range(stack.shape[1])]
        return np.clip(np.array(out), 0, 4095).astype(np.uint16)

    return np.array(Parallel(n_jobs=n_jobs)(delayed(one)(z) for z in range(len(stack))))


def warp_volume(ds: Dataset, index: int, spline_dict=None, output_shape=OUTPUT_SHAPE, n_jobs=-1) -> bool:
    """Straighten volume ``index``; returns False (and skips) if it has no spline or no input tif."""
    if spline_dict is None:
        with open(ds.path("oriented.json")) as f:
            spline_dict = {int(k): v for k, v in json.load(f).items()}
    if index not in spline_dict:
        print(f"No spline for volume {index}; skipping warp.")
        return False
    src = tif_path(ds.path("bleach_corrected"), index)
    if not os.path.exists(src):
        print(f"File not found: {src}")
        return False
    tform = initialize_tform(np.array(spline_dict[index]), output_shape=output_shape)
    stack = tifffile.imread(src).astype(np.float32)
    warped = warp_stack(stack, tform, n_jobs=n_jobs, output_shape=output_shape)
    tifffile.imwrite(tif_path(ds.mkdir("warped"), index), warped, imagej=True)
    pos = sorted(spline_dict).index(index)  # dilated.tif is positional, ordered by volume number
    mask = tifffile.imread(ds.path("dilated.tif"), key=pos)
    tifffile.imwrite(tif_path(ds.mkdir("masks"), index), mask_warp(mask, tform, output_shape))
    return True


def run(ds: Dataset, cfg=None, *, force=False, indices=None, n_jobs=-1) -> int:
    """Step 9 for one dataset: warp every volume with a spline (skipping done ones unless ``force``).

    Returns the number of volumes warped.
    """
    import tqdm

    shape = tuple(cfg.warp_shape) if cfg is not None else OUTPUT_SHAPE
    with open(ds.path("oriented.json")) as f:
        spline_dict = {int(k): v for k, v in json.load(f).items()}
    todo = sorted(spline_dict) if indices is None else [int(i) for i in indices]
    if not force:
        done = tif_indices(ds.path("warped")) & tif_indices(ds.path("masks"))
        skipped = [i for i in todo if i in done]
        todo = [i for i in todo if i not in done]
        if skipped:
            print(f"  Skipped {len(skipped)} already-warped volume(s).")
    n = 0
    for i in tqdm.tqdm(todo, desc="Warping"):
        n += warp_volume(ds, i, spline_dict, output_shape=shape, n_jobs=n_jobs)
    return n
