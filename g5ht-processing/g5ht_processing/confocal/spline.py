"""Step 7: centerline (spline) of the worm mask in every frame of ``label.tif``.

The largest component of the mask is dilated (``cfg.spline_r_dilation``), then eroded by
``r_dilation + r_erosion`` and skeletonized; branch points are removed and the longest remaining
path is walked from one endpoint. Outputs ``<ds>/spline.json`` (volume number -> list of (y, x)),
``dilated.tif``, ``spline.tif`` (QC) and ``spline_0000.png``. Point order is arbitrary here;
step 8 (orient) resolves head/tail.
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import tifffile
import tqdm
from skimage import measure, morphology

from ..common.datasets import Dataset
from ..config import PipelineConfig

R_DILATION = 8
R_EROSION = 32


def resolve_volume_numbers(label_dir, n_frames):
    """Positional label frame -> source volume number (``frames.json``, else bleach_corrected/ listing)."""
    frames_json = os.path.join(label_dir, "frames.json")
    if os.path.exists(frames_json):
        with open(frames_json) as f:
            vols = json.load(f)
        if len(vols) == n_frames:
            return [int(v) for v in vols]
        print(f"Warning: frames.json has {len(vols)} entries but label has {n_frames} frames; falling back.")
    bleach_dir = os.path.join(label_dir, "bleach_corrected")
    if os.path.isdir(bleach_dir):
        try:
            files = sorted(glob.glob(os.path.join(bleach_dir, "*.tif")),
                           key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
            vols = [int(os.path.splitext(os.path.basename(p))[0]) for p in files]
        except ValueError:
            vols = []
        if len(vols) == n_frames:
            return vols
    print("Warning: could not map label frames to volume numbers; using positional indices.")
    return list(range(n_frames))


def plot_spline_overlay(label, spline, save_dir, save=True, show=False):
    """Centerline over a label image, first point green (head after orientation), last red."""
    spline = np.asarray(spline)
    plt.figure(figsize=(8, 8))
    plt.imshow(label, cmap="gray")
    if len(spline):
        plt.plot(spline[:, 1], spline[:, 0], "-", linewidth=3)
        plt.plot(spline[0, 1], spline[0, 0], "go", markersize=10)
        plt.plot(spline[-1, 1], spline[-1, 0], "ro", markersize=10)
        plt.title(f"First Point (green): ({spline[0, 0]}, {spline[0, 1]}), Last Point (red): ({spline[-1, 0]}, {spline[-1, 1]})")
    plt.xticks(np.arange(0, label.shape[1], 25)); plt.yticks(np.arange(0, label.shape[0], 25))
    plt.axis("equal")
    if save:
        plt.savefig(os.path.join(save_dir, "spline_0000.png"), dpi=300)
    if show:
        plt.show()
    plt.close()


def load_and_plot_spline_overlay(ds_dir, save=False, show=True):
    label = tifffile.imread(os.path.join(ds_dir, "label.tif"))[0]
    with open(os.path.join(ds_dir, "spline.json")) as f:
        d = json.load(f)
    first = min(d.keys(), key=int)
    plot_spline_overlay(label, np.array(d[first]), ds_dir, save=save, show=show)


def get_dilated_seg(seg, r=R_DILATION):
    """Largest connected component of ``seg``, isotropically dilated by ``r``."""
    lab = measure.label(seg)
    props = measure.regionprops(lab)
    if not props:
        return np.zeros(seg.shape, bool)
    seg = lab == max(props, key=lambda p: p.area).label
    return morphology.isotropic_dilation(seg, r)


def get_ske(seg, r=R_EROSION + R_DILATION):
    """Erode by ``r`` and skeletonize."""
    return morphology.skeletonize(morphology.isotropic_erosion(seg.copy(), r))


def make_graph(ske):
    """8-connected pixel graph of a skeleton; nodes are (row, col)."""
    G = nx.Graph()
    rows, cols = [i.tolist() for i in np.where(ske)]
    for r, c in zip(rows, cols):
        G.add_node((r, c))
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nb = (r + dr, c + dc)
            if 0 <= nb[0] < ske.shape[0] and 0 <= nb[1] < ske.shape[1] and ske[nb]:
                G.add_edge((r, c), nb)
    return G


def get_largest(G):
    """Remove branch points (degree > 2) and return the largest remaining path (may be empty)."""
    G.remove_nodes_from([n for n, d in G.degree() if d > 2])
    try:
        largest = max(nx.connected_components(G), key=len)
    except ValueError:
        largest = []
    return G.subgraph(largest)


def follow_nodes(G):
    """Order the nodes of a simple path by walking from one endpoint."""
    start = next(n for n, d in G.degree() if d == 1)
    return [start] + [v for _, v in nx.bfs_edges(G, source=start)]


def visualize_frame(seg, nodes, spline_dilation=4):
    out = np.zeros(seg.shape, bool)
    for n in nodes:
        out[n] = True
    out = morphology.isotropic_dilation(out, spline_dilation)
    return np.logical_and(seg, np.logical_not(out))


def fit_splines(label_dir, r_dilation=R_DILATION, r_erosion=R_EROSION):
    """Centerline for every frame of ``<label_dir>/label.tif`` -> spline.json, dilated.tif, spline.tif."""
    label = tifffile.imread(os.path.join(label_dir, "label.tif"))
    volume_numbers = resolve_volume_numbers(label_dir, len(label))
    dilated = np.zeros(label.shape, bool)
    viz = np.zeros(label.shape, bool)
    splines = {}
    for i, frame in tqdm.tqdm(enumerate(label), total=len(label)):
        seg = get_dilated_seg(frame, r_dilation)
        largest = get_largest(make_graph(get_ske(seg, r_erosion + r_dilation)))
        nodes = []
        if len(largest):
            try:
                nodes = follow_nodes(largest)
            except Exception as e:
                print(f"Error processing frame {i}: {e}; setting nodes to empty list for this frame.")
        dilated[i] = seg
        viz[i] = visualize_frame(seg, nodes)
        splines[volume_numbers[i]] = nodes
    tifffile.imwrite(os.path.join(label_dir, "dilated.tif"), dilated)
    tifffile.imwrite(os.path.join(label_dir, "spline.tif"), viz)
    with open(os.path.join(label_dir, "spline.json"), "w") as f:
        json.dump(splines, f, indent=4)
    plot_spline_overlay(label[0], np.array(splines[volume_numbers[0]]), label_dir, save=True)
    return splines


def run(ds: Dataset, cfg: PipelineConfig, *, force=False, n_jobs=None):
    return fit_splines(ds.dir, r_dilation=cfg.spline_r_dilation, r_erosion=cfg.spline_r_erosion)
