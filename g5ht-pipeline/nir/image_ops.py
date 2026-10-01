"""Image-processing stuff - Python ports of the ``woRmTools`` C++
routines and the R helper functions used by the SWT pipeline.
Used Claude to help with C++ translation
    
Ported from:
  - src/thinImage.cpp       -> thin_image  (double-LUT morphological thinning)
  - src/dilateAndErode.cpp  -> box_dilate / box_erode
  - src/interparc.cpp       -> interp_arc
  - src/warpWorm.cpp        -> get_worm_widths
  - the R helper functions defined inline in the analysis script
"""

from __future__ import annotations

import numpy as np
import networkx as nx
from scipy import ndimage
from scipy.spatial.distance import cdist
from skimage.morphology import binary_dilation, binary_erosion


# =============================================================================
# Thinning lookup tables (verbatim from src/thinImage.cpp)
# =============================================================================
# These two 512-entry lookup tables implement the classic double-pass
# morphological thinning (``bwmorph 'thin'``). The 9-bit index encodes the 3x3
# neighbourhood; LUT value 1 means "keep the pixel", 0 means "erode it".

_THIN_LUT1_STR = (
    "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,0,1,1,0,0,1,1,0,0,0,0,0,0,0,"
    "0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,"
    "0,0,0,0,1,1,1,1,1,1,1,1,1,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,"
    "1,1,1,1,1,1,1,1,1,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,"
    "1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,"
    "1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,"
    "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,"
    "0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,"
    "0,0,0,0,0,0,1,1,0,0,0,1,0,0,1,1,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,"
    "1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,"
    "1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,"
    "1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,1,1,1,1,1,1,1,1,"
    "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,"
    "0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1"
)

_THIN_LUT2_STR = (
    "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,0,1,1,1,1,0,0,0,0,0,"
    "0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,"
    "0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,0,1,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,"
    "0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,"
    "1,1,1,1,0,0,1,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,1,1,"
    "1,0,0,1,1,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,0,0,1,0,"
    "1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,1,1,1,0,0,1,1,0,1,1,1,0,"
    "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,"
    "0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,"
    "0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,"
    "1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,"
    "1,1,1,0,0,1,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,1,1,1,0,"
    "0,1,1,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,0,0,1,0,1,1,1,"
    "1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,1,1,1,0,0,1,1,0,1,1,1"
)

def _load_thinning_luts():
    """Return (LUT1, LUT2). Parse the original C++ source when available (the
    authoritative copy), otherwise fall back to the embedded transcription."""
    import os
    import re

    cpp = os.path.join("/home/munib/code/swt","from_saba_gdrive", "src", "thinImage.cpp")
    try:
        with open(cpp, "r") as fh:
            text = fh.read()
        arrays = re.findall(r"int\s+LUT\d\[\]\s*=\s*\{([^}]*)\}", text)
        if len(arrays) == 2:
            lut1 = np.array([int(v) for v in arrays[0].split(",") if v.strip()],
                            dtype=np.uint8)
            lut2 = np.array([int(v) for v in arrays[1].split(",") if v.strip()],
                            dtype=np.uint8)
            if lut1.size == 512 and lut2.size == 512:
                return lut1, lut2
    except OSError:
        pass
    return (np.array(_THIN_LUT1_STR.split(","), dtype=np.uint8),
            np.array(_THIN_LUT2_STR.split(","), dtype=np.uint8))


_THIN_LUT1, _THIN_LUT2 = _load_thinning_luts()
assert _THIN_LUT1.size == 512, f"LUT1 has {_THIN_LUT1.size} entries, expected 512"
assert _THIN_LUT2.size == 512, f"LUT2 has {_THIN_LUT2.size} entries, expected 512"

# Correlation kernel mapping a 3x3 neighbourhood to the 9-bit code used by the
# thinning LUTs. Bit weights follow the exact ordering from thinImage.cpp:
#   (r-1,c-1)=1  (r,c-1)=2  (r+1,c-1)=4
#   (r-1,c  )=8  (r,c  )=16 (r+1,c  )=32
#   (r-1,c+1)=64 (r,c+1)=128 (r+1,c+1)=256
_THIN_KERNEL = np.array([[1, 8, 64],
                         [2, 16, 128],
                         [4, 32, 256]], dtype=np.int32)


# =============================================================================
# Basic elementwise helpers (from the R script)
# =============================================================================

def threshold_image(x, t):
    """threshold(x, t) = 0.5 + 0.5*sign(x - t): binary (0/1) float array."""
    return (x > t).astype(np.float64)


def zero_edges(x):
    """Set the edge rows/columns of a 2D array to zero (zeroEdges in R)."""
    x = x.copy()
    x[0, :] = 0
    x[-1, :] = 0
    x[:, 0] = 0
    x[:, -1] = 0
    return x


def angle_diff(x, y):
    """Angular difference that cannot exceed pi (angleDiff in R)."""
    return np.minimum((x - y) % (2 * np.pi), (y - x) % (2 * np.pi))


def is_local_max(indices, context, k, func=np.max):
    """is.localmax: True where context[i] equals the extreme over a +/-k window.

    ``func`` is ``np.max`` for local maxima or ``np.min`` for local minima. NaN
    padding is used at the boundaries, matching the R implementation.
    """
    indices = np.asarray(indices, dtype=int)
    padded = np.concatenate([np.full(k, np.nan), np.asarray(context, dtype=float),
                             np.full(k, np.nan)])
    shifted = indices + k
    result = np.zeros(len(indices), dtype=bool)
    for out_i, i in enumerate(shifted):
        window = padded[i - k:i + k + 1]
        with np.errstate(invalid="ignore"):
            extreme = func(window)
        result[out_i] = (not np.isnan(extreme)) and (padded[i] == extreme)
    return result


def padded_diff(x, lag):
    """paddedDiff: diff at ``lag`` padded with NaN to preserve length."""
    x = np.asarray(x, dtype=float)
    d = x[lag:] - x[:-lag]
    pad_before = int(np.ceil(lag / 2))
    pad_after = int(np.floor(lag / 2))
    return np.concatenate([np.full(pad_before, np.nan), d, np.full(pad_after, np.nan)])


def min_dist(pt, pt_set):
    """minDist: minimum Euclidean distance from ``pt`` to any point in ``pt_set``."""
    pt = np.asarray(pt, dtype=float)
    pt_set = np.asarray(pt_set, dtype=float)
    dist_sq = (pt[0] - pt_set[:, 0]) ** 2 + (pt[1] - pt_set[:, 1]) ** 2
    return np.sqrt(np.min(dist_sq))


def events_to_timeseries(t_indices, n, val=1):
    """eventsToTimeseries: length-n array with ``val`` at ``t_indices``, else 0."""
    a = np.zeros(n)
    t_indices = np.asarray(t_indices, dtype=int)
    valid = (t_indices >= 0) & (t_indices < n)
    if np.isscalar(val):
        a[t_indices[valid]] = val
    else:
        a[t_indices[valid]] = np.asarray(val)[valid]
    return a


def get_contiguous_segments(x):
    """getContiguousSegments: (N, 2) array of inclusive [start, end] non-NaN runs."""
    bad = np.isnan(np.asarray(x, dtype=float))
    good = ~bad
    if not good.any():
        return np.empty((0, 2), dtype=int)
    starts = np.where(good & np.concatenate([[True], bad[:-1]]))[0]
    ends = np.where(good & np.concatenate([bad[1:], [True]]))[0]
    return np.column_stack([starts, ends])


def runmean2(x, k):
    """runmean2: centered running mean with the R end-rule correction.

    Replicates ``caTools::runmean`` followed by the symmetric end-window fix in
    the R helper ``runmean2``. Accepts a 1D or 2D (n, cols) array.
    """
    x = np.asarray(x, dtype=np.float64)
    squeeze = False
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    n = x.shape[0]
    out = np.zeros_like(x)
    half_k = int(np.ceil(k / 2))
    for col in range(x.shape[1]):
        out[:, col] = ndimage.uniform_filter1d(x[:, col], size=int(k), mode="nearest")
        for i in range(min(half_k, n)):
            out[i, col] = np.mean(x[:max(1, 2 * i + 1), col])
            out[n - 1 - i, col] = np.mean(x[n - 1 - 2 * i:, col])
    return out[:, 0] if squeeze else out


# =============================================================================
# interpArc (src/interparc.cpp)
# =============================================================================

def interp_arc(xy, n_out):
    """interpArc: resample a path to ``n_out`` equally arc-spaced points."""
    xy = np.asarray(xy, dtype=np.float64)
    diffs = np.diff(xy, axis=0)
    seg_lengths = np.sqrt((diffs ** 2).sum(axis=1))
    cum_dist = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    max_dist = cum_dist[-1]
    out = np.zeros((n_out, 2))
    out[0] = xy[0]
    out[-1] = xy[-1]
    i = 0
    j = 1
    target = max_dist / (n_out - 1) * j
    while i < len(xy) - 1 and j < n_out - 1:
        if cum_dist[i] <= target < cum_dist[i + 1]:
            frac = (target - cum_dist[i]) / (cum_dist[i + 1] - cum_dist[i])
            out[j] = (1 - frac) * xy[i] + frac * xy[i + 1]
            j += 1
            target = max_dist / (n_out - 1) * j
        else:
            i += 1
    return out


# =============================================================================
# Morphology (src/dilateAndErode.cpp, src/thinImage.cpp)
# =============================================================================

def box_dilate(binary_img, iters):
    """boxDilate: 3x3 (8-connected) binary dilation for ``iters`` iterations."""
    if iters <= 0:
        return (np.asarray(binary_img) > 0).astype(np.float64)
    struct = np.ones((3, 3), dtype=bool)
    result = np.asarray(binary_img) > 0
    for _ in range(int(iters)):
        result = binary_dilation(result, struct)
    return result.astype(np.float64)


def box_erode(binary_img, iters):
    """boxErode: 3x3 (8-connected) binary erosion for ``iters`` iterations."""
    if iters <= 0:
        return (np.asarray(binary_img) > 0).astype(np.float64)
    struct = np.ones((3, 3), dtype=bool)
    result = np.asarray(binary_img) > 0
    for _ in range(int(iters)):
        result = binary_erosion(result, struct)
    return result.astype(np.float64)


def thin_image(binary_img, max_iters=None):
    """thinImage: double-LUT morphological thinning (skeletonization).

    Exact port of ``src/thinImage.cpp``. Because a pixel eroded during a sub-pass
    still counts as foreground for the remainder of that sub-pass, each sub-pass
    is equivalent to a parallel thinning step and can be vectorised: compute the
    9-bit neighbourhood code for every pixel, then delete all pixels whose LUT
    value is 0.
    """
    img = (np.asarray(binary_img) > 0).astype(np.uint8)
    # Set edges to zero (the C++ routine does this first).
    img[0, :] = 0
    img[-1, :] = 0
    img[:, 0] = 0
    img[:, -1] = 0
    if max_iters is None:
        max_iters = max(img.shape)
    max_subpasses = 2 * int(max_iters)
    it = 0
    while it < max_subpasses:
        changed = False
        for lut in (_THIN_LUT1, _THIN_LUT2):
            code = ndimage.correlate(img.astype(np.int32), _THIN_KERNEL,
                                     mode="constant", cval=0)
            remove = (img == 1) & (lut[code] == 0)
            if remove.any():
                img[remove] = 0
                changed = True
            it += 1
            if it >= max_subpasses:
                break
        if not changed:
            break
    return img.astype(np.float64)


# =============================================================================
# getWormWidths (src/warpWorm.cpp)
# =============================================================================

def get_worm_widths(labeled_img, dL, start_point, angles):
    """getWormWidths: worm width (positive/negative steps) along the backbone.

    Exact port of ``getWormWidths`` in ``src/warpWorm.cpp``. Returns an
    ``(len(angles) + 1, 2)`` array of [posSteps, negSteps] at each backbone point.
    """
    labeled_img = np.asarray(labeled_img)
    rows, cols = labeled_img.shape
    n_angles = len(angles)
    widths = np.zeros((n_angles + 1, 2))
    ybb, xbb = float(start_point[0]), float(start_point[1])

    for i in range(n_angles + 1):
        angle = angles[min(i, n_angles - 1)]
        perpx = np.cos(angle + np.pi / 2)
        perpy = np.sin(angle + np.pi / 2)

        pos_steps = 0
        x, y = xbb, ybb
        while 0 <= x < cols and 0 <= y < rows:
            if labeled_img[int(y), int(x)] == 0:
                break
            pos_steps += 1
            x = xbb + perpx * pos_steps
            y = ybb + perpy * pos_steps

        neg_steps = 0
        x, y = xbb, ybb
        while 0 <= x < cols and 0 <= y < rows:
            if labeled_img[int(y), int(x)] == 0:
                break
            neg_steps += 1
            x = xbb - perpx * neg_steps
            y = ybb - perpy * neg_steps

        widths[i, 0] = pos_steps
        widths[i, 1] = neg_steps

        if i < n_angles:
            xbb += dL * np.cos(angles[i])
            ybb += dL * np.sin(angles[i])

    return widths


# =============================================================================
# Graph-based centerline extraction (getGraphFromThinnedImage, R helpers)
# =============================================================================

def get_graph_from_thinned_image(thinned):
    """getGraphFromThinnedImage: build a graph from a thinned (skeleton) image.

    Skeleton pixels become nodes; orthogonal neighbours (distance 1) are always
    connected, and diagonal neighbours (distance sqrt(2)) are connected only when
    neither of the two "corner" pixels is set (avoids diagonal shortcuts across a
    filled 2x2 block). Node order follows ``np.argwhere`` (row-major).
    """
    nodes = np.argwhere(thinned > 0)  # (row, col) = (y, x)
    if len(nodes) == 0:
        return None, nodes

    d = cdist(nodes, nodes)
    np.fill_diagonal(d, np.inf)

    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))

    ri, ci = np.where(d < 1.5)
    mask = ri < ci  # upper triangle only
    ri, ci = ri[mask], ci[mask]
    for a, b in zip(ri, ci):
        dist = d[a, b]
        if dist <= 1.1:
            G.add_edge(int(a), int(b))
        else:  # diagonal neighbour
            pt1 = nodes[a]
            pt2 = nodes[b]
            if not (thinned[pt1[0], pt2[1]] > 0) and not (thinned[pt2[0], pt1[1]] > 0):
                G.add_edge(int(a), int(b))
    return G, nodes


def is_tree(G):
    """isTree: connected and acyclic (equivalent to the R mst comparison)."""
    if G is None or G.number_of_nodes() == 0:
        return False
    return nx.is_tree(G)


def get_tree_diameter_path(G):
    """getTreeDiameterPath: node indices along the longest shortest path.

    Two breadth-first searches (edges are unit-weight): from an arbitrary node to
    the farthest node ``end1``, then from ``end1`` to the farthest node ``end2``.
    """
    start = next(iter(G.nodes))
    lengths = nx.single_source_shortest_path_length(G, start)
    end1 = max(lengths, key=lengths.get)
    lengths2 = nx.single_source_shortest_path_length(G, end1)
    end2 = max(lengths2, key=lengths2.get)
    return nx.shortest_path(G, end1, end2)
